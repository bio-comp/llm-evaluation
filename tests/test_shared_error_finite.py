"""Independent checks for the finite shared-error diagnostic."""

from collections.abc import Callable
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
from typing import cast

import pytest

from llm_evaluation import shared_error_finite as finite


def bit_probability(path, p):
    return p ** sum(path) * (1 - p) ** (len(path) - sum(path))


def oracle(q, p, w, g, c):
    """Directly enumerate binary paths, without production count formulas."""
    masses = {}
    for h in product((0, 1), repeat=10):
        left, right = h[:5], h[5:]
        separate = (
            (1 - w) * bit_probability(left, q)
            + w * (bit_probability(left[:1], q) if len(set(left)) == 1 else 0)
        ) * (
            (1 - w) * bit_probability(right, q)
            + w * (bit_probability(right[:1], q) if len(set(right)) == 1 else 0)
        )
        human = (1 - g) * separate + g * (
            bit_probability(h[:1], q) if len(set(h)) == 1 else 0
        )
        for pair in product((0, 1), repeat=2):
            judge = (1 - c) * bit_probability(pair, p) + c * (
                bit_probability(pair[:1], p) if pair[0] == pair[1] else 0
            )
            key = (sum(left), sum(right), *pair)
            masses[key] = masses.get(key, F(0)) + human * judge
    return {k: v for k, v in masses.items() if v}


@pytest.mark.parametrize(
    "q,p,w,g,c",
    [
        (F(1, 4), F(3, 8), F(1, 2), F(1, 4), F(1, 4)),
        (F(3, 4), F(3, 4), F(0), F(0), F(0)),
    ],
)
def test_conditional_outcomes(q, p, w, g, c):
    assert finite.conditional_outcomes(q, p, w, g, c) == oracle(q, p, w, g, c)


def test_tiny_lattice():
    law = {-2: F(1, 6), 0: F(1, 3), 3: F(1, 2)}
    for n in (1, 2, 3):
        expected = {}
        for paths in product(law, repeat=n):
            k = sum(paths)
            prob = F(1)
            for x in paths:
                prob *= law[x]
            expected[F(k, n)] = expected.get(F(k, n), F(0)) + prob
        dist = finite.sampling(law, n, n)
        assert {
            F(x, dist.scale): F(v, dist.denominator) for x, v in dist.points()
        } == expected
        mean = sum(x * p for x, p in expected.items())
        assert dist.mean == mean
        assert dist.variance == sum((x - mean) ** 2 * p for x, p in expected.items())


def test_threshold_and_decisions():
    # Probability exactly 1/20 at the upper value; equality is not rejection.
    dist = finite.sampling({0: F(19, 20), 1: F(1, 20)}, 1, 64)
    assert finite.radius(dist, F(0)) == 0
    assert finite.cutoff(dist) == 0
    assert dist.probability(lambda x: x > 0) == F(1, 20)
    assert dist.probability(lambda x: x >= 0) == 1
    d = finite.decision_masses(dist, F(0), F(0))
    assert d == (F(19, 20), F(1, 20), F(0), F(0))
    assert finite.decision_masses(dist, F(0), F(1, 64)) == (0, 0, 1, 0)
    other = finite.sampling({2: F(1)}, 1, 64)
    assert finite.decision_masses(other, F(0), F(0)) == (0, 0, 0, 1)


def test_conditional_mixing_and_omitted_correction():
    cell = finite.Cell(w="0", g="0", s="1/8", c="0")
    for estimator in finite.ESTIMATORS:
        single, repeated = finite.task_laws(cell, estimator)
        mean = sum(F(x, finite.SCALES[estimator]) * p for x, p in single.items())
        assert mean == F(1, 64)
        d = finite.sampling(single, 64, 64 * finite.SCALES[estimator])
        copied = finite.sampling(single, 16, 16 * finite.SCALES[estimator])
        assert copied.variance == 4 * d.variance
        wrong = finite.combine(single, single)
        if estimator == "known":
            assert repeated != wrong
    # With iid votes the uncorrected score has positive bias.
    observations = finite.conditional_outcomes(F(1, 4), F(3, 8), F(0), F(0), F(0))
    corrected = sum(
        F(finite.score(x, F(1, 4), "same"), 100) * p for x, p in observations.items()
    )
    uncorrected = sum(
        (i - F(a, 5)) * (j - F(a, 5)) * p for (a, b, i, j), p in observations.items()
    )
    assert corrected == F(1, 64)
    assert uncorrected - corrected == F(3, 80)


def test_population_expectations():
    for w, g, s, c in product(("0", "1/2"), ("0", "1/4"), ("0", "1/8"), ("0", "1/4")):
        cell = finite.Cell(w=w, g=g, s=s, c=c)
        W, G, S, C = map(F, (w, g, s, c))
        v = F(3, 16)
        expected = {
            "known": S * S + C * (v - S * S),
            "cross": S * S + C * (v - S * S) + G * v,
            "same": S * S + C * (v - S * S) + (G + (1 - G) * W) * v,
        }
        for e in finite.ESTIMATORS:
            single, two = finite.task_laws(cell, e)
            assert sum(single.values()) == sum(two.values()) == 1
            scale = finite.SCALES[e]
            assert sum(F(x, scale) * p for x, p in single.items()) == expected[e]
            assert sum(F(x, 2 * scale) * p for x, p in two.items()) == expected[e]


def test_round_control():
    rows = finite.round_control()
    assert len(rows) == 2
    for row in rows:
        assert row["persistent"] == 0
        assert row["coupled"] == row["renewed"] == F(1, 64)


def test_ingress():
    raw = finite.development_bytes()
    assert len(finite.load_design(raw).cells) == 16
    wrong = json.loads(raw)
    wrong["cells"][0]["w"] = "0/1"
    with pytest.raises(ValueError):
        finite.load_design(json.dumps(wrong).encode())
    with pytest.raises(ValueError):
        finite.load_design(raw.replace(b'"arm":', b'"arm":"development","arm":'))
    wrong = json.loads(raw)
    wrong["cells"][-1] = wrong["cells"][0]
    with pytest.raises(ValueError):
        finite.load_design(json.dumps(wrong).encode())


def test_result_metrics_and_structural_negative_controls():
    # A fixed law containing a wrong singleton and neither.
    dist = finite.sampling({0: F(1, 4), 1: F(1, 4), 2: F(1, 2)}, 1, 64)
    cell = finite.Cell(w="0", g="0", s="0", c="0")
    cal = finite.calibrate("known", "copied").model_copy(
        update={"radius": F(0), "cutoff": F(1, 64)}
    )
    row = finite.make_row(cell, "known", "copied", False, dist, cal)
    assert row.expectation == F(5, 256)
    assert row.variance == F(11, 65536)
    assert row.mse == row.variance + row.bias**2
    assert row.coverage_target == F(1, 4)
    assert row.rejection == F(1, 2)
    assert row.correct_singleton == row.wrong_singleton == F(1, 4)
    assert row.both == 0 and row.neither == F(1, 2)
    assert row.error_among_decisions == F(1, 2)
    assert row.undercoverage and row.excessive_null_rejection
    # Identical crossed moments, different known-q moments.
    global_shock = finite.Cell(w="0", g="1/4", s="0", c="0")
    coupled = finite.Cell(w="0", g="0", s="0", c="1/4")

    def mean(cell, e):
        law, _ = finite.task_laws(cell, e)
        return sum(F(x, finite.SCALES[e]) * p for x, p in law.items())

    assert mean(global_shock, "cross") == mean(coupled, "cross") == F(3, 64)
    assert mean(global_shock, "known") == 0
    assert mean(coupled, "known") == F(3, 64)


def test_complete_contract_on_tiny_panels(monkeypatch):
    # Only test execution uses a tiny allocation; production fixed panels unchanged.
    monkeypatch.setitem(finite.TASKS, "fresh", 2)
    monkeypatch.setitem(finite.TASKS, "copied", 1)
    monkeypatch.setitem(finite.TASKS, "repeated", 1)
    finite.calibrate.cache_clear()
    try:
        raw = finite.development_bytes()
        report = finite.evaluate(raw)
        keys = [(r.identity(), r.estimator, r.panel, r.analysis) for r in report.rows]
        expected = [
            (cell, e, p, a)
            for cell in finite.development_grid()
            for e in ("same", "cross", "known")
            for p, a in (
                ("fresh", "correct"),
                ("copied", "correct"),
                ("copied", "naive"),
                ("repeated", "correct"),
                ("repeated", "naive"),
            )
        ]
        assert keys == expected
        assert len(keys) == len(set(keys)) == 240
        encoded = report.model_dump_json()
        assert finite.Report.model_validate_json(encoded).model_dump_json() == encoded
        assert finite.evaluate(raw).model_dump_json() == encoded
        for row in report.rows:
            assert (
                row.correct_singleton + row.wrong_singleton + row.both + row.neither
                == 1
            )
            assert row.mse == row.variance + row.bias**2
        invalid = json.loads(encoded)
        invalid["rows"][1] = invalid["rows"][0]
        with pytest.raises(ValueError):
            finite.Report.model_validate_json(json.dumps(invalid))
    finally:
        finite.calibrate.cache_clear()


def test_challenge_and_cli_invalid(tmp_path):
    import subprocess
    import sys

    cells = [
        dict(w=w, g=g, s=s, c=c)
        for w, g, c in (
            ("1/3", "0", "0"),
            ("0", "1/16", "0"),
            ("0", "0", "1/16"),
            ("1/3", "1/16", "1/16"),
        )
        for s in ("0", "1/8")
    ]
    raw = json.dumps(
        dict(version="shared-error-finite-v1", arm="challenge", cells=cells)
    ).encode()
    assert len(finite.load_design(raw).cells) == 8
    for bad in (
        raw.replace(b'"1/3"', b'"1/2"'),
        raw.replace(b'"1/16"', b'"1/128"'),
        b" " * 16385,
        b"\xff",
    ):
        with pytest.raises(ValueError):
            finite.load_design(bad)
    invalid = tmp_path / "bad.json"
    invalid.write_text("{}")
    proc = subprocess.run(
        [sys.executable, "scripts/evaluate_shared_error_finite.py", str(invalid)],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2 and not proc.stdout
    assert b"shared_error_finite_rejected" in proc.stderr


# Fixed production counts, not the tiny-panel monkeypatch above.
ProductionProbe = tuple[
    finite.Report,
    dict[str, finite.Distribution],
    dict[tuple[finite.Panel, bool], tuple[finite.Panel, finite.Distribution]],
]


@pytest.fixture(scope="module")
def production_probe() -> ProductionProbe:
    retained: dict[str, finite.Distribution] = {}
    routed: dict[
        tuple[finite.Panel, bool], tuple[finite.Panel, finite.Distribution]
    ] = {}
    original_make_row = finite.make_row

    def retain(key: str, dist: finite.Distribution) -> None:
        if key.startswith("0:0:0:0:cross:"):
            retained[key.rsplit(":", 1)[1]] = dist

    def observe(
        cell: finite.Cell,
        e: finite.Estimator,
        panel: finite.Panel,
        naive: bool,
        dist: finite.Distribution,
        cal: finite.Calibration,
    ) -> finite.Row:
        if cell.identity() == ("0", "0", "0", "0") and e == "cross":
            routed[panel, naive] = (cal.panel, dist)
        return original_make_row(cell, e, panel, naive, dist, cal)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(finite, "make_row", observe)
        finite.calibrate.cache_clear()
        report = finite.evaluate(finite.development_bytes(), retain=retain)
    return report, retained, routed


def _crossed_row(
    report: finite.Report,
    cell: tuple[str, str, str, str],
    panel: finite.Panel,
    analysis: str = "correct",
) -> finite.Row:
    return next(
        r
        for r in report.rows
        if r.identity() == cell
        and r.estimator == "cross"
        and r.panel == panel
        and r.analysis == analysis
    )


def _clean_crossed_integer_counts(tasks: int) -> tuple[dict[int, int], int]:
    """Independent integer paths and direct convolution, no candidate arithmetic.

    For q=1/4, one residual numerator 5*J-sum(H) has five human
    Bernoulli draws and one independent judgment. The six bits have
    denominator 4**6 and weight 3**number_of_zero_bits. At q=3/4
    both residuals reverse sign, preserving their product law.
    """
    from collections import Counter

    residual: Counter[int] = Counter()
    for bits in product((0, 1), repeat=6):
        residual[5 * bits[0] - sum(bits[1:])] += 3 ** (6 - sum(bits))
    one: Counter[int] = Counter()
    for x, nx in residual.items():
        for y, ny in residual.items():
            one[x * y] += nx * ny
    assert sum(one.values()) == 4**12
    counts: Counter[int] = Counter({0: 1})
    for _ in range(tasks):
        nxt: Counter[int] = Counter()
        for total, n in counts.items():
            for score, weight in one.items():
                nxt[total + score] += n * weight
        counts = nxt
    denominator = 4 ** (12 * tasks)
    assert sum(counts.values()) == denominator
    return dict(counts), denominator


def test_production_allocations_and_copied_law(
    production_probe: ProductionProbe,
) -> None:
    report, retained, routed = production_probe
    # Verify the real report's cost metadata, including all estimators and
    # both analyses. The fixed counts are the experimental design, not TASKS.
    expected = {"fresh": (64, 64), "copied": (16, 16), "repeated": (32, 64)}
    for row in report.rows:
        tasks, rounds = expected[row.panel]
        assert row.nominal_rows == 64
        assert row.independent_tasks == tasks
        assert row.genuine_rounds == rounds
        assert row.votes_both_pools == 10 * rounds
        assert row.judge_calls == 2 * rounds
        assert (
            row.marginal_votes_required
            == {"same": 5 * rounds, "cross": 10 * rounds, "known": None}[row.estimator]
        )
        w, g, c = (F(row.w), F(row.g), F(row.c))
        assert row.expected_human_draws == rounds * (10 - 9 * g - 8 * w * (1 - g))
        assert row.expected_judge_draws == rounds * (2 - c)

    # Fourfold copying of each independent original weights every score
    # numerator by four and divides by 64, identical to the 16-original mean.
    counts, den = _clean_crossed_integer_counts(16)
    original_law = {F(x, 25 * 16): F(n, den) for x, n in counts.items()}
    copy_law = {F(4 * x, 25 * 64): F(n, den) for x, n in counts.items()}
    assert original_law == copy_law
    observed = retained["copied"]
    assert {
        F(x, observed.scale): F(n, observed.denominator) for x, n in observed.points()
    } == original_law, "copied production law is not the law of 16 originals"
    assert routed["copied", False][1] is observed
    assert routed["copied", True][1] is observed


def test_production_crossed_clean_calibration_and_strict_tails(
    production_probe: ProductionProbe,
) -> None:
    report, _, _ = production_probe
    cell = ("0", "0", "0", "0")
    fresh = _crossed_row(report, cell, "fresh")
    copied = _crossed_row(report, cell, "copied")
    naive = _crossed_row(report, cell, "copied", "naive")
    assert fresh.variance == F(81, 102400)
    assert copied.variance == naive.variance == F(81, 25600)
    assert (fresh.cutoff, fresh.radius) == (F(3, 64), F(91, 1600))
    assert (copied.cutoff, copied.radius) == (F(19, 200), F(183, 1600))
    assert (naive.cutoff, naive.radius) == (F(3, 64), F(91, 1600))
    # Strict finite tail on the same 16-original integer mass table, not a
    # numerical approximation or a golden emitted by the implementation.
    for n, rows in ((64, (fresh,)), (16, (copied, naive))):
        counts, den = _clean_crossed_integer_counts(n)
        for row in rows:
            strict = F(
                sum(k for x, k in counts.items() if F(x, 25 * n) > row.cutoff), den
            )
            inclusive = F(
                sum(k for x, k in counts.items() if F(x, 25 * n) >= row.cutoff), den
            )
            if row.analysis == "correct":
                assert strict < inclusive  # supported cutoff has a positive tie mass
            else:
                assert strict == inclusive  # fresh cutoff lies off the copied lattice
            assert row.rejection == strict
            assert row.coverage_target == F(
                sum(k for x, k in counts.items() if abs(F(x, 25 * n)) <= row.radius),
                den,
            )
    assert copied.rejection <= F(1, 20) < naive.rejection


def test_production_repeated_state_and_naive_routing(
    production_probe: ProductionProbe,
) -> None:
    report, retained, routed = production_probe
    cell = ("0", "0", "1/8", "1/4")
    fresh = _crossed_row(report, cell, "fresh")
    repeated = _crossed_row(report, cell, "repeated")
    naive = _crossed_row(report, cell, "repeated", "naive")
    # For independent human pools, conditional crossed mean is
    # s**2+c*p*(1-p). The four p values are 1/8,3/8,5/8,7/8.
    means = [
        F(1, 64) + F(1, 4) * p * (1 - p) for p in (F(1, 8), F(3, 8), F(5, 8), F(7, 8))
    ]
    mu = sum(means, F(0)) / 4
    var_state = sum((x - mu) ** 2 for x in means) / 4
    assert var_state == F(1, 4096)
    assert fresh.variance == F(101319, 104857600)
    assert repeated.variance - fresh.variance == var_state / 64 == F(1, 262144)
    assert naive.variance == repeated.variance
    # The two clean calibration thresholds happen to be numerically equal.
    # Observe which real Calibration object reaches production make_row:
    # the panel's own for correct, fresh for naive, with unchanged law.
    for use_naive, expected_calibration in ((False, "repeated"), (True, "fresh")):
        actual_calibration, actual_law = routed["repeated", use_naive]
        assert actual_calibration == expected_calibration
        assert actual_law is retained["repeated"]


@pytest.mark.parametrize("chunk_size", [None, 4096])
def test_cli_read_volume(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    chunk_size: int | None,
) -> None:
    import io
    import runpy
    import sys

    class ObservedInput(io.BytesIO):
        def __init__(self, raw: bytes) -> None:
            super().__init__(raw)
            self.requests: list[int] = []
            self.consumed = 0

        def read(self, size: int = -1) -> bytes:
            self.requests.append(size)
            value = super().read(
                min(size, chunk_size) if chunk_size is not None and size >= 0 else size
            )
            self.consumed += len(value)
            return value

    main = cast(
        Callable[[], None],
        runpy.run_path("scripts/evaluate_shared_error_finite.py")["main"],
    )
    path = tmp_path / "long.json"
    stream = ObservedInput(finite.development_bytes().ljust(65536, b" "))

    def open_design(self: Path, mode: str = "r", buffering: int = -1) -> ObservedInput:
        assert self == path
        assert mode == "rb" and buffering == 0
        return stream

    monkeypatch.setattr(Path, "open", open_design)
    monkeypatch.setattr(sys, "argv", ["evaluate_shared_error_finite.py", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "shared_error_finite_rejected" in captured.err
    expected_requests = [16385] if chunk_size is None else [16385, 12289, 8193, 4097, 1]
    assert stream.requests == expected_requests, f"read requests: {stream.requests}"
    assert stream.consumed == 16385, f"consumed {stream.consumed} bytes"


def test_cli_exact_size_boundary(
    production_probe: ProductionProbe,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import runpy
    import sys

    report, _, _ = production_probe
    main = cast(
        Callable[[], None],
        runpy.run_path("scripts/evaluate_shared_error_finite.py")["main"],
    )
    raw = finite.development_bytes()
    assert finite.load_design(raw.ljust(16384, b" ")) == finite.load_design(raw)
    with pytest.raises(ValueError, match="design exceeds 16 KiB"):
        finite.load_design(raw.ljust(16385, b" "))
    path = tmp_path / "design.json"
    monkeypatch.setattr(sys, "argv", ["evaluate_shared_error_finite.py", str(path)])
    path.write_bytes(raw.ljust(16384, b" "))
    main()
    output = capsys.readouterr()
    assert output.out == report.model_dump_json(indent=2) + "\n" and not output.err
    for bad in (
        raw.ljust(16385, b" "),
        raw.replace(b'"arm":', b'"arm":"development","arm":'),
        b"\xff",
        None,
    ):
        if bad is None:
            path = tmp_path / "missing.json"
            monkeypatch.setattr(
                sys, "argv", ["evaluate_shared_error_finite.py", str(path)]
            )
        else:
            path.write_bytes(bad)
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert not captured.out
        assert "shared_error_finite_rejected" in captured.err
