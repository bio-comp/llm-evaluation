"""Independent checks for the finite shared-error diagnostic."""

from fractions import Fraction as F
from itertools import product
import json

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
