"""Exact finite-task behavior of three shared-error scores under known laws."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal, Inexact, MAX_EMAX, MIN_EMIN, Rounded, localcontext
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from math import comb, gcd, lcm
import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Estimator = Literal["same", "cross", "known"]
Panel = Literal["fresh", "copied", "repeated"]
Arm = Literal["development", "challenge"]
ESTIMATORS: tuple[Estimator, ...] = ("same", "cross", "known")
PANELS: tuple[Panel, ...] = ("fresh", "copied", "repeated")
SCALES: dict[Estimator, int] = {"same": 100, "cross": 25, "known": 16}
TASKS: dict[Panel, int] = {"fresh": 64, "copied": 16, "repeated": 32}
PMF = dict[int, F]
Observation = tuple[int, int, int, int]
Q = (F(1, 4), F(3, 4))
ALPHA = F(1, 20)
SIGNALS = (F(0), F(1, 64))
MAX_DESIGN_BYTES = 16_384


class Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


def rational(value: object) -> F:
    if type(value) is F:
        return value
    if isinstance(value, str) and len(value) <= 4096:
        if re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", value):
            f = F(value)
            if str(f) == value:
                return f
    raise ValueError("expected a canonical reduced fraction string")


Exact = Annotated[F, BeforeValidator(rational)]


class Cell(Record):
    w: str
    g: str
    s: Literal["0", "1/8"]
    c: str

    @model_validator(mode="after")
    def bounded(self) -> Self:
        for raw, upper in ((self.w, F(1, 2)), (self.g, F(1, 4)), (self.c, F(1, 4))):
            if len(raw) > 7:
                raise ValueError("excessive probability length")
            f = rational(raw)
            if not 0 <= f <= upper or f.denominator > 64:
                raise ValueError("probability outside bounded design")
        return self

    def identity(self) -> tuple[str, str, str, str]:
        return self.w, self.g, self.s, self.c


def development_grid() -> list[tuple[str, str, str, str]]:
    return list(product(("0", "1/2"), ("0", "1/4"), ("0", "1/8"), ("0", "1/4")))


class Design(Record):
    version: Literal["shared-error-finite-v1"]
    arm: Arm
    cells: Annotated[tuple[Cell, ...], Field(min_length=1, max_length=16)]

    @model_validator(mode="after")
    def complete(self) -> Self:
        ids = [cell.identity() for cell in self.cells]
        if self.arm == "development":
            if ids != development_grid():
                raise ValueError("expected the unchanged ordered 16-cell grid")
        else:
            # Exactly one intermediate level for each factor alone and jointly,
            # with matched signals. Reject endpoint or duplicate challenge cells.
            if len(ids) != 8 or len(set(ids)) != 8:
                raise ValueError("expected eight distinct challenge cells")
            masks: dict[tuple[bool, ...], set[tuple[str, str, str]]] = defaultdict(set)
            for w, g, s, c in ids:
                values = (F(w), F(g), F(c))
                if any(
                    v == hi
                    for v, hi in zip(values, (F(1, 2), F(1, 4), F(1, 4)), strict=True)
                ):
                    raise ValueError("challenge factors must be zero or intermediate")
                mask = tuple(bool(v) for v in values)
                masks[mask].add((w, g, c))
                if (w, g, "1/8" if s == "0" else "0", c) not in ids:
                    raise ValueError("challenge signals must be paired")
            if set(masks) != {
                (True, False, False),
                (False, True, False),
                (False, False, True),
                (True, True, True),
            }:
                raise ValueError("expected isolated and joint challenge settings")
            if any(len(v) != 1 for v in masks.values()):
                raise ValueError("one paired setting per mask required")
        return self


def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON member")
        out[key] = value
    return out


def load_design(raw: bytes) -> Design:
    if len(raw) > MAX_DESIGN_BYTES:
        raise ValueError("design exceeds 16 KiB")
    try:
        json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc
    return Design.model_validate_json(raw)


def development_bytes() -> bytes:
    return (
        Design(
            version="shared-error-finite-v1",
            arm="development",
            cells=tuple(
                Cell(w=w, g=g, s="0" if s == "0" else "1/8", c=c)
                for w, g, s, c in development_grid()
            ),
        ).model_dump_json(indent=2)
        + "\n"
    ).encode()


def binomial5(q: F, k: int) -> F:
    return F(comb(5, k)) * q**k * (1 - q) ** (5 - k)


def shared_count(q: F, k: int) -> F:
    return 1 - q if k == 0 else q if k == 5 else F(0)


def pair_mass(a: int, b: int, p: F, c: F) -> F:
    iid = p ** (a + b) * (1 - p) ** (2 - a - b)
    shared = (p if a else 1 - p) if a == b else F(0)
    return (1 - c) * iid + c * shared


def conditional_outcomes(q: F, p: F, w: F, g: F, c: F) -> dict[Observation, F]:
    """Count-valued conditional distribution; pool votes retain all dependence."""
    pool = [(1 - w) * binomial5(q, k) + w * shared_count(q, k) for k in range(6)]
    out = {}
    for a, b, i, j in product(range(6), range(6), (0, 1), (0, 1)):
        human = (1 - g) * pool[a] * pool[b] + (g * shared_count(q, a) if a == b else 0)
        mass = human * pair_mass(i, j, p, c)
        if mass:
            out[a, b, i, j] = mass
    if sum(out.values()) != 1:
        raise ArithmeticError("conditional mass not one")
    return out


def combine(a: PMF, b: PMF) -> PMF:
    out: PMF = defaultdict(F)
    for x, px in a.items():
        for y, py in b.items():
            out[x + y] += px * py
    return dict(out)


def score(o: Observation, q: F, estimator: Estimator) -> int:
    a, b, i, j = o
    if estimator == "same":
        # denominator 100; correction A(1-A)/4.
        return 4 * (5 * i - a) * (5 * j - a) - a * (5 - a)
    if estimator == "cross":
        return (5 * i - a) * (5 * j - b)
    v = int(4 * q)
    return (4 * i - v) * (4 * j - v)


def task_laws(cell: Cell, estimator: Estimator) -> tuple[PMF, PMF]:
    """The second PMF is the sum of two fresh rounds conditional on one item."""
    w, g, s, c = map(F, cell.identity())
    single: PMF = defaultdict(F)
    double: PMF = defaultdict(F)
    for q, sign in product(Q, (-1, 1)):
        conditional: PMF = defaultdict(F)
        for obs, mass in conditional_outcomes(q, q + sign * s, w, g, c).items():
            conditional[score(obs, q, estimator)] += mass
        for x, p in conditional.items():
            single[x] += p / 4
        for x, p in combine(conditional, conditional).items():
            double[x] += p / 4
    if sum(single.values()) != 1 or sum(double.values()) != 1:
        raise ArithmeticError("task mass not one")
    return dict(single), dict(double)


@dataclass(frozen=True)
class Distribution:
    lo: int
    step: int
    scale: int
    counts: tuple[int, ...]
    denominator: int

    def points(self) -> Iterator[tuple[int, int]]:
        for i, n in enumerate(self.counts):
            if n:
                yield self.lo + i * self.step, n

    @property
    def mean(self) -> F:
        return F(sum(x * n for x, n in self.points()), self.scale * self.denominator)

    @property
    def variance(self) -> F:
        return (
            F(
                sum(x * x * n for x, n in self.points()),
                self.scale**2 * self.denominator,
            )
            - self.mean**2
        )

    def probability(self, predicate: Callable[[F], bool]) -> F:
        return F(
            sum(n for x, n in self.points() if predicate(F(x, self.scale))),
            self.denominator,
        )


def sampling(law: PMF, n: int, scale: int) -> Distribution:
    """Exact radix-packed polynomial power, one exponent per independent task.

    Integer Decimal arithmetic uses the standard-library arbitrary precision
    engine. Each coefficient is strictly smaller than the radix, so no carry
    crosses a coefficient boundary. Traps forbid rounding or inexact work.
    """
    if (
        not law
        or n < 1
        or n > 64
        or scale < 1
        or any(p <= 0 for p in law.values())
        or sum(law.values()) != 1
    ):
        raise ValueError("invalid bounded sampling law")
    lo, hi = min(law), max(law)
    step = gcd(*(x - lo for x in law)) or 1
    den = lcm(*(p.denominator for p in law.values()))
    total = den**n
    width = len(str(total))
    size = (hi - lo) // step + 1
    coeff = [0] * size
    for x, p in law.items():
        coeff[(x - lo) // step] = int(p * den)
    outsize = (size - 1) * n + 1
    with localcontext() as ctx:
        ctx.prec = width * outsize + 1
        ctx.Emax = MAX_EMAX
        ctx.Emin = MIN_EMIN
        ctx.traps[Inexact] = True
        ctx.traps[Rounded] = True
        packed = Decimal("".join(str(x).zfill(width) for x in reversed(coeff)))
        digits = format(packed**n, "f").zfill(width * outsize)
    counts = tuple(int(digits[i : i + width]) for i in range(0, len(digits), width))[
        ::-1
    ]
    if len(counts) != outsize or sum(counts) != total:
        raise ArithmeticError("convolution mass not one")
    return Distribution(n * lo, step, scale, counts, total)


def radius(dist: Distribution, target: F) -> F:
    """Smallest attainable inclusive distance with at least 95% mass."""
    grouped: dict[F, int] = defaultdict(int)
    for x, n in dist.points():
        grouped[abs(F(x, dist.scale) - target)] += n
    mass = 0
    for d, n in sorted(grouped.items()):
        mass += n
        if mass * 20 >= 19 * dist.denominator:
            return d
    raise ArithmeticError("radius missing")


def cutoff(dist: Distribution) -> F:
    mass = 0
    for x, n in dist.points():
        mass += n
        if mass * 20 >= 19 * dist.denominator:
            return F(x, dist.scale)
    raise ArithmeticError("cutoff missing")


def decision_masses(dist: Distribution, target: F, r: F) -> tuple[F, F, F, F]:
    totals = [0, 0, 0, 0]
    for x, n in dist.points():
        estimate = F(x, dist.scale)
        matches = tuple(v for v in SIGNALS if abs(estimate - v) <= r)
        if len(matches) == 1:
            k = 0 if matches[0] == target else 1
        else:
            k = 2 if matches else 3
        totals[k] += n
    good, bad, both, neither = totals
    return (
        F(good, dist.denominator),
        F(bad, dist.denominator),
        F(both, dist.denominator),
        F(neither, dist.denominator),
    )


def law_for(cell: Cell, e: Estimator, panel: Panel) -> Distribution:
    one, two = task_laws(cell, e)
    n = TASKS[panel]
    rounds = 2 if panel == "repeated" else 1
    return sampling(two if rounds == 2 else one, n, n * rounds * SCALES[e])


class Calibration(Record):
    estimator: Estimator
    panel: Panel
    null_radius: Exact
    alternative_radius: Exact
    radius: Exact
    null_at_radius: Exact
    null_before_radius: Exact
    alternative_at_radius: Exact
    alternative_before_radius: Exact
    cutoff: Exact
    cutoff_tie: Exact
    strict_tail: Exact
    previous_cutoff: Exact | None
    previous_tail: Exact | None


@lru_cache(maxsize=9)
def calibrate(e: Estimator, panel: Panel) -> Calibration:
    null = law_for(Cell(w="0", g="0", s="0", c="0"), e, panel)
    alt = law_for(Cell(w="0", g="0", s="1/8", c="0"), e, panel)
    r0, r1 = radius(null, SIGNALS[0]), radius(alt, SIGNALS[1])
    k = cutoff(null)
    prev = max(
        (F(x, null.scale) for x, _ in null.points() if F(x, null.scale) < k),
        default=None,
    )
    result = Calibration(
        estimator=e,
        panel=panel,
        null_radius=r0,
        alternative_radius=r1,
        radius=max(r0, r1),
        null_at_radius=null.probability(lambda x: abs(x) <= r0),
        null_before_radius=null.probability(lambda x: abs(x) < r0),
        alternative_at_radius=alt.probability(lambda x: abs(x - SIGNALS[1]) <= r1),
        alternative_before_radius=alt.probability(lambda x: abs(x - SIGNALS[1]) < r1),
        cutoff=k,
        cutoff_tie=null.probability(lambda x: x == k),
        strict_tail=null.probability(lambda x: x > k),
        previous_cutoff=prev,
        previous_tail=null.probability(lambda x: x > prev)
        if prev is not None
        else None,
    )
    if result.strict_tail > ALPHA or (
        result.previous_tail is not None and result.previous_tail <= ALPHA
    ):
        raise ArithmeticError("invalid null cutoff")
    if (
        min(result.null_at_radius, result.alternative_at_radius) < 1 - ALPHA
        or max(result.null_before_radius, result.alternative_before_radius) >= 1 - ALPHA
    ):
        raise ArithmeticError("invalid radii")
    return result


class Row(Cell):
    estimator: Estimator
    panel: Panel
    analysis: Literal["correct", "naive"]
    independent_tasks: int
    nominal_rows: int
    genuine_rounds: int
    votes_both_pools: int
    marginal_votes_required: int | None
    judge_calls: int
    expected_human_draws: Exact
    expected_judge_draws: Exact
    privileged_q: bool
    target: Exact
    expectation: Exact
    bias: Exact
    variance: Exact
    mse: Exact
    squared_loss_risk: Exact
    radius: Exact
    interval_width: Exact
    cutoff: Exact
    coverage_target: Exact
    coverage_mean: Exact
    rejection: Exact
    rejection_kind: Literal["false_declaration", "detection"]
    correct_singleton: Exact
    wrong_singleton: Exact
    both: Exact
    neither: Exact
    unconditional_error: Exact
    abstention: Exact
    error_among_decisions: Exact | None
    undercoverage: bool
    excessive_null_rejection: bool


def make_row(
    cell: Cell,
    e: Estimator,
    panel: Panel,
    naive: bool,
    dist: Distribution,
    cal: Calibration,
) -> Row:
    w, g, s, c = map(F, cell.identity())
    target = s * s
    mu, var = dist.mean, dist.variance
    bias = mu - target
    risk = var + bias * bias
    r, k = cal.radius, cal.cutoff
    cover = dist.probability(lambda x: abs(x - target) <= r)
    coverage_mean = dist.probability(lambda x: abs(x - mu) <= r)
    rejection = dist.probability(lambda x: x > k)
    good, bad, both, neither = decision_masses(dist, target, r)
    rounds = TASKS[panel] * (2 if panel == "repeated" else 1)
    return Row(
        **cell.model_dump(),
        estimator=e,
        panel=panel,
        analysis="naive" if naive else "correct",
        independent_tasks=TASKS[panel],
        nominal_rows=64,
        genuine_rounds=rounds,
        votes_both_pools=rounds * 10,
        marginal_votes_required=rounds * (5 if e == "same" else 10)
        if e != "known"
        else None,
        judge_calls=rounds * 2,
        expected_human_draws=rounds * (g + (1 - g) * 2 * (w + 5 * (1 - w))),
        expected_judge_draws=rounds * (2 - c),
        privileged_q=e == "known",
        target=target,
        expectation=mu,
        bias=bias,
        variance=var,
        mse=risk,
        squared_loss_risk=risk,
        radius=r,
        interval_width=2 * r,
        cutoff=k,
        coverage_target=cover,
        coverage_mean=coverage_mean,
        rejection=rejection,
        rejection_kind="false_declaration" if s == 0 else "detection",
        correct_singleton=good,
        wrong_singleton=bad,
        both=both,
        neither=neither,
        unconditional_error=bad,
        abstention=both + neither,
        error_among_decisions=bad / (bad + good) if bad + good else None,
        undercoverage=cover < 1 - ALPHA,
        excessive_null_rejection=s == 0 and rejection > ALPHA,
    )


def round_control() -> list[dict[str, F]]:
    rows = []
    for q in Q:
        first: dict[tuple[int, int], F] = {}
        i_law: dict[tuple[int, ...], F] = {}
        c_law: dict[tuple[int, ...], F] = {}
        r_law: dict[tuple[int, ...], F] = {}
        for a, b in product((0, 1), repeat=2):
            first[a, b] = (
                sum((pair_mass(a, b, q + d, F(0)) for d in (-F(1, 8), F(1, 8))), F(0))
                / 2
            )
            if first[a, b] != pair_mass(a, b, q, F(1, 12)):
                raise ArithmeticError("first-round law mismatch")
        for a, b, x, y in product((0, 1), repeat=4):
            key = a, b, x, y
            i_law[key] = (
                sum(
                    (
                        pair_mass(a, b, q + d, F(0)) * pair_mass(x, y, q + d, F(0))
                        for d in (-F(1, 8), F(1, 8))
                    ),
                    F(0),
                )
                / 2
            )
            c_law[key] = pair_mass(a, b, q, F(1, 12)) * pair_mass(x, y, q, F(1, 12))
            r_law[key] = first[a, b] * first[x, y]
        if c_law != r_law:
            raise ArithmeticError("fresh condition and call laws differ")
        row = {"q": q}
        for name, law in (
            ("persistent", i_law),
            ("coupled", c_law),
            ("renewed", r_law),
        ):
            if sum(law.values()) != 1:
                raise ArithmeticError("round control mass not one")
            for a, b in first:
                if (
                    sum(law[a, b, x, y] for x, y in product((0, 1), repeat=2))
                    != first[a, b]
                ):
                    raise ArithmeticError("round-control marginal mismatch")
            row[name] = sum(
                (F((a - x) * (b - y), 2) * p for (a, b, x, y), p in law.items()), F(0)
            )
        if (row["persistent"], row["coupled"], row["renewed"]) != (
            F(0),
            F(1, 64),
            F(1, 64),
        ):
            raise ArithmeticError("round-control contrast mismatch")
        rows.append(row)
    return rows


class RoundControl(Record):
    q: Exact
    persistent: Exact
    coupled: Exact
    renewed: Exact


class Report(Record):
    version: Literal["shared-error-finite-result-v1"]
    arm: Arm
    calibrations: tuple[Calibration, ...]
    rows: tuple[Row, ...]
    round_control: tuple[RoundControl, ...]

    @model_validator(mode="after")
    def check_count(self) -> Self:
        cells = tuple(dict.fromkeys(r.identity() for r in self.rows))
        # Apply the input contract to the returned cell identities as well.
        Design(
            version="shared-error-finite-v1",
            arm=self.arm,
            cells=tuple(
                Cell(w=w, g=g, s="0" if s == "0" else "1/8", c=c)
                for w, g, s, c in cells
            ),
        )
        expected = [
            (cell, e, p, a)
            for cell in cells
            for e in ESTIMATORS
            for p in PANELS
            for a in (("correct",) if p == "fresh" else ("correct", "naive"))
        ]
        observed = [(r.identity(), r.estimator, r.panel, r.analysis) for r in self.rows]
        if observed != expected:
            raise ValueError("missing, duplicate or misordered result row")
        if [(cal.estimator, cal.panel) for cal in self.calibrations] != list(
            product(ESTIMATORS, PANELS)
        ):
            raise ValueError("incomplete calibration")
        if tuple(r.q for r in self.round_control) != Q:
            raise ValueError("incomplete round control")
        return self


def evaluate(
    raw: bytes, retain: Callable[[str, Distribution], None] | None = None
) -> Report:
    design = load_design(raw)
    calibrations = tuple(calibrate(e, p) for e, p in product(ESTIMATORS, PANELS))
    rows = []
    for cell in design.cells:
        for e in ESTIMATORS:
            for panel in PANELS:
                dist = law_for(cell, e, panel)
                if retain is not None:
                    retain(":".join((*cell.identity(), e, panel)), dist)
                correct = make_row(cell, e, panel, False, dist, calibrate(e, panel))
                rows.append(correct)
                if panel != "fresh":
                    rows.append(
                        make_row(cell, e, panel, True, dist, calibrate(e, "fresh"))
                    )
    return Report(
        version="shared-error-finite-result-v1",
        arm=design.arm,
        calibrations=calibrations,
        rows=tuple(rows),
        round_control=tuple(RoundControl(**row) for row in round_control()),
    )
