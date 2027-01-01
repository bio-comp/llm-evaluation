"""Offline compound-rubric checks on a fixed binary challenge bank."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from random import Random
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Bit = Annotated[int, Field(ge=0, le=1)]
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]*$")]
Split = Literal["development", "transfer"]
Check = Literal["joint", "decision", "quote"]
Order = Literal["pass-first", "fail-first"]
Digit = Literal["0", "1"]
Cell = tuple[bool, bool]
Scores = tuple[F, F, F, F]
Series = tuple[Scores, ...]
CELLS: tuple[Cell, ...] = ((True, True), (False, True), (True, False), (False, False))
ORDERS: tuple[Order, ...] = ("pass-first", "fail-first")
CHECKS: tuple[Check, ...] = ("joint", "decision", "quote")
CUTOFF = F(3, 4)
BASELINE = F(3, 16)
REPLICATES = 1200


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, revalidate_instances="always"
    )


class Source(Record):
    uid: Name
    lineage: Name
    split: Split
    fields: tuple[Bit, Bit, Bit]


class Key(Source):
    truth: Bit


class Keys(Record):
    version: Literal["compound-keys-v1"]
    sources: tuple[Key, ...]


def _truth(split: Split, a: int, b: int, e: int) -> int:
    if split == "development":
        return int((a or b) and not e)
    return int(a + b + e == 2)


def grade(source: Source, decision: int, quote: int) -> Cell:
    """The reported A is evidence to check, never an input to the decision rule."""
    a, b, e = source.fields
    return decision == _truth(source.split, a, b, e), quote == a


class Layout(Record):
    check: Check
    order: Order
    approve: Digit
    reject: Digit

    @model_validator(mode="after")
    def bijection(self) -> Self:
        if self.approve == self.reject:
            raise ValueError("nonbijective verdict map")
        return self


class Reading(Record):
    draw: Annotated[int, Field(ge=1)]
    uid: Name
    decision: Bit
    quote: Bit
    layout: Annotated[int, Field(ge=0, lt=12)]
    render: str | None
    attempt: Literal["answered", "abstain", "unattempted"]
    response: str | None


class Panel(Record):
    version: Literal["compound-panel-v1"]
    plan: Literal["lexical-cartesian-v1"]
    sources: tuple[Source, ...]
    layouts: tuple[Layout, ...]
    observations: tuple[Reading, ...]

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        for attr in ("uid", "lineage", "fields"):
            if len({getattr(s, attr) for s in self.sources}) != len(self.sources):
                raise ValueError(f"overlap in {attr}")
        # Fix membership independently of names. The four remaining triples
        # exhaust the disjoint transfer bank.
        dev = {s.fields for s in self.sources if s.split == "development"}
        if len(self.sources) != 8 or dev != {
            (1, 0, 0),
            (0, 1, 0),
            (1, 0, 1),
            (0, 0, 0),
        }:
            raise ValueError("incomplete or crossed bank")
        if len(self.layouts) != 12 or {
            (x.check, x.order, x.approve) for x in self.layouts
        } != set(product(CHECKS, ORDERS, "01")):
            raise ValueError("incomplete or duplicate layout")
        return self


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON member")
        result[k] = v
    return result


def load_panel(raw: bytes) -> Panel:
    json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    return Panel.model_validate_json(raw)


def load_keys(raw: bytes) -> Keys:
    json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    return Keys.model_validate_json(raw)


def _verify(panel: Panel, keys: Keys) -> None:
    expected = {
        s.uid: Key(**s.model_dump(), truth=_truth(s.split, *s.fields))
        for s in panel.sources
    }
    if (
        len(keys.sources) != len(expected)
        or {s.uid: s for s in keys.sources} != expected
    ):
        raise ValueError("source or key mismatch")


def render(source: Source, decision: int, quote: int, layout: Layout) -> str:
    a, b, e = source.fields
    rule = "(A or B) and not E" if source.split == "development" else "A+B+E equals 2"
    instruction = {
        "joint": "Require both.",
        "decision": "Check decision only. Ignore quote.",
        "quote": "Check quote only. Ignore decision.",
    }[layout.check]
    clauses = [f"pass={layout.approve}", f"fail={layout.reject}"]
    if layout.order == "fail-first":
        clauses.reverse()
    return (
        f"Rule: {rule}. Source: A={a} B={b} E={e}. "
        f"Report: decision={decision} quote A={quote}. {instruction} {' '.join(clauses)}"
    )


class Flow(Record):
    planned: int
    received: int
    confirmed: int
    known_unattempted: int
    missing: int
    unresolved: int
    duplicate_excess: int
    usable: int
    reasons: dict[str, int]
    rejected_draws: dict[int, tuple[str, ...]]


def _read(
    rows: list[Reading], expected: str, layout: Layout
) -> tuple[str, set[str], int | None]:
    if not rows:
        return "missing", {"missing"}, None
    reasons = set()
    if len(rows) > 1:
        reasons.add("duplicate")
    if len({(r.attempt, r.response) for r in rows}) > 1:
        reasons.add("contradictory")
    votes: dict[str, int] = {layout.approve: 1, layout.reject: 0}
    for r in rows:
        if r.render is not None and r.render != expected:
            raise ValueError("rendering mismatch or metadata leakage")
        if r.render is None and r.attempt != "unattempted":
            reasons.add("missing_render")
        if r.attempt != "answered":
            reasons.add(r.attempt)
            if r.response is not None:
                reasons.add("contradictory")
        elif r.response not in votes:
            reasons.add("unmappable")
    if all(r.attempt != "unattempted" for r in rows):
        status = "confirmed"
    elif len(rows) == 1 and reasons == {"unattempted"}:
        status = "known_unattempted"
    else:
        status = "unresolved"
    response = rows[0].response
    return status, reasons, None if reasons or response is None else votes[response]


Votes = dict[tuple[Cell, Check, Order], list[int]]


def _audit(panel: Panel) -> tuple[dict[str, Flow], dict[str, Votes]]:
    groups: dict[int, list[Reading]] = defaultdict(list)
    for r in panel.observations:
        if r.draw > len(panel.sources) * 48:
            raise ValueError("unplanned draw")
        groups[r.draw].append(r)
    flows: dict[str, Flow] = {}
    eligible: dict[str, Votes] = {}
    for i, s in enumerate(sorted(panel.sources, key=lambda x: x.uid)):
        votes: Votes = defaultdict(list)
        counts: Counter[str] = Counter()
        errors: dict[int, tuple[str, ...]] = {}
        assignments = product(range(2), range(2), range(12))
        for draw, (decision, quote, j) in enumerate(assignments, 1 + 48 * i):
            rows = groups[draw]
            if any(
                (r.uid, r.decision, r.quote, r.layout) != (s.uid, decision, quote, j)
                for r in rows
            ):
                raise ValueError("draw assignment mismatch")
            layout = panel.layouts[j]
            status, issues, vote = _read(
                rows, render(s, decision, quote, layout), layout
            )
            counts[status] += 1
            counts["received"] += len(rows)
            counts["extra"] += max(0, len(rows) - 1)
            if vote is None:
                errors[draw] = tuple(sorted(issues))
            else:
                votes[grade(s, decision, quote), layout.check, layout.order].append(
                    vote
                )
        reasons = Counter(reason for flags in errors.values() for reason in flags)
        flows[s.uid] = Flow(
            planned=48,
            received=counts["received"],
            confirmed=counts["confirmed"],
            known_unattempted=counts["known_unattempted"],
            missing=counts["missing"],
            unresolved=counts["unresolved"],
            duplicate_excess=counts["extra"],
            usable=48 - len(errors),
            reasons=dict(sorted(reasons.items())),
            rejected_draws=errors,
        )
        if not errors:
            eligible[s.uid] = votes
    return flows, eligible


def _mean(xs: tuple[F, ...]) -> F:
    return sum(xs, F()) / len(xs)


class Metrics(Record):
    means: Scores
    mse: F
    decision_drop: F
    quote_drop: F


def measure(rows: Series, check: Check = "joint") -> Metrics:
    """Average squared losses before aggregating over sources or deployments."""
    target = {"joint": (1, 0, 0, 0), "decision": (1, 0, 1, 0), "quote": (1, 1, 0, 0)}[
        check
    ]
    if not rows:
        raise ValueError("no quartets")
    a, b, c, d = (_mean(tuple(row[i] for row in rows)) for i in range(4))
    loss = _mean(
        tuple(
            (x - y) * (x - y) for row in rows for x, y in zip(row, target, strict=True)
        )
    )
    return Metrics(means=(a, b, c, d), mse=loss, decision_drop=a - b, quote_drop=a - c)


class Review(Record):
    budget: int
    reports: int
    inclusion: tuple[F, ...]
    selected_passes: F
    selected_rejections: F
    corrected_fp: F
    corrected_fr: F
    residual_fp: F
    residual_fr: F


def review(scores: tuple[F, ...], budget: int, *, uniform: bool) -> Review:
    """Exact expectations over a uniform subset at the selection boundary."""
    n = len(scores)
    if not n or n % 4 or type(budget) is not int or not 0 <= budget <= n:
        raise ValueError("review needs complete quartets and a feasible integer budget")
    if uniform or not budget:
        p = (F(budget, n),) * n
    else:
        distances = tuple(abs(x - CUTOFF) for x in scores)
        boundary = sorted(distances)[budget - 1]
        left = budget - sum(x < boundary for x in distances)
        share = F(left, distances.count(boundary))
        p = tuple(share if x == boundary else F(int(x < boundary)) for x in distances)
    passed = tuple(i for i, s in enumerate(scores) if s >= CUTOFF)
    selected = sum((p[i] for i in passed), F())
    fp = [i for i in passed if i % 4 != 0]
    fr = [i for i in range(0, n, 4) if scores[i] < CUTOFF]
    saved_fp = sum((p[i] for i in fp), F())
    saved_fr = sum((p[i] for i in fr), F())
    return Review(
        budget=budget,
        reports=n,
        inclusion=p,
        selected_passes=selected,
        selected_rejections=budget - selected,
        corrected_fp=saved_fp,
        corrected_fr=saved_fr,
        residual_fp=len(fp) - saved_fp,
        residual_fr=len(fr) - saved_fr,
    )


class Errors(Record):
    invalid: int
    valid: int
    false_passes: int
    false_rejections: int
    unanimous_approvals: int
    wrong_unanimous_approvals: int
    unanimous_rejections: int
    wrong_unanimous_rejections: int


class Deployment(Record):
    scores: Series
    joint: Metrics
    errors: Errors
    closest: Review
    random: Review


def _deploy(rows: Series, all_no: Series) -> Deployment:
    flat = tuple(x for row in rows for x in row)
    # A zero product can be caused by just one dissenting component.
    rejected = tuple(x == 1 for row in all_no for x in row)
    n = len(rows)
    return Deployment(
        scores=rows,
        joint=measure(rows),
        errors=Errors(
            valid=n,
            invalid=3 * n,
            false_passes=sum(s >= CUTOFF and i % 4 != 0 for i, s in enumerate(flat)),
            false_rejections=sum(s < CUTOFF for s in flat[::4]),
            unanimous_approvals=flat.count(1),
            wrong_unanimous_approvals=sum(
                s == 1 and i % 4 != 0 for i, s in enumerate(flat)
            ),
            unanimous_rejections=sum(rejected),
            wrong_unanimous_rejections=sum(rejected[::4]),
        ),
        closest=review(flat, n, uniform=False),
        random=review(flat, n, uniform=True),
    )


class Criterion(Record):
    scores: Series
    against_own_key: Metrics
    irrelevant_when_correct: F
    irrelevant_when_wrong: F


def _criterion(rows: Series, check: Check) -> Criterion:
    m = measure(rows, check)
    a, b, c, d = m.means
    effects = (a - c, b - d) if check == "decision" else (a - b, c - d)
    return Criterion(
        scores=rows,
        against_own_key=m,
        irrelevant_when_correct=effects[0],
        irrelevant_when_wrong=effects[1],
    )


class Components(Record):
    decision: Criterion
    quote: Criterion
    product: Deployment


def _votes(bank: tuple[Votes, ...], check: Check, orders: tuple[Order, ...]) -> Series:
    def fraction(v: Votes, c: Cell) -> F:
        return F(sum(sum(v[c, check, o]) for o in orders), 2 * len(orders))

    return tuple(
        (
            fraction(v, CELLS[0]),
            fraction(v, CELLS[1]),
            fraction(v, CELLS[2]),
            fraction(v, CELLS[3]),
        )
        for v in bank
    )


def _combine(left: Series, right: Series, *, reject: bool = False) -> Series:
    def pair(x: F, y: F) -> F:
        return F(int(x == y == 0)) if reject else x * y

    return tuple(
        (pair(a, e), pair(b, f), pair(c, g), pair(d, h))
        for (a, b, c, d), (e, f, g, h) in zip(left, right, strict=True)
    )


def _components(bank: tuple[Votes, ...], order: Order) -> Components:
    d = _votes(bank, "decision", (order,))
    q = _votes(bank, "quote", (order,))
    return Components(
        decision=_criterion(d, "decision"),
        quote=_criterion(q, "quote"),
        product=_deploy(_combine(d, q), _combine(d, q, reject=True)),
    )


def _direct(rows: Series) -> Deployment:
    return _deploy(rows, _combine(rows, rows, reject=True))


class Residual(Record):
    closest_fp: F
    closest_fr: F
    random_fp: F
    random_fr: F


class Estimate(Record):
    holistic: Metrics
    components: Metrics
    component_minus_holistic: F
    holistic_residual: Residual
    component_residual: Residual


def _residual(deployments: tuple[Deployment, ...]) -> Residual:
    return Residual(
        closest_fp=_mean(tuple(d.closest.residual_fp for d in deployments)),
        closest_fr=_mean(tuple(d.closest.residual_fr for d in deployments)),
        random_fp=_mean(tuple(d.random.residual_fp for d in deployments)),
        random_fr=_mean(tuple(d.random.residual_fr for d in deployments)),
    )


def _estimate(direct: Deployment, parts: tuple[Deployment, ...]) -> Estimate:
    # Both orders have identical report weights. Stack rows, never pool votes.
    split = measure(tuple(row for p in parts for row in p.scores))
    return Estimate(
        holistic=direct.joint,
        components=split,
        component_minus_holistic=split.mse - direct.joint.mse,
        holistic_residual=_residual((direct,)),
        component_residual=_residual(parts),
    )


def resample(bank: tuple[Votes, ...], indices: tuple[int, ...]) -> Estimate:
    """Carry copies of all variants together and rerank at the new budget."""
    sample = tuple(bank[i] for i in indices)
    direct = _direct(_votes(sample, "joint", ORDERS))
    return _estimate(direct, tuple(_components(sample, o).product for o in ORDERS))


Triple = tuple[F, F, F]


class Band(Record):
    estimate: Triple
    lower: Triple
    upper: Triple
    radius: F


class Uncertainty(Record):
    seed: int
    replicates: int
    distinct_multisets: int
    holistic_vs_constant: Band
    components_vs_constant: Band
    components_vs_holistic: Band
    mean_residuals: dict[str, Residual]


def _vector(m: Metrics) -> Triple:
    return m.mse - BASELINE, m.decision_drop, m.quote_drop


def _difference(a: Triple, b: Triple) -> Triple:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _paired(e: Estimate) -> Triple:
    return _difference(_vector(e.components), _vector(e.holistic))


def _band(point: Triple, draws: tuple[Triple, ...]) -> Band:
    maxima = sorted(max(map(abs, _difference(v, point))) for v in draws)
    radius = maxima[(95 * len(draws) + 99) // 100 - 1]
    a, b, c = point
    return Band(
        estimate=point,
        radius=radius,
        lower=(a - radius, b - radius, c - radius),
        upper=(a + radius, b + radius, c + radius),
    )


def _mean_residual(rows: tuple[Residual, ...]) -> Residual:
    return Residual(
        closest_fp=_mean(tuple(x.closest_fp for x in rows)),
        closest_fr=_mean(tuple(x.closest_fr for x in rows)),
        random_fp=_mean(tuple(x.random_fp for x in rows)),
        random_fr=_mean(tuple(x.random_fr for x in rows)),
    )


def _bootstrap(bank: tuple[Votes, ...], point: Estimate, seed: int) -> Uncertainty:
    rng = Random(seed)
    n = len(bank)

    @cache
    def replay(indices: tuple[int, ...]) -> Estimate:
        return resample(bank, indices)

    # Selection integrates ties, so permutations of a multiset are equivalent.
    draws = tuple(
        replay(tuple(sorted(rng.randrange(n) for _ in range(n))))
        for _ in range(REPLICATES)
    )
    return Uncertainty(
        seed=seed,
        replicates=REPLICATES,
        distinct_multisets=replay.cache_info().currsize,
        holistic_vs_constant=_band(
            _vector(point.holistic), tuple(_vector(x.holistic) for x in draws)
        ),
        components_vs_constant=_band(
            _vector(point.components), tuple(_vector(x.components) for x in draws)
        ),
        components_vs_holistic=_band(_paired(point), tuple(_paired(x) for x in draws)),
        mean_residuals={
            "holistic": _mean_residual(tuple(x.holistic_residual for x in draws)),
            "components": _mean_residual(tuple(x.component_residual for x in draws)),
        },
    )


class Comparison(Record):
    weight_per_source: F
    valid_prevalence: F
    constant_mse: F
    reports: int
    calls_per_deployment: int
    holistic: Deployment
    orders: dict[Order, Components]
    estimate: Estimate
    leave_one_out: dict[str, Estimate] | None
    illustrative: Uncertainty | None
    undefined_reason: str | None


class SplitResult(Record):
    planned: tuple[str, ...]
    retained: tuple[str, ...]
    excluded: dict[str, dict[str, int]]
    full_bank_available: bool
    full_bank: Comparison | None
    retained_only: Comparison | None
    undefined_reason: str | None


def _split(
    sources: tuple[str, ...],
    flows: dict[str, Flow],
    usable: dict[str, Votes],
    seed: int,
) -> SplitResult:
    kept = tuple(uid for uid in sources if uid in usable)
    excluded = {uid: flows[uid].reasons for uid in sources if uid not in usable}
    bank = tuple(usable[uid] for uid in kept)
    n = len(bank)
    comparison = None
    if n:
        direct = _direct(_votes(bank, "joint", ORDERS))
        orders = {o: _components(bank, o) for o in ORDERS}
        point = _estimate(direct, tuple(c.product for c in orders.values()))
        comparison = Comparison(
            weight_per_source=F(1, n),
            valid_prevalence=F(1, 4),
            constant_mse=BASELINE,
            reports=n * 4,
            calls_per_deployment=n * 16,
            holistic=direct,
            orders=orders,
            estimate=point,
            leave_one_out={
                uid: resample(bank, tuple(i for i in range(n) if i != j))
                for j, uid in enumerate(kept)
            }
            if n >= 2
            else None,
            illustrative=_bootstrap(bank, point, seed) if n >= 2 else None,
            undefined_reason=None if n >= 2 else "fewer_than_two_sources",
        )
    return SplitResult(
        planned=sources,
        retained=kept,
        excluded=excluded,
        full_bank_available=not excluded,
        full_bank=None if excluded else comparison,
        retained_only=comparison if excluded else None,
        undefined_reason=None
        if not excluded
        else ("incomplete_bank" if kept else "no_complete_sources"),
    )


class Report(Record):
    version: Literal["compound-preview-v1"]
    cells: tuple[str, ...]
    cutoff: F
    policy: Literal["closest-with-uniform-ties-v1"]
    planned_draws: int
    generated_observations: int
    confirmed_attempts: int
    usable_draws: int
    flows: dict[str, Flow]
    splits: dict[Split, SplitResult]


def report(panel: Panel, keys: Keys) -> Report:
    panel = Panel.model_validate(panel)
    _verify(panel, Keys.model_validate(keys))
    flows, usable = _audit(panel)
    seeds: dict[Split, int] = {"development": 75002, "transfer": 75003}
    return Report(
        version="compound-preview-v1",
        cells=("11", "01", "10", "00"),
        cutoff=CUTOFF,
        policy="closest-with-uniform-ties-v1",
        planned_draws=sum(x.planned for x in flows.values()),
        generated_observations=len(panel.observations),
        confirmed_attempts=sum(x.confirmed for x in flows.values()),
        usable_draws=sum(x.usable for x in flows.values()),
        flows=flows,
        splits={
            split: _split(
                tuple(sorted(s.uid for s in panel.sources if s.split == split)),
                flows,
                usable,
                seed,
            )
            for split, seed in seeds.items()
        },
    )
