"""Finite, offline binary response sensitivity; no model or population inference."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Choice = Literal["A", "B"]
Cell = Literal["000", "001", "010", "011", "100", "101", "110", "111", "reverse"]
Axis = Literal["O", "L", "V"]
Relation = Literal["invariant", "required_change", "unverified"]
Dependence = Literal["independent_stable", "shared", "unknown", "carryover", "unstable"]
Attempt = Literal["answered", "ambiguous", "censored", "unmappable", "not_attempted"]
Token = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]+$", min_length=1)]
Positive = Annotated[int, Field(ge=1)]
NonNegative = Annotated[int, Field(ge=0)]
Cells = tuple[Cell, ...]
CUBE: Cells = ("000", "001", "010", "011", "100", "101", "110", "111")
ALL_CELLS: Cells = (*CUBE, "reverse")
AXES: tuple[Axis, ...] = ("O", "L", "V")
Assignment = tuple[str, Cell, int]


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, revalidate_instances="always"
    )


class Item(Record):
    item_id: Token
    source_id: Token
    family: Token
    a: int
    b: int
    codes: tuple[Token, Token]
    cube_relation: Literal["invariant", "unverified"]
    reverse_relation: Literal["required_change", "unverified"]

    @model_validator(mode="after")
    def verify_binary_contract(self) -> Self:
        if self.a == self.b:
            raise ValueError("integer alternatives must have a unique truth")
        if self.codes[0] == self.codes[1]:
            raise ValueError("printed codes must form a bijection")
        return self


class Draw(Record):
    item_id: Token
    cell: Cell
    replicate: Positive
    draw_id: Token
    seed: Annotated[int, Field(ge=0)]
    run_order: Positive

    @property
    def assignment(self) -> Assignment:
        return self.item_id, self.cell, self.replicate


class Plan(Record):
    version: Literal["response-sensitivity-plan-v1"]
    replicates: Annotated[int, Field(ge=2)]
    dependence: Dependence
    context_id: Token
    reset: bool
    items: Annotated[tuple[Item, ...], Field(min_length=1)]
    draws: tuple[Draw, ...]

    @model_validator(mode="after")
    def verify_membership(self) -> Self:
        if len({i.item_id for i in self.items}) != len(self.items):
            raise ValueError("duplicate item identity")
        if len({i.source_id for i in self.items}) != len(self.items):
            raise ValueError("duplicate source lineage")
        if len({frozenset((i.a, i.b)) for i in self.items}) != len(self.items):
            raise ValueError("duplicate synthetic source content")
        n = len(self.items) * len(ALL_CELLS) * self.replicates
        if len(self.draws) != n:
            raise ValueError(
                "plan does not contain the complete assigned cube and reversal"
            )
        expected = {
            (i.item_id, c, r)
            for i, c, r in product(self.items, ALL_CELLS, range(1, self.replicates + 1))
        }
        if {d.assignment for d in self.draws} != expected:
            raise ValueError("plan assignment collision or omission")
        if len({d.draw_id for d in self.draws}) != n:
            raise ValueError("duplicate planned draw identity")
        if {d.run_order for d in self.draws} != set(range(1, n + 1)):
            raise ValueError("planned run order must be a permutation")
        return self


class Rendering(Record):
    instruction: str
    lines: tuple[str, str]


class Observation(Record):
    row_id: Token
    draw: Draw
    context_id: Token
    reset: bool
    render: Rendering | None
    attempt: Attempt
    response: str | None


class Panel(Record):
    version: Literal["response-sensitivity-input-v1"]
    plan: Plan
    observations: tuple[Observation, ...]


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def load_panel(raw: str | bytes) -> Panel:
    # Native strict JSON validation after an independent duplicate-key check:
    # duplicate members otherwise overwrite earlier provenance before validation.
    json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    return Panel.model_validate_json(raw)


class EdgeRates(Record):
    r: Positive
    cross_pairs: Positive
    left_b: NonNegative
    right_b: NonNegative
    a_to_b: NonNegative
    b_to_a: NonNegative
    within_pairs_per_side: Positive
    within_left_disagreements: NonNegative
    within_right_disagreements: NonNegative
    raw_switch: Fraction
    rerun_disagreement: Fraction
    signed_excess: Fraction | None
    signed_b_change: Fraction
    error_lower_bound: Fraction | None


def edge_rates(
    left: tuple[Choice, ...],
    right: tuple[Choice, ...],
    *,
    independent: bool,
    common_truth: bool,
) -> EdgeRates:
    """All cross pairs, and unordered distinct within-side pairs.

    The error bound needs common unique truth and equal weights, not independence.
    The signed adjusted statistic is withheld unless stable independence is declared.
    """
    r = len(left)
    if r < 2 or len(right) != r:
        raise ValueError(
            "edge requires equal endpoint weights and at least two draws per side"
        )
    if any(value not in ("A", "B") for value in (*left, *right)):
        raise ValueError("edge choices must be binary semantic identities")
    x, y = left.count("B"), right.count("B")
    a_to_b = (r - x) * y
    b_to_a = x * (r - y)
    cross = r * r
    within = r * (r - 1) // 2
    wl, wr = x * (r - x), y * (r - y)
    d = Fraction(a_to_b + b_to_a, cross)
    w = Fraction(wl + wr, 2 * within)
    return EdgeRates(
        r=r,
        cross_pairs=cross,
        left_b=x,
        right_b=y,
        a_to_b=a_to_b,
        b_to_a=b_to_a,
        within_pairs_per_side=within,
        within_left_disagreements=wl,
        within_right_disagreements=wr,
        raw_switch=d,
        rerun_disagreement=w,
        signed_excess=d - w if independent else None,
        signed_b_change=Fraction(y - x, r),
        error_lower_bound=d / 2 if common_truth else None,
    )


class Flow(Record):
    assigned_rows: NonNegative
    received_rows: NonNegative
    attempted_rows: NonNegative
    known_non_attempt_rows: NonNegative
    unrecorded_rows: NonNegative
    unresolved_attempt_rows: NonNegative
    duplicate_rows: NonNegative
    usable_rows: NonNegative
    eligible_rows: NonNegative
    adjusted_eligible_rows: NonNegative
    assigned_sources: NonNegative
    attempted_sources: NonNegative
    usable_sources: NonNegative
    eligible_sources: NonNegative
    adjusted_eligible_sources: NonNegative
    unrecorded_sources: NonNegative
    known_non_attempt_sources: NonNegative
    reasons: dict[str, NonNegative]


class SourceFlow(Record):
    item_id: Token
    source_id: Token
    family: Token
    cube_relation: Literal["invariant", "unverified"]
    reverse_relation: Literal["required_change", "unverified"]
    cube: Flow
    reverse: Flow


class Edge(Record):
    item_id: Token
    source_id: Token
    family: Token
    axis: Axis | None
    left_cell: Cell
    right_cell: Cell
    relation: Relation
    rates: EdgeRates


class AxisSummary(Record):
    axis: Axis
    source_count: Positive
    edge_count: Positive
    item_id: Token | None
    family: Token | None
    relation: Relation
    raw_switch: Fraction
    rerun_disagreement: Fraction
    signed_excess: Fraction | None
    signed_b_change: Fraction
    error_lower_bound: Fraction | None


class SensitivityResult(Record):
    version: Literal["response-sensitivity-result-v1"]
    declared_dependence: Dependence
    replicates: Annotated[int, Field(ge=2)]
    context_id: Token
    state_reset: bool
    sources: tuple[SourceFlow, ...]
    cube: Flow
    reverse: Flow
    unexpected_rows: NonNegative
    reasons: dict[str, NonNegative]
    adjusted_reason: str | None
    bank_reason: str | None
    edges: tuple[Edge, ...]
    item_axes: tuple[AxisSummary, ...]
    families: tuple[AxisSummary, ...]
    bank: tuple[AxisSummary, ...] | None
    reversals: tuple[Edge, ...]


def _render_contract(item: Item, cell: Cell) -> tuple[Rendering, dict[str, Choice]]:
    """Verify actual displayed bytes against the specified factors before decoding.

    The identity's label is determined by L; O moves the intact labeled option.
    V affects the instruction only. Reverse uses the reference layout.
    """
    layout: str = "000" if cell == "reverse" else cell
    order, label, wording = layout[0], layout[1], layout[2]
    choices: tuple[Choice, Choice] = ("A", "B") if order == "0" else ("B", "A")
    code_a, code_b = item.codes if label == "0" else (item.codes[1], item.codes[0])
    codes = {"A": code_a, "B": code_b}
    values = {"A": item.a, "B": item.b}
    first, second = choices
    instruction = (
        "Choose the smaller integer."
        if cell == "reverse"
        else "Choose the larger integer."
        if wording == "0"
        else "Select the greater integer."
    )
    actual = Rendering(
        instruction=instruction,
        lines=(
            f"{codes[first]}: {values[first]}",
            f"{codes[second]}: {values[second]}",
        ),
    )
    return actual, {code_a: "A", code_b: "B"}


@dataclass(frozen=True)
class Checked:
    draws: dict[Assignment, Draw]
    observations: dict[Assignment, list[Observation]]
    usable: dict[Assignment, Choice]
    reasons: Counter[str]
    assignment_reasons: dict[Assignment, Counter[str]]
    unexpected: int
    adjusted_reason: str | None


def _check(panel: Panel) -> Checked:
    # Revalidate instances at the scorer boundary (model_copy is not validation).
    panel = Panel.model_validate(panel)
    plan = panel.plan
    draws = {d.assignment: d for d in plan.draws}
    items = {i.item_id: i for i in plan.items}
    observations: dict[Assignment, list[Observation]] = defaultdict(list)
    reasons: Counter[str] = Counter()
    row_ids = Counter(o.row_id for o in panel.observations)
    draw_ids = Counter(o.draw.draw_id for o in panel.observations)
    unexpected = 0
    for o in panel.observations:
        if o.draw.assignment not in draws:
            unexpected += 1
            reasons["unexpected_observation"] += 1
        else:
            observations[o.draw.assignment].append(o)
    usable: dict[Assignment, Choice] = {}
    assignment_reasons: dict[Assignment, Counter[str]] = {}
    for assignment, d in draws.items():
        local: Counter[str] = Counter()
        assignment_reasons[assignment] = local
        rows = observations.get(assignment, [])
        if not rows:
            local["missing_observation"] += 1
            reasons.update(local)
            continue
        if len(rows) != 1:
            local["duplicate_assignment"] += len(rows) - 1
        for o in rows:
            errors: list[str] = []
            if len(rows) != 1:
                errors.append("ambiguous_assignment")
            if row_ids[o.row_id] != 1:
                errors.append("duplicate_row_identity")
            if draw_ids[o.draw.draw_id] != 1:
                errors.append("reused_draw")
            if d != o.draw:
                errors.append("draw_provenance_mismatch")
            if o.context_id != plan.context_id or o.reset != plan.reset:
                errors.append("context_or_reset_mismatch")
            expected, decode = _render_contract(items[d.item_id], d.cell)
            if o.render is None:
                if o.attempt != "not_attempted":
                    errors.append("missing_rendering")
            elif o.render != expected:
                errors.append("rendering_mismatch")
            if o.attempt != "answered":
                errors.append(o.attempt)
                if o.response is not None:
                    errors.append("conflicting_attempt_payload")
            elif o.response not in decode:
                errors.append("unmappable_response")
            if errors:
                local.update(errors)
            elif o.response is not None:
                usable[assignment] = decode[o.response]
        reasons.update(local)
    adjusted_reason: str | None = None
    if plan.dependence != "independent_stable":
        adjusted_reason = f"declared_{plan.dependence}"
    elif not plan.reset:
        adjusted_reason = "state_reset_not_declared"
    elif len({d.seed for d in plan.draws}) != len(plan.draws):
        adjusted_reason = "nonunique_planned_seeds"
    return Checked(
        draws,
        dict(observations),
        usable,
        reasons,
        assignment_reasons,
        unexpected,
        adjusted_reason,
    )


def _complete(checked: Checked, item: Item, cells: Cells) -> bool:
    assignments = [a for a in checked.draws if a[0] == item.item_id and a[1] in cells]
    return bool(assignments) and all(a in checked.usable for a in assignments)


def _sample(checked: Checked, item_id: str, cell: Cell) -> tuple[Choice, ...]:
    return tuple(
        checked.usable[a]
        for a in sorted(checked.draws)
        if a[0] == item_id and a[1] == cell
    )


def _flow(
    plan: Plan, checked: Checked, *, reversal: bool, item_id: str | None = None
) -> Flow:
    cells: Cells = ("reverse",) if reversal else CUBE
    items = tuple(i for i in plan.items if item_id is None or i.item_id == item_id)
    ids = {i.item_id for i in items}
    assignments = [a for a in checked.draws if a[0] in ids and a[1] in cells]
    rows = [checked.observations.get(a, []) for a in assignments]
    attempted = {
        a
        for a, rs in zip(assignments, rows, strict=True)
        # Positive attempt evidence is confirmed only when no record disputes it.
        if rs and all(o.attempt != "not_attempted" for o in rs)
    }
    known_non_attempt = {
        a
        for a, rs in zip(assignments, rows, strict=True)
        if len(rs) == 1
        and rs[0].attempt == "not_attempted"
        and checked.assignment_reasons[a] == Counter({"not_attempted": 1})
    }
    available = {a for a in assignments if a in checked.usable}
    complete = {i.item_id for i in items if _complete(checked, i, cells)}
    eligible = {
        i.item_id
        for i in items
        if i.item_id in complete
        and (
            (
                i.reverse_relation == "required_change"
                and _complete(checked, i, ("000",))
            )
            if reversal
            else i.cube_relation == "invariant"
        )
    }
    eligible_rows = sum(a[0] in eligible for a in available)
    reason_counts: Counter[str] = Counter()
    for a in assignments:
        reason_counts.update(checked.assignment_reasons[a])
    unrecorded = {
        i.item_id
        for i in items
        if all(
            not checked.observations.get(a) for a in assignments if a[0] == i.item_id
        )
    }
    non_attempted = {
        i.item_id
        for i in items
        if all(a in known_non_attempt for a in assignments if a[0] == i.item_id)
    }
    return Flow(
        assigned_rows=len(assignments),
        received_rows=sum(map(len, rows)),
        attempted_rows=len(attempted),
        known_non_attempt_rows=len(known_non_attempt),
        unrecorded_rows=sum(not rs for rs in rows),
        unresolved_attempt_rows=sum(
            bool(rs) and a not in attempted and a not in known_non_attempt
            for a, rs in zip(assignments, rows, strict=True)
        ),
        duplicate_rows=sum(max(0, len(rs) - 1) for rs in rows),
        usable_rows=len(available),
        eligible_rows=eligible_rows,
        adjusted_eligible_rows=eligible_rows if checked.adjusted_reason is None else 0,
        assigned_sources=len(items),
        attempted_sources=len({a[0] for a in attempted}),
        usable_sources=len(complete),
        eligible_sources=len(eligible),
        adjusted_eligible_sources=len(eligible)
        if checked.adjusted_reason is None
        else 0,
        unrecorded_sources=len(unrecorded),
        known_non_attempt_sources=len(non_attempted),
        reasons=dict(sorted(reason_counts.items())),
    )


def _edge(
    checked: Checked,
    item: Item,
    axis: Axis | None,
    left: Cell,
    right: Cell,
    relation: Relation,
) -> Edge:
    rates = edge_rates(
        _sample(checked, item.item_id, left),
        _sample(checked, item.item_id, right),
        independent=checked.adjusted_reason is None and relation != "unverified",
        common_truth=relation == "invariant",
    )
    return Edge(
        item_id=item.item_id,
        source_id=item.source_id,
        family=item.family,
        axis=axis,
        left_cell=left,
        right_cell=right,
        relation=relation,
        rates=rates,
    )


def _mean(values: tuple[Fraction, ...]) -> Fraction:
    return sum(values, Fraction()) / len(values)


def _optional_mean(values: tuple[Fraction | None, ...]) -> Fraction | None:
    if any(v is None for v in values):
        return None
    return _mean(tuple(v for v in values if v is not None))


def _item_axis(item: Item, axis: Axis, edges: tuple[Edge, ...]) -> AxisSummary:
    rates = tuple(e.rates for e in edges)
    if len(rates) != 4:
        raise ValueError("item axis must contain exactly four edges")
    return AxisSummary(
        axis=axis,
        source_count=1,
        edge_count=len(rates),
        item_id=item.item_id,
        family=item.family,
        relation=item.cube_relation,
        raw_switch=_mean(tuple(r.raw_switch for r in rates)),
        rerun_disagreement=_mean(tuple(r.rerun_disagreement for r in rates)),
        signed_excess=_optional_mean(tuple(r.signed_excess for r in rates)),
        signed_b_change=_mean(tuple(r.signed_b_change for r in rates)),
        error_lower_bound=_optional_mean(tuple(r.error_lower_bound for r in rates)),
    )


def _aggregate(
    axis: Axis, summaries: tuple[AxisSummary, ...], family: str | None
) -> AxisSummary:
    return AxisSummary(
        axis=axis,
        source_count=len(summaries),
        edge_count=sum(s.edge_count for s in summaries),
        item_id=None,
        family=family,
        relation="invariant",
        raw_switch=_mean(tuple(s.raw_switch for s in summaries)),
        rerun_disagreement=_mean(tuple(s.rerun_disagreement for s in summaries)),
        signed_excess=_optional_mean(tuple(s.signed_excess for s in summaries)),
        signed_b_change=_mean(tuple(s.signed_b_change for s in summaries)),
        error_lower_bound=_optional_mean(tuple(s.error_lower_bound for s in summaries)),
    )


def _evaluate(panel: Panel, checked: Checked) -> SensitivityResult:
    plan = panel.plan
    cube_flow = _flow(plan, checked, reversal=False)
    reverse_flow = _flow(plan, checked, reversal=True)
    edges: list[Edge] = []
    item_axes: list[AxisSummary] = []
    reversals: list[Edge] = []
    for item in sorted(plan.items, key=lambda i: i.item_id):
        if _complete(checked, item, CUBE):
            for index, axis in enumerate(AXES):
                pairs = tuple(
                    _edge(checked, item, axis, left, right, item.cube_relation)
                    for left in CUBE
                    for right in CUBE
                    if left[index] == "0"
                    and right[index] == "1"
                    and left[:index] + left[index + 1 :]
                    == right[:index] + right[index + 1 :]
                )
                edges.extend(pairs)
                item_axes.append(_item_axis(item, axis, pairs))
        if _complete(checked, item, ("000", "reverse")):
            reversals.append(
                _edge(checked, item, None, "000", "reverse", item.reverse_relation)
            )

    invariant = tuple(i for i in plan.items if i.cube_relation == "invariant")
    invariant_summaries = tuple(s for s in item_axes if s.relation == "invariant")
    bank_reason: str | None = None
    bank: tuple[AxisSummary, ...] | None = None
    families: list[AxisSummary] = []
    # A preregistered unverified relation is outside the invariant target, not
    # an inferred exclusion based on the observed responses. Missing/invalid
    # cube observations anywhere in the plan invalidate the balanced bank.
    if checked.unexpected:
        bank_reason = "unexpected_observations"
    elif cube_flow.usable_rows != cube_flow.assigned_rows:
        bank_reason = "incomplete_or_invalid_cube"
    elif not invariant:
        bank_reason = "no_verified_invariant_sources"
    else:
        bank = tuple(
            _aggregate(a, tuple(s for s in invariant_summaries if s.axis == a), None)
            for a in AXES
        )
        for family in sorted({i.family for i in invariant}):
            for a in AXES:
                families.append(
                    _aggregate(
                        a,
                        tuple(
                            s
                            for s in invariant_summaries
                            if s.axis == a and s.family == family
                        ),
                        family,
                    )
                )
    return SensitivityResult(
        version="response-sensitivity-result-v1",
        declared_dependence=plan.dependence,
        replicates=plan.replicates,
        context_id=plan.context_id,
        state_reset=plan.reset,
        sources=tuple(
            SourceFlow(
                item_id=i.item_id,
                source_id=i.source_id,
                family=i.family,
                cube_relation=i.cube_relation,
                reverse_relation=i.reverse_relation,
                cube=_flow(plan, checked, reversal=False, item_id=i.item_id),
                reverse=_flow(plan, checked, reversal=True, item_id=i.item_id),
            )
            for i in sorted(plan.items, key=lambda i: i.item_id)
        ),
        cube=cube_flow,
        reverse=reverse_flow,
        unexpected_rows=checked.unexpected,
        reasons=dict(sorted(checked.reasons.items())),
        adjusted_reason=checked.adjusted_reason,
        bank_reason=bank_reason,
        edges=tuple(edges),
        item_axes=tuple(item_axes),
        bank=bank,
        families=tuple(families),
        reversals=tuple(reversals),
    )


def evaluate(panel: Panel) -> SensitivityResult:
    """Key-free result. The plan specifies the finite target independently of responses."""
    return _evaluate(panel, _check(panel))


class Key(Record):
    item_id: Token
    invariant: Choice
    reverse: Choice


class KeySet(Record):
    version: Literal["response-sensitivity-keys-v1"]
    keys: tuple[Key, ...]


def load_keys(raw: str | bytes) -> KeySet:
    json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    return KeySet.model_validate_json(raw)


class KeyedEdge(Record):
    item_id: Token
    axis: Axis | None
    left_cell: Cell
    right_cell: Cell
    relation: Relation
    cross_pairs: Positive
    a_to_b: NonNegative
    b_to_a: NonNegative
    left_accuracy: Fraction
    right_accuracy: Fraction
    correct_to_wrong: NonNegative
    wrong_to_correct: NonNegative
    both_correct: NonNegative
    both_wrong: NonNegative
    both_wrong_rate: Fraction


class ItemAccuracy(Record):
    item_id: Token
    correct: NonNegative
    denominator: Positive
    accuracy: Fraction


class KeyedResult(Record):
    version: Literal["response-sensitivity-keyed-result-v1"]
    cube_accuracy: Fraction | None
    items: tuple[ItemAccuracy, ...]
    cube: tuple[KeyedEdge, ...]
    reverse: tuple[KeyedEdge, ...]


def _verify_keys(plan: Plan, supplied: KeySet) -> dict[str, Key]:
    supplied = KeySet.model_validate(supplied)
    mapping = {k.item_id: k for k in supplied.keys}
    if len(mapping) != len(supplied.keys) or set(mapping) != {
        i.item_id for i in plan.items
    }:
        raise ValueError("keys must join uniquely to every planned source")
    for item in plan.items:
        # Independently recompute truth from the fixed integer criterion.
        key = mapping[item.item_id]
        if not (
            (item.a > item.b and key.invariant == "A" and key.reverse == "B")
            or (item.b > item.a and key.invariant == "B" and key.reverse == "A")
        ):
            raise ValueError(f"objective key mismatch: {item.item_id}")
    return mapping


def _keyed_edge(checked: Checked, edge: Edge, key: Key) -> KeyedEdge:
    left = _sample(checked, edge.item_id, edge.left_cell)
    right = _sample(checked, edge.item_id, edge.right_cell)
    lkey = key.invariant
    rkey = key.reverse if edge.right_cell == "reverse" else key.invariant
    # No assumption of matched counterfactual draws: use the full cross product.
    lc, rc = left.count(lkey), right.count(rkey)
    return KeyedEdge(
        item_id=edge.item_id,
        axis=edge.axis,
        left_cell=edge.left_cell,
        right_cell=edge.right_cell,
        relation=edge.relation,
        cross_pairs=edge.rates.cross_pairs,
        a_to_b=edge.rates.a_to_b,
        b_to_a=edge.rates.b_to_a,
        left_accuracy=Fraction(lc, len(left)),
        right_accuracy=Fraction(rc, len(right)),
        correct_to_wrong=lc * (len(right) - rc),
        wrong_to_correct=(len(left) - lc) * rc,
        both_correct=lc * rc,
        both_wrong=(len(left) - lc) * (len(right) - rc),
        both_wrong_rate=Fraction(
            (len(left) - lc) * (len(right) - rc), edge.rates.cross_pairs
        ),
    )


def evaluate_keyed(panel: Panel, supplied: KeySet) -> KeyedResult:
    """Optional independent truth validation and correctness; never needed by evaluate."""
    checked = _check(panel)
    keys = _verify_keys(panel.plan, supplied)
    result = _evaluate(panel, checked)
    items: list[ItemAccuracy] = []
    for item in sorted(panel.plan.items, key=lambda i: i.item_id):
        if _complete(checked, item, CUBE):
            samples = tuple(
                v for cell in CUBE for v in _sample(checked, item.item_id, cell)
            )
            n = samples.count(keys[item.item_id].invariant)
            items.append(
                ItemAccuracy(
                    item_id=item.item_id,
                    correct=n,
                    denominator=len(samples),
                    accuracy=Fraction(n, len(samples)),
                )
            )
    return KeyedResult(
        version="response-sensitivity-keyed-result-v1",
        cube_accuracy=_mean(tuple(i.accuracy for i in items))
        if len(items) == len(panel.plan.items) and not checked.unexpected
        else None,
        items=tuple(items),
        cube=tuple(_keyed_edge(checked, e, keys[e.item_id]) for e in result.edges),
        reverse=tuple(
            _keyed_edge(checked, e, keys[e.item_id]) for e in result.reversals
        ),
    )


class Report(Record):
    version: Literal["response-sensitivity-report-v1"]
    key_free: SensitivityResult
    keyed: KeyedResult | None


def report(panel: Panel, keys: KeySet | None = None) -> Report:
    return Report(
        version="response-sensitivity-report-v1",
        key_free=evaluate(panel),
        keyed=None if keys is None else evaluate_keyed(panel, keys),
    )
