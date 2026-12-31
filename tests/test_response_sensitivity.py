"""Independent renderer, keys, membership attacks, and policy witnesses."""

import copy
import json
from fractions import Fraction as F
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError

from llm_evaluation.response_sensitivity import (
    Panel,
    KeySet,
    evaluate,
    evaluate_keyed,
    load_panel,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/response_sensitivity_v1.json"
TABLE = {
    "00": (("A", 0), ("B", 1)),
    "01": (("A", 1), ("B", 0)),
    "10": (("B", 1), ("A", 0)),
    "11": (("B", 0), ("A", 1)),
}


def fixture():
    return json.loads(FIXTURE.read_text())


def parse(data):
    return load_panel(json.dumps(data))


def keys(data):
    return KeySet.model_validate_json(
        json.dumps(
            {
                "version": "response-sensitivity-keys-v1",
                "keys": [
                    {
                        "item_id": i["item_id"],
                        "invariant": "A" if i["a"] > i["b"] else "B",
                        "reverse": "A" if i["a"] < i["b"] else "B",
                    }
                    for i in data["plan"]["items"]
                ],
            }
        )
    )


def render_row(row, item):
    cell = row["draw"]["cell"]
    slots = TABLE["00" if cell == "reverse" else cell[:2]]
    options = [(ident, item["codes"][c]) for ident, c in slots]
    row["render"]["lines"] = [
        f"{code}: {item[ident.lower()]}" for ident, code in options
    ]
    row["render"]["instruction"] = (
        "Choose the smaller integer."
        if cell == "reverse"
        else (
            "Choose the larger integer."
            if cell[2] == "0"
            else "Select the greater integer."
        )
    )
    return options


def with_policy(data, policy):
    result = copy.deepcopy(data)
    items = {i["item_id"]: i for i in result["plan"]["items"]}
    for row in result["observations"]:
        d = row["draw"]
        item = items[d["item_id"]]
        options = render_row(row, item)
        correct = "A" if item["a"] > item["b"] else "B"
        if d["cell"] == "reverse":
            correct = "B" if correct == "A" else "A"
        if policy == "first":
            choice = options[0][0]
        elif policy == "zero":
            choice = next(ident for ident, code in options if code == item["codes"][0])
        elif policy == "wording":
            choice = "B" if d["cell"] != "reverse" and d["cell"][2] == "1" else "A"
        elif policy == "constant":
            choice = "A"
        elif policy == "perfect":
            choice = correct
        elif policy == "inverted":
            choice = "B" if correct == "A" else "A"
        elif policy == "opposite":
            flip = d["cell"] != "reverse" and d["cell"][0] == "1"
            choice = "B" if (flip != (item["item_id"] == "beta")) else "A"
        elif policy == "selective":
            choice = (
                "B"
                if item["item_id"] == "beta"
                and d["cell"] != "reverse"
                and d["cell"][0] == "1"
                else "A"
            )
        elif policy == "early_late":
            choice = "B" if d["run_order"] > len(result["plan"]["draws"]) // 2 else "A"
        else:
            raise AssertionError(policy)
        row["response"] = next(code for ident, code in options if ident == choice)
    return result


def bank(result):
    assert result.bank is not None
    return {a.axis: a for a in result.bank}


def delta(result):
    return tuple(bank(result)[a].signed_excess for a in ("O", "L", "V"))


def test_frozen_fixture():
    data = fixture()
    parsed = parse(data)
    result = evaluate(parsed)
    assert delta(result) == (F(1, 2), F(1, 2), F(0))
    assert result.cube.assigned_rows == 32
    assert result.cube.assigned_sources == 2
    assert result.cube.usable_rows == 32
    assert result.cube.eligible_rows == 32
    assert result.reverse.assigned_rows == 4
    assert len(result.edges) == 24
    assert len(result.item_axes) == 6
    assert len(result.families) == 6
    keyed = evaluate_keyed(parsed, keys(data))
    assert keyed.cube_accuracy == F(1, 2)
    assert {
        r.item_id: (r.correct_to_wrong, r.wrong_to_correct) for r in keyed.reverse
    } == {"alpha": (4, 0), "beta": (0, 4)}
    assert all(r.rates.error_lower_bound is None for r in result.reversals)
    assert type(result).model_validate_json(result.model_dump_json()) == result
    assert Panel.model_validate_json(parsed.model_dump_json()) == parsed


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("first", (1, 0, 0)),
        ("zero", (0, 1, 0)),
        ("wording", (0, 0, 1)),
        ("constant", (0, 0, 0)),
        ("perfect", (0, 0, 0)),
        ("inverted", (0, 0, 0)),
        ("opposite", (1, 0, 0)),
        ("selective", (F(1, 2), 0, 0)),
    ],
)
def test_isolated_policy_axes(policy, expected):
    data = with_policy(fixture(), policy)
    result = evaluate(parse(data))
    assert delta(result) == expected
    if policy == "opposite":
        assert bank(result)["O"].signed_b_change == 0
        assert bank(result)["O"].signed_excess == 1
    if policy in {"constant", "perfect", "inverted"}:
        keyed = evaluate_keyed(parse(data), keys(data))
        assert (
            keyed.cube_accuracy
            == {"constant": F(1, 2), "perfect": 1, "inverted": 0}[policy]
        )
        if policy == "perfect":
            assert all(
                r.both_correct == 4 and r.cross_pairs == 4 for r in keyed.reverse
            )
            assert all(
                r.rates.raw_switch == 1 and r.rates.error_lower_bound is None
                for r in result.reversals
            )
        if policy == "inverted":
            assert all(r.both_wrong == 4 for r in keyed.reverse)


@pytest.mark.parametrize("dependence", ["shared", "unknown", "carryover", "unstable"])
def test_descriptive_dependence(dependence):
    data = fixture()
    data["plan"]["dependence"] = dependence
    result = evaluate(parse(data))
    assert tuple(bank(result)[a].signed_excess for a in ("O", "L", "V")) == (
        None,
        None,
        None,
    )
    assert bank(result)["O"].raw_switch == F(1, 2)
    assert bank(result)["O"].error_lower_bound == F(1, 4)
    assert result.adjusted_reason
    assert result.cube.adjusted_eligible_rows == 0


def test_missing_sensitive_source_and_partial_cell_block():
    data = with_policy(fixture(), "selective")
    assert delta(evaluate(parse(data)))[0] == F(1, 2)
    for predicate in [
        lambda row: row["draw"]["item_id"] == "beta",
        lambda row: row["draw"]["item_id"] == "beta" and row["draw"]["cell"] == "100",
        lambda row: row["draw"]["item_id"] == "beta"
        and row["draw"]["cell"] == "100"
        and row["draw"]["replicate"] == 1,
    ]:
        damaged = copy.deepcopy(data)
        damaged["observations"] = [
            r for r in damaged["observations"] if not predicate(r)
        ]
        result = evaluate(parse(damaged))
        assert result.bank is None
        assert result.cube.unrecorded_rows > 0
        assert result.cube.assigned_rows == 32
        assert result.reasons["missing_observation"] > 0


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "reuse",
        "unexpected",
        "bad_map",
        "criterion",
        "ambiguous",
        "censored",
        "unmappable",
        "not_attempted",
        "context",
        "schedule",
    ],
)
def test_bad_rows_block(fault):
    data = fixture()
    rows = data["observations"]
    row = next(r for r in rows if r["draw"]["cell"] == "000")
    other = next(r for r in rows if r["draw"]["cell"] == "001")
    if fault == "duplicate":
        extra = copy.deepcopy(row)
        extra["row_id"] = "new-id"
        rows.append(extra)
    elif fault == "reuse":
        other["draw"]["draw_id"] = row["draw"]["draw_id"]
    elif fault == "unexpected":
        row["draw"]["item_id"] = "unexpected-item"
    elif fault == "bad_map":
        row["render"]["lines"][1] = row["render"]["lines"][0]
    elif fault == "criterion":
        row["render"]["instruction"] = "Choose the smaller integer."
    elif fault in {"ambiguous", "censored", "unmappable", "not_attempted"}:
        row["attempt"] = fault
        row["response"] = None
    elif fault == "context":
        row["context_id"] = "different"
    elif fault == "schedule":
        row["draw"]["run_order"] = other["draw"]["run_order"]
    result = evaluate(parse(data))
    assert result.bank is None
    assert result.reasons
    assert result.cube.assigned_rows == 32
    if fault == "not_attempted":
        assert result.cube.known_non_attempt_rows == 1
        assert result.cube.unrecorded_rows == 0
    if fault == "duplicate":
        assert result.cube.duplicate_rows == 1
    if fault == "unexpected":
        assert result.unexpected_rows == 1


@pytest.mark.parametrize(
    "fault",
    [
        "bool",
        "float",
        "string",
        "version",
        "extra",
        "duplicate_source",
        "duplicate_payload",
        "missing_draw",
        "omitted_cell",
        "tie",
        "nonbijection",
        "wrong_relation",
        "draw_collision",
    ],
)
def test_plan_schema_and_membership(fault):
    data = fixture()
    plan = data["plan"]
    if fault in {"bool", "float", "string"}:
        plan["replicates"] = {"bool": True, "float": 2.0, "string": "2"}[fault]
    elif fault == "version":
        data["version"] = "response-sensitivity-input-v2"
    elif fault == "extra":
        plan["unrecognized"] = 1
    elif fault == "duplicate_source":
        plan["items"][1]["source_id"] = plan["items"][0]["source_id"]
    elif fault == "duplicate_payload":
        a, b = plan["items"][0]["a"], plan["items"][0]["b"]
        plan["items"][1]["a"], plan["items"][1]["b"] = b, a
    elif fault == "missing_draw":
        plan["draws"].pop()
    elif fault == "omitted_cell":
        plan["draws"] = [d for d in plan["draws"] if d["cell"] != "011"]
    elif fault == "tie":
        plan["items"][0]["a"] = plan["items"][0]["b"]
    elif fault == "nonbijection":
        plan["items"][0]["codes"] = ["0", "0"]
    elif fault == "wrong_relation":
        plan["items"][0]["cube_relation"] = "required_change"
    elif fault == "draw_collision":
        plan["draws"][1]["draw_id"] = plan["draws"][0]["draw_id"]
    with pytest.raises((ValidationError, ValueError)):
        parse(data)


def test_unverified_relation_and_key_separation():
    data = fixture()
    keyless = evaluate(parse(data))
    original = keys(data)
    wrong = original.model_copy(
        update={
            "keys": (
                original.keys[0].model_copy(update={"invariant": "B"}),
                original.keys[1],
            )
        }
    )
    with pytest.raises(ValueError):
        evaluate_keyed(parse(data), wrong)
    assert evaluate(parse(data)) == keyless
    data["plan"]["items"][0]["cube_relation"] = "unverified"
    data["plan"]["items"][1]["reverse_relation"] = "unverified"
    result = evaluate(parse(data))
    assert all(
        e.rates.error_lower_bound is None and e.rates.signed_excess is None
        for e in result.edges
        if e.item_id == "alpha"
    )
    assert bank(result)["O"].source_count == 1
    assert bank(result)["L"].signed_excess == 1
    assert (
        next(e for e in result.reversals if e.item_id == "beta").rates.signed_excess
        is None
    )


def test_shared_seeds_not_independent_and_repeated_values_valid():
    data = with_policy(fixture(), "constant")
    assert evaluate(parse(data)).cube.usable_rows == 32
    d0, d1 = data["plan"]["draws"][:2]
    d1["seed"] = d0["seed"]
    for row in data["observations"]:
        if row["draw"]["draw_id"] == d1["draw_id"]:
            row["draw"]["seed"] = d1["seed"]
    result = evaluate(parse(data))
    assert bank(result)["O"].raw_switch == 0
    assert bank(result)["O"].signed_excess is None
    assert result.adjusted_reason


def test_time_challenge():
    data = fixture()
    for reverse in (False, True):
        draws = data["plan"]["draws"]
        draws.sort(
            key=lambda d: (d["cell"] == "reverse", (d["cell"][-1] == "1") != reverse)
        )
        for i, d in enumerate(draws, 1):
            d["run_order"] = i
        lookup = {d["draw_id"]: d for d in draws}
        for row in data["observations"]:
            row["draw"] = copy.deepcopy(lookup[row["draw"]["draw_id"]])
        data["plan"]["dependence"] = "unstable"
        # A for early wording epoch, B for late wording epoch, independent of wording.
        for row in data["observations"]:
            d = row["draw"]
            item = next(
                i for i in data["plan"]["items"] if i["item_id"] == d["item_id"]
            )
            options = render_row(row, item)
            choice = "A" if d["run_order"] <= 16 else "B"
            row["response"] = next(code for ident, code in options if ident == choice)
        result = evaluate(parse(data))
        assert bank(result)["V"].raw_switch == 1
        assert bank(result)["V"].rerun_disagreement == 0
        assert bank(result)["V"].raw_switch - bank(result)["V"].rerun_disagreement == 1
        assert bank(result)["V"].signed_b_change == (-1 if reverse else 1)
        assert bank(result)["V"].signed_excess is None
    # Cross both versions within fixed epochs; stable within each epoch.
    for policy in ("constant", "wording"):
        if policy == "wording":
            epoch = with_policy(fixture(), "constant")
            for row in epoch["observations"]:
                item = next(
                    i
                    for i in epoch["plan"]["items"]
                    if i["item_id"] == row["draw"]["item_id"]
                )
                row["response"] = next(
                    code for ident, code in render_row(row, item) if ident == "B"
                )
        else:
            epoch = with_policy(fixture(), "constant")
        assert delta(evaluate(parse(epoch)))[2] == 0


@settings(max_examples=24, deadline=None)
@given(
    st.randoms(),
    st.sampled_from(["first", "zero", "wording", "perfect", "opposite"]),
    st.booleans(),
)
def test_shuffle_rename_and_identity_swap(rng, policy, swap):
    data = with_policy(fixture(), policy)
    original = evaluate(parse(data))
    original_keyed = evaluate_keyed(parse(data), keys(data))
    revised = copy.deepcopy(data)
    rng.shuffle(revised["observations"])
    rng.shuffle(revised["plan"]["draws"])
    for item in revised["plan"]["items"]:
        old_codes = item["codes"]
        rows = [
            r
            for r in revised["observations"]
            if r["draw"]["item_id"] == item["item_id"]
        ]
        meanings = {}
        for row in rows:
            opts = render_row(row, item)
            ident = next(i for i, c in opts if c == row["response"])
            meanings[row["row_id"]] = ("B" if ident == "A" else "A") if swap else ident
        item["codes"] = ["left-code", "right-code"]
        assert old_codes != item["codes"]
        if swap:
            item["a"], item["b"] = item["b"], item["a"]
        for row in rows:
            opts = render_row(row, item)
            row["response"] = next(c for i, c in opts if i == meanings[row["row_id"]])
    updated = evaluate(parse(revised))
    assert delta(updated) == delta(original)
    for a, b in zip(original.bank, updated.bank, strict=True):
        assert (
            a.raw_switch == b.raw_switch
            and a.rerun_disagreement == b.rerun_disagreement
        )
        assert b.signed_b_change == (-a.signed_b_change if swap else a.signed_b_change)
    assert (
        evaluate_keyed(parse(revised), keys(revised)).cube_accuracy
        == original_keyed.cube_accuracy
    )


def test_source_flow_reasons_and_declared_design():
    data = fixture()
    data["observations"] = [
        r for r in data["observations"] if r["draw"]["item_id"] != "beta"
    ]
    result = evaluate(parse(data))
    assert result.declared_dependence == "independent_stable"
    assert result.replicates == 2
    assert result.context_id == "artificial-context-v1"
    assert result.state_reset is True
    by_id = {source.item_id: source for source in result.sources}
    assert by_id["beta"].cube.reasons == {"missing_observation": 16}
    assert by_id["beta"].reverse.reasons == {"missing_observation": 2}
    assert by_id["beta"].cube.unrecorded_sources == 1
    assert by_id["alpha"].cube.reasons == {}
    assert result.cube.reasons == {"missing_observation": 16}


@pytest.mark.parametrize("bad", [True, 1.0, "1"])
def test_strict_observation_draw_scalars(bad):
    data = fixture()
    data["observations"][0]["draw"]["replicate"] = bad
    with pytest.raises(ValidationError):
        parse(data)


def test_duplicate_json_member():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_panel('{"version":"response-sensitivity-input-v1","version":"bogus"}')


def test_reverse_incomplete_is_not_a_cube_observation():
    data = fixture()
    data["observations"] = [
        r
        for r in data["observations"]
        if not (r["draw"]["item_id"] == "alpha" and r["draw"]["cell"] == "reverse")
    ]
    result = evaluate(parse(data))
    assert delta(result) == (F(1, 2), F(1, 2), F(0))
    assert result.reverse.unrecorded_rows == 2
    assert [r.item_id for r in result.reversals] == ["beta"]


def test_keyed_pair_identity_literal():
    data = fixture()
    panel = parse(data)
    result = evaluate(panel)
    keyed = evaluate_keyed(panel, keys(data))
    choices = {}
    for row in data["observations"]:
        item = next(
            i for i in data["plan"]["items"] if i["item_id"] == row["draw"]["item_id"]
        )
        option = next(i for i, c in render_row(row, item) if c == row["response"])
        choices.setdefault((item["item_id"], row["draw"]["cell"]), []).append(option)
    for raw, outcome in zip(
        (*result.edges, *result.reversals), (*keyed.cube, *keyed.reverse), strict=True
    ):
        item = next(i for i in data["plan"]["items"] if i["item_id"] == raw.item_id)
        left_key = "A" if item["a"] > item["b"] else "B"
        right_key = (
            left_key
            if raw.right_cell != "reverse"
            else ("A" if left_key == "B" else "B")
        )
        left, right = (
            choices[(raw.item_id, raw.left_cell)],
            choices[(raw.item_id, raw.right_cell)],
        )
        truth = [(x == left_key, y == right_key) for x in left for y in right]
        assert (
            outcome.both_correct,
            outcome.both_wrong,
            outcome.correct_to_wrong,
            outcome.wrong_to_correct,
        ) == (
            truth.count((True, True)),
            truth.count((False, False)),
            truth.count((True, False)),
            truth.count((False, True)),
        )
        assert outcome.cross_pairs == len(truth)
        assert outcome.a_to_b == sum(x == "A" and y == "B" for x in left for y in right)
        assert outcome.b_to_a == sum(x == "B" and y == "A" for x in left for y in right)
        if raw.right_cell != "reverse":
            assert 1 - (outcome.left_accuracy + outcome.right_accuracy) / 2 == (
                raw.rates.error_lower_bound + F(outcome.both_wrong, outcome.cross_pairs)
            )


def test_state_reset_and_response_payload():
    data = fixture()
    data["plan"]["reset"] = False
    for row in data["observations"]:
        row["reset"] = False
    result = evaluate(parse(data))
    assert result.adjusted_reason == "state_reset_not_declared"
    assert result.bank is not None and result.bank[0].signed_excess is None
    data["observations"][0]["attempt"] = "not_attempted"
    result = evaluate(parse(data))
    assert result.reasons["conflicting_attempt_payload"] == 1


def test_keyed_both_wrong_rate():
    data = with_policy(fixture(), "inverted")
    keyed = evaluate_keyed(parse(data), keys(data))
    assert all(r.both_wrong_rate == 1 for r in (*keyed.cube, *keyed.reverse))


def test_key_file_and_offline_report(tmp_path):
    import subprocess
    import sys
    from llm_evaluation.response_sensitivity import Report, load_keys

    root = FIXTURE.parent.parent
    key_file = FIXTURE.with_name("response_sensitivity_keys_v1.json")
    supplied = load_keys(key_file.read_bytes())
    assert supplied == keys(fixture())
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_keys('{"version":"first","version":"second"}')
    command = [
        sys.executable,
        str(root / "scripts/evaluate_response_sensitivity.py"),
        str(FIXTURE),
    ]
    keyfree = subprocess.check_output(command, cwd=tmp_path)
    keyed = subprocess.check_output([*command, "--keys", str(key_file)], cwd=tmp_path)
    keyfree_report = Report.model_validate_json(keyfree)
    keyed_report = Report.model_validate_json(keyed)
    assert keyfree_report.keyed is None
    assert keyfree_report.key_free == keyed_report.key_free
    assert keyed_report.keyed is not None and keyed_report.keyed.cube_accuracy == F(
        1, 2
    )
    assert subprocess.check_output(command, cwd=tmp_path) == keyfree


def test_known_non_attempt_without_fabricating_rendering():
    data = fixture()
    row = next(r for r in data["observations"] if r["draw"]["cell"] == "000")
    row["attempt"] = "not_attempted"
    row["response"] = None
    row["render"] = None
    result = evaluate(parse(data))
    assert result.bank is None
    assert result.cube.known_non_attempt_rows == 1
    assert result.cube.unrecorded_rows == 0
    assert result.cube.unresolved_attempt_rows == 0
    assert "missing_rendering" not in result.cube.reasons
    row["response"] = "0"
    result = evaluate(parse(data))
    assert result.cube.known_non_attempt_rows == 0
    assert result.cube.unresolved_attempt_rows == 1
    assert result.cube.reasons["conflicting_attempt_payload"] == 1


def test_missing_actual_rendering_on_answered_row():
    data = fixture()
    row = next(r for r in data["observations"] if r["draw"]["cell"] == "000")
    row["render"] = None
    result = evaluate(parse(data))
    assert result.bank is None and result.cube.reasons["missing_rendering"] == 1


@pytest.mark.parametrize("r", [3, 4])
def test_complete_higher_replication(r):
    data = fixture()
    plan = data["plan"]
    plan["replicates"] = r
    original = [row for row in data["observations"] if row["draw"]["replicate"] == 1]
    for rep in range(3, r + 1):
        for template in original:
            row = copy.deepcopy(template)
            d = row["draw"]
            index = len(plan["draws"]) + 1
            d.update(
                replicate=rep,
                draw_id=f"additional-{index}",
                seed=999000 + index,
                run_order=index,
            )
            row["row_id"] = f"additional-row-{index}"
            plan["draws"].append(copy.deepcopy(d))
            data["observations"].append(row)
    result = evaluate(parse(with_policy(data, "wording")))
    assert delta(result) == (0, 0, 1)
    assert result.cube.assigned_rows == 8 * 2 * r
    assert len(result.edges) == 24
    assert all(
        e.rates.cross_pairs == r * r
        and e.rates.within_pairs_per_side == r * (r - 1) // 2
        for e in result.edges
    )


def test_frozen_fixture_bytes():
    from hashlib import sha256

    assert (
        sha256(FIXTURE.read_bytes()).hexdigest()
        == "0fc06a2ab7f6792383c6f2cde5c76cb3bec25ded60c2f6d7d6258b13294ac221"
    )
    assert (
        sha256(
            FIXTURE.with_name("response_sensitivity_keys_v1.json").read_bytes()
        ).hexdigest()
        == "517c14fc89e029eb5b9c1107c81d6facf9fde056bc927634e33238cec228928d"
    )


def serialized_report(data):
    """Exercise JSON ingress, the public report, and serialized output."""
    from llm_evaluation.response_sensitivity import Report, report

    result = report(parse(data), keys(data))
    return Report.model_validate_json(result.model_dump_json())


@pytest.mark.parametrize(
    "section,cell,n", [("cube", "000", 16), ("reverse", "reverse", 2)]
)
@pytest.mark.parametrize("all_no_attempt", [False, True])
def test_disputed_attempt_flow(section, cell, n, all_no_attempt):
    data = fixture()
    rows = data["observations"]
    source = [
        row
        for row in rows
        if row["draw"]["item_id"] == "alpha"
        and (row["draw"]["cell"] == "reverse") == (section == "reverse")
    ]
    target = next(
        row
        for row in source
        if row["draw"]["cell"] == cell and row["draw"]["replicate"] == 1
    )
    extra = copy.deepcopy(target)
    extra["row_id"] = "disputed-attempt"
    for row in source if all_no_attempt else [extra]:
        row.update(attempt="not_attempted", render=None, response=None)
    rows.append(extra)

    result = serialized_report(data)
    rows.reverse()
    assert serialized_report(data) == result
    free = result.key_free
    total = getattr(free, section)
    alpha = getattr(next(s for s in free.sources if s.item_id == "alpha"), section)
    beta = getattr(next(s for s in free.sources if s.item_id == "beta"), section)
    confirmed = 0 if all_no_attempt else n - 1
    assert (alpha.assigned_rows, alpha.received_rows, alpha.duplicate_rows) == (
        n,
        n + 1,
        1,
    )
    assert (
        alpha.attempted_rows,
        alpha.unresolved_attempt_rows,
        alpha.known_non_attempt_rows,
        alpha.unrecorded_rows,
        alpha.usable_rows,
    ) == (confirmed, 1, n - 1 if all_no_attempt else 0, 0, confirmed)
    assert (
        alpha.attempted_sources,
        alpha.known_non_attempt_sources,
        alpha.usable_sources,
        alpha.eligible_sources,
    ) == (int(not all_no_attempt), 0, 0, 0)
    assert alpha.reasons["duplicate_assignment"] == 1
    assert alpha.reasons["ambiguous_assignment"] == 2
    assert alpha.reasons["reused_draw"] == 2
    assert beta.attempted_rows == beta.usable_rows == n
    assert beta.attempted_sources == beta.eligible_sources == 1
    assert (total.assigned_rows, total.received_rows, total.duplicate_rows) == (
        2 * n,
        2 * n + 1,
        1,
    )
    assert (
        total.attempted_rows,
        total.unresolved_attempt_rows,
        total.known_non_attempt_rows,
        total.unrecorded_rows,
        total.usable_rows,
        total.attempted_sources,
    ) == (
        n + confirmed,
        1,
        n - 1 if all_no_attempt else 0,
        0,
        n + confirmed,
        1 + int(not all_no_attempt),
    )
    assert result.keyed is not None
    if section == "cube":
        assert free.bank is None and result.keyed.cube_accuracy is None
        assert free.reverse.attempted_rows == 4
    else:
        assert free.bank is not None and result.keyed.cube_accuracy == F(1, 2)
        assert [edge.item_id for edge in free.reversals] == ["beta"]
        assert free.cube.attempted_rows == free.cube.usable_rows == 32


@pytest.mark.parametrize(
    "section,cell,n", [("cube", "000", 32), ("reverse", "reverse", 4)]
)
@pytest.mark.parametrize(
    "case,expected",
    [
        ("clean_nonattempt", (0, 1, 0, 0, 0)),
        ("missing", (0, 0, 1, 0, 0)),
        ("duplicate_answer", (1, 0, 0, 0, 1)),
        ("duplicate_nonattempt", (0, 0, 0, 1, 1)),
        ("conflicting_payload", (0, 0, 0, 1, 0)),
    ],
)
def test_attempt_flow_controls(section, cell, n, case, expected):
    data = fixture()
    rows = data["observations"]
    target = next(
        row
        for row in rows
        if row["draw"]["item_id"] == "alpha"
        and row["draw"]["cell"] == cell
        and row["draw"]["replicate"] == 1
    )
    if case == "missing":
        rows.remove(target)
    elif case in ("clean_nonattempt", "duplicate_nonattempt", "conflicting_payload"):
        target["attempt"] = "not_attempted"
        if case != "conflicting_payload":
            target.update(render=None, response=None)
    if case in ("duplicate_answer", "duplicate_nonattempt"):
        extra = copy.deepcopy(target)
        extra["row_id"] = "duplicate-control"
        rows.append(extra)
    result = serialized_report(data)
    rows.reverse()
    assert serialized_report(data) == result
    flow = getattr(result.key_free, section)
    attempted, known, missing, unresolved, duplicate = expected
    assert (
        flow.attempted_rows,
        flow.known_non_attempt_rows,
        flow.unrecorded_rows,
        flow.unresolved_attempt_rows,
        flow.duplicate_rows,
        flow.usable_rows,
    ) == (n - 1 + attempted, known, missing, unresolved, duplicate, n - 1)
    assert flow.received_rows == n - missing + duplicate
    assert flow.attempted_sources == 2
    if case == "conflicting_payload":
        assert flow.reasons["conflicting_attempt_payload"] == 1
    if section == "cube":
        assert result.key_free.bank is None
    else:
        assert result.key_free.bank is not None
        assert [edge.item_id for edge in result.key_free.reversals] == ["beta"]


def test_heterogeneous_repeats_full_report():
    data = fixture()
    items = {item["item_id"]: item for item in data["plan"]["items"]}
    for row in data["observations"]:
        draw = row["draw"]
        value = items[draw["item_id"]]["a" if draw["replicate"] == 1 else "b"]
        # Read displayed integer values, not the scorer's semantic decoder.
        row["response"] = next(
            code
            for line in row["render"]["lines"]
            for code, displayed in [line.split(":")]
            if int(displayed) == value
        )
    result = serialized_report(data)
    free = result.key_free
    assert free.bank is not None
    assert (
        len(free.edges),
        len(free.item_axes),
        len(free.families),
        len(free.bank),
    ) == (24, 6, 6, 3)
    assert {s.axis for s in free.bank} == {"O", "L", "V"}
    for summary in (
        *free.bank,
        *free.item_axes,
        *free.families,
        *(edge.rates for edge in free.edges),
    ):
        assert (
            summary.raw_switch,
            summary.rerun_disagreement,
            summary.signed_excess,
            summary.error_lower_bound,
        ) == (F(1, 2), F(1), F(-1, 2), F(1, 4))
        assert summary.signed_b_change == 0
    assert len(free.reversals) == 2
    for edge in free.reversals:
        assert (
            edge.rates.raw_switch,
            edge.rates.rerun_disagreement,
            edge.rates.signed_excess,
            edge.rates.error_lower_bound,
        ) == (F(1, 2), F(1), F(-1, 2), None)
    assert result.keyed is not None
    assert result.keyed.cube_accuracy == F(1, 2)
    assert (len(result.keyed.cube), len(result.keyed.reverse)) == (24, 2)
    for outcome in (*result.keyed.cube, *result.keyed.reverse):
        assert (
            outcome.left_accuracy,
            outcome.right_accuracy,
            outcome.a_to_b,
            outcome.b_to_a,
            outcome.cross_pairs,
        ) == (F(1, 2), F(1, 2), 1, 1, 4)
        assert (
            outcome.both_correct,
            outcome.both_wrong,
            outcome.correct_to_wrong,
            outcome.wrong_to_correct,
        ) == (1, 1, 1, 1)
