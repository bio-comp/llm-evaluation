"""Ingress, draw accounting, adversarial controls and CLI behavior."""

import json
from fractions import Fraction as F
from pathlib import Path
import subprocess
import sys

import pytest
from hypothesis import given, settings, strategies as st

from llm_evaluation import compound_rubric as cr

PANEL = Path("fixtures/compound_rubric_v1.json")
KEYS = Path("fixtures/compound_rubric_keys_v1.json")
CLI = "scripts/evaluate_compound_rubric.py"


def fixture():
    return json.loads(PANEL.read_bytes())


def evaluate(data):
    return cr.report(
        cr.load_panel(json.dumps(data).encode()), cr.load_keys(KEYS.read_bytes())
    )


@pytest.mark.parametrize(
    "path,loader,member",
    [
        (PANEL, cr.load_panel, b'"approve": "1"'),
        (KEYS, cr.load_keys, b'"truth": 1'),
    ],
)
def test_duplicate_member(path, loader, member):
    with pytest.raises(ValueError, match="duplicate JSON member"):
        loader(path.read_bytes().replace(member, member + b"," + member, 1))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("decision", False),
        ("quote", 1.0),
        ("layout", True),
        ("draw", "1"),
        ("attempt", None),
        ("response", 1),
        ("quote", 2),
        ("unknown", 0),
        ("layout", -1),
    ],
)
def test_strict(field, bad):
    data = fixture()
    data["observations"][0][field] = bad
    with pytest.raises(ValueError):
        evaluate(data)


@pytest.mark.parametrize(
    "fault",
    [
        "truth",
        "field",
        "missing",
        "duplicate",
        "split",
        "lineage",
        "id",
        "bool",
        "version",
    ],
)
def test_wrong_keys(fault):
    k = json.loads(KEYS.read_bytes())
    source = k["sources"][0]
    if fault == "missing":
        k["sources"].pop()
    elif fault == "duplicate":
        k["sources"].append(source)
    elif fault == "version":
        k["version"] = "other"
    else:
        # The changed field preserves the final class.
        source.update(
            {
                "truth": {"truth": 0},
                "field": {"fields": [1, 1, 0]},
                "id": {"uid": "birch"},
                "split": {"split": "transfer"},
                "lineage": {"lineage": "misnamed"},
                "bool": {"truth": True},
            }[fault]
        )
    with pytest.raises(ValueError):
        cr.report(
            cr.load_panel(PANEL.read_bytes()), cr.load_keys(json.dumps(k).encode())
        )


@pytest.mark.parametrize(
    "fault",
    [
        "uid",
        "fields",
        "lineage",
        "split",
        "missing",
        "layout",
        "map",
        "plan",
        "version",
    ],
)
def test_malformed_plan_or_renamed_overlap(fault):
    d = fixture()
    a, b = d["sources"][0], d["sources"][-1]
    if fault in ("fields", "lineage", "uid"):
        b[fault] = a[fault]
    elif fault == "split":
        a["split"] = "transfer"
    elif fault == "missing":
        d["sources"].pop()
    elif fault == "layout":
        d["layouts"][0] = d["layouts"][1]
    elif fault == "map":
        d["layouts"][0]["approve"] = "0"
    else:
        d[fault] = "invalid"
    with pytest.raises(ValueError):
        cr.load_panel(json.dumps(d).encode())


@pytest.mark.parametrize(
    "fault",
    ["uid", "answer", "draw", "layout", "extra", "map", "order", "leak", "rule"],
)
def test_bind_render_to_draw(fault):
    d = fixture()
    row = d["observations"][0]
    if fault == "map":
        for layout in d["layouts"]:
            layout["approve"], layout["reject"] = layout["reject"], layout["approve"]
    elif fault == "order":
        row["render"] = row["render"].replace("pass=1 fail=0", "fail=0 pass=1")
    elif fault == "leak":
        row["render"] += " ash development valid packet-3"
    elif fault == "rule":
        row["render"] = row["render"].replace("or", "and")
    else:
        row.update(
            {
                "uid": {"uid": "oak"},
                "answer": {"decision": 1},
                "draw": {"draw": 2},
                "layout": {"layout": 2},
                "extra": {"draw": 385},
            }[fault]
        )
    with pytest.raises(ValueError, match="draw|rendering"):
        evaluate(d)


def test_revalidate_instances():
    p = cr.load_panel(PANEL.read_bytes())
    bad = p.model_copy(update={"sources": p.sources[:-1]})
    with pytest.raises(ValueError, match="bank"):
        cr.report(bad, cr.load_keys(KEYS.read_bytes()))


def test_recode_and_shuffle():
    import random

    d = fixture()
    original = evaluate(d).model_dump_json()
    for layout in d["layouts"]:
        layout["approve"], layout["reject"] = layout["reject"], layout["approve"]
    flip = str.maketrans("10", "01")
    for r in d["observations"]:
        start, a, b = r["render"].rsplit(" ", 2)
        r["render"] = " ".join((start, a.translate(flip), b.translate(flip)))
        r["response"] = r["response"].translate(flip)
    rng = random.Random(75001)
    rng.shuffle(d["observations"])
    rng.shuffle(d["sources"])
    assert evaluate(d).model_dump_json() == original
    # Reverse the recorded verdicts alone. Bijections still validate, but
    # the diagnostic must detect the resulting change against the key.
    for row in d["observations"]:
        row["response"] = row["response"].translate(flip)
    assert evaluate(d).splits["development"].full_bank.holistic.joint.mse != F(31, 128)


@pytest.mark.parametrize(
    "fault,expected,reasons",
    [
        ("missing", (47, 0, 1, 0, 0), {"missing"}),
        ("duplicate", (48, 0, 0, 0, 1), {"duplicate"}),
        ("opposite", (48, 0, 0, 0, 1), {"duplicate", "contradictory"}),
        ("disputed", (47, 0, 0, 1, 1), {"duplicate", "contradictory", "unattempted"}),
        ("unattempted", (47, 1, 0, 0, 0), {"unattempted"}),
        ("double_no", (47, 0, 0, 1, 1), {"unattempted", "duplicate"}),
        ("conflict", (47, 0, 0, 1, 0), {"unattempted", "contradictory"}),
        ("abstain", (48, 0, 0, 0, 0), {"abstain"}),
        ("unmappable", (48, 0, 0, 0, 0), {"unmappable"}),
        ("missing_render", (48, 0, 0, 0, 0), {"missing_render"}),
    ],
)
def test_draw_accounting(fault, expected, reasons):
    d = fixture()
    rows = d["observations"]
    r = rows[0]
    if fault == "missing":
        rows.pop(0)
    elif fault in ("duplicate", "opposite", "disputed"):
        more = r.copy()
        if fault == "opposite":
            more["response"] = str(1 - int(r["response"]))
        if fault == "disputed":
            more.update(attempt="unattempted", render=None, response=None)
        rows.append(more)
    elif fault in ("unattempted", "double_no", "conflict"):
        r["attempt"] = "unattempted"
        if fault != "conflict":
            r.update(response=None, render=None)
        if fault == "double_no":
            rows.append(r)
    elif fault == "abstain":
        r.update(attempt="abstain", response=None)
    elif fault == "missing_render":
        r["render"] = None
    else:
        r["response"] = "maybe"
    panel = cr.load_panel(json.dumps(d).encode())
    flows, eligible = cr._audit(panel)
    f = flows["ash"]
    assert (
        f.confirmed,
        f.known_unattempted,
        f.missing,
        f.unresolved,
        f.duplicate_excess,
    ) == expected
    assert (
        f.confirmed + f.known_unattempted + f.missing + f.unresolved == f.planned == 48
    )
    assert f.received == 48 - f.missing + f.duplicate_excess
    assert f.usable == 47 and f.reasons == dict.fromkeys(reasons, 1)
    assert f.rejected_draws == {1: tuple(sorted(reasons))}
    assert set(eligible) == set(flows) - {"ash"}
    assert cr._audit(
        panel.model_copy(update={"observations": panel.observations[::-1]})
    ) == (flows, eligible)


@pytest.mark.parametrize("count", [0, 1, 3])
def test_balanced_exclusions_and_undefined(count):
    d = fixture()
    names = ("ash", "elm", "fir", "oak")
    # Drop a single component reading from each excluded quartet.
    d["observations"] = [
        r
        for r in d["observations"]
        if not (
            r["uid"] in names[count:]
            and r["layout"] == 11
            and r["decision"] == r["quote"] == 1
        )
    ]
    result = evaluate(d)
    split = result.splits["development"]
    assert result.splits["transfer"].full_bank.estimate.holistic.mse == F(57, 256)
    assert split.planned == names and split.retained == names[:count]
    assert split.excluded == {k: {"missing": 1} for k in names[count:]}
    assert split.full_bank is None and not split.full_bank_available
    b = split.retained_only
    if count == 0:
        assert b is None and split.undefined_reason == "no_complete_sources"
    else:
        assert split.undefined_reason == "incomplete_bank"
        assert b.weight_per_source == F(1, count)
        for policy in (b.holistic, *(x.product for x in b.orders.values())):
            assert len(policy.scores) == count and policy.closest.budget == count
        if count == 1:
            assert b.leave_one_out is b.illustrative is None
            assert b.undefined_reason == "fewer_than_two_sources"


@settings(max_examples=40, deadline=None)
@given(st.lists(st.integers(0, 4), min_size=4, max_size=4), st.integers(0, 4))
def test_review_permutation_and_conservation(values, k):
    scores = tuple(F(v, 4) for v in values)
    r = cr.review(scores, k, uniform=False)
    assert sum(r.inclusion) == k
    assert (
        r.inclusion[0:1] + r.inclusion[1:][::-1]
        == cr.review(scores[:1] + scores[1:][::-1], k, uniform=False).inclusion
    )
    assert r.corrected_fp + r.residual_fp == sum(v >= 3 for v in values[1:])
    assert r.corrected_fr + r.residual_fr == int(values[0] < 3)


@pytest.mark.parametrize("bad", [-1, 5, 1.0, True])
def test_infeasible_review(bad):
    with pytest.raises(ValueError):
        cr.review((F(1),) * 4, bad, uniform=False)


def test_preview_cli(tmp_path):
    command = [sys.executable, CLI, str(PANEL), "--keys", str(KEYS)]
    ok = subprocess.run(command, check=True, capture_output=True)
    assert (
        json.loads(ok.stdout)["splits"]["transfer"]["full_bank"]["estimate"][
            "components"
        ]["mse"]
        == "87/512"
    )
    bad = tmp_path / "bad.json"
    bad.write_text('{"unexpected":"sensitive sentinel"}')
    error = subprocess.run([*command[:-1], str(bad)], capture_output=True)
    assert error.returncode == 2 and not error.stdout
    assert (
        b"compound_preview_rejected" in error.stderr and b"sentinel" not in error.stderr
    )
    out = tmp_path / "forbidden"
    assert (
        subprocess.run([*command, "--output", str(out)], capture_output=True).returncode
        == 2
    )
    assert not out.exists()
