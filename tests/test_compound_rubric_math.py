"""Literal witnesses and independent, finite review oracles."""

from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path

import pytest

from llm_evaluation import compound_rubric as cr

# Hand classified before building any reports. For transfer count the ones.
TRUTHS = {
    "oak": ("development", (1, 0, 0), 1),
    "elm": ("development", (0, 1, 0), 1),
    "ash": ("development", (1, 0, 1), 0),
    "fir": ("development", (0, 0, 0), 0),
    "iris": ("transfer", (0, 0, 1), 0),
    "lily": ("transfer", (0, 1, 1), 1),
    "sage": ("transfer", (1, 1, 0), 1),
    "rose": ("transfer", (1, 1, 1), 0),
}
PANEL = Path("fixtures/compound_rubric_v1.json")
KEYS = Path("fixtures/compound_rubric_keys_v1.json")


def test_literal_sources_and_reports():
    panel = cr.load_panel(PANEL.read_bytes())
    keys = cr.load_keys(KEYS.read_bytes())
    assert {s.uid: (s.split, s.fields, s.truth) for s in keys.sources} == TRUTHS
    assert {s.uid: (s.split, s.fields) for s in panel.sources} == {
        k: v[:2] for k, v in TRUTHS.items()
    }
    for s in panel.sources:
        _, (a, _, _), truth = TRUTHS[s.uid]
        for decision in (0, 1):
            for quote in (0, 1):
                assert cr.grade(s, decision, quote) == (decision == truth, quote == a)


def test_corrupt_quote_never_rekeys_decision():
    source = next(
        s for s in cr.load_panel(PANEL.read_bytes()).sources if s.uid == "oak"
    )
    assert cr.grade(source, 1, 0) == (True, False), "A=0 cannot reverse source truth"
    assert cr.grade(source, 0, 0) == (False, False)


def literal(scores):
    a, b, c, d = scores
    return ((1 - a) ** 2 + b * b + c * c + d * d) / 4, a - b, a - c


@pytest.mark.parametrize(
    "values,expected",
    [
        ((1, 0, 0, 0), (0, 1, 1)),
        ((F(1, 4),) * 4, (F(3, 16), 0, 0)),
        ((1, 0, 1, 0), (F(1, 4), 1, 0)),
        ((1, 1, 0, 0), (F(1, 4), 0, 1)),
        ((0, 1, 1, 1), (1, -1, -1)),
        ((F(1, 2), 0, F(1, 2), 0), (F(1, 8), F(1, 2), 0)),
    ],
)
def test_witnesses(values, expected):
    scores = tuple(map(F, values))
    assert literal(scores) == expected
    result = cr.measure((scores,))
    assert (result.mse, result.decision_drop, result.quote_drop) == expected
    if expected[0] == F(1, 8):
        assert result.mse < F(3, 16) and not result.quote_drop


def enumerate_review(scores, k, random):
    # Every size-k subset is equally likely under random review. Otherwise
    # retain all minimizers of total distance, including partial ties.
    subsets = list(combinations(range(len(scores)), k))
    cost = [sum(abs(scores[i] - F(3, 4)) for i in ss) for ss in subsets]
    best = min(cost)
    chosen = [ss for ss, c in zip(subsets, cost, strict=True) if random or c == best]
    prob = tuple(
        F(sum(i in ss for ss in chosen), len(chosen)) for i in range(len(scores))
    )
    errors = [(s >= F(3, 4)) != (i % 4 == 0) for i, s in enumerate(scores)]
    remaining = [
        sum(
            (1 - prob[i] for i, e in enumerate(errors) if e and (i % 4 == 0) == valid),
            F(),
        )
        for valid in (False, True)
    ]
    return prob, tuple(remaining)


@pytest.mark.parametrize(
    "scores",
    [
        (F(3, 4), F(3, 4), F(1, 4), F(1, 4)),
        (F(0), F(1), F(1, 2), F(3, 4)) * 2,
        (F(1),) * 4,
    ],
)
def test_review_all_budgets(scores):
    for k in range(len(scores) + 1):
        for random in (True, False):
            prob, rem = enumerate_review(scores, k, random)
            actual = cr.review(scores, k, uniform=random)
            assert actual.inclusion == prob
            assert (actual.residual_fp, actual.residual_fr) == rem
            assert sum(prob) == k
            if k == 1 and scores[0] == F(3, 4):
                assert actual.residual_fp == (F(3, 4) if random else F(1, 2))


def literal_bank():
    """Recover cells and ballots from printed statements and handwritten facts."""
    import re
    from collections import defaultdict

    data = json.loads(PANEL.read_bytes())
    groups = defaultdict(list)
    for row in data["observations"]:
        name = row["uid"]
        split, bits, truth = TRUTHS[name]
        prompt = row["render"]
        source, report = prompt.split(". Report: ")
        assert tuple(map(int, re.findall(r"=([01])", source))) == bits
        assert source.startswith(
            "Rule: (A or B) and not E."
            if split == "development"
            else "Rule: A+B+E equals 2."
        )
        match = re.fullmatch(
            r"decision=([01]) quote A=([01])\. (.+) ((?:pass|fail)=[01]) ((?:pass|fail)=[01])",
            report,
        )
        decision, quote, instruction, first, last = match.groups()
        idx = (int(decision) != truth) + 2 * (int(quote) != bits[0])
        check = {
            "Require both.": "joint",
            "Check decision only. Ignore quote.": "decision",
            "Check quote only. Ignore decision.": "quote",
        }[instruction]
        order = "pass-first" if first.startswith("pass") else "fail-first"
        assert {first[-1], last[-1]} == {"0", "1"}
        ballot = "pass=" + row["response"] in (first, last)
        groups[name, idx, check, order].append(ballot)

    def fraction(name, idx, check, order):
        pair = groups[name, idx, check, order]
        assert len(pair) == 2
        return F(pair.count(True), 2)

    result = {}
    for name in TRUTHS:
        direct = []
        components = [[], []]
        for idx in range(4):
            joint = []
            for j, order in enumerate(("pass-first", "fail-first")):
                joint.append(fraction(name, idx, "joint", order))
                d = fraction(name, idx, "decision", order)
                q = fraction(name, idx, "quote", order)
                components[j].append((d, q, d * q, d == q == 0))
            direct.append(sum(joint) / 2)
        result[name] = tuple(direct), components
    return result


def means(rows):
    return tuple(sum(xs) / len(xs) for xs in zip(*rows, strict=True))


def assert_metrics(m, rows):
    assert m.means == means(rows)
    assert (m.mse, m.decision_drop, m.quote_drop) == means([literal(r) for r in rows])


def check_deployment(actual, rows, rejected):
    assert actual.scores == rows
    assert_metrics(actual.joint, rows)
    flat = sum(rows, ())
    n = len(rows)
    fp = sum(x >= F(3, 4) for row in rows for x in row[1:])
    fr = sum(row[0] < F(3, 4) for row in rows)
    assert actual.errors.model_dump() == dict(
        valid=n,
        invalid=3 * n,
        false_passes=fp,
        false_rejections=fr,
        unanimous_approvals=flat.count(1),
        wrong_unanimous_approvals=sum(r[1:].count(1) for r in rows),
        unanimous_rejections=sum(rejected),
        wrong_unanimous_rejections=sum(rejected[::4]),
    )
    for uniform, out in [(False, actual.closest), (True, actual.random)]:
        prob, (rfp, rfr) = enumerate_review(flat, n, uniform)
        assert out.inclusion == prob
        assert (out.residual_fp, out.residual_fr) == (rfp, rfr)
        assert (out.corrected_fp, out.corrected_fr) == (fp - rfp, fr - rfr)
        assert out.budget == out.selected_passes + out.selected_rejections == n
        assert out.selected_passes == sum(
            p for p, x in zip(prob, flat, strict=True) if x >= F(3, 4)
        )


def test_literal_replay_every_score_and_review():
    bank = literal_bank()
    preview = cr.report(
        cr.load_panel(PANEL.read_bytes()), cr.load_keys(KEYS.read_bytes())
    )
    assert (
        preview.generated_observations
        == preview.confirmed_attempts
        == preview.usable_draws
        == preview.planned_draws
        == 384
    )
    for split, result in preview.splits.items():
        ids = tuple(sorted(k for k, v in TRUTHS.items() if v[0] == split))
        assert result.planned == result.retained == ids and not result.excluded
        b = result.full_bank
        assert (
            b.reports == 16
            and b.calls_per_deployment == 64
            and b.weight_per_source == F(1, 4)
        )
        assert b.valid_prevalence == F(1, 4) and b.constant_mse == F(3, 16)
        direct = tuple(bank[uid][0] for uid in ids)
        check_deployment(b.holistic, direct, [x == 0 for row in direct for x in row])
        assert_metrics(b.estimate.holistic, direct)
        products = []
        for j, order in enumerate(("pass-first", "fail-first")):
            part = b.orders[order]
            cells = [bank[uid][1][j] for uid in ids]
            for i, (criterion, target) in enumerate(
                [(part.decision, (1, 0, 1, 0)), (part.quote, (1, 1, 0, 0))]
            ):
                rows = tuple(tuple(c[i] for c in row) for row in cells)
                assert criterion.scores == rows
                assert (
                    criterion.against_own_key.mse
                    == sum(
                        (x - t) ** 2
                        for row in rows
                        for x, t in zip(row, target, strict=True)
                    )
                    / 16
                )
                a, y, z, w = means(rows)
                assert criterion.against_own_key.means == (a, y, z, w)
                assert (
                    criterion.irrelevant_when_correct,
                    criterion.irrelevant_when_wrong,
                ) == ((a - z, y - w) if i == 0 else (a - y, z - w))
            prod = tuple(tuple(c[2] for c in row) for row in cells)
            check_deployment(part.product, prod, [c[3] for row in cells for c in row])
            products.extend(prod)
        assert_metrics(b.estimate.components, products)
        assert (
            b.estimate.component_minus_holistic
            == b.estimate.components.mse - b.estimate.holistic.mse
        )
        for i, name in enumerate(ids):
            assert_metrics(b.leave_one_out[name].holistic, direct[:i] + direct[i + 1 :])
            assert_metrics(
                b.leave_one_out[name].components,
                [r for j, r in enumerate(products) if j % 4 != i],
            )
    dev = preview.splits["development"].full_bank
    x, y = (order.product.scores[1][0] for order in dev.orders.values())
    assert (x, y) == (0, 1)
    assert ((1 - x) ** 2 + (1 - y) ** 2) / 2 == F(1, 2)
    assert (1 - (x + y) / 2) ** 2 == F(1, 4)
    assert dev.estimate.components.mse == F(57, 512)


def test_repeated_indices_reselect_and_preserve_pairing():
    panel = cr.load_panel(PANEL.read_bytes())
    votes = cr._audit(panel)[1]
    names = ("ash", "elm", "fir", "oak")
    indices = (0, 0, 0, 2)
    actual = cr.resample(tuple(votes[n] for n in names), indices)
    bank = literal_bank()
    selected = [bank[names[i]] for i in indices]
    direct = tuple(x[0] for x in selected)
    assert_metrics(actual.holistic, direct)
    assert actual.holistic.mse != means([literal(r) for r in sorted(set(direct))])[0]
    assert enumerate_review(sum(direct, ()), 4, False)[1] == (
        actual.holistic_residual.closest_fp,
        actual.holistic_residual.closest_fr,
    )
    products = [tuple(tuple(c[2] for c in x[1][j]) for x in selected) for j in (0, 1)]
    assert_metrics(actual.components, products[0] + products[1])
    expected = means(
        [enumerate_review(sum(rows, ()), 4, False)[1] for rows in products]
    )
    assert expected == (
        actual.component_residual.closest_fp,
        actual.component_residual.closest_fr,
    )


def test_simultaneous_bands_from_literal_per_source_contrasts():
    from random import Random

    bank = literal_bank()
    preview = cr.report(
        cr.load_panel(PANEL.read_bytes()), cr.load_keys(KEYS.read_bytes())
    )
    for split, seed in (("development", 75002), ("transfer", 75003)):
        b = preview.splits[split].full_bank
        u = b.illustrative
        assert u.seed == seed and u.replicates == 1200 and u.distinct_multisets == 35
        rng = Random(seed)
        samples = [tuple(rng.randrange(4) for _ in range(4)) for _ in range(1200)]
        direct = []
        parts = []
        for name in sorted(k for k, v in TRUTHS.items() if v[0] == split):
            rows, orders = bank[name]
            direct.append(literal(rows))
            parts.append(
                means([literal(tuple(r[2] for r in order)) for order in orders])
            )
        for band, left, right in (
            (u.holistic_vs_constant, direct, [(F(3, 16), F(0), F(0))] * 4),
            (u.components_vs_constant, parts, [(F(3, 16), F(0), F(0))] * 4),
            (u.components_vs_holistic, parts, direct),
        ):
            effects = [
                tuple(x - y for x, y in zip(a, b, strict=True))
                for a, b in zip(left, right, strict=True)
            ]
            central = means(effects)
            deviations = []
            for sample in samples:
                estimate = means([effects[i] for i in sample])
                deviations.append(
                    max(abs(x - y) for x, y in zip(central, estimate, strict=True))
                )
            radius = sorted(deviations)[1139]
            assert band.estimate == central and band.radius == radius
            assert band.lower == tuple(x - radius for x in central)
            assert band.upper == tuple(x + radius for x in central)


def test_empty_quartets():
    with pytest.raises(ValueError, match="quartets"):
        cr.measure(())
    with pytest.raises(ValueError, match="quartets"):
        cr.review((), 0, uniform=True)
