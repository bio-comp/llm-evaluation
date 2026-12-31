"""Independent literal pairs, exact finite-law controls, and error identity."""

from fractions import Fraction as F
from itertools import combinations, product

import pytest

from llm_evaluation.response_sensitivity import edge_rates


def oracle(left, right):
    cross = [(x, y) for x in left for y in right]
    within_l = list(combinations(left, 2))
    within_r = list(combinations(right, 2))
    d = F(sum(x != y for x, y in cross), len(cross))
    w = (
        F(sum(x != y for x, y in within_l), len(within_l))
        + F(sum(x != y for x, y in within_r), len(within_r))
    ) / 2
    return d, w, d - w


def counts_oracle(left, right):
    r = len(left)
    x, y = left.count("B"), right.count("B")
    d = F(x * (r - y) + y * (r - x), r * r)
    w = F(x * (r - x) + y * (r - y), r * (r - 1))
    return d, w, d - w


def actual(left, right):
    result = edge_rates(left, right, independent=True, common_truth=True)
    return result.raw_switch, result.rerun_disagreement, result.signed_excess


@pytest.mark.parametrize(
    "left,right,expected",
    [
        (("A", "B"), ("B", "A"), (F(1, 2), F(1), F(-1, 2))),
        (("A", "A"), ("B", "B"), (F(1), F(0), F(1))),
    ],
)
def test_discriminating_exact(left, right, expected):
    assert oracle(left, right) == expected
    assert actual(left, right) == expected


@pytest.mark.parametrize("r", [2, 3, 4])
def test_all_ordered_tables(r):
    cases = 0
    for seq in product(("A", "B"), repeat=2 * r):
        left, right = seq[:r], seq[r:]
        expected = oracle(left, right)
        assert counts_oracle(left, right) == expected
        result = edge_rates(left, right, independent=True, common_truth=True)
        assert actual(left, right) == expected
        assert result.cross_pairs == r * r
        assert (result.left_b, result.right_b) == (left.count("B"), right.count("B"))
        assert result.a_to_b == sum(x == "A" and y == "B" for x in left for y in right)
        assert result.b_to_a == sum(x == "B" and y == "A" for x in left for y in right)
        assert result.error_lower_bound == expected[0] / 2
        for key in ("A", "B"):
            endpoint_error = F(sum(x != key for x in seq), 2 * r)
            both_wrong = F(
                sum(x != key and y != key for x in left for y in right), r * r
            )
            assert endpoint_error == result.error_lower_bound + both_wrong
        cases += 1
    assert cases == {2: 16, 3: 64, 4: 256}[r]


@pytest.mark.parametrize(
    "p,q,expected",
    [
        (F(1, 2), F(1, 2), (F(1, 2), F(1, 2), F(0))),
        (F(1, 4), F(3, 4), (F(5, 8), F(3, 8), F(1, 4))),
    ],
)
def test_exact_independent_laws(p, q, expected):
    totals = [F(0)] * 3
    mass = F(0)
    for seq in product(("A", "B"), repeat=4):
        prob = F(1)
        for val, param in zip(seq, (p, p, q, q), strict=True):
            prob *= param if val == "B" else 1 - param
        mass += prob
        for j, value in enumerate(actual(seq[:2], seq[2:])):
            totals[j] += prob * value
    assert mass == 1
    assert tuple(totals) == expected


@pytest.mark.parametrize("complement,expected", [(False, F(-1, 4)), (True, F(1, 4))])
def test_exact_coupling_controls(complement, expected):
    naive = F(0)
    for x in product(("A", "B"), repeat=2):
        y = tuple("B" if t == "A" else "A" for t in x) if complement else x
        naive += oracle(x, y)[2] / 4
        r = edge_rates(x, y, independent=False, common_truth=True)
        assert r.signed_excess is None
        assert r.raw_switch == oracle(x, y)[0]
        assert r.error_lower_bound == r.raw_switch / 2
    assert naive == expected


@pytest.mark.parametrize(
    "left,right",
    [
        (("A",), ("B",)),
        (("A", "A"), ("B",)),
        (("A", "X"), ("B", "B")),
    ],
)
def test_ineligible_edge_endpoints(left, right):
    with pytest.raises(ValueError):
        edge_rates(left, right, independent=True, common_truth=True)


def test_raw_bound_without_independence_and_no_bound_without_common_truth():
    left, right = ("A", "A"), ("B", "B")
    shared = edge_rates(left, right, independent=False, common_truth=True)
    assert shared.raw_switch == 1 and shared.error_lower_bound == F(1, 2)
    assert shared.signed_excess is None
    changed = edge_rates(left, right, independent=True, common_truth=False)
    assert changed.raw_switch == 1 and changed.signed_excess == 1
    assert changed.error_lower_bound is None
