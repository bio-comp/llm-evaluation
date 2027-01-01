"""Exact count/outcome oracle independent of the analytical implementation."""

from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

import pytest

# Fixed reference in w,g,s,c order. Columns after the key are S, same, cross, known.
REFERENCE = (
    ("0,0,0,0", "0|0|0|0"),
    ("0,0,0,1/4", "0|3/64|3/64|3/64"),
    ("0,0,1/8,0", "1/64|1/64|1/64|1/64"),
    ("0,0,1/8,1/4", "1/64|15/256|15/256|15/256"),
    ("0,1/4,0,0", "0|3/64|3/64|0"),
    ("0,1/4,0,1/4", "0|3/32|3/32|3/64"),
    ("0,1/4,1/8,0", "1/64|1/16|1/16|1/64"),
    ("0,1/4,1/8,1/4", "1/64|27/256|27/256|15/256"),
    ("1/2,0,0,0", "0|3/32|0|0"),
    ("1/2,0,0,1/4", "0|9/64|3/64|3/64"),
    ("1/2,0,1/8,0", "1/64|7/64|1/64|1/64"),
    ("1/2,0,1/8,1/4", "1/64|39/256|15/256|15/256"),
    ("1/2,1/4,0,0", "0|15/128|3/64|0"),
    ("1/2,1/4,0,1/4", "0|21/128|3/32|3/64"),
    ("1/2,1/4,1/8,0", "1/64|17/128|1/16|1/64"),
    ("1/2,1/4,1/8,1/4", "1/64|45/256|27/256|15/256"),
)


def human_counts(q, w, g):
    def pool(k):
        iid = comb(5, k) * q**k * (1 - q) ** (5 - k)
        shared = (1 - q) * (k == 0) + q * (k == 5)
        return (1 - w) * iid + w * shared

    law = {}
    for a, b in product(range(6), repeat=2):
        common = (1 - q) * (a == b == 0) + q * (a == b == 5)
        law[F(a, 5), F(b, 5)] = g * common + (1 - g) * pool(a) * pool(b)
    return law


def judge_pair(p, c):
    prob = (1 - p, p)
    return {
        (j, k): (1 - c) * prob[j] * prob[k] + c * (j == k) * prob[j]
        for j, k in product(range(2), repeat=2)
    }


def check_pair(law, mean, size):
    assert len(law) == size
    assert min(law.values()) >= 0
    assert sum(law.values()) == 1
    for index in (0, 1):
        assert sum(pair[index] * mass for pair, mass in law.items()) == mean


def covariance(weighted_pairs):
    ex = sum(t * x for t, x, _ in weighted_pairs)
    ey = sum(t * y for t, _, y in weighted_pairs)
    return sum(t * x * y for t, x, y in weighted_pairs) - ex * ey


def test_centering_with_nonzero_means():
    # E[XY] = 7, E[X] E[Y] = 6.
    assert covariance([(F(1, 2), 1, 2), (F(1, 2), 3, 4)]) == 1


def enumerate_cell(w, g, s, c):
    target, same, cross, known = [], [], [], []
    correction = F(0)
    # Keep both signs even at s = 0.
    for q, sign in product((F(1, 4), F(3, 4)), (-1, 1)):
        p = q + sign * s
        assert 0 < q < 1 and 0 < p < 1
        humans = human_counts(q, w, g)
        judges = judge_pair(p, c)
        check_pair(humans, q, 36)
        check_pair(judges, p, 4)
        conditional_mass = F(0)
        for ((a, b), h), ((j, k), r) in product(humans.items(), judges.items()):
            conditional_mass += h * r
            t = h * r / 4
            target.append((t, p - q, p - q))
            same.append((t, j - a, k - a))
            cross.append((t, j - a, k - b))
            known.append((t, j - q, k - q))
            correction += t * a * (1 - a) / 4
        assert conditional_mass == 1

    for pairs in (target, same, cross, known):
        assert len(pairs) == 576
        assert sum(t for t, _, _ in pairs) == 1
        assert sum(t * x for t, x, _ in pairs) == 0
        assert sum(t * y for t, _, y in pairs) == 0
    return (
        covariance(target),
        covariance(same) - correction,
        covariance(cross),
        covariance(known),
    )


@pytest.mark.parametrize("key,expected", REFERENCE)
def test_population_law(key, expected):
    assert enumerate_cell(*map(F, key.split(","))) == tuple(map(F, expected.split("|")))


def test_report_against_reference():
    from llm_evaluation.shared_error_population import evaluate

    rows = evaluate(Path("fixtures/shared_error_population_v1.json").read_bytes()).rows
    assert len(rows) == len({key for key, _ in REFERENCE}) == 16
    for row, (key, expected) in zip(rows, REFERENCE, strict=True):
        assert (row.w, row.g, row.s, row.c) == tuple(key.split(","))
        target, same, cross, known = map(F, expected.split("|"))
        assert row.target == target, key
        assert row.same == same, key
        assert row.cross == cross, key
        assert row.known == known, key
        assert row.same_minus_target == same - target, key
        assert row.cross_minus_target == cross - target, key
        assert row.known_minus_target == known - target, key
