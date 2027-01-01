"""Frozen wire format, parameter inventory, dependence contrasts and CLI."""

import json
import subprocess
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError

from llm_evaluation.shared_error_population import Report, evaluate, load_design

FIXTURE = Path("fixtures/shared_error_population_v1.json")
CLI = "scripts/evaluate_shared_error_population.py"
FIXTURE_SHA = "cfbf22798235fb474d8205f5883181a411e65bb3a82561b8a969c89873ae6bbe"
OUTPUT_SHA = "6b4193bbe0ab2bd88b8bc93659d61b79e974d39e26044b5e53ef61316f4a06a8"


def test_fixture_identity_and_immutability():
    raw = FIXTURE.read_bytes()
    assert sha256(raw).hexdigest() == FIXTURE_SHA
    design = load_design(raw)
    with pytest.raises(ValidationError, match="frozen"):
        design.cells[0].w = "1/2"
    assert evaluate(json.dumps(json.loads(raw), sort_keys=True).encode()) == evaluate(
        raw
    )


def test_two_sources_of_the_same_crossed_covariance():
    cells = {(r.w, r.g, r.s, r.c): r for r in evaluate(FIXTURE.read_bytes()).rows}
    global_shock = cells["0", "1/4", "0", "0"]
    coupled = cells["0", "0", "0", "1/4"]
    assert global_shock.target == coupled.target == 0
    assert global_shock.cross == coupled.cross == F(3, 64)
    assert global_shock.known == 0
    assert coupled.known == F(3, 64)
    within = cells["1/2", "0", "0", "0"]
    assert within.same == F(3, 32)
    assert within.cross == within.known == 0


@pytest.mark.parametrize("raw", [b"{", b"\xff", b"null", b"[]" * 2])
def test_bad_json_or_root(raw):
    with pytest.raises(ValueError):
        evaluate(raw)


def test_excessive_nesting_rejected_as_invalid_input():
    with pytest.raises(ValueError):
        evaluate(b"[" * 100_000 + b"]" * 100_000)


@pytest.mark.parametrize("member", [b'"pool_size": 5', b'"s": "0"'])
def test_duplicate_member(member):
    bad = FIXTURE.read_bytes().replace(member, member + b"," + member, 1)
    with pytest.raises(ValueError, match="duplicate JSON member"):
        evaluate(bad)


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", "shared-error-population-v2"),
        ("law", "independent-signs"),
        ("pool_size", 4),
        ("pool_size", 5.0),
        ("pool_size", True),
        ("pool_size", "5"),
        ("q", ["1/4", "1/4"]),
        ("q", ["3/4", "1/4"]),
        ("q", ["1/4", "5/4"]),
        ("q", [0.25, 0.75]),
        ("unknown", 1),
    ],
)
def test_wrong_design(field, value):
    data = json.loads(FIXTURE.read_bytes())
    data[field] = value
    with pytest.raises(ValidationError):
        evaluate(json.dumps(data).encode())


@pytest.mark.parametrize("field", ["law", "version", "pool_size", "q", "cells"])
def test_missing_header_field(field):
    data = json.loads(FIXTURE.read_bytes())
    del data[field]
    with pytest.raises(ValidationError):
        evaluate(json.dumps(data).encode())


@pytest.mark.parametrize("fault", ["missing", "duplicate", "extra", "order", "field"])
def test_bad_inventory(fault):
    data = json.loads(FIXTURE.read_bytes())
    cells = data["cells"]
    if fault == "missing":
        cells.pop()
    elif fault == "duplicate":
        cells[-1] = cells[0]
    elif fault == "extra":
        cells.append(cells[0])
    elif fault == "order":
        cells.reverse()
    else:
        del cells[0]["c"]
    with pytest.raises(ValidationError):
        evaluate(json.dumps(data).encode())


@pytest.mark.parametrize(
    "key,bad",
    [
        ("g", "1/2"),
        ("w", "-1/2"),
        ("s", "3/8"),
        ("c", "5/4"),
        ("other", "0"),
        ("c", "1/0"),
        ("g", "1/-4"),
        ("g", "1/"),
        ("s", "0/1"),
        ("s", "-0"),
        ("w", 0),
        ("w", False),
        ("w", 0.0),
        ("w", None),
        ("g", " 0"),
        ("w", "0.5"),
        ("g", "01/4"),
        ("s", "+1/8"),
        ("c", {"n": 0, "d": 1}),
    ],
)
def test_bad_cell(key, bad):
    data = json.loads(FIXTURE.read_bytes())
    data["cells"][0][key] = bad
    with pytest.raises(ValidationError):
        evaluate(json.dumps(data).encode())


@settings(derandomize=True, max_examples=32)
@given(st.sampled_from("wgsc"), st.integers(2, 10000))
def test_equivalent_unreduced_parameter_still_rejected(key, scale):
    data = json.loads(FIXTURE.read_bytes())
    cell = data["cells"][-1]
    x = F(cell[key])
    cell[key] = f"{x.numerator * scale}/{x.denominator * scale}"
    assert F(cell[key]) == x
    with pytest.raises(ValidationError):
        evaluate(json.dumps(data).encode())


@pytest.mark.parametrize(
    "bad", [0, 0.0, False, "0/1", "0/0", "1/-4", "01/08", "2/8", "1e-1"]
)
def test_result_rejects_lossy_or_noncanonical_rationals(bad):
    result = evaluate(FIXTURE.read_bytes()).model_dump(mode="json")
    result["rows"][0]["target"] = bad
    with pytest.raises(ValidationError):
        Report.model_validate_json(json.dumps(result))


def cli(path):
    return subprocess.run([sys.executable, CLI, str(path)], capture_output=True)


def test_result_requires_the_full_grid():
    result = evaluate(FIXTURE.read_bytes()).model_dump(mode="json")
    result["rows"][1] = result["rows"][0]
    with pytest.raises(ValidationError, match="distinct cells"):
        Report.model_validate_json(json.dumps(result))


def test_offline_command():
    first = cli(FIXTURE)
    second = cli(FIXTURE)
    assert first.returncode == second.returncode == 0
    assert first.stderr == second.stderr == b""
    assert first.stdout == second.stdout
    assert sha256(first.stdout).hexdigest() == OUTPUT_SHA
    assert Report.model_validate_json(first.stdout) == evaluate(FIXTURE.read_bytes())


@pytest.mark.parametrize("fault", ["absent", "malformed", "last-cell", "duplicate"])
def test_cli_rejects_without_partial_output(tmp_path, fault):
    path = tmp_path / "invalid.json"
    raw = FIXTURE.read_bytes()
    if fault == "malformed":
        path.write_bytes(b'{"secret":')
    elif fault == "last-cell":
        data = json.loads(raw)
        data["cells"][-1]["w"] = "secret"
        path.write_text(json.dumps(data))
    elif fault == "duplicate":
        path.write_bytes(raw.replace(b"{", b'{"pool_size": 5,', 1))
    failed = cli(path)
    assert failed.returncode == 2
    assert failed.stdout == b""
    assert failed.stderr.startswith(b"shared_error_design_rejected error=")
    assert b"secret" not in failed.stderr and b"Traceback" not in failed.stderr
