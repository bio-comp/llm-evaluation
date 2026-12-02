"""Issue #61 R1: raw-wire admission and durable-record integrity controls.

All responses are synthetic; no native selector or subject model is executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError

import llm_evaluation.trex_finite_k as lab
import llm_evaluation.trex_finite_k_cli as cli
from llm_evaluation.trex_runtime_provenance import InstalledArtifact
from test_trex_public_diagnostics import SENSITIVE, assert_private, config

# Deliberately author the raw numeric tokens and repeated keys rather than
# round-tripping a dictionary through a JSON serializer (which loses duplicates).
VALID = (
    b'{"selected":[0,1],"effective_k":10,"solver":"TLARS",'
    b'"dummy_law":"STANDARD iid N(0,1)","scaling":"upstream L2",'
    b'"selection_threshold":0.8,"peak_rss_mib":12.5}'
)
NONFINITE = [
    b"NaN",
    b"Infinity",
    b"-Infinity",
    b"1e999",
    b"-1e999",
    # These are finite JSON integers but overflow the binary64 metadata type.
    b"1" + b"0" * 400,
    b"-1" + b"0" * 400,
]
NUMERIC_FIELDS = [
    (b'"selection_threshold":0.8', b'"selection_threshold":'),
    (b'"peak_rss_mib":12.5', b'"peak_rss_mib":'),
]
DUPLICATES = [
    (b'"selected":[0,1]', b'"selected":[1],"selected":[0,1]'),
    (b'"selected":[0,1]', b'"selected":[0,1],"selected":[0,1]'),
    (b'"effective_k":10', b'"effective_k":99,"effective_k":10'),
    (b'"effective_k":10', b'"effective_k":10,"effective_k":10'),
    (b'"solver":"TLARS"', b'"solver":"LassoCV","solver":"TLARS"'),
    (b'"solver":"TLARS"', b'"solver":"TLARS","solver":"TLARS"'),
    (
        b'"dummy_law":"STANDARD iid N(0,1)"',
        b'"dummy_law":null,"dummy_law":"STANDARD iid N(0,1)"',
    ),
    (b'"scaling":"upstream L2"', b'"scaling":"StandardScaler","scaling":"upstream L2"'),
    (
        b'"selection_threshold":0.8',
        b'"selection_threshold":0.2,"selection_threshold":0.8',
    ),
    (b'"peak_rss_mib":12.5', b'"peak_rss_mib":12.5,"peak_rss_mib":12.5'),
    (b'"selected":[0,1]', b'"select\\u0065d":[1],"selected":[0,1]'),
    (
        b'"solver":"TLARS"',
        b'"solver":' + json.dumps(SENSITIVE).encode() + b',"solver":"TLARS"',
    ),
]


def response(payload: bytes) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(
        ["worker"], 0, stdout=payload, stderr=SENSITIVE.encode()
    )


def execute_payload(payload: bytes) -> tuple[lab.RunRecord, lab.Summary]:
    with patch.object(subprocess, "run", return_value=response(payload)):
        records, summaries = lab.execute(config(kind="trex"))
    assert len(records) == len(summaries) == 1
    return records[0], summaries[0]


def assert_failed(record: lab.RunRecord) -> None:
    # Validate the actual serialized representation, not just the in-memory model.
    wire = record.model_dump_json()
    assert_private(wire)
    restored = lab.RunRecord.model_validate_json(wire)
    assert restored == record
    assert record.status == "failed"
    assert record.error == "worker_invalid_response"
    assert record.elapsed_seconds is not None
    for field in (
        "selected",
        "effective_k",
        "r",
        "tp",
        "v",
        "fdp",
        "tpr",
        "proxy_selected",
        "empty",
        "peak_rss_mib",
        "dummy_multiplier_l",
        "num_dummies",
        "t_stop",
        "selection_threshold",
        "solver",
        "dummy_law",
        "scaling",
    ):
        assert getattr(record, field) is None, field


def strict_json(data: bytes | str) -> object:
    def reject_constant(token: str) -> object:
        raise AssertionError("non-finite JSON token in output")

    value = json.loads(data, parse_constant=reject_constant)
    # Also catches overflowed exponents, unlike parse_constant alone.
    json.dumps(value, allow_nan=False)
    return value


def assert_rejected(payload: bytes) -> None:
    record, summary = execute_payload(payload)
    assert_failed(record)
    assert summary.intended_datasets == 1
    assert summary.successful_datasets == 0
    assert summary.failures == {"failed": 1}
    assert summary.fdr is None and summary.mean_tpr is None
    assert summary.max_peak_rss_mib is None
    strict_json(json.dumps(summary.model_dump(mode="json"), allow_nan=False))


@pytest.mark.parametrize("original,prefix", NUMERIC_FIELDS, ids=["threshold", "rss"])
@pytest.mark.parametrize(
    "token",
    NONFINITE,
    ids=[
        "nan",
        "infinity",
        "negative-infinity",
        "positive-exponent-overflow",
        "negative-exponent-overflow",
        "positive-integer-overflow",
        "negative-integer-overflow",
    ],
)
def test_nonfinite_raw_metadata_rejected(
    original: bytes, prefix: bytes, token: bytes
) -> None:
    assert_rejected(VALID.replace(original, prefix + token))


@pytest.mark.parametrize("original,replacement", DUPLICATES)
def test_duplicate_wire_keys_rejected(original: bytes, replacement: bytes) -> None:
    assert_rejected(VALID.replace(original, replacement))


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff",
        b'{"selected":[0,',
        VALID[:-1] + b',"unexpected":' + json.dumps(SENSITIVE).encode() + b"}",
        VALID.replace(
            b'"solver":"TLARS"', b'"solver":' + json.dumps(SENSITIVE).encode()
        ),
        VALID.replace(b'"selected":[0,1]', b'"selected":[true,1]'),
        VALID.replace(b'"selected":[0,1]', b'"selected":[0.0,1]'),
        VALID.replace(b'"selected":[0,1]', b'"selected":["0",1]'),
        VALID.replace(b'"effective_k":10', b'"effective_k":"10"'),
        VALID.replace(b'"effective_k":10', b'"effective_k":10.0'),
        VALID.replace(b'"selection_threshold":0.8', b'"selection_threshold":"0.8"'),
        VALID.replace(b'"peak_rss_mib":12.5', b'"peak_rss_mib":true'),
        VALID.replace(b'"selected":[0,1]', b'"selected":{"0":0}'),
        VALID.replace(b'"solver":"TLARS"', b'"solver":true'),
    ],
    ids=[
        "invalid-encoding",
        "truncated-json",
        "extra-field",
        "unknown-solver",
        "bool-index",
        "float-index",
        "string-index",
        "string-k",
        "float-k",
        "string-threshold",
        "bool-rss",
        "object-selected",
        "bool-solver",
    ],
)
def test_existing_strict_wire_rejections_preserved(payload: bytes) -> None:
    assert_rejected(payload)


@pytest.mark.parametrize("field", ["selection_threshold", "peak_rss_mib"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_python_worker_result_cannot_serialize_to_null(
    field: str, value: float
) -> None:
    # Producer-side control: a native function may return a non-finite float
    # before the Pydantic serializer has a chance to convert it to JSON null.
    kwargs = {"selected": (0,), "effective_k": None, field: value}
    with pytest.raises(ValidationError):
        lab.WorkerResult.model_validate(kwargs)


def test_finite_metadata_and_json_arrays_preserved() -> None:
    record, summary = execute_payload(VALID)
    assert record.status == "success" and record.error is None
    assert record.selected == (0, 1) and type(record.selected) is tuple
    assert (record.r, record.tp, record.v, record.fdp, record.tpr) == (
        2,
        1,
        1,
        0.5,
        1.0,
    )
    assert record.selection_threshold == 0.8 and record.peak_rss_mib == 12.5
    assert lab.RunRecord.model_validate_json(record.model_dump_json()) == record
    assert summary.successful_datasets == 1 and summary.failures == {}
    assert summary.fdr == 0.5 and summary.max_peak_rss_mib == 12.5
    strict_json(json.dumps(summary.model_dump(mode="json"), allow_nan=False))


@given(
    st.floats(allow_nan=False, allow_infinity=False, width=64),
    st.floats(allow_nan=False, allow_infinity=False, width=64),
)
@settings(max_examples=45)
def test_finite_binary64_metadata_roundtrips(threshold: float, rss: float) -> None:
    raw = json.dumps(
        {
            "selected": [0, 1],
            "effective_k": 10,
            "solver": "TLARS",
            "dummy_law": "STANDARD iid N(0,1)",
            "scaling": "upstream L2",
            "selection_threshold": threshold,
            "peak_rss_mib": rss,
        },
        allow_nan=False,
    ).encode()
    record, summary = execute_payload(raw)
    assert record.status == "success"
    assert (record.selection_threshold, record.peak_rss_mib) == (threshold, rss)
    assert lab.RunRecord.model_validate_json(record.model_dump_json()) == record
    assert summary.max_peak_rss_mib == rss


@given(
    st.sampled_from(NUMERIC_FIELDS),
    st.integers(min_value=309, max_value=2000),
    st.booleans(),
)
@settings(max_examples=25)
def test_valid_exponent_syntax_cannot_admit_overflow(
    field: tuple[bytes, bytes], exponent: int, negative: bool
) -> None:
    original, prefix = field
    token = f"{'-' if negative else ''}1e{exponent}".encode()
    assert math.isinf(float(token))
    assert_rejected(VALID.replace(original, prefix + token))


@pytest.mark.parametrize(
    "payload",
    [
        VALID,
        VALID.replace(b'"selection_threshold":0.8', b'"selection_threshold":1e999'),
        VALID.replace(*DUPLICATES[0]),
    ],
    ids=["valid", "overflow", "duplicate"],
)
def test_real_child_raw_stdout(payload: bytes) -> None:
    original = subprocess.run

    def injected(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert command == [sys.executable, "-m", "llm_evaluation.trex_finite_k_worker"]
        script = (
            f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write({payload!r})"
        )
        return original([sys.executable, "-c", script], **kwargs)

    with patch.object(subprocess, "run", side_effect=injected):
        records, summaries = lab.execute(config(kind="trex"))
    assert len(records) == 1
    if payload == VALID:
        assert records[0].status == "success"
        assert summaries[0].successful_datasets == 1
    else:
        assert_failed(records[0])
        assert summaries[0].failures == {"failed": 1}


@pytest.mark.parametrize(
    "adverse",
    [
        [
            VALID.replace(original, prefix + token)
            for original, prefix in NUMERIC_FIELDS
            for token in NONFINITE
        ],
        [VALID.replace(original, replacement) for original, replacement in DUPLICATES],
    ],
    ids=["nonfinite", "duplicate"],
)
def test_cli_mixed_wire_admission_and_immutable_readback(
    adverse: list[bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    last = VALID.replace(b'"selection_threshold":0.8', b'"selection_threshold":0.25')
    payloads = [VALID, *adverse, last]
    cfg = config(kind="trex", replicates=len(payloads))
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(cfg.model_dump_json())
    output = tmp_path / "output"
    pending = iter(payloads)
    original = subprocess.run
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    def injected(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes] | subprocess.CompletedProcess[str]:
        if command == [sys.executable, "-m", "llm_evaluation.trex_finite_k_worker"]:
            return response(next(pending))
        return original(command, **kwargs)

    # Qualification stub is required solely for synthetic native-success rows.
    monkeypatch.setattr(
        cli, "inspect_installed_trex", lambda: InstalledArtifact(status="qualified")
    )
    monkeypatch.setattr(
        sys, "argv", ["trex", "--config", str(cfg_path), "--output-dir", str(output)]
    )
    with patch.object(subprocess, "run", side_effect=injected):
        assert cli.main() == 0
        assert next(pending, None) is None
        captured = capsys.readouterr()
        assert_private(captured.out + captured.err)
        stdout = json.loads(captured.out)
        files = {p.name: p.read_bytes() for p in output.iterdir()}
        for data in files.values():
            assert_private(data.decode())
        raw_rows = files["records.jsonl"].splitlines()
        for line in raw_rows:
            strict_json(line)
        rows = [lab.RunRecord.model_validate_json(line) for line in raw_rows]
        assert len(rows) == len(payloads)
        assert rows[0].status == rows[-1].status == "success"
        assert (rows[0].selection_threshold, rows[-1].selection_threshold) == (
            0.8,
            0.25,
        )
        for row in (rows[0], rows[-1]):
            assert (row.selected, row.r, row.tp, row.v, row.fdp, row.tpr) == (
                (0, 1),
                2,
                1,
                1,
                0.5,
                1.0,
            )
        for row in rows[1:-1]:
            assert_failed(row)
        assert len({r.dataset_id for r in rows}) == len(payloads)
        assert len({r.selector_seed for r in rows}) == len(payloads)
        strict_json(files["summary.json"])
        summary = lab.Summary.model_validate_json(
            json.dumps(json.loads(files["summary.json"])[0], allow_nan=False)
        )
        assert (summary.intended_datasets, summary.successful_datasets) == (
            len(payloads),
            2,
        )
        assert summary.failures == {"failed": len(adverse)}
        assert (summary.fdr, summary.mean_tpr, summary.max_peak_rss_mib) == (
            0.5,
            1.0,
            12.5,
        )
        manifest = cli.DevelopmentManifest.model_validate_json(files["manifest.json"])
        assert manifest.repository_head_at_execution == head
        assert (
            manifest.planned_primary_runs
            == manifest.record_count_including_reruns_and_explicit_exclusions
            == len(payloads)
        )
        assert (
            manifest.executed_worker_successes
            == manifest.successful_native_trex_executions
            == 2
        )
        assert manifest.artifacts_sha256 == {
            name: hashlib.sha256(files[name]).hexdigest()
            for name in ("configuration.json", "records.jsonl", "summary.json")
        }
        assert "runtime/codec.py" in manifest.source_digests_sha256
        assert manifest.source_digests_sha256 == {
            name: hashlib.sha256(
                (Path(lab.__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in manifest.source_digests_sha256
        }
        assert stdout["successful"] == 2 and stdout["outcome_counts"]["failed"] == len(
            adverse
        )
        assert (
            stdout["manifest_sha256"]
            == hashlib.sha256(files["manifest.json"]).hexdigest()
        )
        with pytest.raises(FileExistsError):
            cli.main()
        assert {p.name: p.read_bytes() for p in output.iterdir()} == files
