"""Issue #61: discriminating public-diagnostic privacy controls.

All paths, credential-like values and exceptions here are fictitious.
No optional research selector is invoked.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings, strategies as st

import llm_evaluation.trex_finite_k as lab
import llm_evaluation.trex_finite_k_cli as cli
import llm_evaluation.trex_finite_k_worker as worker
from llm_evaluation.trex_runtime_provenance import InstalledArtifact

PATH_SENTINEL = "/fictional/private/diagnostic-path"
TOKEN_SENTINEL = "fictional-token-SENTINEL-never-real"
SENSITIVE = f"{PATH_SENTINEL} {TOKEN_SENTINEL}"


def config(
    *, kind: lab.Kind = "bh_independent", replicates: int = 1
) -> lab.PilotConfig:
    return lab.PilotConfig(
        schema_version="trex47-config-v1",
        pilot_id="privacy-control",
        development_namespace="issue47-development-v1",
        scenarios=(
            lab.Scenario(
                name="synthetic",
                n=20,
                p=4,
                covariance="independent_standard_gaussian",
                active=(0,),
                coefficient=2.0,
            ),
        ),
        methods=(
            lab.Method(name="method", kind=kind, k=10 if kind == "trex" else None),
        ),
        independent_replicates=replicates,
        target_q=0.2,
        seed_base=202,
        analysis_seed=303,
        bootstrap_draws=100,
    )


def assert_private(output: str) -> None:
    assert "/fictiona" not in output
    assert "ken-SENTINEL-never-real" not in output
    assert PATH_SENTINEL not in output
    assert TOKEN_SENTINEL not in output


def response(
    *, code: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["worker"], code, stdout, stderr)


@pytest.mark.parametrize(
    ("code", "status", "diagnostic"),
    [
        (42, "unavailable", "worker_dependency_unavailable"),
        (43, "unqualified", "worker_runtime_unqualified"),
        (1, "failed", "worker_nonzero_exit"),
        (-9, "failed", "worker_nonzero_exit"),
    ],
)
@pytest.mark.parametrize("position", ["head", "tail"])
def test_stderr_never_enters_serialized_record(
    code: int, status: str, diagnostic: str, position: str
) -> None:
    stderr = SENSITIVE + "x" * 1000 if position == "head" else "x" * 1000 + SENSITIVE
    with patch.object(
        subprocess, "run", return_value=response(code=code, stderr=stderr)
    ):
        records, summaries = lab.execute(config())
    assert len(records) == 1
    record = records[0]
    assert record.status == status
    assert_private(record.model_dump_json())
    assert record.error == diagnostic
    assert record.selected is None and record.fdp is None
    assert summaries[0].failures == {status: 1}


@pytest.mark.parametrize(
    "payload",
    [
        '{"selected": ["' + SENSITIVE,
        json.dumps({"selected": [SENSITIVE], "effective_k": None}),
        json.dumps({"selected": [], "effective_k": None, SENSITIVE: SENSITIVE}),
    ],
    ids=["malformed-json", "invalid-field", "forbidden-extra"],
)
def test_invalid_worker_payload_never_enters_serialized_record(payload: str) -> None:
    with patch.object(subprocess, "run", return_value=response(stdout=payload)):
        records, _ = lab.execute(config())
    assert records[0].status == "failed"
    assert_private(records[0].model_dump_json())
    assert records[0].error == "worker_invalid_response"


@pytest.mark.parametrize(
    ("exception", "status", "diagnostic"),
    [
        (
            subprocess.TimeoutExpired(SENSITIVE, 1, output=SENSITIVE, stderr=SENSITIVE),
            "timeout",
            "worker_timeout",
        ),
        (OSError(24, SENSITIVE, PATH_SENTINEL), "failed", "worker_launch_failed"),
    ],
)
def test_spawn_and_timeout_keep_status_without_details(
    exception: Exception, status: str, diagnostic: str
) -> None:
    with patch.object(subprocess, "run", side_effect=exception):
        records, summaries = lab.execute(config())
    assert records[0].status == status
    assert_private(records[0].model_dump_json())
    assert records[0].error == diagnostic
    assert summaries[0].failures == {status: 1}


@pytest.mark.parametrize(
    ("script", "status", "diagnostic"),
    [
        ("import os; os.write(1, b'\\xff')", "failed", "worker_invalid_response"),
        (
            "import os; os.write(2, b'\\xff'); raise SystemExit(42)",
            "unavailable",
            "worker_dependency_unavailable",
        ),
    ],
)
def test_non_utf8_process_output(script: str, status: str, diagnostic: str) -> None:
    original = subprocess.run

    def injected(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        return original([sys.executable, "-c", script], **kwargs)

    with patch.object(subprocess, "run", side_effect=injected):
        records, _ = lab.execute(config())
    assert records[0].status == status
    assert records[0].error == diagnostic


def test_scorer_exception_never_enters_serialized_record() -> None:
    result = lab.WorkerResult(selected=(0,), effective_k=None)
    with (
        patch.object(
            subprocess, "run", return_value=response(stdout=result.model_dump_json())
        ),
        patch.object(lab, "score_generated_dataset", side_effect=ValueError(SENSITIVE)),
    ):
        records, summaries = lab.execute(config())
    assert records[0].status == "failed"
    assert_private(records[0].model_dump_json())
    assert records[0].error == "selection_scorer_integrity_failed"
    assert summaries[0].successful_datasets == 0


@pytest.mark.parametrize("selected", [(0, 0), (-1,), (4,)])
def test_actual_invalid_indices_preserve_failed_accounting(
    selected: tuple[int, ...],
) -> None:
    result = lab.WorkerResult(selected=selected, effective_k=None)
    with patch.object(
        subprocess, "run", return_value=response(stdout=result.model_dump_json())
    ):
        records, summaries = lab.execute(config())
    assert records[0].status == "failed"
    assert records[0].error == "selection_scorer_integrity_failed"
    assert records[0].fdp is None and summaries[0].failures == {"failed": 1}


@pytest.mark.parametrize(
    ("kind", "result", "diagnostic"),
    [
        (
            "trex",
            lab.WorkerResult(selected=(0,), effective_k=11),
            "worker_effective_k_mismatch",
        ),
        (
            "trex",
            lab.WorkerResult(selected=(0,), effective_k=10, solver="TLARS"),
            "worker_result_integrity_failed",
        ),
        (
            "bh_independent",
            lab.WorkerResult(selected=(0,), effective_k=10, solver="TLARS"),
            "worker_result_integrity_failed",
        ),
    ],
)
def test_result_integrity_preserves_failed_accounting(
    kind: lab.Kind, result: lab.WorkerResult, diagnostic: str
) -> None:
    with patch.object(
        subprocess, "run", return_value=response(stdout=result.model_dump_json())
    ):
        records, summaries = lab.execute(config(kind=kind))
    assert records[0].status == "failed"
    assert_private(records[0].model_dump_json())
    assert records[0].error == diagnostic
    assert summaries[0].successful_datasets == 0
    assert summaries[0].failures == {"failed": 1}


@pytest.mark.parametrize(
    ("exception", "code", "diagnostic"),
    [
        (ImportError(SENSITIVE), 42, "worker_dependency_unavailable"),
        (worker.UnqualifiedTRexRuntime(SENSITIVE), 43, "worker_runtime_unqualified"),
        (RuntimeError(SENSITIVE), 1, "worker_nonzero_exit"),
    ],
)
def test_worker_entrypoint_does_not_print_exception_detail(
    exception: Exception,
    code: int,
    diagnostic: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = lab.WorkerRequest(
        kind="bh_independent",
        k=None,
        da_method=None,
        seed=1,
        q=0.2,
        x=[[1.0]],
        y=[2.0],
        stability_subsamples=4,
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(request.model_dump_json()))
    with patch.object(worker, "run", side_effect=exception):
        assert worker.main() == code
    output = capsys.readouterr()
    assert_private(output.out + output.err)
    assert output.out == "" and output.err.strip() == diagnostic


def test_worker_entrypoint_malformed_request_is_safe(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"kind": SENSITIVE})))
    assert worker.main() == 1
    output = capsys.readouterr()
    assert_private(output.out + output.err)
    assert output.out == "" and output.err.strip() == "worker_nonzero_exit"


@given(st.text(max_size=800), st.sampled_from([1, 42, 43]))
@settings(max_examples=35)
def test_diagnostic_is_independent_of_arbitrary_stderr(text: str, code: int) -> None:
    expected = {
        1: ("failed", "worker_nonzero_exit"),
        42: ("unavailable", "worker_dependency_unavailable"),
        43: ("unqualified", "worker_runtime_unqualified"),
    }[code]
    with patch.object(
        subprocess, "run", return_value=response(code=code, stderr=text + SENSITIVE)
    ):
        records, _ = lab.execute(config())
    assert_private(records[0].model_dump_json())
    assert (records[0].status, records[0].error) == expected


def test_cli_publication_preserves_counts_science_and_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    selected = lab.WorkerResult(
        selected=(0, 1),
        effective_k=None,
        solver="Pearson marginal BH",
        scaling="centered correlation",
        selection_threshold=0.2,
        peak_rss_mib=10.0,
    )
    cases = [
        response(stdout=selected.model_dump_json(), stderr=SENSITIVE),
        response(code=42, stderr=SENSITIVE),
        response(code=43, stderr=SENSITIVE),
        response(code=1, stderr=SENSITIVE),
        response(stdout=json.dumps({"selected": [SENSITIVE], "effective_k": None})),
        response(
            stdout=lab.WorkerResult(selected=(0, 0), effective_k=None).model_dump_json()
        ),
        response(
            stdout=lab.WorkerResult(
                selected=(0,), effective_k=10, solver="TLARS"
            ).model_dump_json()
        ),
        response(stdout=selected.model_dump_json()),
    ]
    cfg = config(replicates=len(cases))
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(cfg.model_dump_json())
    out = tmp_path / "output"
    original = subprocess.run
    pending = iter(cases)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    def injected(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if command == [sys.executable, "-m", "llm_evaluation.trex_finite_k_worker"]:
            return next(pending)
        return original(command, **kwargs)

    monkeypatch.setattr(
        cli, "inspect_installed_trex", lambda: InstalledArtifact(status="unavailable")
    )
    monkeypatch.setattr(
        sys, "argv", ["trex", "--config", str(cfg_path), "--output-dir", str(out)]
    )
    with patch.object(subprocess, "run", side_effect=injected):
        assert cli.main() == 0
        captured = capsys.readouterr()
        assert_private(captured.out + captured.err)
        stdout = json.loads(captured.out)
        artifacts = {path.name: path.read_bytes() for path in out.iterdir()}
        for data in artifacts.values():
            assert_private(data.decode())
        rows = [
            lab.RunRecord.model_validate_json(line)
            for line in artifacts["records.jsonl"].splitlines()
        ]
        assert [r.status for r in rows] == [
            "success",
            "unavailable",
            "unqualified",
            "failed",
            "failed",
            "failed",
            "failed",
            "success",
        ]
        assert [r.error for r in rows] == [
            None,
            "worker_dependency_unavailable",
            "worker_runtime_unqualified",
            "worker_nonzero_exit",
            "worker_invalid_response",
            "selection_scorer_integrity_failed",
            "worker_result_integrity_failed",
            None,
        ]
        for row in (rows[0], rows[-1]):
            assert (
                row.selected,
                row.true_support,
                row.r,
                row.tp,
                row.v,
                row.fdp,
                row.tpr,
            ) == (
                (0, 1),
                (0,),
                2,
                1,
                1,
                0.5,
                1.0,
            )
            assert row.solver == selected.solver and row.scaling == selected.scaling
            assert row.selection_threshold == selected.selection_threshold
        assert len({r.dataset_id for r in rows}) == len(cases)
        assert len({r.selector_seed for r in rows}) == len(cases)
        summary = lab.Summary.model_validate_json(
            json.dumps(json.loads(artifacts["summary.json"])[0])
        )
        assert (
            summary.intended_datasets,
            summary.successful_datasets,
            summary.fdr,
            summary.mean_tpr,
        ) == (8, 2, 0.5, 1.0)
        assert summary.failures == {"unavailable": 1, "unqualified": 1, "failed": 4}
        manifest = cli.DevelopmentManifest.model_validate_json(
            artifacts["manifest.json"]
        )
        assert manifest.repository_head_at_execution == head
        assert manifest.executed_worker_successes == 2
        assert (
            manifest.planned_primary_runs
            == manifest.record_count_including_reruns_and_explicit_exclusions
            == 8
        )
        assert manifest.artifacts_sha256 == {
            name: hashlib.sha256(artifacts[name]).hexdigest()
            for name in ("configuration.json", "records.jsonl", "summary.json")
        }
        assert manifest.source_digests_sha256 == {
            name: hashlib.sha256(
                (Path(lab.__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in manifest.source_digests_sha256
        }
        assert (
            stdout["manifest_sha256"]
            == hashlib.sha256(artifacts["manifest.json"]).hexdigest()
        )
        assert stdout["outcome_counts"]["failed"] == 4
        assert stdout["successful"] == 2
        assert next(pending, None) is None
        with pytest.raises(FileExistsError):
            cli.main()
        assert {path.name: path.read_bytes() for path in out.iterdir()} == artifacts


def test_valid_native_result_fields_unchanged() -> None:
    result = lab.WorkerResult(
        selected=(0, 1),
        effective_k=10,
        dummy_multiplier_l=2,
        num_dummies=8,
        t_stop=3,
        peak_rss_mib=12.0,
        solver="TLARS",
        dummy_law="STANDARD iid N(0,1)",
        scaling="upstream L2",
        selection_threshold=0.8,
    )
    with patch.object(
        subprocess, "run", return_value=response(stdout=result.model_dump_json())
    ):
        records, summaries = lab.execute(config(kind="trex"))
    row = records[0]
    assert row.status == "success" and row.error is None
    assert (row.fdp, row.tpr, row.r, row.tp, row.v) == (0.5, 1.0, 2, 1, 1)
    for name, value in result.model_dump().items():
        assert getattr(row, name) == value
    assert summaries[0].fdr == 0.5 and summaries[0].successful_datasets == 1


@pytest.mark.parametrize("field", ["solver", "dummy_law", "scaling"])
def test_unrecognized_worker_metadata_is_not_a_diagnostic_channel(field: str) -> None:
    valid = lab.WorkerResult(
        selected=(0, 1),
        effective_k=10,
        solver="TLARS",
        dummy_law="STANDARD iid N(0,1)",
        scaling="upstream L2",
        selection_threshold=0.8,
    )
    payload = json.dumps({**valid.model_dump(), field: SENSITIVE})
    with patch.object(subprocess, "run", return_value=response(stdout=payload)):
        records, summaries = lab.execute(config(kind="trex"))
    assert_private(records[0].model_dump_json())
    assert records[0].status == "failed"
    assert records[0].error == "worker_invalid_response"
    assert summaries[0].failures == {"failed": 1}


def test_cli_failure_serialization_not_just_model_dump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(config(replicates=4).model_dump_json())
    output = tmp_path / "out"
    cases = [
        response(code=42, stderr=SENSITIVE),
        response(code=43, stderr=SENSITIVE),
        response(code=1, stderr=SENSITIVE),
        response(stdout=json.dumps({SENSITIVE: SENSITIVE})),
    ]
    monkeypatch.setattr(cli, "_git_head", lambda: "a" * 40)
    monkeypatch.setattr(
        cli, "inspect_installed_trex", lambda: InstalledArtifact(status="unavailable")
    )
    monkeypatch.setattr(
        sys, "argv", ["trex", "--config", str(cfg_path), "--output-dir", str(output)]
    )
    original = subprocess.run
    pending = iter(cases)

    def injected(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if command == [sys.executable, "-m", "llm_evaluation.trex_finite_k_worker"]:
            return next(pending)
        return original(command, **kwargs)

    with patch.object(subprocess, "run", side_effect=injected):
        assert cli.main() == 0
    assert next(pending, None) is None
    captured = capsys.readouterr()
    assert_private(captured.out + captured.err)
    raw_records = (output / "records.jsonl").read_text()
    assert_private(raw_records)
    records = [
        lab.RunRecord.model_validate_json(line) for line in raw_records.splitlines()
    ]
    assert [(r.status, r.error) for r in records] == [
        ("unavailable", "worker_dependency_unavailable"),
        ("unqualified", "worker_runtime_unqualified"),
        ("failed", "worker_nonzero_exit"),
        ("failed", "worker_invalid_response"),
    ]
    assert json.loads(captured.out)["outcome_counts"]["failed"] == 2


def test_worker_entrypoint_valid_response_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = lab.WorkerRequest(
        kind="bh_independent",
        k=None,
        da_method=None,
        seed=1,
        q=0.2,
        x=[[1.0]],
        y=[2.0],
        stability_subsamples=4,
    )
    result = lab.WorkerResult(
        selected=(0,),
        effective_k=None,
        solver="Pearson marginal BH",
        scaling="centered correlation",
        selection_threshold=0.2,
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(request.model_dump_json()))
    with patch.object(worker, "run", return_value=result) as run:
        assert worker.main() == 0
    run.assert_called_once_with(request)
    output = capsys.readouterr()
    assert output.err == ""
    assert lab.WorkerResult.model_validate_json(output.out) == result


@pytest.mark.parametrize(
    ("kind", "solver", "dummy_law", "scaling", "threshold"),
    [
        ("trex", "TLARS", "STANDARD iid N(0,1)", "upstream L2", 0.8),
        ("trex_da", "TLARS", "STANDARD iid N(0,1)", "upstream L2", 0.8),
        ("lasso_cv", "LassoCV", None, "StandardScaler", 0.12),
        (
            "stability",
            "LassoCV-fixed-alpha subsample stability",
            None,
            "StandardScaler",
            0.8,
        ),
        ("bh_independent", "Pearson marginal BH", None, "centered correlation", 0.2),
    ],
)
def test_real_subprocess_wire_preserves_current_selector_metadata(
    kind: lab.Kind, solver: str, dummy_law: str | None, scaling: str, threshold: float
) -> None:
    # An ordinary Python child exercises the transport (not a research selector).
    k = 10 if kind in ("trex", "trex_da") else None
    request = lab.WorkerRequest(
        kind=kind,
        k=k,
        da_method="EQUI" if kind == "trex_da" else None,
        seed=33,
        q=0.2,
        x=[[1.0, 2.0]],
        y=[3.0],
        stability_subsamples=4,
    )
    result = lab.WorkerResult.model_validate(
        {
            "selected": (0,),
            "effective_k": k,
            "solver": solver,
            "dummy_law": dummy_law,
            "scaling": scaling,
            "selection_threshold": threshold,
        }
    )
    script = (
        "import json, sys; "
        f"assert json.load(sys.stdin) == json.loads({request.model_dump_json()!r}); "
        f"print({SENSITIVE!r}, file=sys.stderr); "
        f"print({result.model_dump_json()!r})"
    )
    original = subprocess.run

    def injected(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes] | subprocess.CompletedProcess[str]:
        assert command == [sys.executable, "-m", "llm_evaluation.trex_finite_k_worker"]
        return original([sys.executable, "-c", script], **kwargs)

    with patch.object(subprocess, "run", side_effect=injected):
        status, actual, error, elapsed = lab._invoke_worker(request, 5)
    assert (status, actual, error) == ("success", result, None)
    assert elapsed >= 0
