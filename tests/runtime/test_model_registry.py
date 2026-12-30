import hashlib
import json
from datetime import date
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from llm_evaluation.model_registry import ApprovedModelRegistry, RuntimeName


def _entry(model: Path) -> dict[str, object]:
    return {
        "logical_id": "approved-fixture",
        "name": "Approved fixture",
        "artifact_path": str(model.resolve()),
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "size_bytes": model.stat().st_size,
        "format": "gguf",
        "quantization": "Q4_K_M",
        "architecture": "fixture",
        "context_capability": 4096,
        "date_verified": "2026-10-26",
        "llamacpp": {
            "status": "qualified",
            "served_model_id": "approved-fixture",
            "runtime_identity": "llama.cpp 0.7.0 build 11669 commit 620d2225c",
            "qualified_on": "2026-10-26",
        },
        "lm_studio": {"status": "unqualified"},
    }


def _write(path: Path, entry: dict[str, object]) -> None:
    path.write_text(json.dumps({"schema_version": 1, "models": [entry]}))


def test_registry_resolves_exact_approved_bytes_and_distinguishes_runtime_status(
    tmp_path: Path,
):
    from llm_evaluation.model_registry import resolve_approved_model

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    registry = tmp_path / "models.json"
    _write(registry, _entry(model))

    approved = resolve_approved_model(registry, "approved-fixture", runtime="llamacpp")
    assert approved.logical_id == "approved-fixture"
    assert approved.sha256 == hashlib.sha256(model.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="not qualified"):
        resolve_approved_model(registry, "approved-fixture", runtime="lm_studio")


def test_registry_fails_closed_on_missing_wrong_or_unapproved_artifact(tmp_path: Path):
    from llm_evaluation.model_registry import resolve_approved_model

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    registry = tmp_path / "models.json"
    entry = _entry(model)
    _write(registry, entry)

    with pytest.raises(KeyError):
        resolve_approved_model(registry, "not-approved", runtime="llamacpp")

    entry["sha256"] = "0" * 64
    _write(registry, entry)
    with pytest.raises(ValueError, match="digest"):
        resolve_approved_model(registry, "approved-fixture", runtime="llamacpp")

    entry = _entry(model)
    entry["artifact_path"] = str(tmp_path / "missing.gguf")
    _write(registry, entry)
    with pytest.raises(ValueError, match="unavailable"):
        resolve_approved_model(registry, "approved-fixture", runtime="llamacpp")


def test_registry_rejects_relative_paths_duplicate_ids_and_qualified_runtime_without_identity(
    tmp_path: Path,
):
    from pydantic import ValidationError

    from llm_evaluation.model_registry import ApprovedModelRegistry

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    entry = _entry(model)

    relative = {**entry, "artifact_path": "fixture.gguf"}
    with pytest.raises(ValidationError, match="absolute"):
        ApprovedModelRegistry.model_validate(
            {"schema_version": 1, "models": [relative]}
        )

    with pytest.raises(ValidationError, match="duplicate"):
        ApprovedModelRegistry.model_validate(
            {"schema_version": 1, "models": [entry, entry]}
        )

    bad_runtime = {**entry, "llamacpp": {"status": "qualified"}}
    with pytest.raises(ValidationError, match="qualified runtime"):
        ApprovedModelRegistry.model_validate(
            {"schema_version": 1, "models": [bad_runtime]}
        )


def _both_qualified_registry(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    entry = _entry(model)
    entry["lm_studio"] = {
        "status": "qualified",
        "served_model_id": "approved-fixture",
        "runtime_identity": "LM Studio test runtime",
        "qualified_on": "2026-10-26",
    }
    registry = tmp_path / "models.json"
    _write(registry, entry)
    return model, registry


@pytest.mark.parametrize("runtime", ("llamacpp", "lm_studio"))
def test_registry_resolves_each_qualified_runtime(tmp_path: Path, runtime: RuntimeName):
    from llm_evaluation.model_registry import resolve_approved_model

    model, registry = _both_qualified_registry(tmp_path)

    result = resolve_approved_model(registry, "approved-fixture", runtime=runtime)
    assert result.logical_id == "approved-fixture"
    assert result.sha256 == hashlib.sha256(model.read_bytes()).hexdigest()

    model.write_bytes(b"GGUFchanged")
    with pytest.raises(ValueError, match="digest mismatch"):
        resolve_approved_model(registry, "approved-fixture", runtime=runtime)


@pytest.mark.parametrize("runtime", ("unknown", "", "LM_STUDIO", "llama.cpp"))
def test_unknown_or_empty_runtime_is_rejected(tmp_path: Path, runtime: str):
    from typing import cast

    from llm_evaluation.model_registry import RuntimeName, resolve_approved_model

    _, registry = _both_qualified_registry(tmp_path)

    with pytest.raises(ValueError, match="unsupported approved model runtime"):
        resolve_approved_model(
            registry, "approved-fixture", runtime=cast(RuntimeName, runtime)
        )


@pytest.mark.parametrize("runtime", (None, False, 0, (), {}, b"lm_studio"))
def test_invalid_runtime_types_are_rejected(tmp_path: Path, runtime: object):
    from typing import cast

    from llm_evaluation.model_registry import RuntimeName, resolve_approved_model

    _, registry = _both_qualified_registry(tmp_path)

    with pytest.raises(TypeError, match="runtime must be a string"):
        resolve_approved_model(
            registry, "approved-fixture", runtime=cast(RuntimeName, runtime)
        )


def test_invalid_runtime_rejects_before_registry_or_artifact_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from typing import cast

    from llm_evaluation import model_registry
    from llm_evaluation.model_registry import RuntimeName

    def forbidden_registry_load(_path: Path | str) -> None:
        pytest.fail("registry was accessed before runtime validation")

    monkeypatch.setattr(model_registry, "load_model_registry", forbidden_registry_load)
    for invalid in ("unknown", "", 0, None):
        error = TypeError if not isinstance(invalid, str) else ValueError
        with pytest.raises(error):
            model_registry.resolve_approved_model(
                tmp_path / "does-not-exist.json",
                "approved-fixture",
                runtime=cast(RuntimeName, invalid),
            )


def test_unqualified_runtime_rejects_before_artifact_access(tmp_path: Path):
    from llm_evaluation.model_registry import resolve_approved_model

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    registry = tmp_path / "models.json"
    _write(registry, _entry(model))
    model.unlink()

    with pytest.raises(ValueError, match="not qualified"):
        resolve_approved_model(registry, "approved-fixture", runtime="lm_studio")


def test_overloaded_str_equality_cannot_bypass_runtime_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typing import cast

    from llm_evaluation import model_registry

    class SpoofedRuntime(str):
        def __eq__(self, other: object) -> bool:
            return True

        __hash__ = str.__hash__

    def forbidden_registry_load(_path: Path | str) -> None:
        pytest.fail("runtime validation was bypassed: registry accessed")

    monkeypatch.setattr(model_registry, "load_model_registry", forbidden_registry_load)

    for value in ("unsupported", "llamacpp"):
        with pytest.raises(TypeError, match="runtime must be a string"):
            model_registry.resolve_approved_model(
                tmp_path / "missing-registry.json",
                "approved-fixture",
                runtime=cast(model_registry.RuntimeName, SpoofedRuntime(value)),
            )


def _snapshot(tmp_path: Path, shared: bool) -> tuple[Path, Path, Path, Path]:
    hub = tmp_path / "hub"
    repo = hub / "models--Example--test"
    snap = repo / "snapshots" / ("a" * 40) / "test.gguf"
    snap.parent.mkdir(parents=True)
    data = b"GGUFfixture"
    digest = hashlib.sha256(data).hexdigest()
    blob = repo / "blobs" / digest
    blob.parent.mkdir()
    target = blob
    if shared:
        key = "bc" * 32
        target = hub / "blobs" / key[:2] / key
        target.parent.mkdir(parents=True)
        (target.parent.parent / ".huggingface-shared-blobs").write_text("1\n")
        blob.symlink_to(f"../../blobs/bc/{key}")
    target.write_bytes(data)
    snap.symlink_to(f"../../blobs/{digest}")
    registry = tmp_path / "models.json"
    _write(registry, {**_entry(target), "artifact_path": str(snap)})
    return registry, snap, blob, target


@pytest.mark.parametrize("shared", [False, True])
def test_pinned_snapshot_identity(tmp_path: Path, shared: bool):
    from llm_evaluation.model_registry import resolve_approved_model

    registry, snap, _, target = _snapshot(tmp_path, shared)
    model = resolve_approved_model(registry, "approved-fixture", runtime="llamacpp")
    assert Path(model.artifact_path) == snap
    assert snap.samefile(target)
    with pytest.raises(ValueError, match="not qualified"):
        resolve_approved_model(registry, "approved-fixture", runtime="lm_studio")


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "dangling",
        "escape",
        "directory",
        "size",
        "digest",
        "chain",
        "absolute",
        "revision",
        "repo",
        "filename",
        "ancestor",
        "extra",
        "wrong_blob",
        "bare_blob",
    ],
)
def test_snapshot_rejects_drift(tmp_path: Path, shared: bool, fault: str):
    from llm_evaluation.model_registry import resolve_approved_model

    registry, snap, blob, target = _snapshot(tmp_path, shared)
    outside = tmp_path / "test.gguf"
    outside.write_bytes(target.read_bytes())
    if fault == "size":
        target.write_bytes(b"GGUF")
    elif fault == "digest":
        target.write_bytes(b"GGUFchanged")
    elif fault == "directory":
        target.unlink()
        target.mkdir()
    elif fault == "dangling":
        target.unlink()
    elif fault == "chain":
        target.unlink()
        target.symlink_to(outside)
    elif fault == "ancestor":
        other = tmp_path / "moved"
        target.parent.rename(other)
        target.parent.symlink_to(other, target_is_directory=True)
    elif fault in ("absolute", "escape", "extra", "wrong_blob"):
        snap.unlink()
        if fault == "absolute":
            snap.symlink_to(blob)
        elif fault == "escape":
            snap.symlink_to(outside)
        elif fault == "extra":
            snap.symlink_to(f"../../blobs/../blobs/{blob.name}")
        else:
            wrong = blob.with_name("d" * 64)
            wrong.write_bytes(outside.read_bytes())
            snap.symlink_to(f"../../blobs/{wrong.name}")
    else:
        logical = snap
        if fault == "revision":
            logical = snap.parent.rename(snap.parent.with_name("main")) / snap.name
        elif fault == "repo":
            repo = snap.parents[2]
            logical = repo.rename(repo.with_name("invalid")) / snap.relative_to(repo)
        elif fault == "filename":
            logical = snap.rename(snap.with_suffix(".part"))
        else:
            logical = target
        _write(registry, {**_entry(outside), "artifact_path": str(logical)})
    with pytest.raises(ValueError):
        resolve_approved_model(registry, "approved-fixture", runtime="llamacpp")


@pytest.mark.parametrize(
    "fault", ["marker", "prefix", "escape", "chain", "absolute", "key"]
)
def test_shared_store_constraints(tmp_path: Path, fault: str):
    from llm_evaluation.model_registry import resolve_approved_model

    registry, _, blob, target = _snapshot(tmp_path, True)
    store = target.parent.parent
    if fault == "marker":
        (store / ".huggingface-shared-blobs").unlink()
    else:
        blob.unlink()
        if fault == "absolute":
            blob.symlink_to(target)
        elif fault == "escape":
            blob.symlink_to("../../../hub/blobs/bc/" + target.name)
        elif fault == "chain":
            target.rename(target.with_suffix(".other"))
            target.symlink_to(target.with_suffix(".other"))
            blob.symlink_to("../../blobs/bc/" + target.name)
        else:
            prefix = "de" if fault == "prefix" else "bc"
            alternate = store / prefix / (target.name if fault == "prefix" else "bc7")
            alternate.parent.mkdir(exist_ok=True)
            alternate.write_bytes(target.read_bytes())
            blob.symlink_to("../../blobs/" + prefix + "/" + alternate.name)
    with pytest.raises(ValueError):
        resolve_approved_model(registry, "approved-fixture", runtime="llamacpp")


def _registry_json(entry: dict[str, object], version_token: str | None = "1") -> str:
    # Preserve numeric tokens that json.dumps would normalize (e.g. 1e0).
    version = "" if version_token is None else f'"schema_version":{version_token},'
    return "{" + version + '"models":' + json.dumps([entry]) + "}"


def _validate_registry_json(
    tmp_path: Path, raw: str, ingress: str
) -> ApprovedModelRegistry:
    from llm_evaluation.model_registry import load_model_registry

    if ingress == "loader":
        registry = tmp_path / "models.json"
        registry.write_text(raw, encoding="utf-8")
        return load_model_registry(registry)
    if ingress == "python":
        return ApprovedModelRegistry.model_validate(json.loads(raw), strict=True)
    assert ingress == "json"
    return ApprovedModelRegistry.model_validate_json(raw, strict=True)


@pytest.mark.parametrize("ingress", ["loader", "python", "json"])
@pytest.mark.parametrize("version_token", ["1", None], ids=["integer", "omitted"])
def test_schema_version_accepts_integer_and_default_round_trip(
    tmp_path: Path, ingress: str, version_token: str | None
):
    from llm_evaluation.model_registry import resolve_approved_model

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    raw = _registry_json(_entry(model), version_token)
    loaded = _validate_registry_json(tmp_path, raw, ingress)
    assert type(loaded.schema_version) is int
    assert loaded.schema_version == 1
    serialized = loaded.model_dump_json()
    assert type(json.loads(serialized)["schema_version"]) is int
    assert _validate_registry_json(tmp_path, serialized, "loader") == loaded
    assert _validate_registry_json(tmp_path, serialized, "json") == loaded
    assert (
        resolve_approved_model(
            tmp_path / "models.json", "approved-fixture", runtime="llamacpp"
        )
        == loaded.models[0]
    )


@pytest.mark.parametrize("ingress", ["loader", "python", "json"])
@pytest.mark.parametrize(
    "token",
    [
        "true",
        "false",
        "1.0",
        "1e0",
        "1.0000000000000001",
        "0.0",
        '"1"',
        "null",
        "0",
        "-1",
        "2",
        "[]",
        "{}",
    ],
)
def test_schema_version_rejects_explicit_non_schema_one_integer(
    tmp_path: Path, ingress: str, token: str
):
    from pydantic import ValidationError

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    with pytest.raises(ValidationError, match="schema_version"):
        _validate_registry_json(tmp_path, _registry_json(_entry(model), token), ingress)


def test_schema_version_direct_rejects_integer_subclass(tmp_path: Path):
    from pydantic import ValidationError

    from llm_evaluation.model_registry import ApprovedModelRegistry

    class Version(int):
        pass

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    with pytest.raises(ValidationError, match="schema_version"):
        ApprovedModelRegistry.model_validate(
            {"schema_version": Version(1), "models": [_entry(model)]}, strict=True
        )


def _with_date(
    entry: dict[str, object], target: str, value: object
) -> dict[str, object]:
    if target == "date_verified":
        return {**entry, target: value}
    if target == "qualified":
        compatibility = entry["llamacpp"]
        assert isinstance(compatibility, dict)
        return {**entry, "llamacpp": {**compatibility, "qualified_on": value}}
    return {**entry, "lm_studio": {"status": target, "qualified_on": value}}


@pytest.mark.parametrize("ingress", ["loader", "python", "json"])
@pytest.mark.parametrize(
    "target", ["date_verified", "qualified", "unqualified", "unsupported"]
)
@pytest.mark.parametrize(
    "value",
    [
        "0001-01-01",
        "9999-12-31",
        "1900-02-28",
        "2000-02-29",
        "2024-02-29",
        "2026-10-26",
    ],
)
def test_calendar_dates_accept_exact_strings(
    tmp_path: Path, ingress: str, target: str, value: str
):
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    loaded = _validate_registry_json(
        tmp_path, _registry_json(_with_date(_entry(model), target, value)), ingress
    )
    record = loaded.models[0]
    actual = (
        record.date_verified
        if target == "date_verified"
        else record.llamacpp.qualified_on
        if target == "qualified"
        else record.lm_studio.qualified_on
    )
    assert type(actual) is str
    assert actual == value
    assert (
        _validate_registry_json(tmp_path, loaded.model_dump_json(), "loader") == loaded
    )


@pytest.mark.parametrize("ingress", ["loader", "python", "json"])
@pytest.mark.parametrize(
    "target", ["date_verified", "qualified", "unqualified", "unsupported"]
)
@pytest.mark.parametrize(
    "value",
    [
        "2026-02-29",
        "1900-02-29",
        "2100-02-29",
        "2026-04-31",
        "2026-13-01",
        "2026-00-01",
        "2026-01-00",
        "0000-01-01",
        "10000-01-01",
        "2026-1-01",
        "20260101",
        "2026-W01-1",
        "２０２６-０１-０１",
        "2026-01-01\n",
        " 2026-01-01",
        "2026-01-01T00:00:00",
        "",
        20260101,
        True,
    ],
)
def test_calendar_dates_reject_noncanonical_or_impossible_values(
    tmp_path: Path, ingress: str, target: str, value: object
):
    from pydantic import ValidationError

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    field = "date_verified" if target == "date_verified" else "qualified_on"
    with pytest.raises(ValidationError, match=field):
        _validate_registry_json(
            tmp_path, _registry_json(_with_date(_entry(model), target, value)), ingress
        )


@pytest.mark.parametrize("ingress", ["loader", "python", "json"])
@pytest.mark.parametrize("status", ["qualified", "unqualified", "unsupported"])
@pytest.mark.parametrize("omitted", [True, False], ids=["omitted", "null"])
def test_qualification_date_nullability(
    tmp_path: Path, ingress: str, status: str, omitted: bool
):
    from pydantic import ValidationError

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    entry = _entry(model)
    compatibility: dict[str, object] = {
        "status": status,
        "served_model_id": "fixture",
        "runtime_identity": "fixture",
    }
    if not omitted:
        compatibility["qualified_on"] = None
    entry["llamacpp"] = compatibility
    raw = _registry_json(entry)
    if status == "qualified":
        with pytest.raises(ValidationError, match="qualified runtime"):
            _validate_registry_json(tmp_path, raw, ingress)
    else:
        assert (
            _validate_registry_json(tmp_path, raw, ingress)
            .models[0]
            .llamacpp.qualified_on
            is None
        )


@pytest.mark.parametrize("ingress", ["loader", "python", "json"])
@pytest.mark.parametrize("field", ["date_verified", "size_bytes", "context_capability"])
@pytest.mark.parametrize("value", [None, True, 1.0, "1"])
def test_registry_preserves_required_strict_scalars(
    tmp_path: Path, ingress: str, field: str, value: object
):
    from pydantic import ValidationError

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    with pytest.raises(ValidationError, match=field):
        _validate_registry_json(
            tmp_path, _registry_json({**_entry(model), field: value}), ingress
        )


@pytest.mark.parametrize("ingress", ["loader", "python", "json"])
def test_registry_preserves_duplicate_ids_and_closed_records(
    tmp_path: Path, ingress: str
):
    from pydantic import ValidationError

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    entry = _entry(model)
    with pytest.raises(ValidationError, match="duplicate"):
        _validate_registry_json(
            tmp_path, json.dumps({"models": [entry, entry]}), ingress
        )
    with pytest.raises(ValidationError, match="extra_forbidden"):
        _validate_registry_json(
            tmp_path, _registry_json({**entry, "unknown": True}), ingress
        )
    loaded = _validate_registry_json(tmp_path, _registry_json(entry), ingress)
    with pytest.raises(ValidationError, match="frozen_instance"):
        setattr(loaded, "schema_version", 2)
    with pytest.raises(ValidationError, match="frozen_instance"):
        setattr(loaded.models[0], "date_verified", "2024-01-01")
    with pytest.raises(ValidationError, match="frozen_instance"):
        setattr(loaded.models[0].llamacpp, "qualified_on", None)


@pytest.mark.parametrize(
    "duplicate",
    [
        '"schema_version":1,"schema_version":1',
        '"schema_version":true,"schema_version":1',
    ],
)
def test_registry_loader_rejects_duplicate_version_keys(tmp_path: Path, duplicate: str):
    from llm_evaluation.model_registry import load_model_registry

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    raw = _registry_json(_entry(model)).replace('"schema_version":1', duplicate)
    registry = tmp_path / "models.json"
    registry.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid approved model registry") as exc:
        load_model_registry(registry)
    assert str(exc.value.__cause__) == "duplicate JSON key"


def test_registry_loader_rejects_nested_duplicate_date_keys(tmp_path: Path):
    from llm_evaluation.model_registry import load_model_registry

    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUFfixture")
    raw = _registry_json(_entry(model)).replace(
        '"qualified_on": "2026-10-26"',
        '"qualified_on": "2026-02-29", "qualified_on": "2026-10-26"',
    )
    registry = tmp_path / "models.json"
    registry.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid approved model registry") as exc:
        load_model_registry(registry)
    assert str(exc.value.__cause__) == "duplicate JSON key"


@given(st.dates())
def test_calendar_date_property_round_trip_and_day_zero_rejection(value: date):
    from pydantic import ValidationError

    from llm_evaluation.model_registry import RuntimeCompatibility

    valid = value.isoformat()
    record = RuntimeCompatibility.model_validate(
        {"status": "unqualified", "qualified_on": valid}, strict=True
    )
    assert record.qualified_on == valid
    assert RuntimeCompatibility.model_validate_json(record.model_dump_json()) == record
    with pytest.raises(ValidationError, match="qualified_on"):
        RuntimeCompatibility.model_validate(
            {"status": "unqualified", "qualified_on": valid[:-2] + "00"}, strict=True
        )
