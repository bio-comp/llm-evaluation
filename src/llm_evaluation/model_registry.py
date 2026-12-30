"""Machine-local authority for user-approved model artifacts.

The registry identifies exact bytes. It never downloads, converts, requantizes, searches
for substitutes, or treats a runtime's model name as artifact identity.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, field_validator, model_validator

from .runtime.codec import parse_json_unique
from .runtime.contracts import ClosedRecord


DEFAULT_MODEL_REGISTRY = Path.home() / ".config" / "llm-runtime" / "model-registry.json"

RuntimeName = Literal["llamacpp", "lm_studio"]
CompatibilityStatus = Literal["qualified", "unqualified", "unsupported"]


def _validate_calendar_date(value: str) -> str:
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError("date must be a canonical Gregorian calendar date")
    return value


CalendarDate = Annotated[
    str,
    Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
    AfterValidator(_validate_calendar_date),
]


class RuntimeCompatibility(ClosedRecord):
    status: CompatibilityStatus
    served_model_id: str | None = None
    runtime_identity: str | None = None
    qualified_on: CalendarDate | None = None

    @model_validator(mode="after")
    def qualification_is_complete(self) -> Self:
        if self.status == "qualified" and not all(
            value is not None and value.strip()
            for value in (
                self.served_model_id,
                self.runtime_identity,
                self.qualified_on,
            )
        ):
            raise ValueError(
                "qualified runtime requires served model, runtime identity and date"
            )
        return self


class ApprovedModel(ClosedRecord):
    logical_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    name: str = Field(min_length=1)
    artifact_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=1)
    format: Literal["gguf"]
    quantization: str = Field(min_length=1)
    architecture: str = Field(min_length=1)
    context_capability: int = Field(ge=1)
    date_verified: CalendarDate
    llamacpp: RuntimeCompatibility
    lm_studio: RuntimeCompatibility

    @field_validator("artifact_path")
    @classmethod
    def absolute_artifact_path(cls, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError("approved model artifact_path must be absolute")
        return str(path)


class ApprovedModelRegistry(ClosedRecord):
    schema_version: Literal[1] = 1
    models: tuple[ApprovedModel, ...]

    @field_validator("schema_version", mode="before")
    @classmethod
    def exact_schema_version(cls, value: object) -> int:
        # Literal[1] alone accepts values equal to 1, including bool and float.
        if type(value) is not int or value != 1:
            raise ValueError("schema_version must be integer 1")
        return value

    @field_validator("models", mode="before")
    @classmethod
    def freeze_json_models(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def unique_model_ids(self) -> Self:
        ids = [model.logical_id for model in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate approved model logical_id")
        return self


def load_model_registry(path: Path | str) -> ApprovedModelRegistry:
    registry_path = Path(path).expanduser()
    if registry_path.is_symlink() or not registry_path.is_file():
        raise ValueError("approved model registry must be an ordinary file")
    try:
        payload = parse_json_unique(registry_path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError("invalid approved model registry") from exc
    return ApprovedModelRegistry.model_validate(payload, strict=True)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_payload(artifact: Path, digest: str) -> Path:
    """Admit only the two pinned Hub layouts documented for this consumer."""
    snapshot = artifact.parent
    repo = snapshot.parent.parent
    if (
        artifact.suffix.lower() != ".gguf"
        or snapshot.parent.name != "snapshots"
        or not re.fullmatch("[0-9a-f]{40}", snapshot.name)
        or not re.fullmatch(
            r"models--[A-Za-z0-9_][A-Za-z0-9_.-]*--[A-Za-z0-9_][A-Za-z0-9_.-]*",
            repo.name,
        )
        or repo.name.count("--") != 2
        or snapshot.resolve(strict=True) != snapshot
        or os.readlink(artifact) != f"../../blobs/{digest}"
    ):
        raise ValueError("unexpected approved model snapshot path or link")

    local = repo / "blobs" / digest
    if local.parent.resolve(strict=True) != local.parent:
        raise ValueError("unexpected repository blob directory")
    if not local.is_symlink():
        return local

    # The shared Xet key names the storage location, not the GGUF SHA-256.
    match = re.fullmatch(
        r"\.\./\.\./blobs/([0-9a-f]{2})/([0-9a-f]{64})", os.readlink(local)
    )
    if match is None or match[1] != match[2][:2]:
        raise ValueError("unexpected shared model blob link")
    store = repo.parent / "blobs"
    marker = store / ".huggingface-shared-blobs"
    payload = store / match[1] / match[2]
    if (
        payload.parent.resolve(strict=True) != payload.parent
        or marker.is_symlink()
        or not marker.is_file()
        or marker.stat().st_size != 2
        or marker.read_bytes() != b"1\n"
        or payload.is_symlink()
    ):
        raise ValueError("unexpected shared model store")
    return payload


def resolve_approved_model(
    registry_path: Path | str,
    logical_id: str,
    *,
    runtime: RuntimeName,
) -> ApprovedModel:
    """Resolve one approved model and independently prove its current local bytes."""

    if type(runtime) is not str:
        raise TypeError("runtime must be a string")
    if runtime not in ("llamacpp", "lm_studio"):
        raise ValueError("unsupported approved model runtime")

    registry = load_model_registry(registry_path)
    matches = [model for model in registry.models if model.logical_id == logical_id]
    if len(matches) != 1:
        raise KeyError(logical_id)
    model = matches[0]
    compatibility = model.llamacpp if runtime == "llamacpp" else model.lm_studio
    if compatibility.status != "qualified":
        raise ValueError(f"approved model is not qualified for {runtime}")

    artifact = Path(model.artifact_path).expanduser()
    try:
        if artifact.is_symlink():
            resolved = _snapshot_payload(artifact, model.sha256)
        else:
            resolved = artifact.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("approved model artifact is unavailable") from exc
    if not resolved.is_file():
        raise ValueError("approved model artifact must be an ordinary file")
    if artifact.suffix.lower() != ".gguf" or model.format != "gguf":
        raise ValueError("approved model artifact format mismatch")
    if resolved.stat().st_size != model.size_bytes:
        raise ValueError("approved model artifact size mismatch")
    if _hash_file(resolved) != model.sha256:
        raise ValueError("approved model artifact digest mismatch")
    return model
