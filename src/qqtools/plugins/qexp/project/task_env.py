"""Per-Task environment validation, reserved/sensitive key guards, and canonical normalization.

Leaf module: depends only on stdlib, ``..kernel``, and ``..storage``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Literal

from ..kernel import (
    RESERVED_ENV_KEYS,
    RESERVED_ENV_PREFIXES,
    Digest,
    ProtocolBounds,
    RuntimeId,
    TaskEnvSpec,
    ValidationError,
    is_reserved_env_key,
    is_valid_env_key,
    require_bounded_utf8,
)
from ..storage import StrictJsonCodec, canonical_json_digest

TOOLCHAIN_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {
        "CONDA_DEFAULT_ENV",
        "CONDA_PREFIX",
        "CUDA_HOME",
        "CUDA_PATH",
        "LD_LIBRARY_PATH",
        "PATH",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    }
)
PORTABLE_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {
        "HF_ENDPOINT",
        "HF_HUB_OFFLINE",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
        "TRANSFORMERS_OFFLINE",
        "WANDB_MODE",
    }
)
TASK_ENV_CURATED_KEYS: Final[frozenset[str]] = TOOLCHAIN_ENV_KEYS | PORTABLE_ENV_KEYS

SENSITIVE_ENV_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^AWS_", re.ASCII),
    re.compile(r"(?:^|_)(?:API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|CREDENTIALS|PRIVATE_KEY|AUTH)$", re.ASCII),
    re.compile(r"^(?:HF_TOKEN|WANDB_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|GITHUB_TOKEN|GITLAB_TOKEN)$", re.ASCII),
)
INLINE_ENV_MAX_BYTES: Final[int] = 2048
INHERIT_MODES: Final[frozenset[str]] = frozenset({"auto", "none", "local"})
_ENV_PAYLOAD_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "inherit_mode",
        "explicit_env",
        "env_digest",
        "submitting_runtime_id",
        "captured_present",
        "captured_unset",
    }
)

_CODEC = StrictJsonCodec()


def _empty_str_mapping() -> Mapping[str, str]:
    return MappingProxyType({})


def _coerce_runtime_id(value: object, label: str = "submitting_runtime_id") -> RuntimeId | None:
    if value is None:
        return None
    if type(value) is RuntimeId:
        return value
    if type(value) is str:
        return RuntimeId(value)
    raise ValidationError(
        "invalid_submitting_runtime_id",
        f"{label} must be a RuntimeId, 64-hex str, or None, got {type(value).__name__}.",
    )


def _validate_captured_value(raw_value: object, key: str) -> tuple[str, int]:
    if type(raw_value) is not str:
        raise ValidationError(
            "invalid_captured_env_value",
            f"captured_present.{key} must be a string, got {type(raw_value).__name__}.",
        )
    if "\x00" in raw_value:
        raise ValidationError(
            "invalid_captured_env_value",
            f"captured_present.{key} must not contain NUL bytes.",
        )
    try:
        encoded = raw_value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValidationError(
            "invalid_captured_env_value",
            f"captured_present.{key} must be valid UTF-8.",
        ) from exc
    if len(encoded) > ProtocolBounds.MAX_ENV_VALUE_BYTES:
        raise ValidationError(
            "env_value_too_large",
            f"captured_present.{key} exceeds {ProtocolBounds.MAX_ENV_VALUE_BYTES} bytes.",
        )
    return raw_value, len(encoded)


def is_sensitive_env_key(key: str) -> bool:
    """Return True if ``key`` matches any credential/secret naming pattern."""
    upper = key.upper()
    return any(pattern.search(upper) is not None for pattern in SENSITIVE_ENV_PATTERNS)


def _validate_inherit_mode(inherit_mode: object) -> Literal["auto", "none", "local"]:
    if type(inherit_mode) is not str or inherit_mode not in INHERIT_MODES:
        raise ValidationError(
            "invalid_inherit_mode",
            f"inherit_mode must be one of {sorted(INHERIT_MODES)}, got {inherit_mode!r}.",
        )
    return inherit_mode  # type: ignore[return-value]


def validate_task_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """Validate and return a sorted copy of explicit per-Task environment variables.

    Rejects malformed keys, reserved qexp/GPU keys, sensitive credential-like keys
    (without exposing values), NUL/surrogate bytes, and count/size limit violations.
    """
    if env is None:
        return {}
    if not isinstance(env, Mapping):
        raise ValidationError(
            "invalid_task_env",
            f"env must be a Mapping of str to str or None, got {type(env).__name__}.",
        )
    if len(env) > ProtocolBounds.MAX_ENV_KEYS:
        raise ValidationError(
            "env_too_many_keys",
            f"env exceeds {ProtocolBounds.MAX_ENV_KEYS} keys ({len(env)}).",
        )

    validated: dict[str, str] = {}
    total_bytes = 0
    for raw_key, raw_value in env.items():
        if not is_valid_env_key(raw_key):
            raise ValidationError("invalid_env_key", f"Environment variable key is invalid: {raw_key!r}.")
        if is_reserved_env_key(raw_key):
            raise ValidationError("reserved_env_key", f"Environment variable key is reserved: {raw_key!r}.")
        if is_sensitive_env_key(raw_key):
            raise ValidationError(
                "sensitive_env_key",
                f"Environment variable key is rejected as sensitive: {raw_key!r}.",
            )
        value = require_bounded_utf8(
            raw_value,
            f"env.{raw_key}",
            max_bytes=ProtocolBounds.MAX_ENV_VALUE_BYTES,
            allow_empty=True,
            reject_control=False,
        )
        total_bytes += len(raw_key.encode("utf-8")) + len(value.encode("utf-8"))
        if total_bytes > ProtocolBounds.MAX_ENV_TOTAL_BYTES:
            raise ValidationError(
                "env_too_large",
                f"env total UTF-8 size exceeds {ProtocolBounds.MAX_ENV_TOTAL_BYTES} bytes.",
            )
        validated[raw_key] = value

    return {key: validated[key] for key in sorted(validated)}


@dataclass(frozen=True, slots=True)
class TaskEnvCapture:
    """Immutable 15-key submit-time environment capture bound to a submitter ``RuntimeId``."""

    submitting_runtime_id: RuntimeId | None = None
    captured_present: Mapping[str, str] = field(default_factory=_empty_str_mapping)
    captured_unset: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        resolved_rid = _coerce_runtime_id(self.submitting_runtime_id)
        if not isinstance(self.captured_present, Mapping):
            raise ValidationError(
                "invalid_captured_present",
                f"captured_present must be a Mapping of str to str, got {type(self.captured_present).__name__}.",
            )
        present: dict[str, str] = {}
        total_bytes = 0
        for raw_key, raw_value in self.captured_present.items():
            if type(raw_key) is not str or raw_key not in TASK_ENV_CURATED_KEYS:
                raise ValidationError(
                    "invalid_captured_env_key",
                    f"captured_present contains non-curated key {raw_key!r}.",
                )
            if is_sensitive_env_key(raw_key):
                raise ValidationError(
                    "sensitive_env_key",
                    f"captured_present key is rejected as sensitive: {raw_key!r}.",
                )
            value, val_bytes = _validate_captured_value(raw_value, raw_key)
            total_bytes += len(raw_key.encode("utf-8")) + val_bytes
            if total_bytes > ProtocolBounds.MAX_ENV_TOTAL_BYTES:
                raise ValidationError(
                    "env_too_large",
                    f"captured_present total UTF-8 size exceeds {ProtocolBounds.MAX_ENV_TOTAL_BYTES} bytes.",
                )
            present[raw_key] = value

        if isinstance(self.captured_unset, (str, bytes, bytearray)) or not isinstance(self.captured_unset, Sequence):
            raise ValidationError(
                "invalid_captured_unset",
                "captured_unset must be a sequence of curated key strings.",
            )
        unset_list = list(self.captured_unset)
        if any(type(item) is not str for item in unset_list):
            raise ValidationError("invalid_captured_unset", "captured_unset entries must be strings.")
        if len(set(unset_list)) != len(unset_list) or unset_list != sorted(unset_list):
            raise ValidationError("invalid_captured_unset", "captured_unset must be sorted and unique.")
        for key in unset_list:
            if key not in TASK_ENV_CURATED_KEYS:
                raise ValidationError(
                    "invalid_captured_env_key",
                    f"captured_unset contains non-curated key {key!r}.",
                )
            if key in present:
                raise ValidationError(
                    "invalid_captured_unset",
                    f"captured key {key!r} cannot be both present and unset.",
                )

        ordered_present = {key: present[key] for key in sorted(present)}
        object.__setattr__(self, "submitting_runtime_id", resolved_rid)
        object.__setattr__(self, "captured_present", MappingProxyType(ordered_present))
        object.__setattr__(self, "captured_unset", tuple(unset_list))

    @property
    def is_empty(self) -> bool:
        """Return True when no runtime identity or curated keys were captured."""
        return self.submitting_runtime_id is None and not self.captured_present and not self.captured_unset


@dataclass(frozen=True, slots=True)
class PersistedTaskEnv:
    """Decoded per-Task environment record pairing explicit overrides with frozen capture."""

    spec: TaskEnvSpec
    capture: TaskEnvCapture = field(default_factory=TaskEnvCapture)
    env_digest: Digest | None = None


def capture_submission_env(
    env: Mapping[str, str] | None,
    *,
    submitting_runtime_id: RuntimeId | str | None = None,
    inherit_mode: Literal["auto", "none", "local"] = "auto",
) -> TaskEnvCapture:
    """Capture ONLY the 15 curated keys from ``env`` bound to ``submitting_runtime_id``.

    Returns an empty :class:`TaskEnvCapture` when ``inherit_mode == "none"``.
    Non-curated keys (including credentials/secrets) are never read or persisted.
    """
    resolved_mode = _validate_inherit_mode(inherit_mode)
    if resolved_mode == "none":
        return TaskEnvCapture()
    resolved_rid = _coerce_runtime_id(submitting_runtime_id)
    if env is None:
        return TaskEnvCapture(submitting_runtime_id=resolved_rid)
    if not isinstance(env, Mapping):
        raise ValidationError(
            "invalid_submission_env",
            f"submission env must be a Mapping of str to str or None, got {type(env).__name__}.",
        )
    present: dict[str, str] = {}
    unset: list[str] = []
    for key in sorted(TASK_ENV_CURATED_KEYS):
        if key in env:
            value, _ = _validate_captured_value(env[key], key)
            present[key] = value
        else:
            unset.append(key)
    return TaskEnvCapture(
        submitting_runtime_id=resolved_rid,
        captured_present=present,
        captured_unset=tuple(unset),
    )


@dataclass(frozen=True, slots=True)
class NormalizedTaskEnv:
    """Validated ``TaskEnvSpec`` + optional ``TaskEnvCapture`` with canonical digest and overflow decision."""

    spec: TaskEnvSpec
    digest: Digest
    encoded_bytes: int
    requires_blob: bool
    capture: TaskEnvCapture = field(default_factory=TaskEnvCapture)


def _canonical_task_env_payload(spec: TaskEnvSpec, capture: TaskEnvCapture) -> dict[str, Any]:
    canonical_payload: dict[str, Any] = {
        "inherit_mode": spec.inherit_mode,
        "explicit_env": dict(spec.explicit_env),
    }
    if not capture.is_empty:
        canonical_payload["submitting_runtime_id"] = (
            None if capture.submitting_runtime_id is None else capture.submitting_runtime_id.value
        )
        canonical_payload["captured_present"] = dict(capture.captured_present)
        canonical_payload["captured_unset"] = list(capture.captured_unset)
    return canonical_payload


def normalize_task_env_spec(
    env: Mapping[str, str] | TaskEnvSpec | None,
    *,
    inherit_mode: Literal["auto", "none", "local"] = "auto",
    capture: TaskEnvCapture | None = None,
) -> NormalizedTaskEnv:
    """Validate ``env`` and optional ``capture``, computing canonical digest and overflow decision."""
    if type(env) is TaskEnvSpec:
        resolved_mode = _validate_inherit_mode(env.inherit_mode)
        validated_env = validate_task_env(env.explicit_env)
    else:
        resolved_mode = _validate_inherit_mode(inherit_mode)
        validated_env = validate_task_env(env)

    if capture is not None and type(capture) is not TaskEnvCapture:
        raise ValidationError(
            "invalid_task_env_capture",
            f"capture must be a TaskEnvCapture or None, got {type(capture).__name__}.",
        )
    effective_capture = TaskEnvCapture() if (resolved_mode == "none" or capture is None) else capture

    spec = TaskEnvSpec(inherit_mode=resolved_mode, explicit_env=validated_env)
    canonical_payload = _canonical_task_env_payload(spec, effective_capture)
    encoded_bytes = len(_CODEC.encode_canonical_bytes(canonical_payload, record_type="task_env_spec"))
    digest = Digest(canonical_json_digest(canonical_payload))
    return NormalizedTaskEnv(
        spec=spec,
        digest=digest,
        encoded_bytes=encoded_bytes,
        requires_blob=encoded_bytes > INLINE_ENV_MAX_BYTES,
        capture=effective_capture,
    )


def encode_task_env_payload(normalized: NormalizedTaskEnv) -> dict[str, Any]:
    """Serialize a :class:`NormalizedTaskEnv` for Format-7 Task spec persistence."""
    if type(normalized) is not NormalizedTaskEnv:
        raise ValidationError(
            "invalid_normalized_task_env",
            f"Expected NormalizedTaskEnv, got {type(normalized).__name__}.",
        )
    payload: dict[str, Any] = {
        "inherit_mode": normalized.spec.inherit_mode,
        "explicit_env": dict(normalized.spec.explicit_env),
        "env_digest": normalized.digest.value,
    }
    if not normalized.capture.is_empty:
        payload["submitting_runtime_id"] = (
            None if normalized.capture.submitting_runtime_id is None else normalized.capture.submitting_runtime_id.value
        )
        payload["captured_present"] = dict(normalized.capture.captured_present)
        payload["captured_unset"] = list(normalized.capture.captured_unset)
    return payload


def decode_task_env_record(raw: Any) -> PersistedTaskEnv:
    """Decode inline or blob-backed Format-7 Task env payloads with backward-read tolerance.

    Older pre-capture Format-7 payloads (containing only ``inherit_mode``,
    ``explicit_env``, and optional ``env_digest``, or a raw key-value mapping)
    decode cleanly with an empty :class:`TaskEnvCapture`. Whenever ``env_digest``
    is present, it is verified fail-closed against the canonical persisted fields.
    Malformed capture fields fail closed with :class:`ValidationError`.
    """
    if not isinstance(raw, Mapping):
        raise ValidationError("invalid_task_env_spec", "Task env payload must be a mapping.")
    structured_keys = {
        "inherit_mode",
        "explicit_env",
        "env_digest",
        "submitting_runtime_id",
        "captured_present",
        "captured_unset",
    }
    if any(k in raw for k in structured_keys):
        unexpected = set(raw.keys()) - _ENV_PAYLOAD_ALLOWED_KEYS
        if unexpected:
            raise ValidationError(
                "invalid_task_env_spec",
                f"Unexpected keys in TaskEnvSpec payload: {sorted(unexpected)}.",
            )
        env_digest: Digest | None = None
        if "env_digest" in raw:
            env_digest = Digest(raw["env_digest"])
        inherit_mode = raw.get("inherit_mode", "auto")
        explicit_env = raw.get("explicit_env", {})
        if not isinstance(explicit_env, Mapping):
            raise ValidationError("invalid_task_env_spec", "explicit_env must be a mapping.")
        spec = TaskEnvSpec(inherit_mode=inherit_mode, explicit_env=dict(explicit_env))
        has_capture_keys = any(k in raw for k in ("submitting_runtime_id", "captured_present", "captured_unset"))
        if has_capture_keys:
            raw_present = raw.get("captured_present", {})
            raw_unset = raw.get("captured_unset", ())
            if not isinstance(raw_present, Mapping):
                raise ValidationError("invalid_captured_present", "captured_present must be a mapping.")
            if isinstance(raw_unset, (str, bytes, bytearray)) or not isinstance(raw_unset, Sequence):
                raise ValidationError("invalid_captured_unset", "captured_unset must be a sequence.")
            capture = TaskEnvCapture(
                submitting_runtime_id=_coerce_runtime_id(raw.get("submitting_runtime_id")),
                captured_present=dict(raw_present),
                captured_unset=tuple(raw_unset),
            )
        else:
            capture = TaskEnvCapture()
        if env_digest is not None:
            expected_digest = Digest(canonical_json_digest(_canonical_task_env_payload(spec, capture)))
            if env_digest != expected_digest:
                raise ValidationError(
                    "task_env_digest_mismatch",
                    f"Persisted task_env env_digest mismatch: expected {expected_digest.value}, got {env_digest.value}.",
                )
        return PersistedTaskEnv(spec=spec, capture=capture, env_digest=env_digest)
    return PersistedTaskEnv(
        spec=TaskEnvSpec(inherit_mode="auto", explicit_env=dict(raw)),
        capture=TaskEnvCapture(),
        env_digest=None,
    )


__all__ = (
    "INHERIT_MODES",
    "INLINE_ENV_MAX_BYTES",
    "PORTABLE_ENV_KEYS",
    "RESERVED_ENV_KEYS",
    "RESERVED_ENV_PREFIXES",
    "SENSITIVE_ENV_PATTERNS",
    "TASK_ENV_CURATED_KEYS",
    "TOOLCHAIN_ENV_KEYS",
    "NormalizedTaskEnv",
    "PersistedTaskEnv",
    "TaskEnvCapture",
    "capture_submission_env",
    "decode_task_env_record",
    "encode_task_env_payload",
    "is_reserved_env_key",
    "is_sensitive_env_key",
    "normalize_task_env_spec",
    "validate_task_env",
)
