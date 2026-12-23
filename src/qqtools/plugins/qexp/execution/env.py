"""Launch-time ``task_env`` digest verification, resolution, and guardian env encoding.

Pure runner leaf: imports only stdlib, L0 ``kernel/``, L0 ``storage/codec``, and
``.errors`` (zero ``machine/`` imports).

Canonical v2 ``task_env_doc`` shape expected by ``resolve_task_env``::

    {
        "schema_version": 2,
        "env_digest": "<64-hex canonical SHA-256 of all other keys>",
        "submitting_runtime_id": "<64-hex RuntimeId>" | null,
        "captured_present": {"<curated-key>": "<str>", ...},
        "captured_unset": ["<sorted curated-key>", ...],
        "tasks": [
            {
                "task_id": "<TaskId>",
                "inherit_mode": "auto" | "local" | "none",
                "explicit_env": {"<non-reserved-key>": "<str>", ...},
            },
            ...
        ],
    }
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from ..kernel import (
    Digest,
    GroupName,
    ProtocolBounds,
    RuntimeId,
    TaskId,
    ValidationError,
    canonical_gpu_ids,
    is_reserved_env_key,
    is_valid_env_key,
    require_strict_bool,
    require_strict_int,
)
from ..storage.codec import canonical_json_digest
from ..storage.errors import StrictJsonError
from .errors import ExecutionReasonCode, TaskEnvResolutionError

TASK_ENV_SCHEMA_VERSION: Final[int] = 2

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

GUARDIAN_TARGET_ENV_PREFIX: Final[str] = "QEXP_GUARDIAN_TARGET_"
_PROGRESS_ENV_PREFIX: Final[str] = "QEXP_PROGRESS_"
_RUN_METADATA_ENV_KEYS: Final[frozenset[str]] = frozenset({"QEXP_TASK_ID", "QEXP_GROUP_NAME", "QEXP_ATTEMPT_NUMBER"})
_INHERIT_MODES: Final[frozenset[str]] = frozenset({"auto", "local", "none"})

_TASK_ENV_DOC_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "env_digest",
        "submitting_runtime_id",
        "captured_present",
        "captured_unset",
        "tasks",
    }
)
_TASK_ENTRY_KEYS: Final[frozenset[str]] = frozenset({"task_id", "inherit_mode", "explicit_env"})


def _fail_env(message: str) -> TaskEnvResolutionError:
    return TaskEnvResolutionError(
        ExecutionReasonCode.TASK_ENV_INVALID.value,
        message,
        reason=ExecutionReasonCode.TASK_ENV_INVALID.to_ref(),
    )


def _validate_env_key(key: object, label: str, *, reject_reserved: bool) -> str:
    if not is_valid_env_key(key):
        raise _fail_env(f"{label} key {key!r} must match ^[A-Za-z_][A-Za-z0-9_]{{0,127}}$.")
    if reject_reserved and is_reserved_env_key(key):
        raise _fail_env(f"{label} cannot set reserved key {key!r}.")
    return key


def _validate_env_value(value: object, key: str, label: str) -> tuple[str, int]:
    if type(value) is not str:
        raise _fail_env(f"{label}.{key} must be a string, got {type(value).__name__}.")
    if "\x00" in value:
        raise _fail_env(f"{label}.{key} must not contain NUL bytes.")
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise _fail_env(f"{label}.{key} must be valid UTF-8.") from exc
    if len(encoded) > ProtocolBounds.MAX_ENV_VALUE_BYTES:
        raise _fail_env(f"{label}.{key} exceeds {ProtocolBounds.MAX_ENV_VALUE_BYTES} bytes.")
    return value, len(encoded)


def _validate_runtime_id(value: object, label: str) -> str | None:
    if value is None:
        return None
    try:
        return RuntimeId(value).value  # type: ignore[arg-type]
    except ValidationError as exc:
        raise _fail_env(f"{label} must be a 64-character lowercase hex RuntimeId or null.") from exc


def _validate_explicit_env(raw: object, label: str) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise _fail_env(f"{label} must be a mapping.")
    if len(raw) > ProtocolBounds.MAX_ENV_KEYS:
        raise _fail_env(f"{label} exceeds {ProtocolBounds.MAX_ENV_KEYS} keys.")
    validated: dict[str, str] = {}
    total_bytes = 0
    for raw_key, raw_value in raw.items():
        key = _validate_env_key(raw_key, label, reject_reserved=True)
        value, value_bytes = _validate_env_value(raw_value, key, label)
        total_bytes += len(key.encode("utf-8")) + value_bytes
        if total_bytes > ProtocolBounds.MAX_ENV_TOTAL_BYTES:
            raise _fail_env(f"{label} total UTF-8 size exceeds {ProtocolBounds.MAX_ENV_TOTAL_BYTES} bytes.")
        validated[key] = value
    return {key: validated[key] for key in sorted(validated)}


def _validate_progress_env(progress_env: Mapping[str, str] | None) -> dict[str, str]:
    if progress_env is None:
        return {}
    if not isinstance(progress_env, Mapping):
        raise _fail_env(f"progress_env must be a mapping, got {type(progress_env).__name__}.")
    validated: dict[str, str] = {}
    for raw_key, raw_value in progress_env.items():
        key = _validate_env_key(raw_key, "progress_env", reject_reserved=False)
        if not key.startswith(_PROGRESS_ENV_PREFIX):
            raise _fail_env(f"progress_env key {key!r} must start with {_PROGRESS_ENV_PREFIX!r}.")
        value, _ = _validate_env_value(raw_value, key, "progress_env")
        validated[key] = value
    return validated


def _validate_task_env_doc(
    doc: Mapping[str, Any],
) -> tuple[str | None, dict[str, str], frozenset[str], list[dict[str, Any]]]:
    if not isinstance(doc, Mapping):
        raise _fail_env(f"task_env_doc must be a mapping, got {type(doc).__name__}.")
    keys = set(doc.keys())
    if keys != _TASK_ENV_DOC_KEYS:
        raise _fail_env(
            f"task_env_doc keys mismatch (missing={sorted(_TASK_ENV_DOC_KEYS - keys)}, "
            f"unknown={sorted(keys - _TASK_ENV_DOC_KEYS)})."
        )
    try:
        version = require_strict_int(doc["schema_version"], "schema_version")
    except ValidationError as exc:
        raise _fail_env("task_env_doc.schema_version must be a strict int.") from exc
    if version != TASK_ENV_SCHEMA_VERSION:
        raise _fail_env(f"task_env_doc.schema_version must be {TASK_ENV_SCHEMA_VERSION}, got {version}.")

    submitting_runtime_id = _validate_runtime_id(doc["submitting_runtime_id"], "task_env_doc.submitting_runtime_id")

    raw_present = doc["captured_present"]
    if not isinstance(raw_present, Mapping):
        raise _fail_env("task_env_doc.captured_present must be a mapping.")
    captured_present: dict[str, str] = {}
    for raw_key, raw_value in raw_present.items():
        if type(raw_key) is not str or raw_key not in TASK_ENV_CURATED_KEYS:
            raise _fail_env(f"task_env_doc.captured_present contains non-curated key {raw_key!r}.")
        value, _ = _validate_env_value(raw_value, raw_key, "task_env_doc.captured_present")
        captured_present[raw_key] = value

    raw_unset = doc["captured_unset"]
    if type(raw_unset) not in (list, tuple) or any(type(item) is not str for item in raw_unset):
        raise _fail_env("task_env_doc.captured_unset must be a sequence of strings.")
    unset_list = list(raw_unset)
    if len(set(unset_list)) != len(unset_list) or unset_list != sorted(unset_list):
        raise _fail_env("task_env_doc.captured_unset must be sorted and unique.")
    for key in unset_list:
        if key not in TASK_ENV_CURATED_KEYS:
            raise _fail_env(f"task_env_doc.captured_unset contains non-curated key {key!r}.")
        if key in captured_present:
            raise _fail_env(f"task_env_doc key {key!r} cannot be both present and unset.")

    raw_tasks = doc["tasks"]
    if type(raw_tasks) not in (list, tuple) or not raw_tasks:
        raise _fail_env("task_env_doc.tasks must be a non-empty sequence.")
    normalized_tasks: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()
    for index, entry in enumerate(raw_tasks):
        label = f"task_env_doc.tasks[{index}]"
        if not isinstance(entry, Mapping):
            raise _fail_env(f"{label} must be a mapping.")
        entry_keys = set(entry.keys())
        if entry_keys != _TASK_ENTRY_KEYS:
            raise _fail_env(
                f"{label} keys mismatch (missing={sorted(_TASK_ENTRY_KEYS - entry_keys)}, "
                f"unknown={sorted(entry_keys - _TASK_ENTRY_KEYS)})."
            )
        try:
            task_id = TaskId(entry["task_id"]).value  # type: ignore[arg-type]
        except ValidationError as exc:
            raise _fail_env(f"{label}.task_id is invalid: {exc}") from exc
        if task_id in seen_task_ids:
            raise _fail_env(f"task_env_doc.tasks contains duplicate task_id {task_id!r}.")
        seen_task_ids.add(task_id)
        inherit_mode = entry["inherit_mode"]
        if type(inherit_mode) is not str or inherit_mode not in _INHERIT_MODES:
            raise _fail_env(f"{label}.inherit_mode must be one of {sorted(_INHERIT_MODES)}, got {inherit_mode!r}.")
        explicit_env = _validate_explicit_env(entry["explicit_env"], f"{label}.explicit_env")
        normalized_tasks.append(
            {
                "task_id": task_id,
                "inherit_mode": inherit_mode,
                "explicit_env": explicit_env,
            }
        )

    return submitting_runtime_id, captured_present, frozenset(unset_list), normalized_tasks


def _validate_boundary_env_key(key: object, label: str) -> str:
    if type(key) is not str or not key or "=" in key or "\x00" in key:
        raise _fail_env(f"{label} contains invalid environment key {key!r}.")
    try:
        key.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise _fail_env(f"{label} key {key!r} must be valid UTF-8.") from exc
    return key


def _validate_boundary_env_value(value: object, key: str, label: str) -> str:
    if type(value) is not str or "\x00" in value:
        raise _fail_env(f"{label}.{key} must be a string without NUL bytes.")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise _fail_env(f"{label}.{key} must be valid UTF-8.") from exc
    return value


def verify_task_env_digest(doc: Mapping[str, Any]) -> Digest:
    """Verify ``env_digest`` against the canonical SHA-256 of all remaining fields in ``doc``."""
    if not isinstance(doc, Mapping):
        raise _fail_env(f"task_env doc must be a mapping, got {type(doc).__name__}.")
    if "env_digest" not in doc:
        raise _fail_env("task_env doc is missing required env_digest.")
    try:
        claimed = Digest(doc["env_digest"])
    except ValidationError as exc:
        raise _fail_env(f"task_env doc env_digest is invalid: {exc}") from exc

    body = {key: value for key, value in doc.items() if key != "env_digest"}
    try:
        computed = Digest(canonical_json_digest(body))
    except (StrictJsonError, TypeError, ValueError, ValidationError) as exc:
        raise _fail_env(f"task_env doc cannot be canonically hashed: {exc}") from exc

    if computed != claimed:
        raise _fail_env(f"task_env env_digest mismatch: expected {computed.value}, got {claimed.value}.")
    return computed


def resolve_task_env(
    task_env_doc: Mapping[str, Any] | None,
    *,
    base_env: Mapping[str, str],
    assigned_gpus: tuple[int, ...],
    is_cpu_only: bool,
    progress_env: Mapping[str, str] | None = None,
    task_id: str | None = None,
    group_name: str | None = None,
    attempt_number: int | None = None,
    executing_runtime_id: str | None = None,
) -> dict[str, str]:
    """Resolve the exact child environment for one Attempt launch.

    Precedence (lowest to highest):
    1. ``base_env`` with stale ``QEXP_TASK_ID``, ``QEXP_GROUP_NAME``,
       ``QEXP_ATTEMPT_NUMBER``, ``QEXP_PROGRESS_*``, and ``QEXP_GUARDIAN_TARGET_*`` stripped.
    2. Curated 15-key submit-time env according to ``inherit_mode`` and machine equality.
    3. Validated ``explicit_env`` overrides (reserved keys strictly rejected).
    4. qexp-owned run metadata (``QEXP_TASK_ID``, ``QEXP_GROUP_NAME``,
       ``QEXP_ATTEMPT_NUMBER``), ``progress_env``, and ``CUDA_VISIBLE_DEVICES``.
    """
    if not isinstance(base_env, Mapping):
        raise _fail_env(f"base_env must be a mapping, got {type(base_env).__name__}.")
    try:
        cpu_only = require_strict_bool(is_cpu_only, "is_cpu_only")
        if type(assigned_gpus) is not tuple:
            raise ValidationError("invalid_assigned_gpus", "assigned_gpus must be a tuple of strict ints.")
        gpus = canonical_gpu_ids(assigned_gpus, allow_empty=True)
        if assigned_gpus != gpus:
            raise ValidationError(
                "invalid_assigned_gpus",
                "assigned_gpus must be strictly ascending unique nonnegative ints.",
            )
    except ValidationError as exc:
        raise _fail_env(str(exc)) from exc
    if cpu_only and gpus:
        raise _fail_env("CPU-only launch cannot specify assigned_gpus.")
    if not cpu_only and not gpus:
        raise _fail_env("GPU launch must specify at least one assigned GPU.")

    validated_task_id: str | None = None
    if task_id is not None:
        try:
            validated_task_id = TaskId(task_id).value
        except ValidationError as exc:
            raise _fail_env(f"task_id is invalid: {exc}") from exc

    validated_group_name: str | None = None
    if group_name is not None:
        if type(group_name) is not str:
            raise _fail_env(f"group_name must be a str or None, got {type(group_name).__name__}.")
        if group_name == "":
            validated_group_name = ""
        else:
            try:
                validated_group_name = GroupName(group_name).value
            except ValidationError as exc:
                raise _fail_env(f"group_name is invalid: {exc}") from exc

    validated_attempt_number: int | None = None
    if attempt_number is not None:
        try:
            validated_attempt_number = require_strict_int(attempt_number, "attempt_number", min_value=1)
        except ValidationError as exc:
            raise _fail_env(f"attempt_number is invalid: {exc}") from exc

    validated_progress = _validate_progress_env(progress_env)
    child_env = {
        key: value
        for key, value in base_env.items()
        if key not in _RUN_METADATA_ENV_KEYS
        and not key.startswith(_PROGRESS_ENV_PREFIX)
        and not key.startswith(GUARDIAN_TARGET_ENV_PREFIX)
    }

    resolved_task_id = validated_task_id
    if task_env_doc is not None:
        verify_task_env_digest(task_env_doc)
        submitting_runtime_id, captured_present, captured_unset, tasks = _validate_task_env_doc(task_env_doc)
        exec_runtime_id = _validate_runtime_id(executing_runtime_id, "executing_runtime_id")
        if validated_task_id is not None:
            task_entry = next((item for item in tasks if item["task_id"] == validated_task_id), None)
            if task_entry is None:
                raise _fail_env(f"task_env_doc has no entry for task_id {validated_task_id!r}.")
        elif len(tasks) == 1:
            task_entry = tasks[0]
            resolved_task_id = task_entry["task_id"]
        else:
            raise _fail_env("task_env_doc has multiple task entries; explicit task_id is required.")

        inherit_mode = task_entry["inherit_mode"]
        is_same_machine = bool(
            submitting_runtime_id is not None
            and exec_runtime_id is not None
            and submitting_runtime_id == exec_runtime_id
        )
        if inherit_mode == "local" or (inherit_mode == "auto" and is_same_machine):
            for key in TASK_ENV_CURATED_KEYS:
                if key in captured_present:
                    child_env[key] = captured_present[key]
                elif key in captured_unset and key != "PATH":
                    child_env.pop(key, None)
        elif inherit_mode == "auto":
            for key in PORTABLE_ENV_KEYS:
                if key in captured_present:
                    child_env[key] = captured_present[key]

        for key, value in task_entry["explicit_env"].items():
            child_env[key] = value

    if resolved_task_id is not None:
        child_env["QEXP_TASK_ID"] = resolved_task_id
        child_env["QEXP_GROUP_NAME"] = "" if validated_group_name is None else validated_group_name
    elif validated_group_name is not None:
        child_env["QEXP_GROUP_NAME"] = validated_group_name
    if validated_attempt_number is not None:
        child_env["QEXP_ATTEMPT_NUMBER"] = str(validated_attempt_number)

    for key, value in validated_progress.items():
        child_env[key] = value

    child_env["CUDA_VISIBLE_DEVICES"] = "" if cpu_only else ",".join(str(gpu) for gpu in gpus)
    return child_env


def encode_guardian_target_env(target_env: Mapping[str, str]) -> dict[str, str]:
    """Encode ``target_env`` losslessly under ``QEXP_GUARDIAN_TARGET_*`` keys."""
    if not isinstance(target_env, Mapping):
        raise _fail_env(f"target_env must be a mapping, got {type(target_env).__name__}.")
    encoded: dict[str, str] = {}
    for raw_key, raw_value in target_env.items():
        key = _validate_boundary_env_key(raw_key, "target_env")
        if key.startswith(GUARDIAN_TARGET_ENV_PREFIX):
            raise _fail_env(f"target_env cannot contain reserved prefix key {key!r}.")
        value = _validate_boundary_env_value(raw_value, key, "target_env")
        encoded[f"{GUARDIAN_TARGET_ENV_PREFIX}{key}"] = value
    return encoded


def decode_guardian_target_env(guardian_env: Mapping[str, str]) -> dict[str, str]:
    """Decode the exact target environment carried under ``QEXP_GUARDIAN_TARGET_*``."""
    if not isinstance(guardian_env, Mapping):
        raise _fail_env(f"guardian_env must be a mapping, got {type(guardian_env).__name__}.")
    decoded: dict[str, str] = {}
    for raw_key, raw_value in guardian_env.items():
        if type(raw_key) is not str:
            raise _fail_env(f"guardian_env keys must be str, got {type(raw_key).__name__}.")
        if not raw_key.startswith(GUARDIAN_TARGET_ENV_PREFIX):
            continue
        target_key = raw_key.removeprefix(GUARDIAN_TARGET_ENV_PREFIX)
        _validate_boundary_env_key(target_key, "guardian_env")
        if target_key.startswith(GUARDIAN_TARGET_ENV_PREFIX):
            raise _fail_env(f"guardian_env contains nested guardian prefix key {raw_key!r}.")
        decoded[target_key] = _validate_boundary_env_value(raw_value, target_key, "guardian_env")
    return decoded


__all__ = (
    "GUARDIAN_TARGET_ENV_PREFIX",
    "PORTABLE_ENV_KEYS",
    "TASK_ENV_CURATED_KEYS",
    "TASK_ENV_SCHEMA_VERSION",
    "TOOLCHAIN_ENV_KEYS",
    "decode_guardian_target_env",
    "encode_guardian_target_env",
    "is_reserved_env_key",
    "resolve_task_env",
    "verify_task_env_digest",
)
