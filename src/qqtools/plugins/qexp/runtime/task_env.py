"""Immutable per-Task environment validation, capture, and launch-time resolution."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .records import validate_identifier

TASK_ENV_VERSION = 1
INHERIT_MODES = frozenset({"auto", "none", "local"})

TOOLCHAIN_ENV_KEYS = frozenset(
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
PORTABLE_ENV_KEYS = frozenset(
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
CURATED_ENV_KEYS = TOOLCHAIN_ENV_KEYS | PORTABLE_ENV_KEYS

ENV_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_RUNTIME_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_LEADING_ASSIGN_PATTERN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_SECRET_KEY_PATTERNS = (
    re.compile(r"^AWS_"),
    re.compile(r"_(?:API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS|PRIVATE_KEY)$"),
    re.compile(r"^(?:HF_TOKEN|WANDB_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|GITHUB_TOKEN|GITLAB_TOKEN)$"),
)

MAX_ENV_KEYS = 128
MAX_ENV_VALUE_BYTES = 16 * 1024
MAX_ENV_TOTAL_BYTES = 64 * 1024

_RESERVED_EXACT_KEYS = frozenset({"CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"})
_OPERATION_FIELDS = frozenset(
    {"version", "env_digest", "submitting_runtime_id", "captured_present", "captured_unset", "tasks"}
)
_TASK_ENTRY_FIELDS = frozenset({"task_id", "inherit_mode", "explicit_env"})

QEXP_GUARDIAN_TARGET_PYTHONPATH = "QEXP_GUARDIAN_TARGET_PYTHONPATH"
QEXP_GUARDIAN_TARGET_PYTHONFAULTHANDLER = "QEXP_GUARDIAN_TARGET_PYTHONFAULTHANDLER"
QEXP_GUARDIAN_TARGET_UNSET = "__QEXP_GUARDIAN_UNSET__"

_ENV_OPTIONS_WITH_VALUE = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string", "-a", "--argv0"})


class TaskEnvError(RuntimeError):
    """Raised when per-Task environment metadata cannot be verified or resolved."""


def is_reserved_env_key(key: str) -> bool:
    return key in _RESERVED_EXACT_KEYS or key.startswith("QEXP_")


def validate_env_key(key: Any, path: str = "env") -> str:
    if not isinstance(key, str) or not ENV_KEY_PATTERN.fullmatch(key):
        raise ValueError(f"{path} key {key!r} must match ^[A-Za-z_][A-Za-z0-9_]{{0,127}}$.")
    if is_reserved_env_key(key):
        raise ValueError(f"{path} cannot set reserved key {key!r}.")
    return key


def validate_env_value(value: Any, key: str, path: str = "env") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path}.{key} must be a string.")
    if "\x00" in value:
        raise ValueError(f"{path}.{key} must not contain NUL bytes.")
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{path}.{key} must be valid UTF-8.") from exc
    if len(encoded) > MAX_ENV_VALUE_BYTES:
        raise ValueError(f"{path}.{key} exceeds {MAX_ENV_VALUE_BYTES} bytes.")
    return value


def validate_explicit_env(
    env_map: Mapping[str, Any] | None,
    path: str = "env",
    *,
    allow_none: bool = False,
) -> dict[str, str | None]:
    if env_map is None:
        return {}
    if not isinstance(env_map, Mapping):
        raise ValueError(f"{path} must be a mapping.")
    if len(env_map) > MAX_ENV_KEYS:
        raise ValueError(f"{path} cannot exceed {MAX_ENV_KEYS} keys.")
    validated: dict[str, str | None] = {}
    total_bytes = 0
    for raw_key, raw_value in env_map.items():
        key = validate_env_key(raw_key, path)
        if raw_value is None:
            if not allow_none:
                raise ValueError(f"{path}.{key} cannot be null.")
            validated[key] = None
            continue
        value = validate_env_value(raw_value, key, path)
        total_bytes += len(key.encode("utf-8")) + len(value.encode("utf-8"))
        if total_bytes > MAX_ENV_TOTAL_BYTES:
            raise ValueError(f"{path} total size exceeds {MAX_ENV_TOTAL_BYTES} bytes.")
        validated[key] = value
    return {key: validated[key] for key in sorted(validated)}


def validate_inherit_mode(value: Any, path: str = "inherit_env") -> str:
    if value is None:
        return "auto"
    if not isinstance(value, str) or value not in INHERIT_MODES:
        raise ValueError(f"{path} must be one of {sorted(INHERIT_MODES)}.")
    return value


def parse_cli_env_assignment(raw: str) -> tuple[str, str]:
    if not isinstance(raw, str) or "=" not in raw:
        raise ValueError(f"-e/--env {raw!r} must use strict KEY=VALUE format.")
    key, value = raw.split("=", 1)
    validate_env_key(key, "-e/--env")
    validate_env_value(value, key, "-e/--env")
    return key, value


def _check_env_wrapper_smuggling(command: Sequence[str]) -> None:
    """Reject `env` command wrappers attempting to smuggle reserved keys."""
    if not command or Path(command[0]).name != "env":
        return
    index = 1
    while index < len(command):
        token = command[index]
        if token == "--":
            index += 1
            break
        if token.startswith("-"):
            head, equals, value = token.partition("=")
            if head in {"-u", "--unset"}:
                target_key = value if equals else (command[index + 1] if index + 1 < len(command) else "")
                if target_key and is_reserved_env_key(target_key):
                    raise ValueError(f"command cannot unset reserved key {target_key!r} via env.")
                index += 1 if equals else 2
                continue
            if head in _ENV_OPTIONS_WITH_VALUE:
                index += 1 if equals else 2
                continue
            index += 1
            continue
        matched = _LEADING_ASSIGN_PATTERN.match(token)
        if matched:
            key = matched.group(1)
            if is_reserved_env_key(key):
                raise ValueError(f"command cannot set reserved key {key!r} via env.")
            index += 1
            continue
        break


def extract_leading_env_and_command(command: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    """Extract leading `KEY=VALUE` assignments from a command argv and guard `env` smuggling."""
    raw = list(command)
    extracted: dict[str, str] = {}
    index = 0
    while index < len(raw):
        token = raw[index]
        matched = _LEADING_ASSIGN_PATTERN.match(token)
        if not matched:
            break
        key, value = matched.group(1), matched.group(2)
        validate_env_key(key, "leading env assignment")
        validate_env_value(value, key, "leading env assignment")
        extracted[key] = value
        index += 1
    remaining = raw[index:]
    if extracted and not remaining:
        raise ValueError("command requires an executable after leading KEY=VALUE assignments.")
    _check_env_wrapper_smuggling(remaining)
    validate_explicit_env(extracted, "leading env assignment")
    return extracted, remaining


def secret_like_env_keys(keys: Iterable[str]) -> list[str]:
    """Return sorted key names that appear to hold credentials or tokens (never values)."""
    flagged: set[str] = set()
    for key in keys:
        upper = key.upper()
        if any(pattern.search(upper) for pattern in _SECRET_KEY_PATTERNS):
            flagged.add(key)
    return sorted(flagged)


def capture_submission_env(environ: Mapping[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    """Capture the 15-key curated allowlist from the submitting environment."""
    source = os.environ if environ is None else environ
    present: dict[str, str] = {}
    unset: list[str] = []
    for key in sorted(CURATED_ENV_KEYS):
        if key not in source:
            unset.append(key)
            continue
        value = source[key]
        if not isinstance(value, str) or "\x00" in value:
            continue
        try:
            encoded = value.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            continue
        if len(encoded) > MAX_ENV_VALUE_BYTES:
            continue
        present[key] = value
    return present, unset


def _task_env_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_runtime_id(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _RUNTIME_ID_PATTERN.fullmatch(value):
        raise TaskEnvError(f"{label} must be a 64-character lowercase hex runtime_instance_id or null.")
    return value


def validate_operation_task_env(
    value: Any,
    task_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize top-level ``operation["task_env"]`` metadata."""
    if not isinstance(value, Mapping) or frozenset(value) != _OPERATION_FIELDS:
        raise TaskEnvError("operation.task_env has invalid fields.")
    if type(value.get("version")) is not int or value["version"] != TASK_ENV_VERSION:
        raise TaskEnvError("operation.task_env version is unsupported.")

    submitting_runtime_id = _validate_runtime_id(
        value.get("submitting_runtime_id"), "operation.task_env.submitting_runtime_id"
    )

    raw_present = value.get("captured_present")
    if not isinstance(raw_present, Mapping):
        raise TaskEnvError("operation.task_env.captured_present must be a mapping.")
    captured_present: dict[str, str] = {}
    for key, item in raw_present.items():
        if key not in CURATED_ENV_KEYS:
            raise TaskEnvError(f"operation.task_env.captured_present contains non-curated key {key!r}.")
        try:
            captured_present[key] = validate_env_value(item, key, "captured_present")
        except ValueError as exc:
            raise TaskEnvError(str(exc)) from exc

    raw_unset = value.get("captured_unset")
    if not isinstance(raw_unset, list) or any(not isinstance(item, str) for item in raw_unset):
        raise TaskEnvError("operation.task_env.captured_unset must be a list of strings.")
    if len(set(raw_unset)) != len(raw_unset) or raw_unset != sorted(raw_unset):
        raise TaskEnvError("operation.task_env.captured_unset must be sorted and unique.")
    for key in raw_unset:
        if key not in CURATED_ENV_KEYS:
            raise TaskEnvError(f"operation.task_env.captured_unset contains non-curated key {key!r}.")
        if key in captured_present:
            raise TaskEnvError(f"operation.task_env key {key!r} cannot be both present and unset.")

    raw_tasks = value.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise TaskEnvError("operation.task_env.tasks must be a non-empty list.")
    normalized_tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(raw_tasks):
        label = f"operation.task_env.tasks[{index}]"
        if not isinstance(entry, Mapping) or frozenset(entry) != _TASK_ENTRY_FIELDS:
            raise TaskEnvError(f"{label} has invalid fields.")
        task_id = entry.get("task_id")
        try:
            validate_identifier(task_id, f"{label}.task_id")
        except (TypeError, ValueError) as exc:
            raise TaskEnvError(str(exc)) from exc
        if task_id in seen_ids:
            raise TaskEnvError("operation.task_env.tasks must have unique task_id entries.")
        seen_ids.add(task_id)
        try:
            inherit_mode = validate_inherit_mode(entry.get("inherit_mode"), f"{label}.inherit_mode")
            explicit = validate_explicit_env(entry.get("explicit_env"), f"{label}.explicit_env", allow_none=False)
        except ValueError as exc:
            raise TaskEnvError(str(exc)) from exc
        normalized_tasks.append(
            {
                "task_id": task_id,
                "inherit_mode": inherit_mode,
                "explicit_env": explicit,
            }
        )

    if task_ids is not None:
        if not isinstance(task_ids, Sequence) or isinstance(task_ids, (str, bytes)):
            raise TaskEnvError("submission task_ids must be a sequence.")
        expected = list(task_ids)
        if [item["task_id"] for item in normalized_tasks] != expected:
            raise TaskEnvError("operation.task_env.tasks does not match submission task_ids order.")

    body = {
        "version": TASK_ENV_VERSION,
        "submitting_runtime_id": submitting_runtime_id,
        "captured_present": {key: captured_present[key] for key in sorted(captured_present)},
        "captured_unset": list(raw_unset),
        "tasks": normalized_tasks,
    }
    digest = value.get("env_digest")
    if not isinstance(digest, str) or not _RUNTIME_ID_PATTERN.fullmatch(digest):
        raise TaskEnvError("operation.task_env.env_digest is invalid.")
    if digest != _task_env_digest(body):
        raise TaskEnvError("operation.task_env.env_digest does not match contents.")
    return {
        **body,
        "env_digest": digest,
    }


def build_operation_task_env(
    tasks: Sequence[Mapping[str, Any]],
    *,
    submitting_runtime_id: str | None,
    captured_present: Mapping[str, str],
    captured_unset: Sequence[str],
) -> dict[str, Any]:
    """Build and validate a version-1 ``operation["task_env"]`` document."""
    body = {
        "version": TASK_ENV_VERSION,
        "submitting_runtime_id": submitting_runtime_id,
        "captured_present": {key: captured_present[key] for key in sorted(captured_present)},
        "captured_unset": sorted(set(captured_unset)),
        "tasks": [
            {
                "task_id": item["task_id"],
                "inherit_mode": validate_inherit_mode(item.get("inherit_mode")),
                "explicit_env": validate_explicit_env(item.get("explicit_env"), allow_none=False),
            }
            for item in tasks
        ],
    }
    doc = {
        **body,
        "env_digest": _task_env_digest(body),
    }
    return validate_operation_task_env(doc)


def resolve_task_env(
    *,
    base_env: Mapping[str, str],
    task_env_doc: Mapping[str, Any],
    task_id: str,
    executing_runtime_id: str | None,
    qexp_env: Mapping[str, str],
) -> dict[str, str]:
    """Resolve the exact child environment for one Task Attempt.

    Precedence:
    1. Executing machine's restored agent env (``base_env``).
    2. Captured curated 15-key submit-time env per ``inherit_mode`` and
       ``is_same_machine``.
    3. Explicit user env (``-e``, Manifest ``env:``, leading ``KEY=VAL``).
    4. qexp-owned env (``CUDA_VISIBLE_DEVICES``, ``QEXP_*``) applied last.
    """
    validated = validate_operation_task_env(task_env_doc)
    task_entry = next((item for item in validated["tasks"] if item["task_id"] == task_id), None)
    if task_entry is None:
        raise TaskEnvError(f"operation.task_env has no entry for Task {task_id!r}.")

    submitting_runtime_id = validated["submitting_runtime_id"]
    exec_runtime_id = _validate_runtime_id(executing_runtime_id, "executing_runtime_id")
    is_same_machine = bool(submitting_runtime_id and exec_runtime_id and submitting_runtime_id == exec_runtime_id)

    child_env = dict(base_env)
    inherit_mode = task_entry["inherit_mode"]
    captured_present = validated["captured_present"]
    captured_unset = set(validated["captured_unset"])

    if inherit_mode == "local" or (inherit_mode == "auto" and is_same_machine):
        for key in CURATED_ENV_KEYS:
            if key in captured_present:
                child_env[key] = captured_present[key]
            elif key in captured_unset and key != "PATH":
                child_env.pop(key, None)
    elif inherit_mode == "auto":
        # Cross-machine spillover: apply portable runtime keys present at submit
        # time without popping remote host defaults, and keep remote toolchains.
        for key in PORTABLE_ENV_KEYS:
            if key in captured_present:
                child_env[key] = captured_present[key]

    for key, value in task_entry["explicit_env"].items():
        child_env[key] = value

    for key, value in qexp_env.items():
        child_env[key] = value

    return child_env


__all__ = [
    "CURATED_ENV_KEYS",
    "ENV_KEY_PATTERN",
    "INHERIT_MODES",
    "MAX_ENV_KEYS",
    "MAX_ENV_TOTAL_BYTES",
    "MAX_ENV_VALUE_BYTES",
    "PORTABLE_ENV_KEYS",
    "QEXP_GUARDIAN_TARGET_PYTHONFAULTHANDLER",
    "QEXP_GUARDIAN_TARGET_PYTHONPATH",
    "QEXP_GUARDIAN_TARGET_UNSET",
    "TASK_ENV_VERSION",
    "TOOLCHAIN_ENV_KEYS",
    "TaskEnvError",
    "build_operation_task_env",
    "capture_submission_env",
    "extract_leading_env_and_command",
    "is_reserved_env_key",
    "parse_cli_env_assignment",
    "resolve_task_env",
    "secret_like_env_keys",
    "validate_env_key",
    "validate_env_value",
    "validate_explicit_env",
    "validate_inherit_mode",
    "validate_operation_task_env",
]
