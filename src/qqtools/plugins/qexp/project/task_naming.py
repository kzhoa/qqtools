"""Pure bounded Task name normalization and CLI command derivation.

Leaf module: depends only on stdlib and ``..kernel``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from ..kernel import ProtocolBounds, ValidationError, require_bounded_utf8

MAX_TASK_NAME_LENGTH: Final[int] = 64

_UNSAFE_NAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+", re.ASCII)
_PYTHON_EXECUTABLES = re.compile(r"^python(\d+(\.\d+)?)?(\.exe)?$")
_SHELL_EXECUTABLES = frozenset({"bash", "sh", "zsh", "dash", "fish"})
_SCRIPT_SUFFIXES = frozenset({".py", ".sh", ".bash", ".zsh", ".rb", ".pl", ".js", ".ts", ".mjs", ".jl", ".r"})

_ENV_VALUE_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})
_NICE_VALUE_FLAGS = frozenset({"-n", "--adjustment"})
_TIMEOUT_FLAGS = frozenset({"-s", "--signal", "-k", "--kill-after"})
_ENV_RUNNERS = frozenset({"uv", "poetry", "pdm", "conda", "micromamba", "mamba"})
_DIST_LAUNCHERS = frozenset({"torchrun", "deepspeed", "mpirun", "mpiexec", "srun"})
_DIST_VALUE_FLAGS = frozenset(
    {
        "-n",
        "-N",
        "-np",
        "-c",
        "-t",
        "-p",
        "--nnodes",
        "--nproc-per-node",
        "--nproc_per_node",
        "--node-rank",
        "--node_rank",
        "--master-addr",
        "--master_addr",
        "--master-port",
        "--master_port",
        "--rdzv-id",
        "--rdzv_id",
        "--rdzv-backend",
        "--rdzv_backend",
        "--rdzv-endpoint",
        "--rdzv_endpoint",
        "--config_file",
        "--config-file",
        "--num_processes",
        "--num-processes",
        "--num_machines",
        "--num-machines",
        "--machine_rank",
        "--machine-rank",
        "--main_process_ip",
        "--main-process-ip",
        "--main_process_port",
        "--main-process-port",
        "--num_gpus",
        "--num_nodes",
        "--hostfile",
        "--include",
        "--exclude",
        "--gpus",
        "--gpus-per-node",
        "--cpus-per-task",
        "--gres",
        "--partition",
        "--ntasks",
    }
)
_RUNNER_VALUE_FLAGS = frozenset({"-n", "--name", "-p", "--prefix", "--directory", "--project", "--python", "-C"})
_PYTHON_VALUE_FLAGS = frozenset({"-W", "-X", "-Q"})
_DIST_SPECIAL_FLAGS = frozenset({"-m"})
_PYTHON_SPECIAL_FLAGS = frozenset({"-m", "-c"})
_SHELL_SPECIAL_FLAGS = frozenset({"-c", "-lc"})
_GENERIC_CONFIG_NAMES = frozenset({"config", "default"})
_GENERIC_CONFIG_DIRS = frozenset({"", ".", "..", "configs", "config", "cfgs", "conf"})


def _sanitize_name(raw: str) -> str:
    return _UNSAFE_NAME_CHARS_RE.sub("-", raw.strip()).strip("-.")[:MAX_TASK_NAME_LENGTH].strip("-.")


def normalize_task_name(name: str) -> str:
    """Normalize ``name`` into a bounded, ASCII-safe Task label (``1..64`` chars).

    Raises ``ValidationError`` if ``name`` is not a valid UTF-8 string or collapses
    to an empty label after sanitization.
    """
    validated = require_bounded_utf8(
        name,
        "task_name",
        max_bytes=ProtocolBounds.MAX_PATH_BYTES,
        allow_empty=False,
        reject_control=False,
    )
    bounded = _sanitize_name(validated)
    if not bounded:
        raise ValidationError("invalid_task_name", f"Task name collapses to empty after sanitization: {name!r}.")
    return bounded


def _sanitize_or_fallback(raw: str, fallback: str) -> str:
    return _sanitize_name(raw) or fallback


def _base_name(token: str) -> str:
    return Path(token).name.lower()


def _consume_flags(
    tokens: list[str],
    idx: int,
    value_flags: frozenset[str],
    *,
    stop_flags: frozenset[str] = frozenset(),
) -> int:
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in stop_flags:
            return idx
        if tok == "--":
            return idx + 1
        if not tok.startswith("-") or tok == "-":
            break
        if "=" in tok:
            idx += 1
            continue
        if tok in value_flags and idx + 1 < len(tokens):
            idx += 2
            continue
        idx += 1
    return idx


def _extract_config_stem(tokens: Sequence[str], start: int, fallback: str) -> str | None:
    """Extract a descriptive config filename stem from trailing CLI flags."""
    idx = start
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            break
        raw_val: str | None = None
        if tok in {"-c", "--config", "--config-file", "--config_file"}:
            if idx + 1 < len(tokens):
                candidate = tokens[idx + 1]
                if candidate and not candidate.startswith("-"):
                    raw_val = candidate
            idx += 2
        elif tok.startswith(("--config=", "--config-file=", "--config_file=")):
            raw_val = tok.split("=", 1)[1]
            idx += 1
        else:
            idx += 1
            continue
        if not raw_val:
            continue
        cfg_path = Path(raw_val)
        stem = cfg_path.stem or cfg_path.name
        if stem.lower() in _GENERIC_CONFIG_NAMES and cfg_path.parent.name.lower() not in _GENERIC_CONFIG_DIRS:
            stem = cfg_path.parent.name
        cleaned = _sanitize_name(stem)
        if cleaned and cleaned != fallback:
            return cleaned
    return None


def _combine_entrypoint_and_config(entrypoint: str, tokens: Sequence[str], config_start: int, fallback: str) -> str:
    base = _sanitize_or_fallback(entrypoint, fallback)
    cfg = _extract_config_stem(tokens, config_start, fallback)
    if cfg and cfg != base and not base.endswith(f"-{cfg}") and not base.endswith(f"_{cfg}"):
        return _sanitize_or_fallback(f"{base}-{cfg}", fallback)
    return base


def derive_task_name(
    command: Sequence[str] | None = None,
    *,
    explicit_name: str | None = None,
    fallback_prefix: str = "task",
) -> str:
    """Derive a concise, bounded, safe Task name from an explicit label or command argv."""
    fallback = normalize_task_name(fallback_prefix)
    if explicit_name is not None:
        return normalize_task_name(explicit_name)

    if command is None:
        return fallback
    if isinstance(command, (str, bytes, bytearray)) or not isinstance(command, Sequence):
        raise ValidationError(
            "invalid_command",
            f"command must be a sequence of strings or None, got {type(command).__name__}.",
        )
    tokens: list[str] = []
    for idx, item in enumerate(command):
        if type(item) is not str:
            raise ValidationError(
                "invalid_command",
                f"command[{idx}] must be str, got {type(item).__name__}.",
            )
        if item:
            tokens.append(item)
    if not tokens:
        return fallback

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if "=" in tok and not tok.startswith(("/", ".", "-")):
            key, _, _ = tok.partition("=")
            if key and key.replace("_", "").isalnum():
                idx += 1
                continue
        name = _base_name(tok)
        if name == "env":
            idx = _consume_flags(tokens, idx + 1, _ENV_VALUE_FLAGS)
            continue
        if name in {"nohup", "time", "setsid"}:
            idx += 1
            continue
        if name == "nice":
            idx = _consume_flags(tokens, idx + 1, _NICE_VALUE_FLAGS)
            continue
        if name == "stdbuf":
            idx = _consume_flags(tokens, idx + 1, frozenset({"-i", "-o", "-e"}))
            continue
        if name == "timeout":
            idx = _consume_flags(tokens, idx + 1, _TIMEOUT_FLAGS)
            if idx < len(tokens):
                idx += 1
            continue
        if name in _ENV_RUNNERS:
            idx = _consume_flags(tokens, idx + 1, _RUNNER_VALUE_FLAGS)
            if idx < len(tokens) and tokens[idx] == "run":
                idx = _consume_flags(tokens, idx + 1, _RUNNER_VALUE_FLAGS)
            continue
        if name == "accelerate":
            idx = _consume_flags(tokens, idx + 1, _DIST_VALUE_FLAGS)
            if idx < len(tokens) and tokens[idx] == "launch":
                idx = _consume_flags(tokens, idx + 1, _DIST_VALUE_FLAGS)
            continue
        if name in _DIST_LAUNCHERS:
            idx = _consume_flags(tokens, idx + 1, _DIST_VALUE_FLAGS, stop_flags=_DIST_SPECIAL_FLAGS)
            if idx + 1 < len(tokens) and tokens[idx] == "-m":
                mod = tokens[idx + 1]
                if mod in {"torch.distributed.launch", "torch.distributed.run"}:
                    idx += 2
                    continue
                return _combine_entrypoint_and_config(mod.split(".")[-1], tokens, idx + 2, fallback)
            continue
        if _PYTHON_EXECUTABLES.fullmatch(name) is not None:
            idx = _consume_flags(tokens, idx + 1, _PYTHON_VALUE_FLAGS, stop_flags=_PYTHON_SPECIAL_FLAGS)
            while idx < len(tokens):
                opt = tokens[idx]
                if opt == "-m" and idx + 1 < len(tokens):
                    mod = tokens[idx + 1]
                    if mod in {"torch.distributed.launch", "torch.distributed.run"}:
                        idx = _consume_flags(tokens, idx + 2, _DIST_VALUE_FLAGS)
                        break
                    return _combine_entrypoint_and_config(mod.split(".")[-1], tokens, idx + 2, fallback)
                if opt == "-c":
                    return "python_inline"
                if opt.startswith("-") and opt != "-":
                    idx += 1
                    continue
                break
            else:
                return "python"
            if idx < len(tokens) and tokens[idx - 2 : idx - 1] != ["-m"]:
                break
            continue
        if name in _SHELL_EXECUTABLES:
            idx = _consume_flags(
                tokens,
                idx + 1,
                frozenset({"-o", "+o"}),
                stop_flags=_SHELL_SPECIAL_FLAGS,
            )
            if idx < len(tokens) and tokens[idx] in {"-c", "-lc"}:
                return "shell_inline"
            continue
        break

    if idx >= len(tokens):
        return fallback

    target = tokens[idx]
    path = Path(target)
    if path.suffix.lower() in _SCRIPT_SUFFIXES or "/" in target or "\\" in target:
        stem = path.stem or path.name
    else:
        stem = path.name
    return _combine_entrypoint_and_config(stem, tokens, idx + 1, fallback)


__all__ = (
    "MAX_TASK_NAME_LENGTH",
    "derive_task_name",
    "normalize_task_name",
)
