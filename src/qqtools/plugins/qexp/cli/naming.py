"""Pure Task name derivation for `qexp run`."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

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


def _base_name(token: str) -> str:
    return Path(token).name.lower()


def _sanitize_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip("-.")
    if not cleaned:
        return "task"
    return cleaned[:64]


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


def derive_task_name(
    command: Sequence[str] | None = None,
    *,
    manifest_path: Path | None = None,
) -> str:
    """Derive a concise readable Task name from command argv or manifest path."""
    tokens = [str(item) for item in (command or ()) if str(item)]
    if not tokens:
        if manifest_path is not None:
            return _sanitize_name(manifest_path.stem)
        return "task"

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
                return _sanitize_name(mod.split(".")[-1])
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
                    return _sanitize_name(mod.split(".")[-1])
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
        if manifest_path is not None:
            return _sanitize_name(manifest_path.stem)
        return "task"

    target = tokens[idx]
    path = Path(target)
    if path.suffix.lower() in _SCRIPT_SUFFIXES or "/" in target or "\\" in target:
        stem = path.stem or path.name
    else:
        stem = path.name
    return _sanitize_name(stem)


__all__ = ["derive_task_name"]
