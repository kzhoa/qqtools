"""Resolve adaptive pytest-xdist worker counts for host and container runs."""

from __future__ import annotations

import math
import os
from pathlib import Path, PurePosixPath


def _parse_positive_int(raw: str, *, label: str) -> int:
    stripped = raw.strip()
    if not stripped or not stripped.isascii() or not stripped.isdigit():
        raise ValueError(f"{label} must be a positive integer, got {raw!r}")
    value = int(stripped)
    if value < 1:
        raise ValueError(f"{label} must be a positive integer, got {raw!r}")
    return value


def _affinity_cpus() -> int:
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count() or 1
    return max(1, affinity)


def _ancestor_dirs(root: Path, rel_path: str) -> list[Path]:
    rel = PurePosixPath(rel_path.strip())
    dirs = [root]
    current = root
    for part in rel.parts:
        if part in ("", "/", ".", ".."):
            continue
        current = current / part
        dirs.append(current)
    return dirs


def _read_cgroup_v2_ratios(root: Path, rel_path: str) -> list[float]:
    ratios: list[float] = []
    for directory in _ancestor_dirs(root, rel_path):
        try:
            text = (directory / "cpu.max").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        parts = text.split()
        if len(parts) != 2 or parts[0] == "max":
            continue
        try:
            quota = int(parts[0])
            period = int(parts[1])
        except ValueError:
            continue
        if quota > 0 and period > 0:
            ratios.append(quota / period)
    return ratios


def _read_cgroup_v1_ratios(root: Path, rel_path: str) -> list[float]:
    ratios: list[float] = []
    for directory in _ancestor_dirs(root, rel_path):
        try:
            quota = int((directory / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
            period = int((directory / "cpu.cfs_period_us").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if quota > 0 and period > 0:
            ratios.append(quota / period)
    return ratios


def _cgroup_quota_cpus(
    *,
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_v2_root: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_roots: tuple[Path, ...] = (Path("/sys/fs/cgroup/cpu"), Path("/sys/fs/cgroup/cpu,cpuacct")),
) -> int | None:
    try:
        lines = proc_cgroup_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    ratios: list[float] = []
    v1_root = next((candidate for candidate in cgroup_v1_roots if candidate.is_dir()), None)
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy_id, controllers, rel_path = parts
        if hierarchy_id == "0" and controllers == "":
            if cgroup_v2_root.is_dir():
                ratios.extend(_read_cgroup_v2_ratios(cgroup_v2_root, rel_path))
        elif "cpu" in controllers.split(",") and v1_root is not None:
            ratios.extend(_read_cgroup_v1_ratios(v1_root, rel_path))
    if not ratios:
        return None
    return max(1, math.floor(min(ratios)))


def resolve_worker_count(
    *,
    cap: int,
    env_var: str = "QQTOOLS_TEST_WORKERS",
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_v2_root: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_roots: tuple[Path, ...] = (Path("/sys/fs/cgroup/cpu"), Path("/sys/fs/cgroup/cpu,cpuacct")),
) -> int:
    """Resolve an adaptive worker count bounded by CPU affinity, cgroup quotas, and ``cap``."""
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError(f"cap must be a positive integer, got {cap!r}")
    raw_override = os.environ.get(env_var)
    if raw_override is not None:
        return _parse_positive_int(raw_override, label=env_var)
    avail = _affinity_cpus()
    quota_cpus = _cgroup_quota_cpus(
        proc_cgroup_path=proc_cgroup_path,
        cgroup_v2_root=cgroup_v2_root,
        cgroup_v1_roots=cgroup_v1_roots,
    )
    if quota_cpus is not None:
        avail = min(avail, quota_cpus)
    return max(1, min(avail, cap))


def xdist_args(workers: int, *, dist: str) -> tuple[str, ...]:
    """Return pytest-xdist flags, omitting ``-n`` and ``--dist`` in serial mode."""
    if workers <= 1:
        return ()
    return ("-n", str(workers), "--dist", dist)
