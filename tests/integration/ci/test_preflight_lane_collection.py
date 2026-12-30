"""Multiplicity-preserving pytest collection equivalence proof for parallel preflight unit lanes."""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.ci import run_preflight

ROOT = Path(__file__).resolve().parents[3]


def _strip_xdist_and_quiet(pytest_cmd: tuple[str, ...]) -> list[str]:
    """Derive a deterministic single-process ``--collect-only`` argv from a runner pytest command."""
    assert pytest_cmd[1:3] == ("-m", "pytest"), f"unexpected pytest command: {pytest_cmd!r}"
    args = list(pytest_cmd[3:])
    cleaned: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in {"-n", "--numprocesses", "--dist"}:
            idx += 2
            continue
        if tok in {"-q", "--quiet"} or tok.startswith(("--numprocesses=", "--dist=")):
            idx += 1
            continue
        cleaned.append(tok)
        idx += 1
    return [sys.executable, "-m", "pytest", *cleaned, "--collect-only", "-q"]


def _collect_nodeid_counter(pytest_cmd: tuple[str, ...]) -> Counter[str]:
    argv = _strip_xdist_and_quiet(pytest_cmd)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"collection failed for {argv!r}:\n{result.stdout}\n{result.stderr}"
    nodeids = [line.strip() for line in result.stdout.splitlines() if "::" in line and not line.startswith("=")]
    assert nodeids, f"no nodeids collected for {argv!r}:\n{result.stdout}"
    return Counter(nodeids)


def test_parallel_preflight_unit_lanes_partition_tests_unit_with_exact_multiplicity() -> None:
    """Prove qexp-unit + core-ml non-torch + unit/torch == tests/unit with zero drops or duplicates."""
    qexp_unit_cmds = run_preflight._commands("feature", None, None, None, lane="qexp-unit")
    core_ml_cmds = run_preflight._commands("feature", None, None, None, lane="core-ml")
    all_cmds = run_preflight._commands("feature", None, None, None, lane="all")

    qexp_unit_cmd = next(cmd for cmd in qexp_unit_cmds if "tests/unit/qexp" in cmd)
    core_unit_cmd = next(cmd for cmd in core_ml_cmds if "tests/unit" in cmd)
    core_torch_cmd = next(cmd for cmd in core_ml_cmds if "tests/unit/torch" in cmd)
    all_unit_non_torch_cmd = next(cmd for cmd in all_cmds if "tests/unit" in cmd)
    all_unit_torch_cmd = next(cmd for cmd in all_cmds if "tests/unit/torch" in cmd)

    qexp_counts = _collect_nodeid_counter(qexp_unit_cmd)
    core_unit_counts = _collect_nodeid_counter(core_unit_cmd)
    core_torch_counts = _collect_nodeid_counter(core_torch_cmd)
    independent_full_unit_counts = _collect_nodeid_counter((sys.executable, "-m", "pytest", "tests/unit"))
    all_lane_counts = _collect_nodeid_counter(all_unit_non_torch_cmd) + _collect_nodeid_counter(all_unit_torch_cmd)

    # Disjointness across all three unit invocations
    assert not (set(qexp_counts) & set(core_unit_counts))
    assert not (set(qexp_counts) & set(core_torch_counts))
    assert not (set(core_unit_counts) & set(core_torch_counts))

    # Exact multiset equality against both unfiltered tests/unit and default --lane all
    assert qexp_counts + core_unit_counts + core_torch_counts == independent_full_unit_counts
    assert all_lane_counts == independent_full_unit_counts

    # Relocated torch/qpipeline bridge tests live once in core-ml, never in qexp-unit;
    # Part B pure qexp parser test remains once in qexp-unit.
    bridge_prefix = "tests/unit/plugins/qpipeline/runner/test_qexp_progress_pull_bridge.py::"
    for name in (
        "test_a2_27_qpipeline_validation_progress_visible_to_pull",
        "test_r2_34_part_a_eval_runner_emits_explicit_stage_for_pull_log",
    ):
        nodeid = bridge_prefix + name
        assert core_unit_counts[nodeid] == 1
        assert qexp_counts[nodeid] == 0

    part_b = (
        "tests/unit/qexp/test_audit_r2_notify_progress.py::"
        "test_r2_34_part_b_early_stop_preserves_observed_counters_and_clears_validation_stage"
    )
    assert qexp_counts[part_b] == 1
    assert core_unit_counts[part_b] == 0
