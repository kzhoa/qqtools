"""Regression tests for Wave R3 CLI safety, agent_version, filters, and 12+ Handler-to-View renders."""

from __future__ import annotations

import pytest

from qqtools.plugins.qexp.agent.daemon import AgentDaemonConfig
from qqtools.plugins.qexp.app.cli.dispatch import is_pure_read_only
from qqtools.plugins.qexp.app.cli.output import CliOutput, OutputKind, RenderContext, render
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.cli.spec import get_command_spec
from qqtools.plugins.qexp.app.commands.models import BatchMutationItem, BatchMutationResult, ConfigUpdateResult
from qqtools.version import __version__


def _ctx(*, details: bool = False) -> RenderContext:
    return RenderContext(color=False, unicode=False, terminal_width=100, details=details)


def test_agent_daemon_config_defaults_to_package_version(tmp_path) -> None:
    """P0-15: AgentDaemonConfig.agent_version defaults to qqtools.__version__ (never hardcoded '2.0.0')."""
    cfg = AgentDaemonConfig(runtime_root=tmp_path)
    assert cfg.agent_version == __version__


@pytest.mark.parametrize(
    "argv",
    [
        ["task", "move", "000000000001", "--front", "--dry-run"],
        ["task", "pause", "000000000001", "--dry-run"],
        ["task", "resume", "000000000001", "--dry-run"],
        ["task", "placement", "set", "000000000001", "--group-pool", "--dry-run"],
    ],
)
def test_task_queue_controls_dry_run_marked_pure_read_only(argv: list[str]) -> None:
    """P0-14: task {move,pause,resume,placement set} --dry-run are enforced pure read-only."""
    parser = build_parser()
    args = parser.parse_args(argv)
    spec = get_command_spec(args)
    assert spec is not None
    assert is_pure_read_only(spec, args) is True


def test_all_wave_r3_handler_to_view_human_outputs_no_longer_unknown() -> None:
    """P0-18: All 12+ previously mismatched Handler->View pairs render meaningful human output."""
    ctx = _ctx()

    # 1. gpus <spec> (ConfigUpdateResult)
    out_gpus = render(
        CliOutput(
            OutputKind.GPU_POLICY,
            ConfigUpdateResult(scope="machine", key="gpu_policy", new_value={"mode": "explicit", "gpu_ids": [0, 1]}),
        ),
        ctx,
    )
    assert "unknown" not in out_gpus.lower()
    assert "0,1" in out_gpus

    # 2. cpus <N> (ConfigUpdateResult)
    out_cpus = render(
        CliOutput(
            OutputKind.CPU_LANE,
            ConfigUpdateResult(scope="machine", key="cpu_lane", new_value={"capacity": 4}),
        ),
        ctx,
    )
    assert "unknown" not in out_cpus.lower()
    assert "4" in out_cpus

    # 3. agent config idle-job show & set
    out_idle_show = render(
        CliOutput(
            OutputKind.IDLE_JOB,
            {
                "config": {
                    "enabled": True,
                    "command": ["python", "idle.py"],
                    "gpu_ids": [0, 1],
                    "idle_delay_seconds": 60,
                }
            },
        ),
        ctx,
    )
    assert "unknown" not in out_idle_show.lower()
    assert "python idle.py" in out_idle_show

    # 4. agent name --set-to
    out_name = render(
        CliOutput(
            OutputKind.AGENT_CONFIG,
            ConfigUpdateResult(scope="machine", key="machine_name", previous_value="old", new_value="gpu-box"),
        ),
        ctx,
    )
    assert "gpu-box" in out_name
    assert "Status: -" not in out_name

    # 5. task {move,pause,resume,placement,gather,ungather} BatchMutationResult
    batch = BatchMutationResult(
        operation="pause",
        requested_count=1,
        items=(BatchMutationItem(task_id="000000000001", status="dry_run", message="Would apply pause (dry-run)."),),
        applied_count=1,
        skipped_count=0,
        failed_count=0,
    )
    out_tqc = render(CliOutput(OutputKind.TASK_QUEUE_CONTROL, batch), ctx)
    assert "unknown" not in out_tqc.lower()
    assert "000000000001" in out_tqc
    assert "dry run" in out_tqc.lower()

    # 6. task dependencies {show,add,remove,replace}
    out_deps = render(
        CliOutput(
            OutputKind.DEPENDENCIES,
            {
                "task_id": "000000000002",
                "depends_on_task_ids": ["000000000001", "000000000003"],
                "previous_depends_on_task_ids": ["000000000001"],
            },
        ),
        ctx,
    )
    assert "No dependencies." not in out_deps
    assert "000000000001" in out_deps and "000000000003" in out_deps
    assert "Added: 000000000003" in out_deps

    # 7. project {enable,disable,remove,drain} & admin {retire,rebind} nested envelopes
    out_rebind = render(
        CliOutput(
            OutputKind.PROJECT_OPERATION,
            {
                "action": "rebind",
                "result": {
                    "status": "confirmation_required",
                    "shared_root": "/proj/.qexp",
                    "machine_name": "box1",
                    "operation_id": "op-rebind-1",
                    "expected": "tok-confirm-123",
                },
            },
        ),
        ctx,
    )
    assert "op-rebind-1" in out_rebind
    assert "tok-confirm-123" in out_rebind

    # 8. admin check --identity (issues list)
    out_id = render(
        CliOutput(
            OutputKind.MACHINE_IDENTITY_DIAGNOSIS,
            {"status": "degraded", "runtime_root": "/rt", "issues": ["runtime_id mismatch detected"]},
        ),
        ctx,
    )
    assert "runtime_id mismatch detected" in out_id

    # 9. admin clean --dry-run (lists eligible candidates even with prepared_obligations=[])
    out_clean = render(
        CliOutput(
            OutputKind.CLEAN,
            {
                "dry_run": True,
                "shared_root": "/proj/.qexp",
                "candidates": ["000000000001", "000000000002"],
                "prepared_obligations": [],
            },
        ),
        ctx,
    )
    assert "000000000001" in out_clean and "000000000002" in out_clean

    # 10. admin unstick
    out_unstick = render(
        CliOutput(
            OutputKind.TASK_RECOVER_PRELAUNCH,
            {
                "action": "commit_terminal",
                "task_id": "000000000001",
                "attempt_id": "000000000001-attempt-1",
                "outcome": "committed",
            },
        ),
        ctx,
    )
    assert "unknown" not in out_unstick.lower()
    assert "commit_terminal" in out_unstick and "committed" in out_unstick

    # 11. group worker {set,drain,resume,remove} with worker_set mapping
    out_gw = render(
        CliOutput(
            OutputKind.GROUP_WORKER_CHANGE,
            {
                "name": "exp-a",
                "rev": 3,
                "worker_set": {"box1": {"state": "active", "scheduling_role": "primary", "gpu_limit_gpus": 2}},
            },
        ),
        ctx,
    )
    assert "exp-a" in out_gw and "box1" in out_gw and "gpu_limit=2" in out_gw

    # 12. group cancel (applied > 0 with empty items must NOT print 'No tasks matched.')
    out_gc = render(
        CliOutput(
            OutputKind.GROUP_CANCEL,
            {"group_name": "exp-a", "applied_count": 3, "skipped_count": 0, "failed_count": 0, "items": []},
        ),
        ctx,
    )
    assert "exp-a" in out_gc
    assert "3 applied" in out_gc
    assert "No tasks matched." not in out_gc

    # 13. agent diagnostics repair
    out_diag_rep = render(
        CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, {"dry_run": True, "active": [{"code": "f1"}]}),
        ctx,
    )
    assert "No diagnostic entries." not in out_diag_rep
    assert "Active diagnostic entries: 1" in out_diag_rep
