"""Pure unit tests for ``views_task``, ``views_queue``, and ``views_health`` renderers (zero ``subprocess``)."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app.cli.output import (
    OUTPUT_CONTRACTS,
    CliOutput,
    OutputKind,
    RenderContext,
    render,
    views_health,
    views_queue,
    views_task,
)
from qqtools.plugins.qexp.app.cli.output.components import display_width, strip_ansi
from qqtools.plugins.qexp.app.commands.models import (
    BatchMutationItem,
    BatchMutationResult,
    MultiWaitResult,
    ProjectResolution,
    SubmissionCommandResult,
    WaitResult,
)
from qqtools.plugins.qexp.app.queries.models import (
    AgentDiagnosticsView,
    AgentStatusView,
    AttemptDetailView,
    AttemptSummaryView,
    DoctorCheckItem,
    GroupListView,
    GroupShowView,
    GroupWorkersView,
    HistoryPageView,
    MachineDetailView,
    MachineDoctorView,
    MachineListView,
    MachineStatusView,
    ObservationMeta,
    PrelaunchObservationView,
    ProgressView,
    ProjectDoctorView,
    PsSummaryView,
    QueueIdleSummary,
    QueueMachineSummary,
    QueueSharedPoolSummary,
    QueueView,
    ReservationsView,
    TaskListView,
    TaskPageView,
    TaskShowView,
    TaskWhyView,
)
from qqtools.plugins.qexp.kernel import ExpectedRevision, ProjectId, ProofVerdict, ReasonRef, Revision, TaskId
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

_LONG_TASK_ID = "lf-stab-2026-experiment-alpha-very-long-copyable-task-id-0123456789abcdef"
_ATTEMPT_ID = "att-0001-unsupervised-claim"
_PROJECT_PATH = "/shared/proj"

_PLAIN = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=120, is_tty=False)
_PLAIN_80 = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=80, is_tty=False)
_TTY_120 = RenderContext(format="human", details=False, color=True, unicode=True, terminal_width=120, is_tty=True)
_TTY_ASCII = RenderContext(format="human", details=False, color=True, unicode=False, terminal_width=120, is_tty=True)
_DETAILS = RenderContext(format="human", details=True, color=False, unicode=True, terminal_width=120, is_tty=False)
_IMPLICIT_PLAIN = RenderContext(
    format="human",
    details=False,
    color=False,
    unicode=True,
    terminal_width=120,
    is_tty=False,
    project_context_implicit=True,
)


def _cov(state: CoverageState = CoverageState.VERIFIED, reason: ReasonRef | None = None) -> CoverageEnvelope:
    verdict = {
        CoverageState.VERIFIED: ProofVerdict.VERIFIED,
        CoverageState.UNVERIFIED: ProofVerdict.UNVERIFIED,
        CoverageState.INCOMPLETE: ProofVerdict.INCOMPLETE,
        CoverageState.PARTIAL: ProofVerdict.INCOMPLETE,
    }[state]
    return CoverageEnvelope(state=state, verdict=verdict, reason=reason)


def _meta(shared_root: str = _PROJECT_PATH, cov: CoverageEnvelope | None = None) -> ObservationMeta:
    return ObservationMeta(
        observed_at="2026-12-22T10:00:00Z",
        project_id="proj-abc",
        shared_root=shared_root,
        machine_name="g3",
        coverage=cov,
    )


def _sample_payloads() -> dict[OutputKind, Any]:
    verified = _cov()
    meta = _meta()
    proj_res = ProjectResolution(
        shared_root=Path(_PROJECT_PATH),
        project_root=Path(_PROJECT_PATH),
        project_id=ProjectId("proj-abc"),
        source="cli",
    )
    attempt = AttemptDetailView(
        attempt_id=_ATTEMPT_ID,
        task_id=_LONG_TASK_ID,
        attempt_number=1,
        phase="running",
        machine_name="g3",
        lane="gpu",
        started_at="2026-12-22T09:50:00Z",
        gpu_ids=(0,),
        fencing_token=42,
        launch_id="launch-xyz-999",
        log_path="/shared/proj/.qexp/logs/t1.log",
    )
    attempt_sum = AttemptSummaryView(
        attempt_id=_ATTEMPT_ID,
        task_id=_LONG_TASK_ID,
        attempt_number=1,
        phase="failed",
        machine_name="g3",
        exit_code=1,
        reason=ReasonRef("execution", "process_absent"),
    )
    progress = ProgressView(
        status="active",
        source="v3_file",
        protocol_version=3,
        overall={"stage": "train", "current": 2, "total": 4, "unit": "epochs"},
        eta_seconds=120.0,
        detail="internal-progress-detail",
    )
    idle_degraded = QueueIdleSummary(
        configured_enabled=True,
        capability_status="degraded",
        training_admission_impact="may_block",
        lease_phase="held",
        resolved_gpu_ids=(0,),
        blocking_reasons=(ReasonRef("agent", "idle_lease_unverified"),),
        detail="Lease heartbeat overdue",
    )
    return {
        # views_task (14)
        OutputKind.SUMMARY: PsSummaryView(
            coverage=verified,
            meta=meta,
            phase_counts={"running": 1, "queued": 1, "blocked": 0, "failed": 1, "succeeded": 3},
            paused_queued_count=1,
            total_tasks=6,
            active_sample=(
                {
                    "task_id": _LONG_TASK_ID,
                    "phase": "running",
                    "name": "mix-c s233",
                    "group": "sweep-a",
                    "requested_gpus": 2,
                    "note": "epoch 2/4",
                    "progress": {
                        "activity": {
                            "stage": "train",
                            "current": 4,
                            "total": 10,
                            "unit": "batch",
                            "message": "Epoch 2/4",
                        },
                        "overall": {
                            "current": 14,
                            "total": 40,
                            "unit": "batch",
                            "label": "Training",
                        },
                        "eta_seconds": 120.0,
                    },
                },
            ),
            recent_failed_sample=(
                {
                    "task_id": "task-failed-full-id-999",
                    "phase": "failed",
                    "name": "crash-run",
                    "requested_gpus": 1,
                    "reason": "exit 1",
                },
            ),
            project_name="proj",
            group_filter="sweep-a",
        ),
        OutputKind.HISTORY: HistoryPageView(
            coverage=verified,
            meta=meta,
            items=(
                {
                    "task_id": _LONG_TASK_ID,
                    "phase": "succeeded",
                    "name": "done-run",
                    "group_name": "sweep-a",
                    "exit_code": 0,
                    "ended_at": "2026-12-22T09:00:00Z",
                },
            ),
            next_cursor="cur-2",
            has_more=True,
            scanned_count=10,
        ),
        OutputKind.TASK_SHOW: TaskShowView(
            coverage=verified,
            meta=meta,
            task_id=_LONG_TASK_ID,
            name="mix-c s233",
            phase="running",
            group_name="sweep-a",
            lane="gpu",
            requested_gpus=2,
            queue_rank=3,
            placement_mode="machines",
            placement_machines=("g3", "g4"),
            created_at="2026-12-22T09:00:00Z",
            phase_changed_at="2026-12-22T09:50:00Z",
            current_attempt=attempt,
            attempt_count=1,
            progress=progress,
            dependencies=("dep-task-alpha-full-id",),
            blocking_dependencies=(),
        ),
        OutputKind.TASK_WATCH: TaskShowView(
            coverage=verified,
            meta=meta,
            task_id=_LONG_TASK_ID,
            name="watch-run",
            phase="running",
            requested_gpus=1,
            current_attempt=attempt,
            attempt_count=1,
            progress=progress,
        ),
        OutputKind.TASK_WHY: TaskWhyView(
            coverage=verified,
            meta=meta,
            task_id=_LONG_TASK_ID,
            phase="failed",
            ready=False,
            summary="Exited with code 1",
            reasons=("Process exited abnormally",),
            blocking_dependencies=("upstream-full-task-id-1",),
            satisfied_dependencies=("upstream-full-task-id-0",),
            group_name="sweep-a",
            group_dispatch_state="active",
            failure_log_tail="Traceback line 1\nRuntimeError: boom",
            last_attempt=attempt_sum,
        ),
        OutputKind.TASK_LIST: TaskListView(
            coverage=verified,
            meta=meta,
            items=(
                {
                    "task_id": _LONG_TASK_ID,
                    "phase": "queued",
                    "name": "list-run",
                    "group_name": "sweep-a",
                    "requested_gpus": 1,
                    "queue_rank": 1,
                    "paused": True,
                },
            ),
            total_matched=1,
            scanned_count=5,
        ),
        OutputKind.TASK_PAGE: TaskPageView(
            coverage=verified,
            meta=meta,
            items=(
                {
                    "task_id": _LONG_TASK_ID,
                    "phase": "queued",
                    "name": "page-run",
                    "requested_gpus": 1,
                },
            ),
            next_cursor="cur-next",
            has_more=True,
            scanned_count=3,
        ),
        OutputKind.TASK_WAIT: WaitResult(
            task_id=_LONG_TASK_ID,
            terminal=True,
            phase="succeeded",
            elapsed_seconds=75.0,
            attempt_id=_ATTEMPT_ID,
            exit_code=0,
            coverage=verified,
            summary="Finished cleanly",
        ),
        OutputKind.TASK_QUEUE_CONTROL: {
            "action": "gather",
            "outcome": "accepted",
            "task_id": _LONG_TASK_ID,
            "worker": "g3",
            "message": "Moved to front",
            "queue_rank": 0,
            "revision": 12,
            "operation_id": "op-queue-secret-1",
            "preserved_placement": "group",
        },
        OutputKind.TASK_RECOVER_PRELAUNCH: PrelaunchObservationView(
            coverage=verified,
            project_id="proj-abc",
            attempt_id=_ATTEMPT_ID,
            status="eligible_for_recovery",
            intent_pending=True,
            launch_aborted_status="absent",
            responsibility_state="expired",
        ),
        OutputKind.DEPENDENCIES: {
            "task_id": _LONG_TASK_ID,
            "action": "show",
            "status": "ok",
            "dependencies": ("dep-full-task-id-1",),
            "blocking_dependencies": ("dep-full-task-id-1",),
            "satisfied_dependencies": ("dep-full-task-id-0",),
            "revision": 7,
        },
        OutputKind.BATCH_MUTATION: BatchMutationResult(
            operation="retry",
            items=(
                BatchMutationItem(
                    task_id=TaskId("0123456789ab"),
                    status="applied",
                    message="Queued for retry",
                    expected_rev=ExpectedRevision(Revision(1)),
                    new_rev=Revision(2),
                ),
            ),
            requested_count=1,
            applied_count=1,
            skipped_count=0,
            failed_count=0,
            summary="All retried",
        ),
        OutputKind.MULTI_WAIT: MultiWaitResult(
            results=(
                WaitResult(
                    task_id=_LONG_TASK_ID,
                    terminal=True,
                    phase="failed",
                    elapsed_seconds=12.0,
                    exit_code=2,
                    summary="Crashed",
                ),
            ),
            all_terminal=True,
            timed_out=False,
            elapsed_seconds=12.0,
            succeeded_count=0,
            failed_count=1,
            cancelled_count=0,
            pending_count=0,
        ),
        OutputKind.SUBMISSION: SubmissionCommandResult(
            mode="command",
            outcome="committed",
            project=proj_res,
            operation_id="op-sub-tier3-999",
            idempotency_key="idem-tier3-888",
            group_name="sweep-a",
            task_ids=(_LONG_TASK_ID,),
            prepared_rev=5,
            activation={"agent_running": True},
        ),
        # views_queue (9)
        OutputKind.QUEUE: QueueView(
            coverage=verified,
            meta=meta,
            machines=(
                QueueMachineSummary(
                    machine_name="g3",
                    registration_status="enabled",
                    capacity_known=True,
                    visible_gpus=(0, 1),
                    usable_gpus=1,
                    free_cpus=8,
                    candidates=({"task_id": _LONG_TASK_ID, "lane": "gpu", "queue_rank": 1, "reason": "waiting_gpus"},),
                ),
            ),
            paused_queued_task_ids=("paused-full-task-id-1",),
            shared_pools=(
                QueueSharedPoolSummary(
                    scope_key="group:sweep-a",
                    owner_key="sweep-a",
                    bucket_name="sweep-a",
                    lane="gpu",
                    width=2,
                    entry_count=1,
                ),
            ),
            waiting_breakdown={"gpu": (_LONG_TASK_ID,)},
            gather_statuses=({"machine_name": "g3", "status": "idle"},),
            gather_recommendations=("Consider gathering sweep-a on g3",),
            idle_summary=idle_degraded,
            file_reads=17,
            task_hydrations=4,
            bytes_read=8192,
        ),
        OutputKind.GROUP_LIST: GroupListView(
            coverage=verified,
            meta=meta,
            groups=({"group_name": "sweep-a", "dispatch_state": "active", "worker_count": 2, "task_count": 4},),
            total_count=1,
        ),
        OutputKind.GROUP_SHOW: GroupShowView(
            coverage=verified,
            meta=meta,
            group_name="sweep-a",
            dispatch_state="active",
            worker_count=2,
            workers=({"machine_name": "g3", "state": "active", "usable_gpus": 2, "free_cpus": 8},),
            active_barriers=1,
            phase_counts={"running": 2, "queued": 1},
            pending_submission=True,
        ),
        OutputKind.GROUP_STATE_CHANGE: {
            "group_name": "sweep-a",
            "action": "pause",
            "dispatch_state": "paused",
            "outcome": "accepted",
            "revision": 9,
            "operation_id": "op-grp-1",
            "message": "Paused dispatch",
        },
        OutputKind.GROUP_RETRY: {
            "group_name": "sweep-a",
            "applied_count": 1,
            "skipped_count": 0,
            "failed_count": 0,
            "operation_id": "op-grp-retry",
            "revision": 10,
            "items": ({"task_id": _LONG_TASK_ID, "status": "applied", "message": "Retried"},),
        },
        OutputKind.GROUP_CANCEL: {
            "group_name": "sweep-a",
            "applied_count": 1,
            "skipped_count": 0,
            "failed_count": 0,
            "operation_id": "op-grp-cancel",
            "revision": 11,
            "items": (
                {
                    "task_id": _LONG_TASK_ID,
                    "status": "applied",
                    "message": "Cancelled",
                    "unsupervised_claim": True,
                    "attempt_id": _ATTEMPT_ID,
                },
            ),
        },
        OutputKind.GROUP_WORKER_CHANGE: {
            "group_name": "sweep-a",
            "action": "drain",
            "outcome": "accepted",
            "revision": 12,
            "total_count": 1,
            "workers": ({"machine_name": "g3", "state": "draining", "status": "ok", "message": "Draining"},),
        },
        OutputKind.GROUP_MACHINES: GroupWorkersView(
            coverage=verified,
            group_name="sweep-a",
            workers=({"machine_name": "g3", "state": "active", "usable_gpus": 2, "free_cpus": 8},),
            total_count=1,
        ),
        OutputKind.GROUP_PROGRESS_POLICY: {
            "live_progress": True,
            "revision": 5,
            "source": "configured",
            "applies_to": "new_submissions",
            "group_identity": {
                "name": "sweep-a",
                "created_at": "2026-12-22T08:00:00Z",
                "creation_operation_id": "op-create-1",
            },
        },
        # views_health (16)
        OutputKind.MACHINES: MachineListView(
            coverage=verified,
            meta=meta,
            machines=(
                {
                    "machine_name": "g3",
                    "registration_status": "enabled",
                    "visible_gpus": (0, 1),
                    "usable_gpus": 2,
                    "free_cpus": 16,
                    "snapshot_age_seconds": 5.0,
                },
            ),
            total_count=1,
        ),
        OutputKind.AGENT_OPERATION: {
            "action": "started",
            "agent_state": "running",
            "pid": 4321,
            "previous_pid": 4000,
            "agent_mode": "daemon",
            "operation_reference": "op-agent-1",
            "message": "Agent ready",
            "next_action": "qexp ps",
        },
        OutputKind.AGENT_STATUS: AgentStatusView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="running",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            progress_evidence_stale=True,
            idle_summary=idle_degraded,
            instance_id="inst-tier3-abc",
            pid=4321,
            boot_id="boot-tier3-xyz",
            process_alive=True,
            sample_seq=99,
            lanes={"gpu": "active"},
            active_fault_count=1,
            overflow_count=2,
        ),
        OutputKind.AGENT_CONFIG: {
            "machine_name": "g3",
            "agent_mode": "daemon",
            "visible_gpus": "0,1",
            "cpu_slots": 16,
            "runtime_root": "/var/lib/qexp/rt",
            "revision": 4,
            "source": "configured",
        },
        OutputKind.AGENT_READINESS: {
            "ready": True,
            "runtime_root": "/var/lib/qexp/rt",
            "projects": ({"project_id": "proj-abc", "state": "ready", "reason": None, "write_eligible": True},),
        },
        OutputKind.IDLE_JOB: idle_degraded,
        OutputKind.SCHEDULER_DIAGNOSTICS: AgentDiagnosticsView(
            coverage=verified,
            runtime_root="/var/lib/qexp/rt",
            mode="active",
            telemetry_coverage="partial",
            summary_health_state="degraded",
            overflow_count=1,
            full_rescan_required=True,
            items=({"scope": "gpu", "state": "degraded", "summary": "Delayed probe"},),
            next_cursor="diag-cur-2",
        ),
        OutputKind.CPU_LANE: {
            "machine_name": "g3",
            "free_slots": 8,
            "reserved_slots": 4,
            "capacity": 12,
            "runtime_root": "/var/lib/qexp/rt",
            "revision": 3,
            "source": "configured",
        },
        OutputKind.GPU_POLICY: {
            "machine_name": "g3",
            "visible_gpu_ids": (0, 1),
            "draining_gpu_ids": (1,),
            "external_vram_policy": "prefer-clean",
            "runtime_root": "/var/lib/qexp/rt",
            "revision": 2,
            "source": "configured",
        },
        OutputKind.MACHINE_IDENTITY_DIAGNOSIS: {
            "status": "degraded",
            "summary": "Hostname changed",
            "runtime_root": "/var/lib/qexp/rt",
            "runtime_id": "rt-tier3-1",
            "expected_machine": "g3",
            "observed_machine": "g3-new",
            "checks": ({"name": "identity", "status": "warn", "summary": "Name mismatch", "detail": "raw detail"},),
        },
        OutputKind.STATUS: MachineStatusView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="running",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            healthy=True,
            machine_name="g3",
            runtime_id="rt-tier3-secret",
            agent_mode="daemon",
            agent_running=True,
            held_gpu_ids=(0,),
            held_cpu_slots=4,
            idle_summary=idle_degraded,
        ),
        OutputKind.MACHINE_SHOW: MachineDetailView(
            coverage=verified,
            meta=meta,
            machine_name="g3",
            registration_status="enabled",
            snapshot_age_seconds=12.0,
            visible_gpus=(0, 1),
            usable_gpus=2,
            free_cpus=8,
            groups=("sweep-a",),
            agent_state={"status": "running"},
            gpu_state={"free": [0, 1]},
        ),
        OutputKind.AGENT_RESERVATIONS: ReservationsView(
            coverage=verified,
            runtime_root="/var/lib/qexp/rt",
            held_gpu_ids=(0,),
            held_cpu_slots=4,
            hot_count=1,
            drain_shared_count=0,
            cleanup_count=0,
            total_entries=1,
            backpressure_active=True,
            capacity_uncertain=False,
            census_complete=True,
            by_project_gpus={"proj-abc": (0,)},
            by_project_cpus={"proj-abc": 4},
        ),
        OutputKind.MACHINE_STATUS: MachineStatusView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="running",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            healthy=True,
            machine_name="g3",
            runtime_id="rt-tier3-secret",
            agent_mode="daemon",
            agent_running=True,
            held_gpu_ids=(0,),
            held_cpu_slots=2,
        ),
        OutputKind.MACHINE_DOCTOR: MachineDoctorView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            healthy=False,
            checks=(
                DoctorCheckItem(
                    name="agent",
                    status="ok",
                    summary="Agent active",
                    detail="pid 4321",
                ),
                DoctorCheckItem(
                    name="mounts",
                    status="fail",
                    summary="Mount stalled",
                    detail="stat timeout",
                    fix_hint="qexp doctor",
                ),
            ),
        ),
        OutputKind.PROJECT_DOCTOR: ProjectDoctorView(
            coverage=verified,
            meta=meta,
            shared_root=_PROJECT_PATH,
            project_id="proj-abc",
            schema_format=7,
            healthy=True,
            checks=(DoctorCheckItem(name="schema", status="ok", summary="Format 7 valid", detail="rev 10"),),
        ),
    }


_VIEW_MODULES = {
    "views_task": views_task,
    "views_queue": views_queue,
    "views_health": views_health,
}


def test_all_39_renderer_contracts_match_registry() -> None:
    expected = {k: v for k, v in OUTPUT_CONTRACTS.items() if v.view_module in _VIEW_MODULES}
    assert len(expected) == 39
    assert len(views_task.RENDERERS) == 14
    assert len(views_queue.RENDERERS) == 9
    assert len(views_health.RENDERERS) == 16
    for kind, contract in expected.items():
        mod = _VIEW_MODULES[contract.view_module]
        assert kind in mod.RENDERERS
        fn = getattr(mod, contract.renderer_name)
        assert callable(fn)
        assert mod.RENDERERS[kind] is fn


def test_owned_files_hygiene_rules() -> None:
    root = Path(__file__).absolute().parents[4]
    targets = [
        root / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli" / "output" / "views_task.py",
        root / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli" / "output" / "views_queue.py",
        root / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli" / "output" / "views_health.py",
    ]
    for py_file in targets:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in {"json", "rich", "fcntl"}
                    assert not alias.name.startswith(("rich.", "qqtools.plugins.qexp.", "qqtools.plugins.qexp"))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert node.module not in {"json", "rich", "fcntl"}
                assert not node.module.startswith(("rich.", "qqtools.plugins.qexp.", "qqtools.plugins.qexp"))
            elif isinstance(node, ast.Attribute) and node.attr == "resolve":
                raise AssertionError(f"{py_file.name}:{node.lineno}: .resolve() forbidden")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "qqtools.plugins.qexp" not in node.value


@pytest.mark.parametrize("kind", sorted(_sample_payloads().keys(), key=lambda k: k.value))
def test_all_39_renderers_modes_and_widths(kind: OutputKind) -> None:
    payload = _sample_payloads()[kind]
    contract = OUTPUT_CONTRACTS[kind]
    renderer = _VIEW_MODULES[contract.view_module].RENDERERS[kind]

    plain = renderer(payload, _PLAIN)
    assert isinstance(plain, str) and plain.strip()
    assert "\x1b[" not in plain

    tty = renderer(payload, _TTY_120)
    assert isinstance(tty, str) and tty.strip()
    assert strip_ansi(tty).strip()

    ascii_out = renderer(payload, _TTY_ASCII)
    assert isinstance(ascii_out, str) and ascii_out.strip()

    narrow = renderer(payload, _PLAIN_80)
    assert isinstance(narrow, str) and narrow.strip()

    details = renderer(payload, _DETAILS)
    assert isinstance(details, str) and details.strip()
    assert "Details" in details


def test_copyable_task_ids_never_truncated_at_80_cols() -> None:
    payloads = _sample_payloads()
    for kind in (
        OutputKind.SUMMARY,
        OutputKind.HISTORY,
        OutputKind.TASK_SHOW,
        OutputKind.TASK_WHY,
        OutputKind.TASK_LIST,
        OutputKind.TASK_PAGE,
        OutputKind.TASK_WAIT,
        OutputKind.MULTI_WAIT,
        OutputKind.SUBMISSION,
        OutputKind.QUEUE,
        OutputKind.GROUP_RETRY,
        OutputKind.GROUP_CANCEL,
    ):
        contract = OUTPUT_CONTRACTS[kind]
        out = _VIEW_MODULES[contract.view_module].RENDERERS[kind](payloads[kind], _PLAIN_80)
        assert _LONG_TASK_ID in out, f"{kind.value} truncated task ID at 80 cols:\n{out}"
    batch_out = views_task.render_batch_mutation(
        {
            "operation": "retry",
            "applied_count": 1,
            "skipped_count": 0,
            "failed_count": 0,
            "items": ({"task_id": _LONG_TASK_ID, "status": "applied", "message": "Queued"},),
        },
        _PLAIN_80,
    )
    assert _LONG_TASK_ID in batch_out


def test_empty_history_exact_spec_6_2_output() -> None:
    empty_hist = HistoryPageView(
        coverage=_cov(),
        meta=_meta(shared_root="/shared/proj"),
        items=(),
        next_cursor=None,
        has_more=False,
        scanned_count=0,
    )
    out = views_task.render_history(empty_hist, _IMPLICIT_PLAIN)
    assert out == "Project: /shared/proj\nNo completed tasks match this filter.\nNext: qexp ps"

    empty_with_cursor = HistoryPageView(
        coverage=_cov(),
        meta=_meta(shared_root="/shared/proj"),
        items=(),
        next_cursor="cur-more",
        has_more=True,
        scanned_count=2,
    )
    out_cur = views_task.render_history(empty_with_cursor, _IMPLICIT_PLAIN)
    assert "more entries available" in out_cur
    assert "qexp history --cursor cur-more" in out_cur


def test_honest_unverified_and_incomplete_coverage() -> None:
    unv = _cov(CoverageState.UNVERIFIED, ReasonRef("projections", "index_unavailable"))
    inc = _cov(CoverageState.INCOMPLETE, ReasonRef("projections", "pending_writes"))

    ps_unv = views_task.render_summary(
        PsSummaryView(coverage=unv, meta=_meta(cov=unv), phase_counts={}, paused_queued_count=0, total_tasks=0),
        _PLAIN,
    )
    assert "unverified" in ps_unv.lower()
    assert "unverified · (unverified)" not in ps_unv
    assert "—" in ps_unv
    assert "No tasks yet." not in ps_unv
    assert "healthy" not in ps_unv.lower()

    status_unv = views_health.render_status(
        MachineStatusView(
            coverage=unv,
            runtime_root="/var/lib/qexp/rt",
            healthy=True,
            machine_name="g3",
            summary_health_state="healthy",
        ),
        _PLAIN,
    )
    assert "unverified" in status_unv.lower()
    assert "healthy" not in status_unv.lower()

    queue_inc = views_queue.render_queue(
        QueueView(
            coverage=inc,
            machines=(
                QueueMachineSummary(
                    machine_name="g3",
                    registration_status="enabled",
                    capacity_known=False,
                    visible_gpus=(0,),
                ),
            ),
        ),
        _PLAIN,
    )
    assert "(incomplete)" in queue_inc
    assert "—" in queue_inc


def test_cues_stale_unsupervised_version_mismatch_and_idle_job() -> None:
    sub_out = views_task.render_submission(_sample_payloads()[OutputKind.SUBMISSION], _PLAIN)
    assert "op-sub-tier3-999" not in sub_out
    assert "idem-tier3-888" not in sub_out
    sub_details = views_task.render_submission(_sample_payloads()[OutputKind.SUBMISSION], _DETAILS)
    assert "op-sub-tier3-999" in sub_details
    assert "idem-tier3-888" in sub_details

    why_out = views_task.render_task_why(
        {
            "task_id": _LONG_TASK_ID,
            "phase": "running",
            "progress_evidence_stale": True,
            "unsupervised_claim": True,
            "unsupervised_attempt_id": _ATTEMPT_ID,
        },
        _TTY_120,
    )
    plain_why = strip_ansi(why_out)
    assert "›" in plain_why
    assert "Progress evidence is stale" in plain_why
    assert f"qexp cancel {_LONG_TASK_ID} --supersede-attempt {_ATTEMPT_ID}" in plain_why

    agent_out = views_health.render_agent_status(
        {
            "process_alive": True,
            "agent_version": "1.4.6",
            "cli_version": "1.4.7",
            "progress_evidence_stale": True,
            "instance_id": "inst-secret",
            "boot_id": "boot-secret",
        },
        _TTY_120,
    )
    plain_agent = strip_ansi(agent_out)
    assert "● qexp agent v1.4.6" in plain_agent
    assert "› CLI is v1.4.7" in plain_agent
    assert "qexp agent restart" in plain_agent
    assert "Progress evidence is stale" in plain_agent
    assert "inst-secret" not in plain_agent

    idle_disabled = views_health.render_status(
        MachineStatusView(
            coverage=_cov(),
            runtime_root="/var/lib/qexp/rt",
            healthy=True,
            machine_name="g3",
            summary_health_state="healthy",
            idle_summary=QueueIdleSummary(configured_enabled=False, capability_status="disabled"),
        ),
        _PLAIN,
    )
    assert "Idle job" not in idle_disabled

    ps_out = views_task.render_summary(_sample_payloads()[OutputKind.SUMMARY], _IMPLICIT_PLAIN)
    assert ps_out.count("Project: /shared/proj") == 1
    next_lines = [line for line in ps_out.splitlines() if line.startswith("Next: ")]
    assert len(next_lines) <= 2


def test_r1_fixes_real_producer_dtos_and_edge_cases() -> None:
    from qqtools.plugins.qexp.app.queries.models import HintAction, ProjectStatusView, TaskReadinessView
    from qqtools.plugins.qexp.machine.gpu_policy import GpuDiscovery, GpuPolicyView
    from qqtools.plugins.qexp.machine.responsibilities import CpuLanePolicy

    unv = _cov(CoverageState.UNVERIFIED, ReasonRef("projections", "index_unavailable"))

    # P1 #1: SUBMISSION preview reads item_count & activation reads activation_failed
    sub_prev = SubmissionCommandResult(
        mode="file",
        outcome="preview",
        project=ProjectResolution(Path("/shared/proj/.qexp"), Path("/shared/proj"), ProjectId("proj-abc"), "cli"),
        operation_id="op-p1",
        idempotency_key="idem-p1",
        group_name="sweep",
        task_ids=(),
        preview={"item_count": 3, "target_group": "sweep", "position_intent": "front", "semantic_digest": "abc123"},
    )
    prev_out = views_task.render_submission(sub_prev, _PLAIN)
    assert "3 tasks would be submitted" in prev_out
    assert "abc123" not in prev_out
    prev_det = views_task.render_submission(sub_prev, _DETAILS)
    assert "abc123" in prev_det

    sub_act_fail = SubmissionCommandResult(
        mode="command",
        outcome="committed",
        project=ProjectResolution(Path("/shared/proj/.qexp"), Path("/shared/proj"), ProjectId("proj-abc"), "saved"),
        operation_id="op-a1",
        idempotency_key="idem-a1",
        group_name=None,
        task_ids=("0123456789ab",),
        activation={"outcome": "failed", "activation_failed": True, "detail": "daemon refused"},
    )
    act_out = views_task.render_submission(sub_act_fail, _PLAIN)
    assert "activation failed (daemon refused)" in act_out
    assert "qexp agent start" in act_out

    # P1 #2: BatchMutationItem unwraps TaskId/ExpectedRevision/Revision & checks details
    bm = BatchMutationResult(
        operation="cancel",
        items=(
            BatchMutationItem(
                task_id=TaskId("0123456789ab"),
                status="applied",
                message="Cancelled",
                expected_rev=ExpectedRevision(Revision(2)),
                new_rev=Revision(3),
                details={"unsupervised_claim": True, "attempt_id": "att-99"},
            ),
        ),
        requested_count=1,
        applied_count=1,
        skipped_count=0,
        failed_count=0,
    )
    bm_out = views_task.render_batch_mutation(bm, _PLAIN)
    assert "TaskId(" not in bm_out
    assert "0123456789ab" in bm_out
    assert "qexp cancel 0123456789ab --supersede-attempt att-99" in bm_out
    bm_det = views_task.render_batch_mutation(bm, _DETAILS)
    assert "2->3" in bm_det

    # P1 #3: Verified PsSummary shows explicit 0 for absent phase counts; unverified shows —
    ps_ver_zero = views_task.render_summary(
        PsSummaryView(
            coverage=_cov(),
            meta=_meta(),
            phase_counts={"running": 1},
            paused_queued_count=0,
            total_tasks=1,
            recent_terminal_sample=({"task_id": "t-done-1", "phase": "succeeded", "name": "done"},),
        ),
        _PLAIN,
    )
    assert "running 1 · queued 0 · blocked 0 · failed 0" in ps_ver_zero

    ps_idle_with_failed = views_task.render_summary(
        PsSummaryView(
            coverage=_cov(),
            meta=_meta(),
            phase_counts={"failed": 1, "succeeded": 1},
            paused_queued_count=0,
            total_tasks=2,
            recent_failed_sample=({"task_id": "t-fail-1", "phase": "failed", "name": "bad"},),
            recent_terminal_sample=({"task_id": "t-done-1", "phase": "succeeded", "name": "ok"},),
        ),
        _PLAIN,
    )
    assert "Recent completed (1):" in ps_idle_with_failed
    assert "t-done-1" in ps_idle_with_failed

    # P1 #4: History unverified empty + phase_changed_at + no exact total_matched
    hist_unv = views_task.render_history(
        HistoryPageView(coverage=unv, meta=_meta(cov=unv), items=(), next_cursor=None, has_more=False, scanned_count=0),
        _IMPLICIT_PLAIN,
    )
    assert "No completed tasks match this filter." not in hist_unv
    assert "history unavailable" in hist_unv

    hist_row = views_task.render_history(
        HistoryPageView(
            coverage=_cov(),
            meta=_meta(),
            items=(
                {"task_id": "t-hist-1", "phase": "succeeded", "name": "h1", "phase_changed_at": "2026-12-22T11:00:00Z"},
            ),
            total_matched=999,
            scanned_count=1,
        ),
        _DETAILS,
    )
    assert "2026-12-22T11:00:00Z" in hist_row
    assert "Total matched" not in hist_row

    # P1 #3 & #5: TaskShow unavailable observation_state + HintAction cue + no double LED+spinner
    show_unavail = views_task.render_task_show(
        TaskShowView(
            coverage=_cov(),
            task_id="t-unavail-1",
            name="x",
            phase="unknown",
            requested_gpus=0,
            attempt_count=0,
            observation_state="unavailable",
            hints=(HintAction("Cancel unsupervised claim", "qexp cancel t-unavail-1 --supersede-attempt att-1"),),
        ),
        _PLAIN,
    )
    assert "0 GPU" not in show_unavail
    assert "Attempts —" in show_unavail
    assert "qexp cancel t-unavail-1 --supersede-attempt att-1" in show_unavail

    watch_tty = views_task.render_task_watch(
        TaskShowView(coverage=_cov(), task_id="t-watch-1", name="w", phase="running", requested_gpus=1),
        _TTY_120,
    )
    first_plain = strip_ansi(watch_tty.splitlines()[0])
    assert "●" not in first_plain  # spinner replaces LED, never double-prefixed
    assert "t-watch-1" in first_plain

    # Clean project header in default output; source suffix appears in --details
    ps_src_payload = {
        "coverage": _cov(),
        "phase_counts": {},
        "total_tasks": 0,
        "shared_root": "/shared/proj/.qexp",
        "project_source": "saved",
    }
    ps_src = views_task.render_summary(ps_src_payload, _PLAIN)
    assert "Project: /shared/proj" in ps_src
    assert "(saved)" not in ps_src
    assert "/.qexp" not in ps_src
    ps_src_det = views_task.render_summary(ps_src_payload, _DETAILS)
    assert "Project: /shared/proj (~/.qqtools/qexp-machine/cli/saved-context.json)" in ps_src_det

    # Queue visual lane view: humanized reasons, slot bar, carriage, and gather phase
    q_real = views_queue.render_queue(
        QueueView(
            coverage=_cov(),
            machines=(
                QueueMachineSummary(
                    machine_name="g3",
                    registration_status="eligible",
                    capacity_known=True,
                    visible_gpus=(0,),
                    usable_gpus=1,
                    free_cpus=4,
                    candidates=(
                        {
                            "task_id": "t-q-1",
                            "name": "train-a",
                            "group_name": "sweep",
                            "lane": "gpu",
                            "width": 1,
                            "queue_rank": 1,
                            "status": "waiting_capacity",
                            "reasons": ("gpu_busy",),
                        },
                    ),
                ),
            ),
            gather_statuses=({"machine_name": "g3", "phase": "ARMING"},),
        ),
        _PLAIN,
    )
    assert "Machines" in q_real
    assert "g3  [ □ 1/1 unreserved ]  1 waiting" in q_real
    assert "GPU queue (1)  dispatch order (first-fit)" in q_real
    assert "#1  t-q-1  train-a  1G" in q_real
    assert "group sweep · waiting for capacity · GPU busy" in q_real
    assert "Gather: g3: ARMING" in q_real

    diag_real = views_health.render_scheduler_diagnostics(
        AgentDiagnosticsView(
            coverage=_cov(),
            runtime_root="/var/lib/qexp/rt",
            mode="active",
            summary_health_state="degraded",
            items=(
                {
                    "subject_key": "proj:abc",
                    "severity": "fault",
                    "code": "snapshot_overdue",
                    "resolution_reason": "retrying",
                },
            ),
        ),
        _PLAIN,
    )
    assert "proj:abc" in diag_real
    assert "fault" in diag_real

    # P1 #8: render_status with ProjectStatusView + doctor --fix envelope
    psv = ProjectStatusView(
        coverage=_cov(),
        project_id="proj-abc",
        shared_root="/shared/proj/.qexp",
        schema_format=7,
        phase_counts={"running": 2},
        total_tasks=2,
        registered_machines=("g3",),
        mount_qualified=False,
        readiness=(
            TaskReadinessView(
                coverage=_cov(), task_id="t-r-1", found=True, ready=False, phase="queued", reasons=("gpu_busy",)
            ),
        ),
    )
    psv_out = views_health.render_status(psv, _PLAIN)
    assert "running 2 · queued 0 · blocked 0 · failed 0" in psv_out
    assert "Mount unqualified" in psv_out
    assert "qexp admin qualify-mount" in psv_out

    doc_env = views_health.render_project_doctor(
        {
            "doctor": {
                "healthy": True,
                "shared_root": "/shared/proj/.qexp",
                "checks": ({"name": "schema", "status": "ok", "summary": "OK"},),
            },
            "repair": {"repaired": 1, "status": "ok"},
        },
        _PLAIN,
    )
    assert "Project doctor" in doc_env
    assert "Repair" in doc_env
    assert "Repaired" in doc_env

    # P1 #9: CpuLanePolicy & unavailable GpuPolicyView
    cpu_out = views_health.render_cpu_lane(CpuLanePolicy(capacity=6, revision=Revision(4)), _PLAIN)
    assert "healthy" in cpu_out
    assert "capacity 6" in cpu_out
    assert "Revision" not in cpu_out
    cpu_det = views_health.render_cpu_lane(CpuLanePolicy(capacity=6, revision=Revision(4)), _DETAILS)
    assert "Revision" in cpu_det and ": 4" in cpu_det

    gpu_unavail = GpuPolicyView.unavailable(
        GpuDiscovery(status="unavailable", gpu_ids=None, reason="no_nvidia_smi"),
        mode="auto",
        source="unavailable",
        revision=None,
        policy_fingerprint=None,
        reason="nvidia_smi_missing",
        warning_reason="nvidia_smi_missing",
        warning_message="nvidia-smi not found",
    )
    gpu_out = views_health.render_gpu_policy(gpu_unavail, _PLAIN)
    assert "unknown" in gpu_out
    assert "0 visible" not in gpu_out
    assert "Visible none" not in gpu_out
    assert "Visible —" in gpu_out

    # P2 #10: GroupList/GroupWorkers/MachineList real field names
    gl_out = views_queue.render_group_list(
        GroupListView(
            coverage=_cov(),
            groups=(
                {
                    "group_name": "g-a",
                    "dispatch_state": "active",
                    "active_worker_count": 1,
                    "worker_count": 2,
                    "running": 3,
                    "queued": 1,
                },
            ),
            total_count=1,
        ),
        _PLAIN,
    )
    assert "g-a" in gl_out and "1" in gl_out and "3" in gl_out

    gw_out = views_queue.render_group_machines(
        GroupWorkersView(
            coverage=_cov(),
            group_name="g-a",
            workers=({"machine_name": "g3", "state": "active", "scheduling_role": "primary", "gpu_limit_gpus": 2},),
            total_count=1,
        ),
        _PLAIN,
    )
    assert "primary" in gw_out and "2" in gw_out

    ml_out = views_health.render_machines(
        MachineListView(
            coverage=_cov(),
            machines=(
                {
                    "machine_name": "g3",
                    "registration_status": "eligible",
                    "visible_gpus": [0, 1],
                    "usable_gpus": 2,
                    "free_cpus": 8,
                    "last_renewed_at": "2026-12-22T11:00:00Z",
                },
            ),
            total_count=1,
        ),
        _PLAIN,
    )
    assert "2/2" in ml_out and "2026-12-22T11:00:00Z" in ml_out

    # P2 #12: MultiWait derives aggregate coverage honestly from children
    mw_unv = views_task.render_multi_wait(
        MultiWaitResult(
            results=(
                WaitResult(task_id="t-mw-1", terminal=True, phase="succeeded", elapsed_seconds=1.0, coverage=None),
            ),
            all_terminal=True,
            succeeded_count=1,
        ),
        _PLAIN,
    )
    assert "(unverified)" in mw_unv

    # P2 #13: Exact 80-col card cell check for long Task ID
    card_out = views_task.render_task_list(
        TaskListView(
            coverage=_cov(), items=({"task_id": _LONG_TASK_ID, "phase": "queued", "name": "n", "requested_gpus": 1},)
        ),
        _PLAIN_80,
    )
    assert f"Task ID: {_LONG_TASK_ID}" in card_out.splitlines()


def test_r2_polish_render_context_history_filters_version_hint_and_registry() -> None:
    from qqtools.plugins.qexp.app.cli.output import CliOutput, render
    from qqtools.plugins.qexp.app.queries.models import HintAction

    # P1 #1 & #4: RenderContext.project_path / project_source flow into BatchMutation & PsSummary
    ctx_explicit = RenderContext(
        format="human",
        details=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        project_context_implicit=False,
        project_path="/shared/proj",
        project_source="saved context",
    )
    bm = BatchMutationResult(
        operation="retry",
        items=(BatchMutationItem(task_id=TaskId("0123456789ab"), status="skipped", message="Already running"),),
        requested_count=1,
        applied_count=0,
        skipped_count=1,
        failed_count=0,
    )
    bm_out = views_task.render_batch_mutation(bm, ctx_explicit)
    assert "--project /shared/proj" in bm_out

    ps_real = PsSummaryView(coverage=_cov(), phase_counts={}, paused_queued_count=0, total_tasks=0)
    ps_out = views_task.render_summary(ps_real, ctx_explicit)
    assert "Project: /shared/proj" in ps_out
    assert "(saved context)" not in ps_out
    ctx_explicit_det = RenderContext(
        format="human",
        details=True,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        project_context_implicit=False,
        project_path="/shared/proj",
        project_source="saved context",
    )
    assert "Project: /shared/proj (saved context)" in views_task.render_summary(ps_real, ctx_explicit_det)

    # End-to-end registry._import_view_module static wiring
    via_registry = render(CliOutput(kind=OutputKind.SUMMARY, payload=ps_real), ctx_explicit)
    assert via_registry == ps_out

    # P1 #2: Real HistoryPageView preserves phase_filter, group_filter, page_size
    hist_real = HistoryPageView(
        coverage=_cov(),
        meta=_meta(),
        items=(),
        next_cursor="cur-x",
        has_more=True,
        phase_filter="failed",
        group_filter="sweep",
        page_size=10,
    )
    hist_out = views_task.render_history(hist_real, _IMPLICIT_PLAIN)
    assert "qexp history --cursor cur-x --phase failed --group sweep --page-size 10" in hist_out

    # P1 #3: Real version-mismatch producer helper reading instance["agent_version"]
    from types import SimpleNamespace

    from qqtools.plugins.qexp.app.queries.agent_health import _version_mismatch_hints
    from qqtools.version import __version__ as cli_ver

    mismatch_hints = _version_mismatch_hints(SimpleNamespace(instance={"agent_version": "0.9.0"}))
    assert mismatch_hints and mismatch_hints[0].command == "qexp agent restart"
    assert _version_mismatch_hints(SimpleNamespace(instance={"agent_version": cli_ver})) == ()
    assert _version_mismatch_hints(SimpleNamespace(instance={"agent_version": f"v{cli_ver}"})) == ()
    agent_real = AgentStatusView(
        coverage=_cov(),
        runtime_root="/var/lib/qexp/rt",
        process_alive=True,
        summary_health_state="healthy",
        telemetry_coverage="complete",
        hints=mismatch_hints,
    )
    agent_out = views_health.render_agent_status(agent_real, _TTY_120)
    plain_agent = strip_ansi(agent_out)
    assert f"› CLI is v{cli_ver.lstrip('v')}" in plain_agent
    assert "qexp agent restart" in plain_agent

    # P2 #5: MultiWait --details does not print contradictory Coverage: verified + Aggregate coverage: unverified
    mw_det = views_task.render_multi_wait(
        MultiWaitResult(
            results=(
                WaitResult(task_id="t-mw-1", terminal=True, phase="succeeded", elapsed_seconds=1.0, coverage=None),
            ),
            all_terminal=True,
            succeeded_count=1,
        ),
        _DETAILS,
    )
    assert "Coverage: verified" not in mw_det
    assert "Aggregate coverage" not in mw_det
    assert "unverified" in mw_det


def test_visual_polish_queue_lanes_ps_hero_submission_and_why() -> None:
    q_view = QueueView(
        coverage=_cov(),
        meta=_meta(),
        machines=(
            QueueMachineSummary(
                machine_name="gpu-01",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=1,
                free_cpus=8,
                candidates=(
                    {
                        "task_id": "t-second-002",
                        "name": "train-base",
                        "group_name": "sweep",
                        "owner_key": "group.sweep",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 2,
                        "status": "waiting_capacity",
                        "reasons": ("waiting_gpus",),
                    },
                    {
                        "task_id": "t-front-0001",
                        "name": "train-large",
                        "group_name": "sweep",
                        "owner_key": "group.sweep",
                        "lane": "gpu",
                        "width": 2,
                        "queue_rank": 0,
                        "status": "waiting_capacity",
                        "reasons": ("waiting_gpus",),
                    },
                    {
                        "task_id": "t-dep-000003",
                        "name": "eval-ckpt",
                        "group_name": "sweep",
                        "owner_key": "group.sweep",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 3,
                        "status": "dependencies_waiting",
                        "reasons": ("dependencies_waiting",),
                        "blocking_dependencies": ("t-second-002",),
                    },
                    {
                        "task_id": "t-cpu-000004",
                        "name": "prep-data",
                        "owner_key": "any",
                        "lane": "cpu",
                        "width": 2,
                        "queue_rank": 4,
                        "status": "waiting_cpus",
                        "reasons": ("waiting_cpus",),
                    },
                ),
            ),
        ),
    )

    # Wide Unicode compact queue view: top Machines strip + deduplicated rank-ordered GPU queue
    wide = strip_ansi(views_queue.render_queue(q_view, _TTY_120))
    assert "● Queue · queued · 1 machine · 1/2 GPUs unreserved · 4 queued" in wide
    assert "GPU 0" not in wide and "GPU 1" not in wide  # never fabricate per-device occupancy
    assert "Machines" in wide
    assert "gpu-01  [ ■□ 1/2 unreserved ]  2 waiting" in wide
    assert "GPU queue (2)  dispatch order (first-fit)" in wide
    assert wide.index("t-front-0001") < wide.index("t-second-002")
    assert "waiting for GPUs" in wide
    assert "Waiting on dependencies" in wide
    assert "#3  t-dep-000003  eval-ckpt  1G" in wide and "after t-second-002" in wide
    assert "CPU" in wide and "t-cpu-000004" in wide
    assert "Next: qexp why t-front-0001" in wide

    # Incomplete coverage with 0 machines never claims 0 machines / 0 queued / No registered machines
    inc_cov = _cov(CoverageState.INCOMPLETE, ReasonRef("projections", "pending_writes"))
    inc_q = views_queue.render_queue(QueueView(coverage=inc_cov, machines=()), _PLAIN)
    assert "0 machines" not in inc_q and "0 queued" not in inc_q
    assert "No registered machines" not in inc_q
    assert "machine queue state unavailable" in inc_q

    # Multi-machine CPU readiness preserves distinct reasons + blocked dependency distinction
    multi_q = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="worker-a",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1, 2, 3, 4, 5, 6, 7),
                usable_gpus=2,
                free_cpus=8,
                candidates=(
                    {
                        "task_id": "t-cpu-multi1",
                        "name": "cpu-job",
                        "lane": "cpu",
                        "width": 2,
                        "queue_rank": 1,
                        "status": "runnable",
                    },
                    {
                        "task_id": "t-dep-fail01",
                        "name": "downstream",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 2,
                        "status": "dependencies_blocked",
                        "blocking_dependencies": ("t-bad-000001",),
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="worker-b",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                free_cpus=0,
                candidates=(
                    {
                        "task_id": "t-cpu-multi1",
                        "name": "cpu-job",
                        "lane": "cpu",
                        "width": 2,
                        "queue_rank": 1,
                        "status": "waiting_cpus",
                    },
                ),
            ),
        ),
    )
    multi_out = views_queue.render_queue(multi_q, _PLAIN)
    assert "worker-a: ready; worker-b: waiting for CPUs" in multi_out
    assert "blocked by dependencies (t-bad-000001)" in multi_out

    # 8-GPU host at 40 cols stays narrow-safe without overflowing the bar line
    narrow40 = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=40, is_tty=False)
    out40 = views_queue.render_queue(multi_q, narrow40)
    worker_a_line = next(ln for ln in out40.splitlines() if ln.strip().startswith("worker-a"))
    assert len(worker_a_line) <= 40

    # Strict ASCII mode emits ZERO non-ASCII characters across core views
    ascii_ctx = RenderContext(format="human", details=False, color=True, unicode=False, terminal_width=100, is_tty=True)
    ascii_q = strip_ansi(views_queue.render_queue(q_view, ascii_ctx))
    assert "GPU queue (2)  dispatch order (first-fit)" in ascii_q and "◀═" not in ascii_q
    assert "[ #. 1/2 unreserved ]" in ascii_q
    assert all(ord(c) < 128 for c in ascii_q)
    assert all(
        ord(c) < 128 for c in strip_ansi(views_queue.render_queue(QueueView(coverage=inc_cov, machines=()), ascii_ctx))
    )

    # LED rail emitted for queued/cancelled/ok states
    from qqtools.plugins.qexp.app.cli.output.components import StyleContext, status_led

    sty_tty = StyleContext(color=True, unicode=True, width=100, is_tty=True)
    for st in ("queued", "pending", "claimed", "cancelled", "ok", "accepted"):
        assert status_led(st, sty_tty) != ""

    # ps hero uses directory name over raw 16-hex project_id, labels queued accurately, and surfaces stopped agent cue
    ps_queued = views_task.render_summary(
        {
            "coverage": _cov(),
            "shared_root": "/work/vision_bench/.qexp",
            "project_name": "0123456789abcdef",
            "phase_counts": {"running": 0, "queued": 2, "blocked": 0, "failed": 0},
            "total_tasks": 2,
        },
        RenderContext(
            format="human",
            details=False,
            color=True,
            unicode=True,
            terminal_width=100,
            is_tty=True,
            local_agent_running=False,
        ),
    )
    ps_plain = strip_ansi(ps_queued)
    assert "Project: /work/vision_bench" in ps_plain
    assert "/.qexp" not in ps_plain
    assert "● vision_bench · queued · 2 active" in ps_plain
    assert "Local agent is stopped" in ps_plain
    assert "0123456789abcdef" not in ps_plain

    # status omits duplicate unverified · (unverified), renders project verdict, avoids Held GPUs jargon
    unv_cov = _cov(CoverageState.UNVERIFIED, ReasonRef("projections", "telemetry_unavailable"))
    st_out = strip_ansi(
        views_health.render_machine_status(
            {
                "coverage": unv_cov,
                "machine_name": "gpu-01",
                "agent_running": False,
                "healthy": False,
                "project": {"shared_root": "/work/vision_bench/.qexp", "enabled": True},
            },
            _TTY_120,
        )
    )
    assert "● Machine gpu-01 · unverified" in st_out
    assert "(unverified)" not in st_out
    assert "Held GPUs" not in st_out
    assert "● Project /work/vision_bench · enabled" in st_out

    # doctor shows machine name, humanized labels, colored markers, and Next: qexp agent start
    doc_raw = views_health.render_machine_doctor(
        {
            "coverage": unv_cov,
            "healthy": False,
            "checks": (
                {"name": "config", "status": "pass", "summary": "machine=gpu-01, mode=on_demand"},
                {"name": "lifecycle", "status": "pass", "summary": "state=STOPPED"},
                {"name": "local_locks", "status": "warn", "summary": "Missing scheduler.lock"},
            ),
        },
        _TTY_120,
    )
    assert "\x1b[" in doc_raw
    doc_plain = strip_ansi(doc_raw)
    assert "● Machine gpu-01 · unverified · 1 warning" in doc_plain
    assert "Local locks:" in doc_plain
    assert "Next: qexp agent start" in doc_plain

    # Submission committed renders queued (not succeeded)
    sub_out = views_task.render_submission(_sample_payloads()[OutputKind.SUBMISSION], _PLAIN)
    assert "queued" in sub_out and "succeeded" not in sub_out

    # Task why deduplicates blocking reason, suppresses group state active, and points Next to blocking task
    why_out = views_task.render_task_why(
        {
            "task_id": "t-dep-000003",
            "phase": "queued",
            "group_name": "sweep",
            "group_dispatch_state": "active",
            "summary": "Task t-dep-000003 is queued: dependencies_waiting.",
            "reasons": ("dependencies_waiting",),
            "blocking_dependencies": ("t-second-002",),
        },
        _PLAIN,
    )
    assert "Waiting on 1 upstream dependency: t-second-002" in why_out
    assert "Reasons:" not in why_out
    assert "group state active" not in why_out
    assert "Next: qexp why t-second-002" in why_out

    # Show hides Progress: unavailable on 0-attempt queued task and deduplicates identical timestamps
    show_q = views_task.render_task_show(
        {
            "coverage": _cov(),
            "task_id": "t-show-00001",
            "name": "train-a",
            "phase": "queued",
            "requested_gpus": 1,
            "attempt_count": 0,
            "created_at": "2026-12-22T12:00:00Z",
            "phase_changed_at": "2026-12-22T12:00:00Z",
            "progress": {"status": "unavailable"},
        },
        _PLAIN,
    )
    assert "Progress: unavailable" not in show_q
    assert "Updated " not in show_q

    # group list surfaces Next: qexp group show <first_group>
    gl_out = views_queue.render_group_list(
        {"coverage": _cov(), "groups": ({"group_name": "sweep-lr", "dispatch_state": "active"},)},
        _PLAIN,
    )
    assert "Next: qexp group show sweep-lr" in gl_out


def test_all_output_kinds_ascii_fallback_and_queue_narrow_pool_dep_honesty() -> None:
    from qqtools.plugins.qexp.app.cli.output.components import display_width
    from qqtools.plugins.qexp.app.cli.output.registry import CliOutput, render

    # 1. All 61 OutputKinds must emit zero non-ASCII chrome when unicode=False (both default and --details).
    for det in (False, True):
        ascii_ctx = RenderContext(
            format="human", details=det, color=False, unicode=False, terminal_width=80, is_tty=False
        )
        for kind in OutputKind:
            for payload in (
                {},
                {"coverage": {"state": "unverified"}, "machine_name": "worker-a"},
                {
                    "coverage": {"state": "verified"},
                    "machines": [{"machine_name": "gpu-01", "capacity_known": False}],
                    "shared_pools": [
                        {
                            "scope_key": "ready:standalone",
                            "owner_key": "any",
                            "bucket_name": "b1",
                            "lane": "gpu",
                            "width": 1,
                            "entry_count": 3,
                        }
                    ],
                },
            ):
                rendered = render(CliOutput(kind=kind, payload=payload), ascii_ctx)
                assert all(ord(ch) < 128 for ch in rendered), (
                    f"{kind.value} (details={det}) emitted non-ASCII: {rendered!r}"
                )
    ascii_ctx = RenderContext(format="human", color=False, unicode=False, terminal_width=80, is_tty=False)

    # 2. Shared pools without matching machine candidates must NOT report "0 queued";
    # disjoint paused + matched + unmatched ready-pool entries must sum accurately.
    pool_only = views_queue.render_queue(
        {
            "coverage": _cov(),
            "machines": (),
            "shared_pools": (
                {
                    "scope_key": "ready:standalone",
                    "owner_key": "any",
                    "bucket_name": "gpu-8",
                    "lane": "gpu",
                    "width": 8,
                    "entry_count": 3,
                },
            ),
        },
        _PLAIN,
    )
    assert "3 queued" in pool_only
    assert "0 queued" not in pool_only
    assert "3 queued in 1 shared pool" in pool_only

    disjoint_pool = views_queue.render_queue(
        {
            "coverage": _cov(),
            "paused_queued_task_ids": ("t-paused-1",),
            "machines": (
                {
                    "machine_name": "gpu-01",
                    "capacity_known": True,
                    "visible_gpus": (0,),
                    "usable_gpus": 0,
                    "candidates": (
                        {
                            "task_id": "t-matched-1",
                            "lane": "gpu",
                            "width": 1,
                            "queue_rank": 1,
                            "status": "waiting_capacity",
                            "reasons": ("waiting_gpus",),
                        },
                    ),
                },
            ),
            "shared_pools": (
                {
                    "scope_key": "ready:standalone",
                    "owner_key": "any",
                    "bucket_name": "gpu-4",
                    "lane": "gpu",
                    "width": 4,
                    "entry_count": 2,
                },
            ),
        },
        _PLAIN,
    )
    assert "3 queued" in disjoint_pool
    assert "1 queued in 1 shared pool" in disjoint_pool

    # 3. dependencies_blocked reflects actual reason (cancelled / generic) rather than always "failed dependency".
    dep_payload = {
        "project_name": "vision_bench",
        "shared_root": "/tmp/vision_bench/.qexp",
        "coverage": _cov(),
        "machines": (
            {
                "machine_name": "gpu-01",
                "capacity_known": True,
                "visible_gpus": (0, 1, 2, 3),
                "usable_gpus": 1,
                "free_cpus": 8,
                "candidates": (
                    {
                        "task_id": "t-cpu-1",
                        "name": "preprocess-very-long-descriptive-task-name",
                        "lane": "cpu",
                        "width": 4,
                        "queue_rank": 1,
                        "group_name": "ablations",
                        "status": "ready",
                        "reasons": (),
                    },
                    {
                        "task_id": "t-dep-cancel",
                        "name": "publish-very-long-report-task-name",
                        "lane": "cpu",
                        "width": 1,
                        "queue_rank": 2,
                        "status": "dependencies_blocked",
                        "reasons": ("dependency_cancelled",),
                        "blocking_dependencies": ("t-up-1", "t-up-2"),
                    },
                    {
                        "task_id": "t-dep-generic",
                        "name": "finalize",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 3,
                        "status": "dependencies_blocked",
                        "reasons": (),
                        "blocking_dependencies": ("t-missing-9",),
                    },
                ),
            },
            {
                "machine_name": "gpu-02",
                "capacity_known": True,
                "visible_gpus": (0, 1),
                "usable_gpus": 2,
                "free_cpus": 0,
                "candidates": (
                    {
                        "task_id": "t-cpu-1",
                        "name": "preprocess-long-task",
                        "lane": "cpu",
                        "width": 4,
                        "queue_rank": 1,
                        "group_name": "ablations",
                        "status": "waiting_capacity",
                        "reasons": ("waiting_cpus",),
                    },
                ),
            },
        ),
    }
    wide_dep = views_queue.render_queue(dep_payload, _PLAIN)
    assert "blocked (dependency cancelled): t-up-1, t-up-2" in wide_dep
    assert "blocked by dependencies (t-missing-9)" in wide_dep
    assert "failed dependency" not in wide_dep

    # 4. Complete 40-column narrow wrapping: every content line (excluding copyable Next: hints) fits <= 40 cells.
    for uni in (True, False):
        ctx40 = RenderContext(
            format="human",
            color=False,
            unicode=uni,
            terminal_width=40,
            is_tty=False,
            local_agent_running=True,
        )
        narrow_out = views_queue.render_queue(dep_payload, ctx40)
        assert "  4C" in narrow_out and "  1C" in narrow_out
        for line in narrow_out.splitlines():
            if line.startswith("Next: "):
                continue
            assert display_width(line) <= 40, f"line exceeded 40 cells (unicode={uni}): {line!r}"
        # Incomplete coverage queue message also wraps <= 40 cells.
        inc_40 = views_queue.render_queue(
            QueueView(
                coverage=_cov(CoverageState.INCOMPLETE, ReasonRef("projections", "dirty_scope")),
                machines=(),
            ),
            ctx40,
        )
        for line in inc_40.splitlines():
            if line.startswith("Next: "):
                continue
            assert display_width(line) <= 40, f"incomplete queue exceeded 40 cells: {line!r}"

    # 5. Restored phase-grouped borderless `ps` layout + `›` cue glyph (unicode & ASCII & 40-col narrow).
    rich_ps = PsSummaryView(
        coverage=_cov(),
        meta=_meta(),
        project_name="vision_bench",
        phase_counts={"running": 1, "queued": 2, "blocked": 1, "failed": 1, "cancelled": 1},
        paused_queued_count=1,
        total_tasks=6,
        active_sample=(
            {
                "task_id": "t-run-0001",
                "name": "llama-70b-sft",
                "phase": "running",
                "lane": "gpu",
                "requested_gpus": 4,
                "claim_machine": "gpu-01",
                "group_name": "ablations",
                "elapsed_seconds": 750,
                "progress": {"overall": {"stage": "epoch 3", "current": 340, "total": 500}},
            },
            {
                "task_id": "t-q-0002",
                "name": "train-base",
                "phase": "queued",
                "lane": "gpu",
                "requested_gpus": 1,
                "group_name": "ablations",
                "paused": False,
            },
            {
                "task_id": "t-q-0003",
                "name": "train-paused",
                "phase": "queued",
                "lane": "gpu",
                "requested_gpus": 2,
                "group_name": "ablations",
                "paused": True,
            },
            {
                "task_id": "t-blk-0004",
                "name": "eval-ckpt",
                "phase": "blocked",
                "lane": "gpu",
                "requested_gpus": 1,
                "group_name": "ablations",
                "blocking_dependencies": ("t-run-0001",),
            },
        ),
        recent_failed_sample=(
            {
                "task_id": "t-fail-0005",
                "name": "broken-job",
                "phase": "failed",
                "lane": "gpu",
                "requested_gpus": 1,
                "claim_machine": "gpu-01",
                "group_name": "ablations",
                "exit_code": 1,
                "reason": "OOM",
            },
        ),
    )
    ps_wide = strip_ansi(views_task.render_summary(rich_ps, _TTY_120))
    assert "Task ID" not in ps_wide and "────" not in ps_wide
    assert "● Running (1)" in ps_wide
    assert "◌ Queued (2)" in ps_wide
    assert "◇ Blocked (1)" in ps_wide
    assert "✕ Failed (1)" in ps_wide
    assert "› epoch 3" in ps_wide
    assert "waiting for capacity" not in ps_wide
    assert "paused" in ps_wide
    assert "after t-run-0001" in ps_wide
    assert "exit 1: OOM" in ps_wide
    assert '1 cancelled · run "qexp history' in ps_wide

    ps_ascii = views_task.render_summary(rich_ps, ascii_ctx)
    assert all(ord(ch) < 128 for ch in ps_ascii), f"ps ASCII leaked non-ASCII: {ps_ascii!r}"
    assert "Running (1)" in ps_ascii and "-> epoch 3" in ps_ascii

    ps_40 = views_task.render_summary(
        rich_ps,
        RenderContext(
            format="human",
            color=False,
            unicode=True,
            terminal_width=40,
            is_tty=False,
            project_context_implicit=True,
        ),
    )
    assert "● Running (1)" in ps_40 and "t-run-0001" in ps_40
    for line in ps_40.splitlines():
        if line.startswith("Next: "):
            continue
        assert display_width(line) <= 40, f"ps 40-col line exceeded 40 cells: {line!r}"

    # Long push-v3 progress labels (ASCII 64-char, English, and CJK double-width) wrap cleanly at 40 & 60 cols.
    for w in (40, 60):
        for uni in (False, True):
            labels = (
                ("validation on held out samples", "x" * 64, "验证" * 10)
                if uni
                else ("validation on held out samples", "x" * 64)
            )
            for lbl in labels:
                long_prog_ps = PsSummaryView(
                    coverage=_cov(),
                    meta=_meta(),
                    project_name="vision_bench",
                    phase_counts={"running": 1},
                    paused_queued_count=0,
                    total_tasks=1,
                    active_sample=(
                        {
                            "task_id": "t-run-long",
                            "name": "eval-sweep",
                            "phase": "running",
                            "lane": "gpu",
                            "requested_gpus": 1,
                            "progress": {
                                "overall": {
                                    "label": lbl,
                                    "current": 1200,
                                    "total": 10000,
                                    "unit": "batches",
                                }
                            },
                        },
                    ),
                )
                out_w = views_task.render_summary(
                    long_prog_ps,
                    RenderContext(
                        format="human",
                        color=False,
                        unicode=uni,
                        terminal_width=w,
                        is_tty=False,
                        project_context_implicit=True,
                    ),
                )
                assert "12%" in out_w
                assert "1,200/10,000 batches" in out_w
                for line in out_w.splitlines():
                    if line.startswith("Next: "):
                        continue
                    assert display_width(line) <= w, (
                        f"ps {w}-col (uni={uni}, len={len(lbl)}) exceeded {w} cells: {line!r}"
                    )


def test_project_header_ancestor_and_environment_source_notices() -> None:
    from qqtools.plugins.qexp.app.cli.output.registry import format_project_source_suffix

    ps_real = PsSummaryView(coverage=_cov(), phase_counts={}, paused_queued_count=0, total_tasks=0)

    # Exact project root and .qexp control dir omit "(from parent directory)" suffix
    assert format_project_source_suffix("cwd_ancestor", project_root="/shared/proj", cwd=Path("/shared/proj")) is None
    assert (
        format_project_source_suffix("cwd_ancestor", project_root="/shared/proj", cwd=Path("/shared/proj/.qexp"))
        is None
    )
    ctx_cwd_exact = RenderContext(
        format="human",
        details=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        cwd=Path("/shared/proj"),
        project_context_implicit=True,
        project_path="/shared/proj",
        project_source="cwd_ancestor",
    )
    out_exact = views_task.render_summary(ps_real, ctx_cwd_exact)
    assert "Project: /shared/proj\n" in out_exact
    assert "(from parent directory)" not in out_exact

    # Nested subdirectory emits "(from parent directory)"
    ctx_cwd_parent = RenderContext(
        format="human",
        details=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        cwd=Path("/shared/proj/nested/dir"),
        project_context_implicit=True,
        project_path="/shared/proj",
        project_source="cwd_ancestor",
    )
    out_parent = views_task.render_summary(ps_real, ctx_cwd_parent)
    assert "Project: /shared/proj (from parent directory)" in out_parent

    # Manifest directory and environment notices
    ctx_manifest = RenderContext(
        format="human",
        details=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        cwd=Path("/other/dir"),
        project_context_implicit=True,
        project_path="/shared/proj",
        project_source="manifest_ancestor",
    )
    assert "Project: /shared/proj (from manifest directory)" in views_task.render_summary(ps_real, ctx_manifest)

    ctx_env = RenderContext(
        format="human",
        details=False,
        color=False,
        unicode=True,
        terminal_width=120,
        is_tty=False,
        cwd=Path("/other/dir"),
        project_context_implicit=True,
        project_path="/shared/proj",
        project_source="environment",
    )
    assert "Project: /shared/proj (from $QEXP_SHARED_ROOT)" in views_task.render_summary(ps_real, ctx_env)


def test_progress_summary_preserves_validation_stage_and_activity_context() -> None:
    from qqtools.plugins.qexp.app.cli.output.components import StyleContext

    style = StyleContext(color=False, unicode=True, width=120)
    val_prog = {
        "activity": {
            "stage": "validation",
            "current": 10,
            "total": 20,
            "unit": "batch",
            "message": "Dataset B | Standard",
        },
        "overall": {"current": 14, "total": 40, "unit": "batch", "label": "Training"},
    }
    rendered_val = views_task._progress_summary(val_prog, style)
    assert "Training" in rendered_val
    assert "35%" in rendered_val
    assert "14/40 batch" in rendered_val
    assert "validation 10/20 batch" in rendered_val
    assert "Dataset B | Standard" in rendered_val

    train_prog = {
        "activity": {"stage": "train", "current": 4, "total": 10, "unit": "batch", "message": "Input batching enabled"},
        "overall": {"current": 14, "total": 40, "unit": "batch", "label": "Training"},
        "eta_seconds": 120.0,
    }
    rendered_train = views_task._progress_summary(train_prog, style)
    assert "35%" in rendered_train
    assert "14/40 batch" in rendered_train
    assert "4/10 batch" in rendered_train
    assert "Input batching enabled" in rendered_train
    assert "ETA 2m 00s" in rendered_train

    # Identical STEP overall and activity counters are deduplicated structurally.
    step_prog = {
        "activity": {"stage": "train", "current": 45, "total": 200, "unit": "step", "message": "Epoch 3"},
        "overall": {"current": 45, "total": 200, "unit": "step", "label": "Training"},
    }
    rendered_step = views_task._progress_summary(step_prog, style)
    assert "23%" in rendered_step
    assert rendered_step.count("45/200") == 1
    assert "Epoch 3" in rendered_step

    act_only = {
        "activity": {"stage": "train", "current": 5700, "total": 6250, "unit": "batch", "message": "Epoch 4"},
        "overall": None,
    }
    rendered_act = views_task._progress_summary(act_only, style)
    assert "91%" in rendered_act
    assert "5,700/6,250 batch" in rendered_act
    assert "Epoch 4" in rendered_act

    # Activity-only without total still renders known current count with no fabricated percent.
    open_act = {
        "activity": {"stage": "train", "current": 1250, "total": None, "unit": "step", "message": "Epoch 2"},
        "overall": None,
    }
    rendered_open = views_task._progress_summary(open_act, style)
    assert "%" not in rendered_open
    assert "1,250 step" in rendered_open
    assert "Epoch 2" in rendered_open

    # Zero-total counter stays honest (0/0 with no bar and no fabricated percentage).
    zero_act = {
        "activity": {"stage": "validation", "current": 0, "total": 0, "unit": "batch", "message": None},
        "overall": None,
    }
    rendered_zero = views_task._progress_summary(zero_act, style)
    assert "%" not in rendered_zero
    assert "[" not in rendered_zero
    assert "0/0 batch" in rendered_zero


def test_progress_summary_percent_mode_differentiation_and_width_adaptation() -> None:
    from qqtools.plugins.qexp.app.cli.output.components import StyleContext, display_width

    # 1. Step mode (Pull): percent next to bar, coarse-to-fine order, progressive drop on narrow ps.
    pull_step = {
        "source": "log",
        "activity": {"stage": "train", "current": 100, "total": 6250, "unit": "batch", "message": "Epoch 5/10"},
        "overall": {"current": 25100, "total": 48000, "unit": "step", "label": "Training"},
        "eta_seconds": 3301.0,
    }
    ps_step_payload = PsSummaryView(
        coverage=_cov(),
        meta=_meta(),
        project_name="lieformer",
        phase_counts={"running": 1},
        paused_queued_count=0,
        total_tasks=1,
        active_sample=(
            {
                "task_id": "v6p1xeqfrjjc",
                "name": "QO2Mol-step-run",
                "phase": "running",
                "lane": "gpu",
                "requested_gpus": 2,
                "claim_machine": "g2",
                "group": "wave1",
                "progress": pull_step,
            },
        ),
    )

    out_120 = strip_ansi(views_task.render_summary(ps_step_payload, _TTY_120))
    line2_120 = next(line for line in out_120.splitlines() if "›" in line)
    assert "Training [\u2588\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591\u2591]  52%" in line2_120
    assert "25,100/48,000 step" in line2_120
    assert "Epoch 5/10" in line2_120
    assert "100/6,250 batch" in line2_120
    assert "ETA 55m 01s" in line2_120
    assert line2_120.index("Epoch 5/10") < line2_120.index("100/6,250 batch")
    assert display_width(line2_120) <= 120

    out_80 = strip_ansi(
        views_task.render_summary(
            ps_step_payload,
            RenderContext(format="human", color=True, unicode=True, terminal_width=80, is_tty=True),
        )
    )
    line2_80 = next(line for line in out_80.splitlines() if "›" in line)
    assert "Training [\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591]  52%" in line2_80
    assert "25,100/48,000 step" in line2_80
    assert "Epoch 5/10" in line2_80
    assert "ETA 55m 01s" in line2_80
    assert "100/6,250 batch" not in line2_80
    assert display_width(line2_80) <= 80

    out_55 = strip_ansi(
        views_task.render_summary(
            ps_step_payload,
            RenderContext(format="human", color=False, unicode=True, terminal_width=55, is_tty=True),
        )
    )
    line2_55 = next(line for line in out_55.splitlines() if "›" in line)
    assert "Training \u00b7 52%" in line2_55
    assert "25,100/48,000 step" in line2_55
    assert "ETA 55m 01s" in line2_55
    assert "[" not in line2_55
    assert display_width(line2_55) <= 55

    # 2. Step mode (Push): same rules work without source branching; long message truncates cleanly at 80 cols.
    push_step = {
        "source": "push",
        "activity": {
            "stage": "train",
            "current": 25100,
            "total": 48000,
            "unit": "step",
            "message": "Epoch 5/10 \u00b7 Batch 100/6250",
        },
        "overall": {"current": 25100, "total": 48000, "unit": "step", "label": "Training"},
    }
    push_80 = views_task._progress_summary(
        push_step,
        StyleContext(color=False, unicode=True, width=80),
        max_width=74,
    )
    assert "Training [\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591]  52%" in push_80
    assert push_80.count("25,100/48,000 step") == 1
    assert "Epoch 5/10" in push_80
    assert display_width(push_80) <= 74

    # 3. Epoch mode (Pull): suppresses synthetic total-batch ratio in summary while keeping percent + Epoch + batch + ETA;
    # qexp show still exposes the full Overall counter on its detail line.
    pull_epoch = {
        "status": "available",
        "observation_state": "available",
        "source": "log",
        "activity": {"stage": "train", "current": 100, "total": 6250, "unit": "batch", "message": "Epoch 5/10"},
        "overall": {"current": 25100, "total": 62500, "unit": "batch", "label": "Training"},
        "eta_seconds": 4320.0,
    }
    epoch_80 = views_task._progress_summary(
        pull_epoch,
        StyleContext(color=False, unicode=True, width=80),
        max_width=74,
    )
    assert "40%" in epoch_80
    assert "Epoch 5/10" in epoch_80
    assert "100/6,250 batch" in epoch_80
    assert "ETA 1h 12m" in epoch_80
    assert "25,100/62,500" not in epoch_80
    assert display_width(epoch_80) <= 74

    show_epoch = views_task.render_task_show(
        {
            "task_id": "v6p1xeqfrjjc",
            "name": "epoch-run",
            "phase": "running",
            "lane": "gpu",
            "requested_gpus": 1,
            "progress": pull_epoch,
        },
        _PLAIN,
    )
    assert (
        "Progress: Training [\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591\u2591\u2591]  40% \u00b7 Epoch 5/10 \u00b7 100/6,250 batch \u00b7 ETA 1h 12m"
        in show_epoch
    )
    assert "Overall: Training: 40% \u00b7 25,100/62,500 batch" in show_epoch

    # 4. Validation during training drops background step counter at 80 cols so active validation stays on 1 line.
    val_during_train = {
        "source": "log",
        "activity": {
            "stage": "validation",
            "current": 10,
            "total": 20,
            "unit": "batch",
            "message": "Dataset B | Standard",
        },
        "overall": {"current": 25100, "total": 48000, "unit": "step", "label": "Training"},
    }
    val_80 = views_task._progress_summary(
        val_during_train,
        StyleContext(color=False, unicode=True, width=80),
        max_width=74,
    )
    assert "52%" in val_80
    assert "validation 10/20 batch" in val_80
    assert "Dataset B | Standard" in val_80
    assert "25,100/48,000 step" not in val_80
    assert display_width(val_80) <= 74

    # 5. <100% rounding guard and task list --fields progress compact 36-col budget.
    near_done = {
        "source": "log",
        "activity": {"stage": "train", "current": 999, "total": 1000, "unit": "step", "message": "Epoch 10/10"},
        "overall": {"current": 999, "total": 1000, "unit": "step", "label": "Training"},
    }
    near_out = views_task._progress_summary(near_done, StyleContext(color=False, unicode=True, width=120))
    assert "<100%" in near_out
    assert "100%" not in near_out.replace("<100%", "")

    compact_cell = views_task._format_task_field(
        {"progress": pull_step},
        "progress",
        StyleContext(color=True, unicode=True, width=120, is_tty=True),
    )
    assert "52%" in compact_cell
    assert "25,100/48,000 step" in compact_cell
    assert "[" not in compact_cell
    assert "\x1b" not in compact_cell
    assert display_width(compact_cell) <= 36

    # End-to-end colored task-list table must never escape literal ANSI and must keep percent even with long/backslash labels or narrow width.
    long_label_step = {
        **pull_step,
        "overall": {"current": 25100, "total": 48000, "unit": "step", "label": "x" * 64},
    }
    backslash_label_step = {
        **pull_step,
        "overall": {"current": 25100, "total": 48000, "unit": "step", "label": r"C:\data\train\runs\fold\batch"},
    }
    tl_colored = strip_ansi(
        views_task.render_task_list(
            {
                "items": [
                    {"task_id": "v6p1xeqfrjjc", "progress": pull_step},
                    {"task_id": "b660v5q22emv", "progress": long_label_step},
                    {"task_id": "8e3w5stbv99a", "progress": backslash_label_step},
                ],
                "fields": ["task", "progress"],
            },
            RenderContext(format="human", color=True, unicode=True, terminal_width=120, is_tty=True),
        )
    )
    assert "\\x1b" not in tl_colored
    assert "52% \u00b7 Training \u00b7 25,100/48,000 step" in tl_colored
    for tid in ("v6p1xeqfrjjc", "b660v5q22emv", "8e3w5stbv99a"):
        row = next(line for line in tl_colored.splitlines() if tid in line)
        assert "52%" in row

    tl_narrow_40 = views_task.render_task_list(
        {
            "items": [{"task_id": "b660v5q22emv", "progress": long_label_step}],
            "fields": ["task", "progress"],
        },
        RenderContext(format="human", color=False, unicode=False, terminal_width=40, is_tty=False),
    )
    assert "52%" in tl_narrow_40

    # Pull Epoch completion after validation must not reintroduce the synthesized batch total as a validation counter,
    # while genuine equal-valued incomplete validation/single-epoch counters remain visible.
    from datetime import datetime, timezone

    from qqtools.plugins.qexp.app.progress.pull_log import parse_progress_from_log_text
    from qqtools.plugins.qexp.app.queries._task_io import _to_progress_view

    fin_obs = parse_progress_from_log_text(
        "\n".join(
            [
                "[Train] Epoch 5/10 Batch 100/6250",
                "[Val] Batch 10/20",
                "Training finished: reason=max_epochs",
            ]
        ),
        task_id="v6p1xeqfrjjc",
        attempt_id="v6p1xeqfrjjc-attempt-1",
        attempt_number=1,
        machine_name="g2",
        default_timestamp=datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc),
    )
    assert fin_obs is not None
    fin_dto = _to_progress_view(fin_obs)
    assert fin_dto is not None
    fin_summary = views_task._progress_summary(fin_dto, StyleContext(color=False, unicode=True, width=120))
    assert "100%" in fin_summary
    assert "validation" in fin_summary
    assert "reason=max_epochs" in fin_summary
    assert "62,500/62,500" not in fin_summary

    same_val_obs = parse_progress_from_log_text(
        "[Train] Epoch 1/2 Batch 3/10\n[Val] Batch 3/20\n",
        task_id="v6p1xeqfrjjc",
        attempt_id="v6p1xeqfrjjc-attempt-1",
        attempt_number=1,
        machine_name="g2",
        default_timestamp=datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc),
    )
    assert same_val_obs is not None
    same_val_summary = views_task._progress_summary(
        _to_progress_view(same_val_obs),
        StyleContext(color=False, unicode=True, width=120),
    )
    assert "15%" in same_val_summary
    assert "validation 3/20 batch" in same_val_summary

    single_ep_obs = parse_progress_from_log_text(
        "[Train] Epoch 1/1 Batch 3/20\n",
        task_id="v6p1xeqfrjjc",
        attempt_id="v6p1xeqfrjjc-attempt-1",
        attempt_number=1,
        machine_name="g2",
        default_timestamp=datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc),
    )
    assert single_ep_obs is not None
    single_ep_summary = views_task._progress_summary(
        _to_progress_view(single_ep_obs),
        StyleContext(color=False, unicode=True, width=120),
    )
    assert "15%" in single_ep_summary
    assert "Epoch 1/1" in single_ep_summary
    assert "3/20 batch" in single_ep_summary

    # ASCII mode (unicode=False) emits strictly ASCII across show and task list even for Push messages containing "·".
    ascii_ctx = RenderContext(format="human", color=False, unicode=False, terminal_width=80, is_tty=False)
    show_push_ascii = views_task.render_task_show(
        {
            "task_id": "v6p1xeqfrjjc",
            "name": "push-step-run",
            "phase": "running",
            "lane": "gpu",
            "requested_gpus": 2,
            "progress": {**push_step, "status": "available", "observation_state": "available"},
        },
        ascii_ctx,
    )
    assert show_push_ascii.isascii(), f"Non-ASCII in show output: {show_push_ascii!r}"
    assert "52%" in show_push_ascii
    assert "Epoch 5/10 | Batch 100/6250" in show_push_ascii
    assert "Overall: Training: 52% | 25,100/48,000 step" in show_push_ascii

    # 6. Long 64-char label under colored 60-col TTY never overflows terminal width.
    long_lbl_ps = PsSummaryView(
        coverage=_cov(),
        meta=_meta(),
        project_name="vision_bench",
        phase_counts={"running": 1},
        paused_queued_count=0,
        total_tasks=1,
        active_sample=(
            {
                "task_id": "t-run-long",
                "name": "eval-sweep",
                "phase": "running",
                "lane": "gpu",
                "requested_gpus": 1,
                "progress": {"overall": {"label": "x" * 64, "current": 1200, "total": 10000, "unit": "batches"}},
            },
        ),
    )
    colored_60 = views_task.render_summary(
        long_lbl_ps,
        RenderContext(format="human", color=True, unicode=True, terminal_width=60, is_tty=True),
    )
    for line in colored_60.splitlines():
        if not line.startswith("Next: "):
            assert display_width(line) <= 60, f"colored 60-col line overflowed: {strip_ansi(line)!r}"


def test_render_summary_reconciles_dependency_blocked_counts() -> None:
    payload = {
        "coverage": _cov(),
        "shared_root": "/work/proj/.qexp",
        "project_name": "proj",
        "total_tasks": 2,
        "phase_counts": {"running": 0, "queued": 1, "blocked": 0, "failed": 1},
        "active_sample": (
            {
                "task_id": "t-dep-0002",
                "name": "downstream",
                "phase": "queued",
                "reason": "dependencies_blocked",
                "blocking_dependencies": ("t-up-0001",),
                "lane": "gpu",
                "requested_gpus": 1,
            },
        ),
        "recent_failed_sample": (
            {
                "task_id": "t-up-0001",
                "name": "upstream",
                "phase": "failed",
                "lane": "gpu",
                "requested_gpus": 1,
                "exit_code": 1,
            },
        ),
    }
    rendered = strip_ansi(views_task.render_summary(payload, _TTY_120))
    assert "● proj · blocked · 1 active" in rendered
    assert "running 0 · queued 0 · blocked 1 · failed 1" in rendered
    assert "◇ Blocked (1)" in rendered
    assert "◌ Queued" not in rendered

    mixed_payload = {
        **payload,
        "total_tasks": 3,
        "phase_counts": {"running": 0, "queued": 2, "blocked": 0, "failed": 1},
        "active_sample": (
            {
                "task_id": "t-q-0003",
                "name": "runnable",
                "phase": "queued",
                "lane": "gpu",
                "requested_gpus": 1,
            },
            *payload["active_sample"],
        ),
    }
    mixed = strip_ansi(views_task.render_summary(mixed_payload, _TTY_120))
    assert "● proj · queued · 2 active" in mixed
    assert "running 0 · queued 1 · blocked 1 · failed 1" in mixed
    assert "◌ Queued (1)" in mixed
    assert "◇ Blocked (1)" in mixed


def test_queue_rendering_partial_gpu_coverage_unreserved_and_gpu_capacity_known() -> None:
    # 0/N GPU-known (including gpu_capacity_known=False with CPU known, and capacity_known=False with gpu_capacity_known=True)
    none_known = QueueView(
        coverage=_cov(),
        meta=_meta(),
        machines=(
            QueueMachineSummary(
                machine_name="m-nogpu-disc",
                registration_status="eligible",
                capacity_known=True,
                gpu_capacity_known=False,
                visible_gpus=(0, 1),
                usable_gpus=0,
                free_cpus=6,
            ),
            QueueMachineSummary(
                machine_name="m-unknown",
                registration_status="eligible",
                capacity_known=False,
                gpu_capacity_known=True,
                visible_gpus=(),
                usable_gpus=0,
                free_cpus=0,
            ),
        ),
    )
    none_wide = strip_ansi(views_queue.render_queue(none_known, _DETAILS))
    assert "2 machines · GPUs unknown · 0 queued" in none_wide
    assert none_wide.count("[ ? GPUs ]") == 2
    assert "m-nogpu-disc  6 free slots" in none_wide
    assert "m-unknown     —" in none_wide

    # k/N (0 < k < N) partial GPU coverage across wide, compact, narrow, ASCII, and non-VERIFIED
    partial_known = QueueView(
        coverage=_cov(),
        meta=_meta(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                gpu_capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=0,
                free_cpus=8,
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                gpu_capacity_known=False,
                visible_gpus=(),
                usable_gpus=0,
                free_cpus=4,
            ),
            QueueMachineSummary(
                machine_name="g3",
                registration_status="eligible",
                capacity_known=False,
                visible_gpus=(),
                usable_gpus=0,
                free_cpus=0,
            ),
        ),
    )
    partial_wide = strip_ansi(views_queue.render_queue(partial_known, _TTY_120))
    assert "3 machines · 0/4 GPUs unreserved (1/3 machines) · 0 queued" in partial_wide
    assert "[ ■■■■ 0/4 unreserved ]" in partial_wide
    assert partial_wide.count("[ ? GPUs ]") == 2
    assert "free" not in partial_wide

    compact_ctx = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=80)
    partial_compact = strip_ansi(views_queue.render_queue(partial_known, compact_ctx))
    assert "3 machines · 0/4 GPUs unreserved (1/3 machines)" in partial_compact
    assert "[ 0/4 unreserved ]" in partial_compact
    assert partial_compact.count("[ ? ]") == 2

    narrow_ctx = RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=60)
    partial_narrow = strip_ansi(views_queue.render_queue(partial_known, narrow_ctx))
    assert "0/4 GPUs unreserved (1/3 machines)" in partial_narrow
    assert "[ 0/4 unreserved ]" in partial_narrow

    ascii_ctx = RenderContext(format="human", details=False, color=False, unicode=False, terminal_width=120)
    partial_ascii = views_queue.render_queue(partial_known, ascii_ctx)
    assert "3 machines | 0/4 GPUs unreserved (1/3 machines) | 0 queued" in partial_ascii
    assert "[ #### 0/4 unreserved ]" in partial_ascii
    assert all(ord(c) < 128 for c in partial_ascii)

    unver_out = strip_ansi(
        views_queue.render_queue(
            QueueView(
                coverage=_cov(CoverageState.INCOMPLETE, ReasonRef("projections", "pending_writes")),
                machines=partial_known.machines,
            ),
            _TTY_120,
        )
    )
    assert "GPUs unreserved" not in unver_out
    assert unver_out.count("[ ? GPUs ]") == 3

    # N/N GPU-known (including valid zero-GPU machine) + JSON roundtrip + legacy dict without gpu_capacity_known
    all_known = QueueView(
        coverage=_cov(),
        meta=_meta(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                gpu_capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=2,
                free_cpus=8,
            ),
            QueueMachineSummary(
                machine_name="cpu-node",
                registration_status="eligible",
                capacity_known=True,
                gpu_capacity_known=True,
                visible_gpus=(),
                usable_gpus=0,
                free_cpus=16,
            ),
        ),
    )
    all_wide = strip_ansi(views_queue.render_queue(all_known, _TTY_120))
    assert "2 machines · 2/4 GPUs unreserved · 0 queued" in all_wide
    assert "(2/2 machines)" not in all_wide
    assert "[ no GPUs ]" in all_wide

    serialized = json.loads(render(CliOutput(OutputKind.QUEUE, all_known), RenderContext(format="json")))
    assert [m["gpu_capacity_known"] for m in serialized["machines"]] == [True, True]

    legacy_dict_payload = {
        "coverage": {"state": "verified", "verdict": "verified"},
        "machines": [
            {
                "machine_name": "legacy-m1",
                "registration_status": "eligible",
                "capacity_known": True,
                "visible_gpus": [0, 1],
                "usable_gpus": 1,
                "free_cpus": 4,
            }
        ],
    }
    legacy_out = strip_ansi(views_queue.render_queue(legacy_dict_payload, _TTY_120))
    assert "1 machine · 1/2 GPUs unreserved · 0 queued" in legacy_out
    assert "[ ■□ 1/2 unreserved ]" in legacy_out


def test_queue_compact_dedup_rank_hint_roles_gather_and_json_parity() -> None:
    from qqtools.plugins.qexp.app.cli.output import CliOutput, render

    # 1. 5-machine shared-pool Project (g1..g5) with 5 queued GPU tasks: deduplicated, compact, exact pools.
    t1 = {
        "task_id": "kj1xf8tbg4vq",
        "name": "ZF-ARCH-01-W1B-mu-M_Q-600ep-L1-s233",
        "group_name": "zf-arch-01-w1b",
        "owner_key": "group.zf-arch-01-w1b",
        "lane": "gpu",
        "width": 1,
        "queue_rank": 74,
        "status": "waiting_capacity",
        "reasons": ("waiting_gpus",),
    }
    t2 = {
        "task_id": "0k6nede4mq65",
        "name": "ZF-ARCH-01-W1B-r2-R_S-COM-600ep-L1-s233",
        "group_name": "zf-arch-01-w1b",
        "owner_key": "group.zf-arch-01-w1b",
        "lane": "gpu",
        "width": 1,
        "queue_rank": 75,
        "status": "waiting_capacity",
        "reasons": ("waiting_gpus",),
    }
    t3 = {
        "task_id": "ybsp6ay22xwg",
        "name": "ZF-3D-01-Official-Baseline-ScoreDenoise-12-set",
        "group_name": "zf-3d-01-official-eval",
        "owner_key": "group.zf-3d-01-official-eval",
        "lane": "gpu",
        "width": 1,
        "queue_rank": 88,
        "status": "waiting_capacity",
        "reasons": ("waiting_gpus",),
    }
    t4 = {
        "task_id": "asdn12345678",
        "name": "ZF-3D-01-Official-Baseline-ASDN-12-set",
        "group_name": "zf-3d-01-official-eval",
        "owner_key": "group.zf-3d-01-official-eval",
        "lane": "gpu",
        "width": 1,
        "queue_rank": 89,
        "status": "waiting_capacity",
        "reasons": ("waiting_gpus",),
    }
    t5 = {
        "task_id": "spcf12345678",
        "name": "ZF-3D-01-Official-Baseline-StraightPCF-12-set",
        "group_name": "zf-3d-01-official-eval",
        "owner_key": "group.zf-3d-01-official-eval",
        "lane": "gpu",
        "width": 1,
        "queue_rank": 90,
        "status": "waiting_capacity",
        "reasons": ("waiting_gpus",),
    }
    five_machine_view = QueueView(
        coverage=_cov(),
        meta=_meta(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=0,
                free_cpus=8,
                candidates=(t3, t4, t5),
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=0,
                free_cpus=8,
                candidates=(t3, t4, t5),
            ),
            QueueMachineSummary(
                machine_name="g3",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                free_cpus=8,
                candidates=(t3, t4, t5),
            ),
            QueueMachineSummary(
                machine_name="g4",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                free_cpus=8,
                candidates=(t1, t2, t3, t4, t5),
            ),
            QueueMachineSummary(
                machine_name="g5",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=0,
                free_cpus=8,
                candidates=(t1, t2, t3, t4, t5),
            ),
        ),
    )

    out_120 = strip_ansi(views_queue.render_queue(five_machine_view, _TTY_120))
    assert out_120.count("kj1xf8tbg4vq") == 2  # once in GPU queue, once in Next: qexp why
    assert out_120.count("ybsp6ay22xwg") == 1
    assert out_120.count("asdn12345678") == 1
    assert out_120.count("spcf12345678") == 1
    assert "[g4,g5]" in out_120
    assert "[g1\u2013g5]" in out_120
    assert "3 waiting" in out_120 and "5 waiting" in out_120
    assert "more GPU tasks" not in out_120
    assert len(out_120.splitlines()) <= 28
    assert out_120.index("kj1xf8tbg4vq") < out_120.index("0k6nede4mq65") < out_120.index("ybsp6ay22xwg")
    assert "ScoreDenoise-12-set" in out_120 and "ASDN-12-set" in out_120 and "StraightPCF-12-set" in out_120

    ctx_80_tty = RenderContext(format="human", color=True, unicode=True, terminal_width=80, is_tty=True)
    out_80 = strip_ansi(views_queue.render_queue(five_machine_view, ctx_80_tty))
    assert "ScoreDenoise-12-set" in out_80 and "ASDN-12-set" in out_80 and "StraightPCF-12-set" in out_80
    assert "[ 0/4 unreserved ]" in out_80 and "[ 0/2 unreserved ]" in out_80
    for line in out_80.splitlines():
        if not line.startswith("Next: "):
            assert display_width(line) <= 79, f"80-col line exceeded eff_width 79: {line!r}"

    # JSON output remains byte-for-byte identical between brief and --details.
    json_brief = render(CliOutput(OutputKind.QUEUE, five_machine_view), RenderContext(format="json", details=False))
    json_det = render(CliOutput(OutputKind.QUEUE, five_machine_view), RenderContext(format="json", details=True))
    assert json_brief == json_det

    # 2. Global rank-first Next: qexp why across GPU/CPU/Dependencies, tie-breaking, and unranked/paused fallback.
    rank_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {"task_id": "t-gpu-88", "lane": "gpu", "width": 1, "queue_rank": 88, "status": "waiting_gpus"},
                    {
                        "task_id": "t-dep-05",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 5,
                        "status": "dependencies_waiting",
                        "blocking_dependencies": ("t-up-01",),
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {"task_id": "t-cpu-02b", "lane": "cpu", "width": 1, "queue_rank": 2, "status": "waiting_cpus"},
                    {"task_id": "t-cpu-02a", "lane": "cpu", "width": 1, "queue_rank": 2, "status": "waiting_cpus"},
                ),
            ),
        ),
    )
    rank_out = views_queue.render_queue(rank_view, _PLAIN)
    assert "Next: qexp why t-cpu-02a" in rank_out

    dep_wins_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {"task_id": "t-gpu-88", "lane": "gpu", "width": 1, "queue_rank": 88, "status": "waiting_gpus"},
                    {
                        "task_id": "t-dep-05",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 5,
                        "status": "dependencies_waiting",
                        "blocking_dependencies": ("t-up-01",),
                    },
                ),
            ),
        ),
    )
    assert "Next: qexp why t-dep-05" in views_queue.render_queue(dep_wins_view, _PLAIN)

    paused_only_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=0,
                candidates=(),
            ),
        ),
        paused_queued_task_ids=("t-paused-only",),
    )
    paused_only_out = views_queue.render_queue(paused_only_view, _PLAIN)
    assert "Next: qexp why t-paused-only" in paused_only_out
    assert "idle" not in paused_only_out  # saturated 0/4 unreserved machine must never be labeled idle

    # Unranked fallback selects the first observed ID (original order, not lexicographically smallest).
    unranked_order_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {"task_id": "zzzzzzzzzzzz", "lane": "gpu", "width": 1, "status": "waiting_gpus"},
                    {"task_id": "aaaaaaaaaaaa", "lane": "gpu", "width": 1, "status": "waiting_gpus"},
                ),
            ),
        ),
    )
    assert "Next: qexp why zzzzzzzzzzzz" in views_queue.render_queue(unranked_order_view, _PLAIN)

    # Conflicting ranks across machines under UNVERIFIED coverage retain the lowest rank consistently with Next:.
    conflict_rank_view = QueueView(
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("projections", "coverage_vector_changed")),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "ta0000000001",
                        "name": "task-a",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 88,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "tb0000000002",
                        "name": "task-b",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 4,
                        "status": "waiting_gpus",
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "ta0000000001",
                        "name": "task-a",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    conflict_out = views_queue.render_queue(conflict_rank_view, _PLAIN)
    assert "#1  ta0000000001" in conflict_out
    assert "#88" not in conflict_out
    assert conflict_out.index("ta0000000001") < conflict_out.index("tb0000000002")
    assert "Next: qexp why ta0000000001" in conflict_out

    # Cross-section mixed observations (dependencies_waiting on g1 + waiting_gpus on g2 under UNVERIFIED)
    # consolidate into one row with the lowest rank and diverging reasons rather than duplicating across sections.
    mixed_sec_view = QueueView(
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("projections", "coverage_vector_changed")),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "tmix00000001",
                        "name": "mixed-dep-gpu",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 88,
                        "status": "dependencies_waiting",
                        "blocking_dependencies": ("t-up-01",),
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "tmix00000001",
                        "name": "mixed-dep-gpu",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    mixed_sec_out = views_queue.render_queue(mixed_sec_view, _PLAIN)
    assert mixed_sec_out.count("mixed-dep-gpu") == 1
    assert "#1  tmix00000001" in mixed_sec_out and "#88" not in mixed_sec_out
    assert "Waiting on dependencies" not in mixed_sec_out
    assert "g1: after t-up-01; g2: waiting for GPUs" in mixed_sec_out

    # 3. Single-machine Project omits [g4] pool suffix while preserving borrow & pinned on line 2.
    single_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g4",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "t-pin-000001",
                        "name": "pinned-job",
                        "owner_key": "machine.g4",
                        "role": "borrow",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    single_out = views_queue.render_queue(single_view, _PLAIN)
    assert "[g4]" not in single_out
    assert "pinned · borrow · waiting for GPUs" in single_out

    # 4. Mixed primary + borrow roles and diverging per-machine reasons across GPU, CPU, and Dependencies.
    mixed_roles_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                free_cpus=4,
                candidates=(
                    {
                        "task_id": "t-gpu-mix001",
                        "name": "gpu-mixed",
                        "group_name": "grp",
                        "owner_key": "group.grp",
                        "role": "primary",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "group_limit_blocked",
                    },
                    {
                        "task_id": "t-cpu-mix002",
                        "name": "cpu-mixed",
                        "role": "primary",
                        "lane": "cpu",
                        "width": 2,
                        "queue_rank": 2,
                        "status": "runnable",
                    },
                    {
                        "task_id": "t-dep-mix003",
                        "name": "dep-mixed",
                        "role": "primary",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 3,
                        "status": "dependencies_waiting",
                        "blocking_dependencies": ("t-up-1",),
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="g4",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                free_cpus=0,
                candidates=(
                    {
                        "task_id": "t-gpu-mix001",
                        "name": "gpu-mixed",
                        "group_name": "grp",
                        "owner_key": "group.grp",
                        "role": "borrow",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "t-cpu-mix002",
                        "name": "cpu-mixed",
                        "role": "borrow",
                        "lane": "cpu",
                        "width": 2,
                        "queue_rank": 2,
                        "status": "waiting_cpus",
                    },
                    {
                        "task_id": "t-dep-mix003",
                        "name": "dep-mixed",
                        "role": "borrow",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 3,
                        "status": "dependencies_blocked",
                        "reasons": ("dependency_cancelled",),
                        "blocking_dependencies": ("t-up-1",),
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="g5",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                free_cpus=0,
                candidates=(
                    {
                        "task_id": "t-gpu-mix001",
                        "name": "gpu-mixed",
                        "group_name": "grp",
                        "owner_key": "group.grp",
                        "role": "borrow",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    mixed_out = views_queue.render_queue(mixed_roles_view, _PLAIN)
    assert "borrow on g4,g5" in mixed_out
    assert "g1: group GPU limit reached; g4,g5: waiting for GPUs" in mixed_out
    assert "borrow on g4 · g1: ready; g4: waiting for CPUs" in mixed_out
    assert "borrow on g4 · g1: after t-up-1; g4: blocked (dependency cancelled): t-up-1" in mixed_out

    # 5. Gather ACTIVE+runnable target, ARMING, UNKNOWN, single-owner recommendation dedup, unmatched top-level rec, fallback status.
    shared_rec = "Wait for 2 running tasks on g1 to finish so Gather can launch t-gath-run1."
    unmatched_rec = "Consider draining g9 if multi-GPU starvation persists."
    gather_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=2,
                gather={
                    "phase": "ACTIVE",
                    "target_task_id": "t-gath-run1",
                    "requested_gpus": 4,
                    "recommendation": shared_rec,
                },
                candidates=(
                    {
                        "task_id": "t-gath-run1",
                        "name": "multi-gpu-runnable",
                        "lane": "gpu",
                        "width": 4,
                        "queue_rank": 1,
                        "status": "runnable",
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                gather={
                    "phase": "ARMING",
                    "target_task_id": "t-gath-arm2",
                    "requested_gpus": 2,
                    "recommendation": shared_rec,
                },
                candidates=(
                    {
                        "task_id": "t-gath-arm2",
                        "name": "arming-target",
                        "lane": "gpu",
                        "width": 2,
                        "queue_rank": 2,
                        "status": "gather_target",
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="g3",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=1,
                gather={"phase": "UNKNOWN", "reason": "telemetry_unavailable"},
                candidates=(),
            ),
        ),
        gather_recommendations=(shared_rec, unmatched_rec, unmatched_rec),
        gather_statuses=(
            {"machine_name": "g1", "phase": "ACTIVE"},
            {"machine_name": "g4", "phase": "ARMING"},
        ),
    )
    gather_out = strip_ansi(views_queue.render_queue(gather_view, _TTY_120))
    assert gather_out.count(shared_rec) == 1
    assert gather_out.count(unmatched_rec) == 1
    assert "◆ Gather ACTIVE t-gath-run1 (4G)" in gather_out
    assert "◆ Gather ARMING t-gath-arm2 (2G)" in gather_out
    assert "Gather UNKNOWN · telemetry unavailable" in gather_out
    assert "◆ t-gath-run1" in gather_out
    assert "gather target on g1" in gather_out
    assert "◆ t-gath-arm2" in gather_out
    assert "Gather: g4: ARMING" in gather_out
    assert "g1: ACTIVE" not in gather_out  # already rendered on g1 machine row


def test_queue_boundaries_caps_collisions_machine_names_widths_watch_and_degraded() -> None:
    from qqtools.plugins.qexp.app.cli.watch import WatchFrame, WatchLoop

    # 1. Machine-representative GPU display cap: 22 unique tasks (g1: #1..#20, g2: #21,#22) -> #21 stays visible, 1 omitted.
    g1_cands = tuple(
        {
            "task_id": f"tg1-{i:08d}",
            "name": f"job-g1-{i:02d}",
            "lane": "gpu",
            "width": 1,
            "queue_rank": i,
            "status": "waiting_gpus",
        }
        for i in range(1, 21)
    )
    g2_cands = (
        {
            "task_id": "tg2-00000021",
            "name": "job-g2-head",
            "lane": "gpu",
            "width": 1,
            "queue_rank": 21,
            "status": "group_limit_blocked",
        },
        {
            "task_id": "tg2-00000022",
            "name": "job-g2-second",
            "lane": "gpu",
            "width": 1,
            "queue_rank": 22,
            "status": "waiting_gpus",
        },
    )
    cap_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=g1_cands,
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=g2_cands,
            ),
        ),
    )
    cap_out = views_queue.render_queue(cap_view, _PLAIN)
    assert "tg2-00000021" in cap_out and "group GPU limit reached" in cap_out
    assert "tg2-00000022" not in cap_out
    assert "... 1 more GPU tasks" in cap_out
    cap_det = views_queue.render_queue(cap_view, _DETAILS)
    assert "tg2-00000022" in cap_det and "more GPU tasks" not in cap_det

    # Ranked candidate with queue_rank > 10**9 must still beat an unranked candidate for machine head-of-line visibility.
    large_rank_cap = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=g1_cands,
            ),
            QueueMachineSummary(
                machine_name="g2",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {"task_id": "tg2-unranked", "lane": "gpu", "width": 1, "status": "waiting_gpus"},
                    {
                        "task_id": "tg2-bigrank1",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1_000_000_001,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    large_rank_out = views_queue.render_queue(large_rank_cap, _PLAIN)
    assert "tg2-bigrank1" in large_rank_out
    assert "tg2-unranked" not in large_rank_out

    # 2. Collisions: 2-way prefix+suffix collision, 3-way nested, asymmetric inline-vs-wrapped, empty name, name==task_id.
    # Choose terminal width so name_budget == 22 for `  #1  tid000000001` (18) + 2 + `  1G` (4) => eff_width = 46 => width = 47.
    coll_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "tid000000001",
                        "name": "ZF-ARCH-01-W1B-mu-M_Q-600ep-L1-s233",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "tid000000002",
                        "name": "ZF-ARCH-01-W1B-r2-R_S-COM-600ep-L1-s233",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 2,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "tid000000003",
                        "name": "ZF-ARCH-01-W1B-v3-X_Y-600ep-L1-s233",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 3,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "tid000000004",
                        "name": "",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 4,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "tid000000005",
                        "name": "tid000000005",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 5,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    ctx_47 = RenderContext(format="human", color=False, unicode=True, terminal_width=47, is_tty=False)
    coll_out = views_queue.render_queue(coll_view, ctx_47)
    assert "ZF-ARCH\u2026-600ep-L1-s233" not in coll_out
    assert "ZF-ARCH-01-W1B-mu-M_Q-600ep-L1-s233" in coll_out
    assert "ZF-ARCH-01-W1B-r2-R_S-COM-600ep-L1-s233" in coll_out
    assert "ZF-ARCH-01-W1B-v3-X_Y-600ep-L1-s233" in coll_out
    assert coll_out.count("tid000000005") == 1  # name == task_id is not repeated

    # Asymmetric collision: one row's literal name matches another row's truncated form (while row 1 is wrapped).
    asym_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "very-long-wrapped-task-id-0001",
                        "name": "ZF-ARCH\u2026-600ep-L1-s233",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "tid000000002",
                        "name": "ZF-ARCH-01-W1B-mu-M_Q-600ep-L1-s233",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 2,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    asym_out = views_queue.render_queue(asym_view, ctx_47)
    assert "ZF-ARCH-01-W1B-mu-M_Q-600ep-L1-s233" in asym_out
    assert "ZF-ARCH\u2026-600ep-L1-s233" in asym_out

    # 3. Machine list formatting edge cases: non-contiguous, 2-item, non-numeric, zero-padded, lexical, duplicates,
    # literal range-like machine name (`g1-g3`), and 64-character machine names.
    assert (
        views_queue._format_machine_list(["g1", "g3", "g5"], all_machine_names={"g1", "g3", "g5"}, dash="\u2013")
        == "g1,g3,g5"
    )
    assert views_queue._format_machine_list(["g4", "g5"], all_machine_names={"g4", "g5"}, dash="\u2013") == "g4,g5"
    assert (
        views_queue._format_machine_list(["worker-a", "worker-b"], all_machine_names={"worker-a", "worker-b"}, dash="-")
        == "worker-a,worker-b"
    )
    assert (
        views_queue._format_machine_list(["g01", "g02", "g03"], all_machine_names={"g01", "g02", "g03"}, dash="\u2013")
        == "g01,g02,g03"
    )
    assert views_queue._format_machine_list(["g9", "g10"], all_machine_names={"g9", "g10"}, dash="\u2013") == "g9,g10"
    assert (
        views_queue._format_machine_list(["g1", "g2", "g1", "g3"], all_machine_names={"g1", "g2", "g3"}, dash="\u2013")
        == "g1\u2013g3"
    )
    assert (
        views_queue._format_machine_list(["g1", "g2", "g3"], all_machine_names={"g1", "g2", "g3", "g1-g3"}, dash="-")
        == "g1,g2,g3"
    )
    assert (
        views_queue._format_machine_list(
            ["g1", "g2", "g3"], all_machine_names={"g1", "g2", "g3", "g1-g3"}, dash="\u2013"
        )
        == "g1,g2,g3"
    )

    long_machine = "m-" + ("a" * 62)
    long_m_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name=long_machine,
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=tuple(range(10)),  # >8 GPUs compact bar
                usable_gpus=3,
                free_cpus=16,
                candidates=(
                    {
                        "task_id": "t-longm-0001",
                        "name": "eval-task",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                ),
            ),
            QueueMachineSummary(
                machine_name="cpu-only",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(),
                usable_gpus=0,
                free_cpus=8,
                candidates=(),
            ),
        ),
        paused_queued_task_ids=tuple(f"tpause{i:06d}" for i in range(1, 8)),
    )
    for width in (40, 69, 70, 80, 100, 120):
        ctx_w = RenderContext(format="human", details=True, color=False, unicode=True, terminal_width=width)
        rendered_w = views_queue.render_queue(long_m_view, ctx_w)
        assert "[ 3/10 unreserved ]" in rendered_w
        assert ("[ no GPUs ]" if width >= 100 else "[ 0 GPUs ]") in rendered_w
        for idx in range(1, 8):
            assert f"tpause{idx:06d}" in rendered_w  # every paused ID stays intact
        in_queue_body = False
        for line in rendered_w.splitlines():
            if line == "Machines":
                in_queue_body = True
            if line.startswith("Next: ") or line == "Details":
                in_queue_body = False
            if in_queue_body:
                assert display_width(line) <= width - 1, f"width={width} line exceeded eff_width {width - 1}: {line!r}"
            elif not line.startswith("Next: "):
                assert display_width(line) <= width, f"width={width} line overflowed: {line!r}"

    # Capped GPU and CPU omission footers wrap strictly within eff_width (width - 1) at 40 and 80 cols
    # under both verified and non-verified coverage.
    cpu_22_cands = tuple(
        {
            "task_id": f"tcpu{i:08d}",
            "name": f"cpu-job-{i:02d}",
            "lane": "cpu",
            "width": 1,
            "queue_rank": 100 + i,
            "status": "waiting_cpus",
        }
        for i in range(1, 23)
    )
    for is_ver, cov_obj in (
        (True, _cov()),
        (False, _cov(CoverageState.PARTIAL, ReasonRef("projections", "budget_exhausted"))),
    ):
        capped_both = QueueView(
            coverage=cov_obj,
            machines=(
                QueueMachineSummary(
                    machine_name="g1",
                    registration_status="eligible",
                    capacity_known=True,
                    visible_gpus=(0,),
                    usable_gpus=0,
                    free_cpus=0,
                    candidates=(*g1_cands, *g2_cands, *cpu_22_cands),
                ),
            ),
        )
        for width in (40, 80):
            out_cap = views_queue.render_queue(
                capped_both,
                RenderContext(format="human", details=False, color=False, unicode=True, terminal_width=width),
            )
            obs_word = "" if is_ver else "observed "
            assert f"more {obs_word}GPU" in out_cap
            assert f"more {obs_word}CPU" in out_cap
            in_body = False
            for line in out_cap.splitlines():
                if line == "Machines":
                    in_body = True
                if line.startswith("Next: "):
                    in_body = False
                if in_body:
                    assert display_width(line) <= width - 1, (
                        f"capped (verified={is_ver}, width={width}) exceeded {width - 1}: {line!r}"
                    )

    # 4. Separate NO_COLOR vs ASCII checks (ASCII preserves printable Unicode user text while keeping chrome ASCII).
    uni_task_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=1,
                candidates=(
                    {
                        "task_id": "t-uni-000001",
                        "name": "实验-模型-α",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    no_color_out = views_queue.render_queue(
        uni_task_view, RenderContext(format="human", color=False, unicode=True, terminal_width=100, is_tty=True)
    )
    assert "\x1b[" not in no_color_out
    assert "[ ■□ 1/2 unreserved ]" in no_color_out

    ascii_uni_text = views_queue.render_queue(
        uni_task_view, RenderContext(format="human", color=False, unicode=False, terminal_width=100, is_tty=False)
    )
    assert "实验-模型-α" in ascii_uni_text
    assert "[ #. 1/2 unreserved ]" in ascii_uni_text
    assert "·" not in ascii_uni_text and "■" not in ascii_uni_text

    # 5. ANSI --watch frame test at 80x24: exact 79-cell ASCII and CJK lines do not double-wrap; IDs stay intact.
    # For `  #1  wtch00000001  ` (20) + name (55) + `  1G` (4) == exact 79 cells.
    watch_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1, 2, 3),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "wtch00000001",
                        "name": "a" * 55,
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                    {
                        "task_id": "wtch00000002",
                        "name": "实" * 10 + "-模型配置参数-" + "验" * 10 + "x",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 2,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
        paused_queued_task_ids=tuple(f"wpause{i:06d}" for i in range(1, 7)),
    )
    watch_ctx = RenderContext(format="human", color=True, unicode=True, terminal_width=80, is_tty=True)
    rendered_watch = views_queue.render_queue(watch_view, watch_ctx)
    rendered_watch_plain = strip_ansi(rendered_watch)
    ascii_watch_row = next(
        ln for ln in rendered_watch_plain.splitlines() if "wtch00000001" in ln and not ln.startswith("Next:")
    )
    cjk_watch_row = next(
        ln for ln in rendered_watch_plain.splitlines() if "wtch00000002" in ln and not ln.startswith("Next:")
    )
    assert display_width(ascii_watch_row) == 79, (
        f"expected exact 79-cell ASCII row, got {display_width(ascii_watch_row)}: {ascii_watch_row!r}"
    )
    assert display_width(cjk_watch_row) == 79, (
        f"expected exact 79-cell CJK row, got {display_width(cjk_watch_row)}: {cjk_watch_row!r}"
    )
    buf = io.StringIO()
    WatchLoop(
        lambda: WatchFrame(payload=watch_view, rendered_human=rendered_watch, terminal=True),
        stdout=buf,
        use_ansi=True,
        width=80,
        height=24,
        interval_seconds=0.0,
        sleep=lambda _: None,
    ).run()
    watch_plain = strip_ansi(buf.getvalue())
    assert ascii_watch_row in watch_plain
    assert cjk_watch_row in watch_plain
    for idx in range(1, 7):
        assert f"wpause{idx:06d}" in watch_plain
    # Every non-Next line rendered by render_queue appears intact (not double-wrapped) inside watch output.
    for line in rendered_watch_plain.splitlines():
        if not line.startswith("Next: "):
            assert display_width(line) <= 79, f"watch 80x24 line exceeded 79 cells: {line!r}"
            if line.strip():
                assert line in watch_plain, f"watch 80x24 unexpectedly wrapped line: {line!r}"

    # Oversized queue_rank (10**19) + ASCII Gather tag at 40 cols must never split copyable 12-char Task ID in watch mode.
    huge_rank_view = QueueView(
        coverage=_cov(),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0,),
                usable_gpus=0,
                candidates=(
                    {
                        "task_id": "kj1xf8tbg4vq",
                        "name": "huge-rank-gather",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 10**19,
                        "status": "gather_target",
                    },
                    {
                        "task_id": "norm00000001",
                        "name": "normal-rank-peer",
                        "lane": "gpu",
                        "width": 1,
                        "queue_rank": 1,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    huge_rank_ctx = RenderContext(format="human", color=False, unicode=False, terminal_width=40, is_tty=True)
    rendered_huge_rank = views_queue.render_queue(huge_rank_view, huge_rank_ctx)
    buf_huge = io.StringIO()
    WatchLoop(
        lambda: WatchFrame(payload=huge_rank_view, rendered_human=rendered_huge_rank, terminal=True),
        stdout=buf_huge,
        use_ansi=True,
        width=40,
        height=24,
        interval_seconds=0.0,
        sleep=lambda _: None,
    ).run()
    huge_watch_plain = strip_ansi(buf_huge.getvalue())
    huge_row = next(ln for ln in rendered_huge_rank.splitlines() if "kj1xf8tbg4vq" in ln and not ln.startswith("Next:"))
    norm_row = next(ln for ln in rendered_huge_rank.splitlines() if "norm00000001" in ln and not ln.startswith("Next:"))
    assert display_width(huge_row) <= 39
    assert display_width(norm_row) <= 39
    assert huge_row in huge_watch_plain
    assert norm_row in huge_watch_plain
    assert "#10000000000000000000" in rendered_huge_rank

    # 6. Nonempty PARTIAL (budget_exhausted) and UNVERIFIED (coverage-vector invalidation) use observational wording
    # and preserve unverified precedence over budget_exhausted.
    degraded_cands = tuple(
        {
            "task_id": f"tdeg{i:08d}",
            "name": f"deg-job-{i:02d}",
            "lane": "gpu",
            "width": 1,
            "queue_rank": i,
            "status": "waiting_gpus",
        }
        for i in range(1, 23)
    )
    unv_budget_view = QueueView(
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("projections", "coverage_vector_changed")),
        budget_exhausted=True,
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=1,
                candidates=degraded_cands,
            ),
        ),
    )
    unv_out = strip_ansi(views_queue.render_queue(unv_budget_view, _TTY_120))
    assert "● Queue · unverified" in unv_out
    assert "  g1  [ ? GPUs ]  22 observed" in unv_out
    assert "22 waiting" not in unv_out
    assert "GPU queue (22 observed)" in unv_out
    assert "... 2 more observed GPU tasks" in unv_out
    assert "Observation budget exhausted" in unv_out

    for cov_state, reason_code, hero_lbl in (
        (CoverageState.PARTIAL, "budget_exhausted", "● Queue · degraded"),
        (CoverageState.INCOMPLETE, "pending_writes", "● Queue · degraded"),
    ):
        deg_view = QueueView(
            coverage=_cov(cov_state, ReasonRef("projections", reason_code)),
            budget_exhausted=(cov_state == CoverageState.PARTIAL),
            machines=unv_budget_view.machines,
        )
        deg_out = strip_ansi(views_queue.render_queue(deg_view, _TTY_120))
        assert hero_lbl in deg_out
        assert "  g1  [ ? GPUs ]  22 observed" in deg_out
        assert "GPU queue (22 observed)" in deg_out
        assert "... 2 more observed GPU tasks" in deg_out

    # 7. Huge rank + long ID fallback at 40 cols never splits task_id; Gather target omitted from candidates;
    # stopped local agent and blocked idle_summary cues stay intact.
    edge_view = QueueView(
        coverage=_cov(),
        idle_summary=QueueIdleSummary(capability_status="blocked"),
        machines=(
            QueueMachineSummary(
                machine_name="g1",
                registration_status="eligible",
                capacity_known=True,
                visible_gpus=(0, 1),
                usable_gpus=0,
                gather={"phase": "ACTIVE", "target_task_id": "t-omitted-01", "requested_gpus": 2},
                candidates=(
                    {
                        "task_id": "synthetic-very-long-task-id-0123456789",
                        "name": "huge-rank-job",
                        "lane": "gpu",
                        "width": 2,
                        "queue_rank": 999999,
                        "status": "waiting_gpus",
                    },
                ),
            ),
        ),
    )
    edge_40 = views_queue.render_queue(
        edge_view,
        RenderContext(
            format="human",
            color=False,
            unicode=True,
            terminal_width=40,
            is_tty=False,
            local_agent_running=False,
        ),
    )
    assert "synthetic-very-long-task-id-0123456789" in edge_40
    assert "Gather ACTIVE t-omitted-01 (2G)" in edge_40
    assert "Local agent is stopped" in edge_40
    assert "Idle job blocked" in edge_40


def test_agent_status_and_machine_status_idle_job_hierarchy_and_projects() -> None:
    long_proj = "/inspire/hdd/tenant_predefaa-9a1b-4522-bb10-8850f313be13/global_user/6168-liuweiqi/proj/ziformer/.qexp"
    tty_80 = RenderContext(format="human", details=False, color=True, unicode=True, terminal_width=80, is_tty=True)
    tty_details = RenderContext(format="human", details=True, color=True, unicode=True, terminal_width=80, is_tty=True)

    # 1. Running healthy agent with unconfigured idle job: Machine + Healthy, Idle job below, Projects heading, no telemetry noise.
    unset_view = AgentStatusView(
        coverage=_cov(),
        meta=_meta(),
        runtime_root="/var/lib/qexp/rt",
        lifecycle_state="ACTIVE",
        summary_health_state="healthy",
        telemetry_coverage="complete",
        idle_summary=QueueIdleSummary(configured_enabled=None, capability_status="disabled"),
        pid=9074,
        process_alive=True,
        cli_version="1.5.6",
        agent_version="1.5.6",
        projects=({"project_id": "p1", "shared_root": long_proj, "enabled": True},),
    )
    tty_out = views_health.render_agent_status(unset_view, tty_80)
    plain_tty = strip_ansi(tty_out)
    lines = plain_tty.splitlines()
    assert lines[0] == "● qexp agent v1.5.6 · running · PID 9074"
    assert lines[1] == "  Machine g3 · Healthy"
    assert lines[2] == "  Idle job not configured"
    assert "Health healthy" not in plain_tty
    assert "Telemetry" not in plain_tty
    assert "Projects (1):" in plain_tty
    assert "/.qexp" not in plain_tty
    assert "/inspire/…/" in plain_tty
    assert plain_tty.splitlines()[5].endswith("/proj/ziformer")
    assert all(display_width(ln) <= 80 for ln in plain_tty.splitlines())
    assert "\x1b[" in tty_out

    plain_out = views_health.render_agent_status(unset_view, _PLAIN)
    assert "qexp agent v1.5.6 · running · PID 9074" in plain_out
    assert "Machine g3 · Healthy" in plain_out
    assert "Idle job not configured" in plain_out
    assert "Projects (1):" in plain_out
    assert f"  * {long_proj[: -len('/.qexp')]}" in plain_out
    assert "Telemetry" not in plain_out

    det_out = strip_ansi(views_health.render_agent_status(unset_view, tty_details))
    assert "Telemetry coverage" in det_out
    assert "complete" in det_out
    assert long_proj[: -len("/.qexp")] in det_out

    # 2. Agent status: disabled idle job + all live healthy idle job phases below Machine context line.
    for idle_summary, expected_line in (
        (QueueIdleSummary(configured_enabled=False, capability_status="disabled"), "Idle job disabled"),
        (
            QueueIdleSummary(
                configured_enabled=True,
                capability_status="healthy",
                lease_phase="RUNNING",
                resolved_gpu_ids=(7,),
            ),
            "Idle job running (GPU 7)",
        ),
        (
            QueueIdleSummary(
                configured_enabled=True,
                capability_status="healthy",
                lease_phase="ARMED",
                resolved_gpu_ids=(0, 1),
            ),
            "Idle job running (GPUs 0,1)",
        ),
        (
            QueueIdleSummary(
                configured_enabled=True,
                capability_status="healthy",
                lease_phase="STOPPING",
                resolved_gpu_ids=(7,),
            ),
            "Idle job stopping (GPU 7)",
        ),
        (
            QueueIdleSummary(
                configured_enabled=True,
                capability_status="healthy",
                lease_phase="PREPARING",
            ),
            "Idle job preparing",
        ),
        (
            QueueIdleSummary(
                configured_enabled=True,
                capability_status="healthy",
                advisory_state="waiting",
            ),
            "Idle job waiting",
        ),
    ):
        view = AgentStatusView(
            coverage=_cov(),
            meta=_meta(),
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="ACTIVE",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            idle_summary=idle_summary,
            pid=9074,
            process_alive=True,
            cli_version="1.5.6",
            agent_version="1.5.6",
        )
        out_lines = strip_ansi(views_health.render_agent_status(view, _TTY_120)).splitlines()
        ctx_idx = next(i for i, ln in enumerate(out_lines) if "Machine g3 · Healthy" in ln)
        idle_idx = next(i for i, ln in enumerate(out_lines) if expected_line in ln)
        assert idle_idx == ctx_idx + 1
        assert "Projects: none" not in out_lines

    # 3. Cleanly stopped agent (unverified telemetry_unavailable) renders stopped + CLI version without bogus Health/Telemetry noise.
    stopped_view = AgentStatusView(
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("agent", "telemetry_unavailable")),
        meta=_meta(),
        runtime_root="/var/lib/qexp/rt",
        lifecycle_state="STOPPED",
        summary_health_state="unknown",
        telemetry_coverage="unavailable",
        idle_summary=QueueIdleSummary(configured_enabled=None, capability_status="disabled"),
        process_alive=False,
        cli_version="1.5.6",
        agent_version=None,
    )
    stopped_plain = strip_ansi(views_health.render_agent_status(stopped_view, _TTY_120))
    stopped_lines = stopped_plain.splitlines()
    assert stopped_lines[0] == "○ qexp agent · stopped · CLI v1.5.6"
    assert stopped_lines[1] == "  Machine g3"
    assert stopped_lines[2] == "  Idle job not configured"
    assert "(unverified)" not in stopped_plain
    assert "Health" not in stopped_plain
    assert "Telemetry" not in stopped_plain
    assert "Next: qexp agent start" in stopped_plain

    # 4. Degraded health + real partial/unavailable telemetry coverage + disabled/name_mismatch tags + narrow 40-col fit + unreadable registry.
    degraded_view = AgentStatusView(
        coverage=_cov(CoverageState.PARTIAL, ReasonRef("agent", "telemetry_partial")),
        meta=_meta(),
        runtime_root="/var/lib/qexp/rt",
        lifecycle_state="ACTIVE",
        summary_health_state="degraded",
        telemetry_coverage="partial",
        idle_summary=QueueIdleSummary(
            configured_enabled=True,
            capability_status="degraded",
            detail="Idle job is waiting to retry after 2 failure(s).",
        ),
        pid=9074,
        process_alive=True,
        cli_version="1.5.6",
        agent_version="1.5.6",
        projects=(
            {"project_id": "p1", "shared_root": "/shared/proj-a/.qexp", "enabled": False},
            {"project_id": "p2", "shared_root": "/shared/proj-b/.qexp", "enabled": True, "status": "name_mismatch"},
        ),
    )
    deg_plain = views_health.render_agent_status(degraded_view, _PLAIN)
    assert "Diagnostics incomplete" in deg_plain
    assert "Observation partial" not in deg_plain
    assert "Idle job degraded: Idle job is waiting to retry after 2 failure(s)." in deg_plain
    assert "qexp agent config idle-job show" in deg_plain
    assert "Projects (2):" in deg_plain
    assert "  - /shared/proj-a (disabled)" in deg_plain
    assert "  - /shared/proj-b (name mismatch)" in deg_plain

    # Verified complete telemetry + degraded health renders "Machine g3 · Degraded" (never "Health degraded").
    deg_complete = views_health.render_agent_status(
        AgentStatusView(
            coverage=_cov(),
            meta=_meta(),
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="ACTIVE",
            summary_health_state="degraded",
            telemetry_coverage="complete",
            process_alive=True,
            cli_version="1.5.6",
            agent_version="1.5.6",
        ),
        _PLAIN,
    )
    assert "Machine g3 · Degraded" in deg_complete
    assert "Health degraded" not in deg_complete

    # Real unavailable telemetry on a live process surfaces the plain-language cue without duplicate generic coverage cue,
    # and unreadable registry renders Projects: unavailable rather than Projects: none.
    unavail_live = AgentStatusView(
        coverage=_cov(CoverageState.UNVERIFIED, ReasonRef("agent", "telemetry_unavailable")),
        meta=_meta(),
        runtime_root="/var/lib/qexp/rt",
        lifecycle_state="ACTIVE",
        summary_health_state="unknown",
        telemetry_coverage="unavailable",
        process_alive=True,
        cli_version="1.5.6",
        warnings=("registry_unreadable: PermissionError",),
    )
    unavail_plain = views_health.render_agent_status(unavail_live, _PLAIN)
    assert "Agent diagnostics unavailable" in unavail_plain
    assert "qexp agent status --details" in unavail_plain
    assert "Observation unverified" not in unavail_plain
    assert "Projects: unavailable" in unavail_plain
    assert "Projects: none" not in unavail_plain

    unavail_det = views_health.render_agent_status(unavail_live, _DETAILS)
    assert "Agent diagnostics unavailable" in unavail_det
    assert "qexp agent status --details" not in unavail_det

    # Combined disabled + name_mismatch tags respect narrow 40-column TTY budget.
    tty_40 = RenderContext(format="human", details=False, color=True, unicode=True, terminal_width=40, is_tty=True)
    narrow_proj = views_health.render_agent_status(
        {
            "process_alive": True,
            "summary_health_state": "healthy",
            "telemetry_coverage": "complete",
            "projects": [
                {
                    "enabled": False,
                    "status": "name_mismatch",
                    "shared_root": "/shared/tenant/other/long/project/myapp/.qexp",
                }
            ],
        },
        tty_40,
    )
    narrow_plain = strip_ansi(narrow_proj)
    assert all(display_width(ln) <= 40 for ln in narrow_plain.splitlines())
    assert "myapp (disabled, name mismatch)" in narrow_plain

    # 5. qexp status (render_machine_status & render_status): quiet when disabled/unset, live phase below Agent context line.
    for renderer in (views_health.render_machine_status, views_health.render_status):
        quiet_out = renderer(
            MachineStatusView(
                coverage=_cov(),
                runtime_root="/var/lib/qexp/rt",
                healthy=True,
                intake="ready",
                machine_name="g3",
                agent_running=True,
                summary_health_state="healthy",
                idle_summary=QueueIdleSummary(configured_enabled=None, capability_status="disabled"),
            ),
            _PLAIN,
        )
        assert "Idle job" not in quiet_out

        running_out = strip_ansi(
            renderer(
                MachineStatusView(
                    coverage=_cov(),
                    runtime_root="/var/lib/qexp/rt",
                    healthy=True,
                    intake="ready",
                    machine_name="g3",
                    agent_running=True,
                    summary_health_state="healthy",
                    idle_summary=QueueIdleSummary(
                        configured_enabled=True,
                        capability_status="healthy",
                        lease_phase="RUNNING",
                        resolved_gpu_ids=(7,),
                    ),
                ),
                _TTY_120,
            )
        )
        r_lines = running_out.splitlines()
        agent_idx = next(i for i, ln in enumerate(r_lines) if "Agent running" in ln)
        idle_idx = next(i for i, ln in enumerate(r_lines) if "Idle job running (GPU 7)" in ln)
        assert idle_idx == agent_idx + 1
