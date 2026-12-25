"""Focused regression tests for Round-2 Audit Fix Track R2-C6."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qqtools.plugins.qexp.app.cli.output.components import StyleContext, Table, TableColumn, render_table
from qqtools.plugins.qexp.app.cli.output.hints import build_next_hints
from qqtools.plugins.qexp.app.cli.output.registry import OutputKind, RenderContext
from qqtools.plugins.qexp.app.cli.output.views_health import render_status
from qqtools.plugins.qexp.app.cli.output.views_lifecycle import render_project_operation
from qqtools.plugins.qexp.app.cli.output.views_task import (
    _summary_row_elapsed,
    _task_column_spec,
    render_submission,
    render_task_queue_control,
    render_task_recover_prelaunch,
)
from qqtools.plugins.qexp.app.cli.watch import WatchFrame, WatchLoop
from qqtools.plugins.qexp.app.queries._task_io import validate_archive_payload
from qqtools.plugins.qexp.app.queries.agent_health import _assess_binding_name_mismatch
from qqtools.plugins.qexp.app.queries.summary import _enrich_ps_rows


def _ctx(*, details: bool = False, width: int = 120) -> RenderContext:
    return RenderContext(color=False, unicode=False, terminal_width=width, details=details)


# --- A2-3: Failed / uncertain project disable must never suggest project enable ---


def test_a2_3_partial_disable_shows_durability_and_same_direction_retry() -> None:
    payload = {
        "action": "project_disabled",
        "status": "partially_committed",
        "requested_enabled": False,
        "effective_enabled": False,
        "inventory_converged": False,
        "reason": "inventory_mirror_incomplete",
        "binding": {"project_id": "proj-1", "shared_root": "/data/P", "machine_name": "gpu1", "enabled": False},
    }
    out = render_project_operation(payload, _ctx())
    assert "project enable" not in out
    assert "durability_status=partially_committed" in out
    assert "effective_enabled=False" in out
    assert "inventory_converged=False" in out
    assert "qexp project disable /data/P" in out


def test_a2_3_not_committed_disable_not_rendered_as_disabled_and_no_enable_hint() -> None:
    payload = {
        "action": "project_disabled",
        "status": "not_committed",
        "requested_enabled": False,
        "effective_enabled": True,
        "reason": "registry_not_committed",
        "binding": {"project_id": "proj-1", "shared_root": "/data/P", "machine_name": "gpu1", "enabled": True},
    }
    out = render_project_operation(payload, _ctx())
    assert "project enable" not in out
    assert "durability_status=not_committed" in out
    assert "effective_enabled=True" in out
    assert "qexp project disable /data/P" in out


def test_a2_3_outcome_unknown_disable_preserves_none_effective_enabled() -> None:
    payload = {
        "action": "project_disabled",
        "status": "outcome_unknown",
        "requested_enabled": False,
        "effective_enabled": None,
        "reason": "registry_outcome_unknown",
        "binding": {"project_id": "proj-1", "shared_root": "/data/P", "machine_name": "gpu1", "enabled": True},
    }
    out = render_project_operation(payload, _ctx())
    assert "effective_enabled=unknown" in out
    assert "project enable" not in out
    out_details = render_project_operation(payload, _ctx(details=True))
    assert "Enabled:" not in out_details
    assert "Durability status: outcome_unknown" in out_details


def test_a2_3_outcome_unknown_disable_hints_inspect_then_same_direction_retry() -> None:
    hints = build_next_hints(
        OutputKind.PROJECT_OPERATION,
        {"action": "disable", "durability_status": "outcome_unknown", "requested_enabled": False},
        project_path="/data/P",
    )
    assert all("project enable" not in h for h in hints)
    assert hints[0] == "qexp project list"
    assert "qexp project disable /data/P" in hints


# --- A2-9: Rebind human output preserves phase, generation, and continuation ---


def test_a2_9_rebind_prepared_not_completed_and_has_continuation() -> None:
    payload = {
        "action": "rebind",
        "phase": "prepared",
        "operation_id": "op-123",
        "project_id": "proj-1",
        "shared_root": "/data/P",
        "runtime_root": "/rt/custom",
    }
    out = render_project_operation(payload, _ctx())
    assert "completed" not in out.lower()
    assert "prepared" in out
    assert "op-123" in out
    assert "--runtime-root /rt/custom" in out
    assert "--operation-id op-123" in out


def test_a2_9_rebind_awaiting_confirmation_includes_successor_generation() -> None:
    payload = {
        "action": "rebind",
        "phase": "awaiting_confirmation",
        "operation_id": "op-456",
        "successor_generation": "gen-2",
        "project_id": "proj-1",
        "shared_root": "/data/P",
    }
    out = render_project_operation(payload, _ctx())
    assert "op-456" in out
    assert "gen-2" in out
    assert "--confirm-generation gen-2" in out
    out_details = render_project_operation(payload, _ctx(details=True))
    assert "gen-2" in out_details


def test_a2_9_rebind_uses_context_project_path_instead_of_dot() -> None:
    payload = {
        "action": "rebind",
        "phase": "awaiting_confirmation",
        "operation_id": "op-ctx",
        "successor_generation": "gen-7",
        "runtime_root": "/rt/alt",
    }
    ctx = RenderContext(color=False, unicode=False, terminal_width=120, project_path="/data/MyProj")
    out = render_project_operation(payload, ctx)
    assert "/data/MyProj" in out
    assert "admin rebind . " not in out
    assert "--runtime-root /rt/alt" in out
    assert "--confirm-generation gen-7" in out


def test_a2_9_rebind_busy_is_not_completed() -> None:
    payload = {
        "action": "rebind",
        "phase": "busy",
        "operation_id": "op-789",
        "project_id": "proj-1",
        "shared_root": "/data/P",
        "successor_generation": "gen-3",
    }
    # Without rebind_step="confirm", busy must NOT suggest --confirm-generation even when successor_generation is present.
    out = render_project_operation(payload, _ctx())
    assert "completed" not in out.lower()
    assert "busy" in out
    assert "--operation-id op-789" in out
    assert "--confirm-generation" not in out

    # Busy intermediate step keeps bare --operation-id even when successor_generation is present.
    out_inter = render_project_operation({**payload, "rebind_step": "install_successor"}, _ctx())
    assert "--operation-id op-789" in out_inter
    assert "--confirm-generation" not in out_inter
    assert "--authorize-rebind" not in out_inter

    # Busy prepare suggests --authorize-rebind (with --expected when present, or without when absent).
    out_prep_no_dig = render_project_operation({**payload, "rebind_step": "prepare"}, _ctx())
    assert "--authorize-rebind" in out_prep_no_dig
    assert "--confirm-generation" not in out_prep_no_dig

    busy_prepare = {**payload, "rebind_step": "prepare", "expected_digest": "dig-9"}
    out_prep = render_project_operation(busy_prepare, _ctx())
    assert "--authorize-rebind" in out_prep
    assert "--expected dig-9" in out_prep
    assert "--confirm-generation" not in out_prep

    # Busy confirm suggests --confirm-generation.
    busy_confirm = {**payload, "rebind_step": "confirm"}
    out_conf = render_project_operation(busy_confirm, _ctx())
    assert "--confirm-generation gen-3" in out_conf


# --- A2-12: Scoped reservation recovery hint and pending GPU cleanup ---


def test_a2_12_project_status_surfaces_reservation_unstick_hint() -> None:
    payload = {
        "project_id": "proj-1",
        "shared_root": "/data/P",
        "phase_counts": {"queued": 1},
        "registered_machines": ["gpu1"],
        "mount_qualified": True,
        "coverage": {"state": "verified"},
        "hints": [
            {
                "label": "Recover expired reservation",
                "command": "qexp admin unstick t1 --expected-target reservation:att1:fence1 -p /data/P",
            }
        ],
    }
    out = render_status(payload, _ctx())
    assert "reservation:att1:fence1" in out
    assert "admin unstick" in out


def test_a2_12_unstick_displays_shared_outcome_and_pending_gpu_cleanup() -> None:
    payload = {
        "action": "expire_prelaunch",
        "task_id": "task-1",
        "attempt_id": "att-1",
        "outcome": "expired",
        "shared_requeued": False,
        "committed_phase": "cancelled",
        "local_reservation_cleanup": "pending_local_cleanup",
    }
    out = render_task_recover_prelaunch(payload, _ctx())
    assert "Shared requeued no" in out
    assert "Committed phase cancelled" in out
    assert "pending_local_cleanup" in out
    assert "GPU remains occupied" in out

    out_details = render_task_recover_prelaunch(payload, _ctx(details=True))
    assert "pending_local_cleanup" in out_details
    assert "cancelled" in out_details


# --- S2-8: Consistent machine-name mismatch reporting ---


def test_s2_8_assess_binding_name_mismatch_and_status_cue() -> None:
    binding = SimpleNamespace(
        machine_name=SimpleNamespace(value="old-host"),
        shared_root="/data/my proj",
        project_id=SimpleNamespace(value="proj-1"),
    )
    mismatch = _assess_binding_name_mismatch(binding, "new-host")
    assert mismatch is not None
    assert mismatch["binding_machine_name"] == "old-host"
    assert mismatch["configured_machine_name"] == "new-host"
    opts = mismatch["repair_options"]
    assert len(opts) == 2
    assert "agent name --set-to old-host" in opts[0]
    assert "project disable '/data/my proj'" in opts[1]
    assert "project drain '/data/my proj'" in opts[1]
    assert "project remove '/data/my proj'" in opts[1]
    assert "project register '/data/my proj'" in opts[1]
    assert "machine rename" not in " ".join(opts)
    assert "admin rebind" not in " ".join(opts)
    assert _assess_binding_name_mismatch(binding, "old-host") is None

    from qqtools.plugins.qexp.app.queries.models import HintAction, ProjectStatusView
    from qqtools.plugins.qexp.kernel import ProofVerdict, ReasonRef
    from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

    psv = ProjectStatusView(
        project_id="proj-1",
        shared_root="/data/my proj",
        schema_format=7,
        phase_counts={},
        total_tasks=0,
        registered_machines=("new-host",),
        mount_qualified=True,
        readiness=(),
        coverage=CoverageEnvelope(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
        warnings=("name_mismatch: binding=old-host configured=new-host",),
        hints=(
            HintAction(
                label="Machine name mismatch: binding=old-host, configured=new-host",
                command=opts[0],
                reason=ReasonRef("machine", "name_mismatch"),
            ),
            HintAction(
                label="Or disable, drain, remove, and re-register project",
                command=opts[1],
                reason=ReasonRef("machine", "name_mismatch"),
            ),
        ),
    )
    status_out = render_status(psv, _ctx())
    assert "old-host" in status_out
    assert "new-host" in status_out
    assert "agent name --set-to old-host" in status_out
    assert "project disable" in status_out
    assert "project drain" in status_out
    assert "project remove" in status_out
    assert "machine rename" not in status_out
    assert "admin rebind" not in status_out


# --- S2-19: Human submission receipts include promised metadata ---


def test_s2_19_single_task_committed_receipt_shows_name_resources_placement() -> None:
    payload = {
        "outcome": "committed",
        "task_ids": ["t-001"],
        "submitted_tasks": [
            {
                "key": "train",
                "task_id": "t-001",
                "name": "resnet-train",
                "resources": "gpu=2",
                "placement": {"mode": "explicit", "machines": ["gpu-a", "gpu-b"]},
            }
        ],
    }
    out = render_submission(payload, _ctx())
    assert "t-001" in out
    assert "resnet-train" in out
    assert "gpu=2" in out
    assert "gpu-a,gpu-b" in out


def test_s2_19_multi_task_committed_receipt_pairs_and_bounds() -> None:
    entries = [
        {"key": f"job-{i}", "task_id": f"t-{i:03d}", "name": f"n-{i}", "resources": "cpu=1", "placement": "any"}
        for i in range(15)
    ]
    payload = {
        "outcome": "committed",
        "task_ids": [e["task_id"] for e in entries],
        "submitted_tasks": entries,
    }
    out = render_submission(payload, _ctx())
    assert "job-0 -> t-000" in out
    assert "job-11 -> t-011" in out
    assert "job-14 -> t-014" not in out
    assert "+3 more" in out


# --- S2-20: Execution duration excludes claimed_at ---


def test_s2_20_summary_row_elapsed_excludes_claimed_at_and_uses_process_created_at_then_running_at() -> None:
    style = StyleContext(color=False, unicode=False, width=100)
    now = datetime.now(timezone.utc)
    claimed = (now - timedelta(hours=2)).isoformat()
    running = (now - timedelta(seconds=65)).isoformat()
    proc_created = (now - timedelta(seconds=20)).isoformat()

    assert _summary_row_elapsed({"phase": "running", "claimed_at": claimed}, style) == ""
    assert _summary_row_elapsed({"phase": "running", "phase_changed_at": claimed}, style) == ""
    elapsed_run = _summary_row_elapsed({"phase": "running", "claimed_at": claimed, "running_at": running}, style)
    assert elapsed_run != "" and "h" not in elapsed_run
    elapsed_proc = _summary_row_elapsed(
        {"phase": "running", "running_at": running, "process_created_at": proc_created},
        style,
    )
    assert "s" in elapsed_proc and "m" not in elapsed_proc


def test_s2_20_enrich_ps_rows_emits_verified_timestamps_without_claimed_at() -> None:
    now = datetime.now(timezone.utc)
    claimed = (now - timedelta(hours=2)).isoformat()
    running = (now - timedelta(seconds=30)).isoformat()
    agg = SimpleNamespace(
        rev=SimpleNamespace(value=1),
        current_attempt=SimpleNamespace(
            attempt_id=SimpleNamespace(value="att-1"),
            attempt_number=1,
            phase="running",
            timestamps={"claimed_at": claimed, "running_at": running},
        ),
        active_claim=None,
        control=SimpleNamespace(cleanup_pending=False),
        phase="running",
        spec_ref=SimpleNamespace(live_progress=False),
        placement=SimpleNamespace(mode=SimpleNamespace(value="any"), machines=()),
        group_name=None,
        task_id=SimpleNamespace(value="t-1"),
    )
    reader = SimpleNamespace(read_task=lambda *_a, **_kw: agg)
    facade = SimpleNamespace(store=None)
    layout = SimpleNamespace(shared_root=Path("/data/P"), logs_dir=Path("/data/P/logs"))
    row = {"task_id": "t-1", "phase": "running", "source_task_rev": 1, "current_attempt_id": "att-1"}
    with (
        patch("qqtools.plugins.qexp.app.queries.summary.TaskId", side_effect=lambda v: SimpleNamespace(value=v)),
        patch("qqtools.plugins.qexp.app.queries.summary.verified_attempt_location", return_value=None),
        patch("qqtools.plugins.qexp.app.queries.summary.assess_claim_ownership", return_value=None),
        patch("qqtools.plugins.qexp.app.queries.summary._observe_live_progress_cached", return_value={}),
    ):
        (enriched,) = _enrich_ps_rows(facade, layout, reader, [row], budget=[5], include_dependencies=False)
    assert enriched.get("running_at") == running
    assert enriched.get("started_at") == running
    assert enriched.get("claimed_at") is None
    style = StyleContext(color=False, unicode=False, width=100)
    elapsed = _summary_row_elapsed(enriched, style)
    assert elapsed != "" and "h" not in elapsed


def test_s2_20_archive_attempt_summary_ignores_claimed_at() -> None:
    tid = SimpleNamespace(value="task-1")
    from qqtools.plugins.qexp.project import FORMAT_VERSION

    payload = {
        "schema_format": FORMAT_VERSION,
        "kind": "attempt_archive",
        "attempt_id": "att-1",
        "task_id": "task-1",
        "attempt_number": 1,
        "terminal_phase": "succeeded",
        "closed_tx_id": "tx-1",
        "closed_at": "2026-01-01T00:05:00Z",
        "timestamps": {"claimed_at": "2026-01-01T00:00:00Z"},
    }
    with patch("qqtools.plugins.qexp.app.queries._task_io.parse_aid") as mock_parse:
        mock_parse.return_value = SimpleNamespace(attempt_number=1)
        summary = validate_archive_payload(payload, tid)
    assert summary is not None
    assert summary.started_at is None


# --- S2-23: _enrich_ps_rows gates dependency reads on include_dependencies ---


def test_s2_23_enrich_ps_rows_skips_dependency_reads_when_disabled() -> None:
    agg = SimpleNamespace(
        rev=SimpleNamespace(value=1),
        current_attempt=None,
        phase="queued",
        spec_ref=SimpleNamespace(live_progress=False),
        placement=SimpleNamespace(mode=SimpleNamespace(value="any"), machines=()),
        group_name=None,
        task_id=SimpleNamespace(value="t-1"),
        depends_on_blob_ref="blob-1",
    )
    reader = SimpleNamespace(read_task=lambda *_a, **_kw: agg)
    facade = SimpleNamespace(store=None)
    layout = SimpleNamespace(shared_root=Path("/data/P"), logs_dir=Path("/data/P/logs"))
    row = {"task_id": "t-1", "phase": "queued", "source_task_rev": 1, "current_attempt_id": None}

    with (
        patch("qqtools.plugins.qexp.app.queries.summary.TaskId", side_effect=lambda v: SimpleNamespace(value=v)),
        patch("qqtools.plugins.qexp.app.queries.summary.read_task_depends_on_blob") as mock_deps,
        patch("qqtools.plugins.qexp.app.queries.summary.verified_attempt_location", return_value=None),
    ):
        _enrich_ps_rows(facade, layout, reader, [row], budget=[5], include_dependencies=False)
        mock_deps.assert_not_called()

        mock_deps.return_value = ()
        _enrich_ps_rows(facade, layout, reader, [row], budget=[5], include_dependencies=True)
        mock_deps.assert_called_once()


# --- S2-24: Task table preserves placement/activity/overall and uses 48-cell reason limit ---


def test_s2_24_table_column_no_truncate_and_reason_limit() -> None:
    style = StyleContext(color=False, unicode=False, width=60)
    assert _task_column_spec("placement", style).no_truncate is True
    assert _task_column_spec("activity", style).no_truncate is True
    assert _task_column_spec("overall-progress", style).no_truncate is True
    assert _task_column_spec("reason", style).max_width == 48
    assert _task_column_spec("note", style).max_width == 48

    long_placement = "node-alpha,node-beta,node-gamma,node-delta-01"
    table = Table(
        columns=(
            TableColumn("Task ID", copyable_id=True),
            TableColumn("Placement", no_truncate=True),
        ),
        rows=(("task-123456", long_placement),),
    )
    rendered = render_table(table, style)
    assert long_placement in rendered
    narrow_rendered = render_table(table, StyleContext(color=False, unicode=False, width=36))
    assert "Placement:" in narrow_rendered
    assert long_placement in narrow_rendered


# --- A2-15: Mixed queue dry-run summary skipped count ---


def test_a2_15_mixed_dry_run_summary_preserves_actual_skipped_count() -> None:
    payload = {
        "operation": "pause",
        "dry_run": True,
        "applied_count": 0,
        "skipped_count": 1,
        "failed_count": 0,
        "items": [
            {"task_id": "t-a", "status": "dry_run", "details": {"dry_run": True, "eligible": True}},
            {"task_id": "t-b", "status": "skipped", "reason": "already_paused"},
        ],
    }
    out = render_task_queue_control(payload, _ctx())
    assert "1 previewed" in out
    assert "1 skipped" in out


# --- A2-16: WatchLoop rejects stale concurrent-transition terminal frames ---


def test_a2_16_watch_loop_resamples_stale_task_show_view_dataclass_then_stops() -> None:
    from qqtools.plugins.qexp.app.queries.models import TaskShowView
    from qqtools.plugins.qexp.kernel import ProofVerdict, ReasonRef
    from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

    stale_view = TaskShowView(
        "t-1",
        "job",
        "failed",
        observation_state="unavailable",
        coverage=CoverageEnvelope(
            CoverageState.UNVERIFIED,
            ProofVerdict.STALE,
            reason=ReasonRef("query", "concurrent_transition"),
        ),
        reason=ReasonRef("query", "concurrent_transition"),
        warnings=("concurrent_transition_detected",),
    )
    healthy_view = TaskShowView(
        "t-1",
        "job",
        "succeeded",
        observation_state="available",
        coverage=CoverageEnvelope(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
    )
    frames = iter(
        [
            WatchFrame(payload=stale_view, rendered_human="stale failed frame", terminal=True),
            WatchFrame(payload=healthy_view, rendered_human="verified succeeded frame", terminal=True),
        ]
    )
    calls = 0

    def _fetch() -> WatchFrame:
        nonlocal calls
        calls += 1
        return next(frames)

    import io

    buf = io.StringIO()
    loop = WatchLoop(_fetch, interval_seconds=0.0, stdout=buf, max_iterations=5)
    rc = loop.run()
    assert rc == 0
    assert calls == 2


def test_a2_16_watch_loop_stops_on_verified_missing_and_cleaned_dataclass_frames() -> None:
    import io

    from qqtools.plugins.qexp.app.queries.models import TaskShowView
    from qqtools.plugins.qexp.kernel import ProofVerdict, ReasonRef
    from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

    for phase, code in (("missing", "task_not_found"), ("cleaned", "task_cleaned")):
        calls = 0

        def _fetch(_p: str = phase, _c: str = code) -> WatchFrame:
            nonlocal calls
            calls += 1
            return WatchFrame(
                payload=TaskShowView(
                    "t-1",
                    "t-1",
                    _p,
                    observation_state="unavailable",
                    coverage=CoverageEnvelope(CoverageState.VERIFIED, ProofVerdict.VERIFIED),
                    reason=ReasonRef("query", _c),
                ),
                rendered_human=f"{_p} frame",
                terminal=True,
            )

        buf = io.StringIO()
        loop = WatchLoop(_fetch, interval_seconds=0.0, stdout=buf, max_iterations=5)
        assert loop.run() == 0
        assert calls == 1
