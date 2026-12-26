"""Regression tests for Track 4 audit fixes (B-4 stale instance telemetry, B-10 diagnostics filtering)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.telemetry.health import TelemetrySnapshotView
from qqtools.plugins.qexp.app.queries import QueryFacade, inspect_agent_status, inspect_diagnostics
from qqtools.plugins.qexp.app.queries import agent_health as agent_health_mod
from qqtools.plugins.qexp.app.queries.models import QueueIdleSummary
from qqtools.plugins.qexp.kernel import InstanceId, ReasonRef, RuntimeId
from qqtools.plugins.qexp.machine import MachinePaths, PreemptibleLeaseObservation

_INST_A = "a" * 32
_INST_B = "b" * 32
_RUNTIME_ID = "1" * 64


def _make_owner(instance_id: str, pid: int, boot_id: str = "boot-b") -> SimpleNamespace:
    return SimpleNamespace(
        instance_id=InstanceId(instance_id),
        pid=pid,
        boot_id=SimpleNamespace(value=boot_id),
        start_ticks=12345,
    )


def _patch_agent_status_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    owner: SimpleNamespace | None,
    snapshot: TelemetrySnapshotView | None,
    agent_running: bool | None = True,
    idle_instance_ids: list[str | None] | None = None,
) -> None:
    paths = MachinePaths(tmp_path, allow_volatile_for_test=True)
    ident = SimpleNamespace(runtime_id=RuntimeId(_RUNTIME_ID), host_id=SimpleNamespace(value="host-1"))
    config = SimpleNamespace(agent_mode="daemon", machine_name=SimpleNamespace(value="m1"))
    lifecycle = SimpleNamespace(owner=owner, state="ACTIVE")

    monkeypatch.setattr(
        agent_health_mod,
        "_build_local_context",
        lambda facade, runtime_root, **kwargs: (
            paths,
            ident,
            config,
            lifecycle,
            snapshot,
            agent_running,
            owner.instance_id if owner is not None else None,
            [],
            [],
        ),
    )
    monkeypatch.setattr(
        agent_health_mod,
        "_safe_observe_capacity",
        lambda facade, paths, **kwargs: (None, PreemptibleLeaseObservation(False, False, None, None)),
    )

    def _fake_idle_summary(paths: Any, **kwargs: Any) -> QueueIdleSummary:
        if idle_instance_ids is not None:
            idle_instance_ids.append(kwargs.get("instance_id"))
        return QueueIdleSummary()

    monkeypatch.setattr(agent_health_mod, "_build_idle_summary", _fake_idle_summary)


class TestB4StaleInstanceTelemetry:
    """B-4: Live lifecycle owner must never inherit stale telemetry from a previous instance."""

    def test_stale_snapshot_from_previous_instance_is_suppressed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        owner_b = _make_owner(_INST_B, pid=22222, boot_id="boot-b")
        stale_snap_a = TelemetrySnapshotView(
            instance={
                "instance_id": _INST_A,
                "process": {"pid": 11111, "boot_id": "boot-a"},
                "sample_seq": 99,
                "agent_version": "0.0.1",
            },
            health={
                "instance_id": _INST_A,
                "sample_seq": 99,
                "state": "degraded",
                "reactor": {"state": "degraded"},
                "gpu_probe": {"ok": True, "count": 4},
            },
            faults={
                "instance_id": _INST_A,
                "sample_seq": 99,
                "coverage": "complete",
                "overflow_count": 2,
                "active": [{"code": "executor_hang_limit_exceeded", "subject_key": "worker_pool"}],
            },
            telemetry_coverage="partial",
            progress_evidence_stale=True,
            summary_health_state="degraded",
            reasons=(ReasonRef("agent", "executor_hang_limit_exceeded"),),
        )
        seen_idle_ids: list[str | None] = []
        _patch_agent_status_env(
            monkeypatch,
            tmp_path,
            owner=owner_b,
            snapshot=stale_snap_a,
            agent_running=True,
            idle_instance_ids=seen_idle_ids,
        )

        view = inspect_agent_status(QueryFacade(), runtime_root=tmp_path, allow_volatile_for_test=True)

        assert view.instance_id == _INST_B
        assert view.pid == 22222
        assert view.boot_id == "boot-b"
        assert view.process_alive is True
        assert view.sample_seq is None
        assert view.lanes == {}
        assert view.gpu_probe is None
        assert view.agent_version is None
        assert view.version_mismatch is False
        assert view.active_fault_count == 0
        assert view.overflow_count == 0
        assert view.telemetry_coverage == "unavailable"
        assert view.summary_health_state == "unknown"
        assert ReasonRef("agent", "telemetry_instance_mismatch") in view.reasons
        assert seen_idle_ids == [_INST_B]

    def test_partial_section_mismatch_in_health_is_suppressed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        owner_b = _make_owner(_INST_B, pid=22222, boot_id="boot-b")
        mixed_snap = TelemetrySnapshotView(
            instance={"instance_id": _INST_B, "sample_seq": 1},
            health={
                "instance_id": _INST_A,
                "sample_seq": 42,
                "state": "healthy",
                "heartbeat": {"state": "healthy"},
                "gpu_probe": {"ok": False},
            },
            faults=None,
            telemetry_coverage="partial",
            progress_evidence_stale=False,
            summary_health_state="incomplete",
            reasons=(),
        )
        _patch_agent_status_env(monkeypatch, tmp_path, owner=owner_b, snapshot=mixed_snap, agent_running=True)

        view = inspect_agent_status(QueryFacade(), runtime_root=tmp_path, allow_volatile_for_test=True)

        assert view.instance_id == _INST_B
        assert view.pid == 22222
        assert view.sample_seq is None
        assert view.lanes == {}
        assert view.gpu_probe is None
        assert view.telemetry_coverage == "unavailable"
        assert view.summary_health_state == "unknown"

    def test_matching_owner_and_snapshot_preserves_telemetry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        owner_b = _make_owner(_INST_B, pid=22222, boot_id="boot-b")
        snap_b = TelemetrySnapshotView(
            sample_seq=7,
            instance={
                "instance_id": _INST_B,
                "process": {"pid": 22222, "boot_id": "boot-b"},
                "sample_seq": 9,
                "agent_version": "0.0.1",
            },
            health={
                "instance_id": _INST_B,
                "sample_seq": 7,
                "state": "healthy",
                "heartbeat": {"state": "healthy"},
                "reactor": {"state": "healthy"},
                "gpu_probe": {"ok": True},
            },
            faults={
                "instance_id": _INST_B,
                "sample_seq": 7,
                "coverage": "complete",
                "overflow_count": 0,
                "active": [],
            },
            telemetry_coverage="complete",
            progress_evidence_stale=False,
            summary_health_state="healthy",
            reasons=(),
        )
        _patch_agent_status_env(monkeypatch, tmp_path, owner=owner_b, snapshot=snap_b, agent_running=True)

        view = inspect_agent_status(QueryFacade(), runtime_root=tmp_path, allow_volatile_for_test=True)

        assert view.instance_id == _INST_B
        assert view.pid == 22222
        assert view.boot_id == "boot-b"
        assert view.sample_seq == 7
        assert view.lanes == {"heartbeat": "healthy", "reactor": "healthy"}
        assert view.gpu_probe == {"ok": True}
        assert view.agent_version == "0.0.1"
        assert view.telemetry_coverage == "complete"
        assert view.summary_health_state == "healthy"

    def test_faults_only_instance_mismatch_is_suppressed(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        owner_b = _make_owner(_INST_B, pid=22222, boot_id="boot-b")
        faults_mismatch_snap = TelemetrySnapshotView(
            instance={"instance_id": _INST_B, "sample_seq": 5},
            health={"instance_id": _INST_B, "sample_seq": 5, "state": "healthy", "reactor": {"state": "healthy"}},
            faults={
                "instance_id": _INST_A,
                "sample_seq": 5,
                "coverage": "complete",
                "overflow_count": 1,
                "active": [{"code": "executor_hang_limit_exceeded", "subject_key": "worker_pool"}],
            },
            telemetry_coverage="partial",
            progress_evidence_stale=False,
            summary_health_state="degraded",
            reasons=(ReasonRef("agent", "executor_hang_limit_exceeded"),),
        )
        _patch_agent_status_env(monkeypatch, tmp_path, owner=owner_b, snapshot=faults_mismatch_snap, agent_running=True)

        view = inspect_agent_status(QueryFacade(), runtime_root=tmp_path, allow_volatile_for_test=True)

        assert view.instance_id == _INST_B
        assert view.pid == 22222
        assert view.sample_seq is None
        assert view.lanes == {}
        assert view.active_fault_count == 0
        assert view.overflow_count == 0
        assert view.telemetry_coverage == "unavailable"
        assert view.summary_health_state == "unknown"
        assert ReasonRef("agent", "telemetry_instance_mismatch") in view.reasons

    def test_build_local_context_suppresses_stale_progress_warning_on_mismatch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        owner_b = _make_owner(_INST_B, pid=22222, boot_id="boot-b")
        lifecycle = SimpleNamespace(owner=owner_b, state="ACTIVE")
        stale_snap = TelemetrySnapshotView(
            instance={"instance_id": _INST_A},
            health={"instance_id": _INST_A, "sample_seq": 9},
            faults=None,
            telemetry_coverage="partial",
            progress_evidence_stale=True,
            summary_health_state="degraded",
            reasons=(),
        )
        monkeypatch.setattr(
            agent_health_mod, "_read_lifecycle_and_identity", lambda paths, warnings: (None, None, lifecycle, [])
        )
        monkeypatch.setattr(
            agent_health_mod,
            "_verify_live_owner",
            lambda ident, lc, verified_cls, warnings: (None, True, owner_b.instance_id),
        )
        monkeypatch.setattr(agent_health_mod, "_load_telemetry_snapshot", lambda *args, **kwargs: stale_snap)

        *_, warnings = agent_health_mod._build_local_context(
            QueryFacade(), tmp_path, allow_volatile_for_test=True, now_mono=None
        )
        assert not any("progress_evidence_stale" in w for w in warnings)


class TestB10DiagnosticsFiltering:
    """B-10: Structured diagnostics filters must apply before limit/cursor pagination."""

    @staticmethod
    def _patch_diag_snapshot(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, active: list[dict[str, Any]], history: list[dict[str, Any]]
    ) -> None:
        paths = MachinePaths(tmp_path, allow_volatile_for_test=True)
        snapshot = TelemetrySnapshotView(
            instance={"instance_id": "inst-1"},
            health={"instance_id": "inst-1", "sample_seq": 1, "state": "degraded"},
            faults={
                "instance_id": "inst-1",
                "sample_seq": 1,
                "coverage": "complete",
                "overflow_count": 0,
                "active": active,
                "history_ring": history,
            },
            telemetry_coverage="complete",
            progress_evidence_stale=False,
            summary_health_state="degraded",
            reasons=(),
        )
        monkeypatch.setattr(
            agent_health_mod,
            "_build_local_context",
            lambda facade, runtime_root, **kwargs: (paths, None, None, None, snapshot, True, None, [], []),
        )

    def test_project_id_filter_runs_before_limit_pagination(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        active = [
            {"code": "project_snapshot_overdue", "subject_key": "proj-a:1", "details": {}},
            {"code": "project_snapshot_overdue", "subject_key": "proj-a:2", "details": {}},
            {"code": "project_snapshot_overdue", "subject_key": "proj-b:att-1", "details": {}},
            {"code": "executor_hang_limit_exceeded", "subject_key": "worker_pool", "details": {"project_id": "proj-b"}},
        ]
        self._patch_diag_snapshot(monkeypatch, tmp_path, active=active, history=[])

        page1 = inspect_diagnostics(QueryFacade(), mode="active", runtime_root=tmp_path, limit=1, project_id="proj-b")
        assert len(page1.items) == 1
        assert page1.items[0]["subject_key"] == "proj-b:att-1"
        assert page1.next_cursor == "1"

        page2 = inspect_diagnostics(
            QueryFacade(), mode="active", runtime_root=tmp_path, limit=1, cursor=page1.next_cursor, project_id="proj-b"
        )
        assert len(page2.items) == 1
        assert page2.items[0]["subject_key"] == "worker_pool"
        assert page2.next_cursor is None

    def test_reason_producer_scope_filters_apply_before_limit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        active = [
            {"code": "other_code", "subject_key": "dispatch", "details": {"producer": "sync", "scope": "global"}},
            {
                "code": "target_code",
                "subject_key": "proj-x:1",
                "details": {"producer": "reactor", "scope": "project"},
            },
            {
                "code": "target_code",
                "subject_key": "proj-y:1",
                "details": {"producer": "dispatch", "scope": "project"},
            },
        ]
        history = [
            {
                "code": "project_snapshot_overdue",
                "subject_key": "proj-a:1",
                "resolution_reason": "later_success_observed",
            },
            {
                "code": "project_snapshot_overdue",
                "subject_key": "proj-b:1",
                "resolution_reason": "manual_clear",
            },
        ]
        self._patch_diag_snapshot(monkeypatch, tmp_path, active=active, history=history)

        res = inspect_diagnostics(
            QueryFacade(),
            mode="active",
            runtime_root=tmp_path,
            limit=1,
            reason="target_code",
            producer="dispatch",
            scope="project",
        )
        assert [i["subject_key"] for i in res.items] == ["proj-y:1"]
        assert res.next_cursor is None

        hist_res = inspect_diagnostics(
            QueryFacade(),
            mode="history",
            runtime_root=tmp_path,
            limit=1,
            reason="manual_clear",
            project_id="proj-b",
        )
        assert [i["subject_key"] for i in hist_res.items] == ["proj-b:1"]
        assert hist_res.next_cursor is None

    def test_nested_details_reason_matches_before_limit(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        active = [
            {"code": "generic_fault", "subject_key": "proj-a:1", "details": {"reason": "other_reason"}},
            {
                "code": "generic_fault",
                "reason": "outer_reason",
                "subject_key": "proj-b:1",
                "details": {"reason": "nested_target_reason"},
            },
        ]
        self._patch_diag_snapshot(monkeypatch, tmp_path, active=active, history=[])

        res = inspect_diagnostics(
            QueryFacade(),
            mode="active",
            runtime_root=tmp_path,
            limit=1,
            reason="nested_target_reason",
        )
        assert [i["subject_key"] for i in res.items] == ["proj-b:1"]
        assert res.next_cursor is None
