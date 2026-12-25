"""Regression tests for Track W3-F: D13 (ProgressView JSON), D14 (clock difference), D20 (fixed 8 KiB wire limit)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.app.cli.output.components import StyleContext
from qqtools.plugins.qexp.app.cli.output.views_task import _format_task_field, _task_table
from qqtools.plugins.qexp.app.progress import format as _pfmt
from qqtools.plugins.qexp.app.progress import policy as _ppolicy
from qqtools.plugins.qexp.app.progress import reader as _reader
from qqtools.plugins.qexp.app.queries import summary as _summary
from qqtools.plugins.qexp.app.queries._task_io import _to_progress_view, observe_live_progress
from qqtools.plugins.qexp.app.queries.models import ProgressView
from qqtools.plugins.qexp.project.config import FIXED_PROGRESS_PAYLOAD_BYTES, ProgressPolicy, ProjectConfigStore
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.store import initialize_shared_root


def _init_project(tmp_path: Path) -> tuple[ProjectLayout, _s.DurableStore]:
    root = tmp_path / ".qexp"
    store = _s.DurableStore()
    initialize_shared_root(root, storage=store, created_at=datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone.utc))
    return ProjectLayout(root), store


# ---------------------------------------------------------------------------
# D14 — Negative-age clock difference in views_task.py / format.py
# ---------------------------------------------------------------------------


def test_d14_format_progress_age_preserves_clock_difference_zero_and_missing() -> None:
    now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
    future = (now + timedelta(seconds=15)).isoformat().replace("+00:00", "Z")
    same = now.isoformat().replace("+00:00", "Z")
    past = (now - timedelta(seconds=42)).isoformat().replace("+00:00", "Z")
    assert _pfmt.format_progress_age(future, now=now) == _pfmt.CLOCK_DIFFERENCE_LABEL
    assert _pfmt.format_progress_age(same, now=now) == "0s"
    assert _pfmt.format_progress_age(past, now=now) == "42s"
    assert _pfmt.format_progress_age(None, now=now, empty="-") == "-"
    assert _pfmt.format_progress_age("not-a-timestamp", now=now, empty="-") == "-"
    with pytest.raises(ValueError, match="timezone-aware"):
        _pfmt.format_progress_age(past, now=datetime(2026, 12, 24, 12, 0, 0))


def test_d14_views_task_report_age_does_not_clamp_future_timestamp_to_zero() -> None:
    future_ts = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    item = SimpleNamespace(
        progress=ProgressView(
            status="available",
            observation_state="available",
            source="push",
            protocol_version=3,
            reported_at=future_ts,
        )
    )
    style = StyleContext(unicode=True, color=False, width=120)
    rendered = _format_task_field(item, "report-age", style)
    assert rendered == _pfmt.CLOCK_DIFFERENCE_LABEL
    assert rendered != "0s"


def test_d14_views_task_report_age_renders_zero_missing_and_positive_durations() -> None:
    now = datetime.now(timezone.utc)
    zero_item = SimpleNamespace(
        progress=ProgressView(
            status="available",
            observation_state="available",
            source="push",
            protocol_version=3,
            reported_at=now.isoformat().replace("+00:00", "Z"),
        )
    )
    missing_item = SimpleNamespace(
        progress=ProgressView(
            status="unavailable",
            observation_state="no_report",
            source="push",
            protocol_version=3,
            reported_at=None,
        )
    )
    past_item = SimpleNamespace(
        progress=ProgressView(
            status="available",
            observation_state="available",
            source="push",
            protocol_version=3,
            reported_at=(now - timedelta(seconds=90)).isoformat().replace("+00:00", "Z"),
        )
    )
    style = StyleContext(unicode=True, color=False, width=120)
    assert _format_task_field(zero_item, "report-age", style) == "0s"
    assert _format_task_field(missing_item, "report-age", style) is None
    rendered_past = _format_task_field(past_item, "report-age", style)
    assert isinstance(rendered_past, str)
    assert "m" in rendered_past
    assert "clock difference" not in rendered_past


def test_d14_rendered_progress_table_does_not_truncate_clock_difference() -> None:
    future_ts = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    row = {
        "task_id": "nt6prjsa14j5",
        "phase": "running",
        "name": "train",
        "progress": ProgressView(
            status="available",
            observation_state="available",
            source="push",
            protocol_version=3,
            reported_at=future_ts,
            activity={"stage": "train", "current": 1, "total": 10, "unit": "epoch"},
        ),
    }
    style = StyleContext(unicode=True, color=False, width=160)
    table = _task_table([row], style, empty_message="empty", view="progress")
    assert _pfmt.CLOCK_DIFFERENCE_LABEL in table


# ---------------------------------------------------------------------------
# D13 — ProgressView.observation_state and structured ReasonRef across states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obs", "expected_state", "expected_status", "expected_reason_code"),
    [
        (
            {
                "status": "unavailable",
                "observation_state": "pending",
                "reason": "not_started",
                "source": "push",
                "protocol_version": 3,
            },
            "pending",
            "unavailable",
            "not_started",
        ),
        (
            {
                "status": "unavailable",
                "observation_state": "no_report",
                "reason": "no_snapshot",
                "source": "push",
                "protocol_version": 3,
            },
            "no_report",
            "unavailable",
            "no_snapshot",
        ),
        (
            {
                "status": "unavailable",
                "observation_state": "no_report",
                "reason": "registration_superseded",
                "source": "push",
                "protocol_version": 3,
            },
            "no_report",
            "unavailable",
            "registration_superseded",
        ),
        (
            {
                "status": "unavailable",
                "observation_state": "unavailable",
                "reason": "invalid_snapshot",
                "source": "push",
                "protocol_version": 3,
            },
            "unavailable",
            "unavailable",
            "invalid_snapshot",
        ),
        (
            {
                "status": "available",
                "observation_state": "available",
                "reason": None,
                "source": "push",
                "protocol_version": 3,
                "reported_at": "2026-12-24T10:00:00Z",
                "advanced_at": "2026-12-24T10:00:00Z",
                "progress": {
                    "activity": {"stage": "train", "current": 3, "total": 10, "unit": "epoch", "message": "ok"},
                    "overall": None,
                    "metrics": {"loss": 0.5},
                    "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
                },
            },
            "available",
            "available",
            None,
        ),
        (
            {
                "status": "available",
                "observation_state": "available",
                "reason": None,
                "source": "pull",
                "protocol_version": 3,
                "reported_at": "2026-12-24T10:00:00Z",
                "progress": {
                    "activity": {"stage": "train", "current": 1, "total": 4, "unit": "step", "message": None},
                    "overall": None,
                    "metrics": {},
                    "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
                },
            },
            "available",
            "available",
            None,
        ),
    ],
    ids=[
        "pending",
        "no_report",
        "registration_superseded",
        "unavailable_corrupt",
        "available_push",
        "available_pull",
    ],
)
def test_d13_to_progress_view_exposes_observation_state_and_reason_ref(
    obs: dict[str, Any],
    expected_state: str,
    expected_status: str,
    expected_reason_code: str | None,
) -> None:
    view = _to_progress_view(obs)
    assert view is not None
    data = view.to_dict()
    assert data["observation_state"] == expected_state
    assert data["status"] == expected_status
    assert data["source"] == obs["source"]
    assert data["protocol_version"] == 3
    if expected_reason_code is None:
        assert data["reason"] is None
        assert data["detail"] is None
    else:
        assert isinstance(data["reason"], dict)
        assert data["reason"]["code"] == expected_reason_code
        assert data["reason"]["namespace"] == "progress"
        assert data["detail"] == expected_state
    # Legacy dual-version fields must not be reintroduced.
    assert "progress_scoped" not in data
    assert "selected_progress_protocol_version" not in data


def test_d13_to_progress_view_preserves_stale_state_mapping() -> None:
    obs = {
        "status": "stale",
        "observation_state": "stale",
        "reason": "stale_report",
        "source": "push",
        "protocol_version": 3,
        "reported_at": "2026-12-24T09:00:00Z",
    }
    view = _to_progress_view(obs)
    assert view is not None
    data = view.to_dict()
    assert data["status"] == "stale"
    assert data["observation_state"] == "stale"
    assert data["detail"] == "stale"
    assert data["source"] == "push"
    assert data["protocol_version"] == 3
    assert data["reported_at"] == "2026-12-24T09:00:00Z"
    assert data["reason"] == {"namespace": "progress", "code": "stale_report"}


def test_d13_queued_task_observe_live_progress_matches_reader_contract(tmp_path: Path) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    task = SimpleNamespace(phase="queued", active_claim=None, current_attempt=None)
    view = observe_live_progress(None, layout, task, False, None, 1024, 0.1)  # type: ignore[arg-type]
    assert view is not None
    data = view.to_dict()
    assert data["observation_state"] == "pending"
    assert data["status"] == "unavailable"
    assert data["source"] == "push"
    assert data["protocol_version"] == 3
    assert data["reason"]["code"] == "not_started"
    assert data["detail"] == "pending"


def test_d13_ps_enrichment_preserves_unavailable_and_replaces_no_report_on_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    tid_unavail = _k.TaskId("nt6prjsa14j5")
    aid_unavail = _k.AttemptId(task_id=tid_unavail, attempt_number=1)
    tid_pull = _k.TaskId("nt6prjsa14j6")
    aid_pull = _k.AttemptId(task_id=tid_pull, attempt_number=1)

    aggs = {
        tid_unavail.value: SimpleNamespace(
            task_id=tid_unavail,
            rev=_k.Revision(2),
            phase="running",
            placement=SimpleNamespace(mode=SimpleNamespace(value="any"), machines=()),
            control=SimpleNamespace(cleanup_pending=False),
            active_claim=SimpleNamespace(
                machine_name=_k.MachineName("node-a"),
                authority_mode=_k.AuthorityMode.BOUNDED_LEASE,
            ),
            current_attempt=SimpleNamespace(attempt_id=aid_unavail, attempt_number=1, phase="running", timestamps={}),
        ),
        tid_pull.value: SimpleNamespace(
            task_id=tid_pull,
            rev=_k.Revision(3),
            phase="running",
            placement=SimpleNamespace(mode=SimpleNamespace(value="any"), machines=()),
            control=SimpleNamespace(cleanup_pending=False),
            active_claim=SimpleNamespace(
                machine_name=_k.MachineName("node-a"),
                authority_mode=_k.AuthorityMode.BOUNDED_LEASE,
            ),
            current_attempt=SimpleNamespace(attempt_id=aid_pull, attempt_number=1, phase="running", timestamps={}),
        ),
    }

    class _FakeReader:
        def read_task(self, tid: _k.TaskId, *, ensure_durable: bool = False) -> Any:
            return aggs[tid.value]

    def _fake_observe(layout_arg: Any, agg: Any, *, store: Any, enable_pull: bool) -> dict[str, Any]:
        if agg.task_id == tid_unavail:
            return {
                "status": "unavailable",
                "observation_state": "unavailable",
                "reason": "registration_unreadable",
                "source": "push",
                "protocol_version": 3,
            }
        return {
            "status": "unavailable",
            "observation_state": "no_report",
            "reason": "no_snapshot",
            "source": "push",
            "protocol_version": 3,
        }

    def _fake_pull_batch(requests: Any) -> dict[str, Any]:
        assert [r.task_id for r in requests] == [tid_pull.value]
        return {
            aid_pull.value: {
                "status": "available",
                "observation_state": "available",
                "reason": None,
                "source": "pull",
                "protocol_version": 3,
                "task_id": tid_pull.value,
                "attempt_id": aid_pull.value,
                "reported_at": "2026-12-24T10:00:00Z",
                "advanced_at": "2026-12-24T10:00:00Z",
                "eta_seconds": 12.5,
                "progress": {
                    "activity": {"stage": "train", "current": 2, "total": 5, "unit": "epoch", "message": None},
                    "overall": None,
                    "metrics": {},
                    "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
                },
            }
        }

    monkeypatch.setattr(_summary, "verified_attempt_location", lambda *a, **kw: None)
    monkeypatch.setattr(_summary, "observe_task_progress", _fake_observe)
    monkeypatch.setattr(_summary, "pull_progress_batch", _fake_pull_batch)

    rows = [
        {
            "task_id": tid_unavail.value,
            "phase": "running",
            "source_task_rev": 2,
            "current_attempt_id": aid_unavail.value,
        },
        {"task_id": tid_pull.value, "phase": "running", "source_task_rev": 3, "current_attempt_id": aid_pull.value},
    ]
    facade = SimpleNamespace(store=_s.DurableStore())
    enriched = _summary._enrich_ps_rows(facade, layout, _FakeReader(), rows, budget=[10])  # type: ignore[arg-type]

    unavail_prog = enriched[0]["progress"]
    assert unavail_prog["status"] == "unavailable"
    assert unavail_prog["observation_state"] == "unavailable"
    assert unavail_prog["protocol_version"] == 3
    assert unavail_prog["reason"]["code"] == "registration_unreadable"

    pull_prog = enriched[1]["progress"]
    assert pull_prog["status"] == "available"
    assert pull_prog["observation_state"] == "available"
    assert pull_prog["source"] == "pull"
    assert pull_prog["protocol_version"] == 3
    assert pull_prog["reported_at"] == "2026-12-24T10:00:00Z"
    assert pull_prog["advanced_at"] == "2026-12-24T10:00:00Z"
    assert pull_prog["eta_seconds"] == 12.5
    assert pull_prog["reason"] is None


def test_d13_reader_status_obs_carries_observation_state(tmp_path: Path) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    obs = _reader.observe_attempt_progress(
        layout,
        task_id=_k.TaskId("nt6prjsa14j5"),
        attempt_id=_k.AttemptId(task_id=_k.TaskId("nt6prjsa14j5"), attempt_number=1),
        fencing_token=_k.FencingToken(1),
        registration_generation=_k.Incarnation("gen-1"),
        machine_name=_k.MachineName("node-a"),
        task_phase="queued",
        attempt_phase=None,
        enable_pull=False,
    )
    assert obs["observation_state"] == "pending"
    assert obs["reason"] == "not_started"
    assert obs["protocol_version"] == 3


# ---------------------------------------------------------------------------
# D20 — Freeze 8 KiB wire ceiling without breaking existing projects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_limit", [256, 4096, 16384])
def test_d20_new_writes_reject_non_8192_payload_limit(tmp_path: Path, bad_limit: int) -> None:
    layout, store = _init_project(tmp_path)
    cfg_store = ProjectConfigStore(layout, storage=store)

    with pytest.raises(_k.ValidationError) as exc_info:
        _ppolicy.build_progress_policy(max_payload_bytes=bad_limit)
    assert exc_info.value.code == "unsupported_progress_payload_limit"

    with pytest.raises(_k.ValidationError) as exc_info:
        _ppolicy.set_progress_policy(layout, store=store, max_payload_bytes=bad_limit)
    assert exc_info.value.code == "unsupported_progress_payload_limit"

    with pytest.raises(_k.ValidationError) as exc_info:
        cfg_store.save_progress_policy(ProgressPolicy(max_payload_bytes=bad_limit))
    assert exc_info.value.code == "unsupported_progress_payload_limit"


def test_d20_new_write_accepts_8192_payload_limit(tmp_path: Path) -> None:
    layout, store = _init_project(tmp_path)
    view = _ppolicy.set_progress_policy(layout, store=store, max_payload_bytes=FIXED_PROGRESS_PAYLOAD_BYTES)
    assert view.max_payload_bytes == 8192
    assert view.effective_max_payload_bytes == 8192
    assert view.to_dict()["effective_max_payload_bytes"] == 8192


@pytest.mark.parametrize("legacy_limit", [4096, 16384])
def test_d20_legacy_persisted_payload_limit_still_loads_and_exposes_effective_8192(
    tmp_path: Path, legacy_limit: int
) -> None:
    layout, store = _init_project(tmp_path)
    legacy_record = {
        "enabled": True,
        "sample_interval_seconds": 30.0,
        "max_payload_bytes": legacy_limit,
        "live_progress_mode": "auto",
        "updated_at": "2026-12-20T00:00:00Z",
        "schema_format": 7,
    }
    layout.progress_policy_file.parent.mkdir(parents=True, exist_ok=True)
    layout.progress_policy_file.write_text(json.dumps(legacy_record), encoding="utf-8")

    # Reading the existing project succeeds without breaking.
    loaded = ProjectConfigStore(layout, storage=store).read_progress_policy()
    assert loaded.max_payload_bytes == legacy_limit

    view = _ppolicy.show_progress_policy(layout, store=store)
    assert view.max_payload_bytes == legacy_limit
    assert view.effective_max_payload_bytes == FIXED_PROGRESS_PAYLOAD_BYTES
    assert view.to_dict()["effective_max_payload_bytes"] == 8192

    # Updating an unrelated field on a legacy project normalizes cleanly to 8192 instead of failing.
    updated = _ppolicy.set_progress_policy(layout, store=store, enabled=False)
    assert updated.enabled is False
    assert updated.max_payload_bytes == FIXED_PROGRESS_PAYLOAD_BYTES
    assert updated.effective_max_payload_bytes == FIXED_PROGRESS_PAYLOAD_BYTES
