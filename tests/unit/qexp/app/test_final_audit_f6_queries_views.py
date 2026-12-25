"""Regression tests for Track F6 final audit findings (A4, A5, A7, A10, A11, A12, A13, A14, A16, A18)."""

from __future__ import annotations

import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.app.cli.output import views_task
from qqtools.plugins.qexp.app.cli.output.registry import RenderContext
from qqtools.plugins.qexp.app.commands.models import BatchMutationItem, BatchMutationResult
from qqtools.plugins.qexp.app.progress.format import ProgressEtaTracker, format_scoped_counter
from qqtools.plugins.qexp.app.queries import summary as q_summary
from qqtools.plugins.qexp.app.queries import tasks as q_tasks
from qqtools.plugins.qexp.app.queries._task_io import supersede_attempt_hint
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState

_PLAIN = RenderContext(format="human", details=False, color=False, unicode=False, terminal_width=120, is_tty=False)
_STYLE = views_task._style(_PLAIN)
_TID = "0123456789ab"
_TID_OBJ = kernel.TaskId(_TID)
_AID_OBJ = kernel.AttemptId(_TID_OBJ, 1)
_AID = _AID_OBJ.value


def _obs(current: int, total: int, ts: str, *, stage: str = "train", unit: str = "steps") -> dict[str, Any]:
    return {
        "status": "available",
        "reported_at": ts,
        "advanced_at": ts,
        "progress": {
            "activity": {
                "stage": stage,
                "current": current,
                "total": total,
                "unit": unit,
            }
        },
    }


def _fake_layout(root: Path) -> Any:
    return SimpleNamespace(
        shared_root=root,
        logs_dir=root / "logs",
        schema_lock_file=root / "schema.lock",
        progress_policy_file=root / "project" / "progress-policy.json",
    )


def _fake_facade(root: Path, store: Any = None, reader: Any = None, obs_store: Any = None) -> Any:
    verified = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)
    layout = _fake_layout(root)

    class _FakeFacade:
        runtime_root = None
        store = None

        def project_layout(self, _shared_root: Any = None) -> Any:
            return layout

        def project_reader(self, _shared_root: Any = None) -> Any:
            return reader

        def observation_query_store(self, _shared_root: Any = None) -> Any:
            return obs_store

        def cli_query_budget(self) -> Any:
            return None

        def verified_coverage(self) -> CoverageEnvelope:
            return verified

        def unverified_coverage(self, reason: Any) -> CoverageEnvelope:
            return CoverageEnvelope(
                state=CoverageState.UNVERIFIED,
                verdict=kernel.ProofVerdict.UNVERIFIED,
                reason=reason,
            )

        def shared_lock_readonly(self, _key: Any) -> Any:
            class _Ctx:
                def __enter__(self) -> object:
                    return object()

                def __exit__(self, *_args: object) -> bool:
                    return False

            return _Ctx()

        def coverage_for_lock_failure(self, _acq: Any) -> None:
            return None

        def run_read_only(self, fn: Any) -> Any:
            return fn()

    ff = _FakeFacade()
    ff.store = store
    return ff


# ---------------------------------------------------------------------------
# A18: supersede_attempt_hint explicit project scope
# ---------------------------------------------------------------------------


def test_a18_supersede_attempt_hint_includes_quoted_project_root() -> None:
    root = Path("/tmp/my project/.qexp")
    quoted = shlex.quote(str(root))
    hint = supersede_attempt_hint(_TID, _AID, project_root=root)
    assert hint.command == f"qexp cancel -p {quoted} {_TID} --supersede-attempt {_AID}"

    dash_hint = supersede_attempt_hint("-weird", _AID, project_root=root)
    assert dash_hint.command == f"qexp cancel -p {quoted} --supersede-attempt {_AID} -- -weird"


# ---------------------------------------------------------------------------
# A4 & A7: project status hints (expired reservation + quoted -p)
# ---------------------------------------------------------------------------


def test_a4_and_a7_project_status_emits_scoped_hints_and_expired_reservation(tmp_path: Path) -> None:
    shared_root = tmp_path / "proj with space" / ".qexp"
    shared_root.mkdir(parents=True)
    quoted = shlex.quote(str(shared_root))

    expired_claim = SimpleNamespace(
        authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
        attempt_id=_AID_OBJ,
        fencing_token=kernel.FencingToken(7),
        initial_lease_expires_at="2020-01-01T00:00:00Z",
    )
    active_task = SimpleNamespace(
        task_id=_TID_OBJ,
        phase="claimed",
        active_claim=expired_claim,
        current_attempt=SimpleNamespace(phase="claimed"),
    )
    live_tid = kernel.TaskId("abcdef012345")
    live_claim = SimpleNamespace(
        authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
        attempt_id=kernel.AttemptId(live_tid, 1),
        fencing_token=kernel.FencingToken(2),
        initial_lease_expires_at="2099-01-01T00:00:00Z",
    )
    unexpired_task = SimpleNamespace(
        task_id=live_tid,
        phase="claimed",
        active_claim=live_claim,
        current_attempt=SimpleNamespace(phase="claimed"),
    )
    tasks_by_id = {_TID: active_task, "abcdef012345": unexpired_task}

    class _Reader:
        def read_project_schema(self) -> Any:
            return SimpleNamespace(format=7)

        def read_project_identity(self) -> Any:
            return SimpleNamespace(project_id=kernel.ProjectId("0123456789abcdef"))

        def read_mount_qualification(self) -> Any:
            return SimpleNamespace(qualified=False)

        def read_task(self, tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
            return tasks_by_id[tid.value]

    verified = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)
    partial = CoverageEnvelope(state=CoverageState.PARTIAL, verdict=kernel.ProofVerdict.UNVERIFIED)

    class _ObsStore:
        def dashboard_summary(self, **_kw: Any) -> Any:
            return SimpleNamespace(
                phase_counts={"claimed": 2},
                total_tasks=2,
                active_sample=(SimpleNamespace(task_id=_TID), SimpleNamespace(task_id="abcdef012345")),
                coverage=partial,
            )

        def explain_task_readiness(self, target: Any) -> Any:
            return SimpleNamespace(
                task_id=str(target),
                found=True,
                phase="claimed",
                paused=False,
                group_name=None,
                group_dispatch_state=None,
                lane=None,
                ready=False,
                reasons=(),
                blocking_dependencies=(),
                satisfied_dependencies=(),
                coverage=verified,
            )

    orig_list_machines = q_summary._list_registered_machines_readonly
    orig_read_lease = q_summary.read_task_lease
    q_summary._list_registered_machines_readonly = lambda *_a, **_k: ((), (), ())
    q_summary.read_task_lease = lambda *_a, **_k: None
    try:
        view = q_summary.inspect_project_status(
            _fake_facade(shared_root, reader=_Reader(), obs_store=_ObsStore()),
            shared_root=shared_root,
        )
    finally:
        q_summary._list_registered_machines_readonly = orig_list_machines
        q_summary.read_task_lease = orig_read_lease

    cmds = [h.command for h in view.hints]
    assert f"qexp admin check -p {quoted}" in cmds
    assert f"qexp admin qualify-mount -p {quoted}" in cmds
    assert f"qexp admin unstick {_TID} --expected-target reservation:{_AID}:7 -p {quoted}" in cmds
    assert not any("abcdef012345" in c for c in cmds)


# ---------------------------------------------------------------------------
# A5: unsupervised cue does not fabricate supersede from ownership_observation
# ---------------------------------------------------------------------------


def test_a5_unsupervised_cue_does_not_fabricate_supersede_attempt() -> None:
    bm = BatchMutationResult(
        operation="cancel",
        items=(
            BatchMutationItem(
                task_id=kernel.TaskId(_TID),
                status="applied",
                message=f"Cancellation requested for {_TID} (phase=running; pending termination).",
                expected_rev=kernel.ExpectedRevision(kernel.Revision(2)),
                new_rev=kernel.Revision(3),
                details={
                    "phase": "running",
                    "pending_termination": True,
                    "unsupervised_claim": True,
                    "ownership_observation": {"unsupervised": True, "attempt_id": _AID},
                },
            ),
        ),
        requested_count=1,
        applied_count=1,
        skipped_count=0,
        failed_count=0,
    )
    out = views_task.render_batch_mutation(bm, _PLAIN)
    assert f"Cancellation requested for {_TID}" in out
    assert "Unsupervised active claim detected" in out
    assert "--supersede-attempt" not in out


# ---------------------------------------------------------------------------
# A10: ps --json depends_on_task_ids contract
# ---------------------------------------------------------------------------


def test_a10_ps_enrich_preserves_full_depends_on_and_none_when_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dep_ok = kernel.TaskId("111111111111")
    dep_wait = kernel.TaskId("222222222222")
    dep_fail = kernel.TaskId("333333333333")
    tid_q = kernel.TaskId("aaaaaaaaaaaa")
    tid_empty = kernel.TaskId("bbbbbbbbbbbb")
    tid_unr = kernel.TaskId("cccccccccccc")

    def _agg(tid: kernel.TaskId, phase: str, rev: int = 1) -> Any:
        return SimpleNamespace(
            task_id=tid,
            phase=phase,
            rev=kernel.Revision(rev),
            current_attempt=None,
            active_claim=None,
            group_name=None,
            placement=SimpleNamespace(mode=SimpleNamespace(value="any"), machines=()),
            last_archive_ref=None,
            phase_reason=None,
            tx_decisions=SimpleNamespace(hot={}),
        )

    tasks_map = {
        tid_q.value: _agg(tid_q, "queued"),
        tid_empty.value: _agg(tid_empty, "queued"),
        dep_ok.value: _agg(dep_ok, "succeeded"),
        dep_wait.value: _agg(dep_wait, "running"),
        dep_fail.value: _agg(dep_fail, "failed"),
    }

    class _Reader:
        def read_task(self, tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
            if tid.value == tid_unr.value:
                raise OSError("boom")
            return tasks_map[tid.value]

    def _fake_deps(agg: Any, _reader: Any) -> tuple[kernel.TaskId, ...]:
        if agg.task_id == tid_q:
            return (dep_ok, dep_wait, dep_fail)
        return ()

    monkeypatch.setattr(q_summary, "read_task_depends_on_blob", _fake_deps)
    monkeypatch.setattr(q_summary, "verified_attempt_location", lambda *_a, **_k: None)

    rows = (
        {"task_id": tid_q.value, "phase": "queued", "source_task_rev": 1, "current_attempt_id": None},
        {"task_id": tid_empty.value, "phase": "queued", "source_task_rev": 1, "current_attempt_id": None},
        {"task_id": tid_unr.value, "phase": "queued", "source_task_rev": 1, "current_attempt_id": None},
    )
    enriched = q_summary._enrich_ps_rows(
        _fake_facade(tmp_path, reader=_Reader()),
        _fake_layout(tmp_path),
        _Reader(),
        rows,
        budget=[10],
    )
    by_id = {r["task_id"]: r for r in enriched}
    assert by_id[tid_q.value]["depends_on_task_ids"] == (dep_ok.value, dep_wait.value, dep_fail.value)
    assert by_id[tid_q.value]["blocking_dependencies"] == (dep_fail.value,)
    assert by_id[tid_q.value]["waiting_dependencies"] == (dep_wait.value,)
    assert by_id[tid_empty.value]["depends_on_task_ids"] == ()
    assert by_id[tid_unr.value]["depends_on_task_ids"] is None


# ---------------------------------------------------------------------------
# A11: verified archive pair reader rejects tampered exit code
# ---------------------------------------------------------------------------


def test_a11_verified_archived_exit_code_rejects_tampered_archive(tmp_path: Path) -> None:
    tid = _TID_OBJ
    aid = _AID_OBJ
    att_rel = f"attempts/{tid.value}/{aid.value}.json"
    claim_rel = f"claims/archive/{tid.value}/{aid.value}.json"
    att_path = tmp_path / att_rel
    claim_path = tmp_path / claim_rel
    att_path.parent.mkdir(parents=True)
    claim_path.parent.mkdir(parents=True)

    att_payload = {
        "schema_format": 7,
        "kind": "attempt_archive",
        "task_id": tid.value,
        "attempt_id": aid.value,
        "attempt_number": 1,
        "phase": "failed",
        "archived_at": "2026-01-01T00:00:00Z",
        "exit_code": 2,
    }
    claim_payload = {
        "task_id": tid.value,
        "attempt_id": aid.value,
    }
    digest = storage.canonical_json_digest(
        {
            "attempt_ref": att_rel,
            "claim_ref": claim_rel,
            "attempt_digest": storage.canonical_json_digest(att_payload),
            "claim_digest": storage.canonical_json_digest(claim_payload),
        }
    )

    data_by_path = {att_path: dict(att_payload), claim_path: dict(claim_payload)}

    class _Store:
        def read_json_limited(self, path: Path, **_kw: Any) -> dict[str, Any]:
            return data_by_path[path]

    task = SimpleNamespace(
        task_id=tid,
        phase="failed",
        phase_changed_at="2026-01-01T00:00:00Z",
        rev=kernel.Revision(5),
        tx_decisions=SimpleNamespace(hot={}),
        last_archive_ref=SimpleNamespace(
            attempt_ref=att_rel,
            claim_ref=claim_rel,
            digest=SimpleNamespace(value=digest),
        ),
    )
    facade = _fake_facade(tmp_path, store=_Store())
    layout = _fake_layout(tmp_path)

    assert q_summary._read_verified_archived_exit_code(facade, layout, task) == 2

    # Tamper exit_code after commit -> digest mismatch -> None
    data_by_path[att_path]["exit_code"] = 0
    assert q_summary._read_verified_archived_exit_code(facade, layout, task) is None


# ---------------------------------------------------------------------------
# A12: enrich_task_list_records guards against revision/phase/attempt drift
# ---------------------------------------------------------------------------


def test_a12_enrich_task_list_skips_mismatched_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tid = _TID_OBJ
    newer_task = SimpleNamespace(
        task_id=tid,
        phase="running",
        rev=kernel.Revision(10),
        current_attempt=SimpleNamespace(attempt_id=_AID_OBJ),
        placement=SimpleNamespace(mode=SimpleNamespace(value="any"), machines=()),
    )

    class _Reader:
        def read_task(self, _tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
            return newer_task

    monkeypatch.setattr(q_tasks, "verified_attempt_location", lambda *_a, **_k: "machine-B")

    rows = (
        {
            "task_id": _TID,
            "phase": "failed",
            "source_task_rev": 7,
            "current_attempt_id": None,
        },
    )
    out = q_tasks.enrich_task_list_records(_fake_facade(tmp_path, reader=_Reader()), tmp_path, rows)
    assert len(out) == 1
    assert out[0]["source_task_rev"] == 7
    assert out[0]["placement"] is None
    assert "location" not in out[0]
    assert out[0]["dependency_state"] == "invalid"


# ---------------------------------------------------------------------------
# A13: stage-only activity text, overall availability, preserve progress cols
# ---------------------------------------------------------------------------


def test_a13_stage_only_activity_and_overall_availability_and_columns() -> None:
    stage_only = {"stage": "validating", "message": "phase 1"}
    assert format_scoped_counter(stage_only) == "validating: phase 1"

    item = {
        "task_id": _TID,
        "phase": "running",
        "progress": {
            "status": "available",
            "activity": stage_only,
            "overall": None,
            "metrics": None,
        },
    }
    assert views_task._format_task_field(item, "activity", _STYLE) == "validating | phase 1"
    assert views_task._format_task_field(item, "overall-progress", _STYLE) == "not provided"
    assert views_task._format_task_field({**item, "progress_policy_enabled": False}, "overall-progress", _STYLE) == (
        "Not enabled"
    )
    assert (
        views_task._format_task_field(
            {"task_id": _TID, "phase": "running", "progress_policy_enabled": True}, "overall-progress", _STYLE
        )
        == "unavailable"
    )
    table = views_task._task_table((item,), _STYLE, empty_message="none", view="progress")
    assert "Overall" in table
    assert "Activity" in table


# ---------------------------------------------------------------------------
# A14: ProgressEtaTracker resets on counter regression or unit change
# ---------------------------------------------------------------------------


def test_a14_progress_eta_tracker_resets_on_regression_and_unit_change() -> None:
    tracker = ProgressEtaTracker()
    assert tracker.update(_obs(10, 100, "2026-01-01T00:00:00Z"), attempt_id=_AID) is None
    eta = tracker.update(_obs(80, 100, "2026-01-01T00:00:10Z"), attempt_id=_AID)
    assert eta is not None
    assert eta == pytest.approx(20.0 / 7.0, rel=1e-6)
    # Regression 80 -> 20 resets baseline instead of reporting 160s against original 10
    assert tracker.update(_obs(20, 100, "2026-01-01T00:00:20Z"), attempt_id=_AID) is None
    # Advancing from new baseline 20 -> 40 works cleanly
    eta2 = tracker.update(_obs(40, 100, "2026-01-01T00:00:30Z"), attempt_id=_AID)
    assert eta2 is not None
    assert eta2 == pytest.approx(30.0, rel=1e-6)
    # Unit change resets baseline
    assert tracker.update(_obs(50, 100, "2026-01-01T00:00:40Z", unit="epochs"), attempt_id=_AID) is None


# ---------------------------------------------------------------------------
# A16: ps --all continuation preserves group/limit & empty page distinction
# ---------------------------------------------------------------------------


def test_a16_ps_all_continuation_and_empty_page() -> None:
    empty_past_end = {
        "projects": [],
        "total_projects": 3,
        "next_cursor": None,
        "has_more": False,
    }
    out_past = views_task.render_summary(empty_past_end, _PLAIN)
    assert "0 shown (3 registered)" in out_past
    assert "0 registered" not in out_past

    empty_registry = {
        "projects": [],
        "total_projects": 0,
        "next_cursor": None,
        "has_more": False,
    }
    assert "0 registered" in views_task.render_summary(empty_registry, _PLAIN)

    page = {
        "projects": [
            {
                "phase_counts": {"running": 0, "queued": 0, "blocked": 0, "failed": 0, "succeeded": 0, "cancelled": 0},
                "total_tasks": 0,
                "coverage": {"state": "verified", "verdict": "exact"},
            }
        ],
        "total_projects": 3,
        "group": "my group",
        "limit": 1,
        "next_cursor": "1",
        "has_more": True,
    }
    out_page = views_task.render_summary(page, _PLAIN)
    assert "qexp ps --all --group 'my group' --limit 1 --cursor 1" in out_page


# ---------------------------------------------------------------------------
# A5 behavioral: cancel_tasks passes ps.reader and emits concise pending msg
# ---------------------------------------------------------------------------


def test_a5_cancel_tasks_passes_reader_and_sets_pending_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.app.commands import task_ops
    from qqtools.plugins.qexp.app.queries.models import OwnershipObservationView

    running_agg = SimpleNamespace(
        task_id=_TID_OBJ,
        phase="running",
        rev=kernel.Revision(4),
        active_claim=SimpleNamespace(
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            attempt_id=_AID_OBJ,
        ),
        current_attempt=SimpleNamespace(attempt_id=_AID_OBJ, phase="running"),
    )
    fake_reader = SimpleNamespace(marker="truth_reader")
    seen_readers: list[Any] = []

    class _FakeProjectStore:
        reader = fake_reader

        def read_task(self, _tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
            return running_agg

        def cancel_task(self, *_a: Any, **_k: Any) -> Any:
            return running_agg

    def _fake_assess(reader: Any, _task: Any) -> OwnershipObservationView:
        seen_readers.append(reader)
        return OwnershipObservationView(
            task_id=_TID,
            attempt_id=_AID,
            machine_name="m1",
            state="unsupervised",
            unsupervised=True,
            reason=kernel.ReasonRef("ownership", "registration_superseded"),
        )

    monkeypatch.setattr(task_ops, "assess_claim_ownership", _fake_assess)
    monkeypatch.setattr(task_ops, "is_supersede_attempt_eligible", lambda *_a, **_k: True)
    monkeypatch.setattr(
        task_ops,
        "_run_item_batch",
        lambda _op, _root, targets, step, **_k: BatchMutationResult(
            operation="cancel",
            items=(
                step(
                    _FakeProjectStore(),
                    SimpleNamespace(principal=kernel.PrincipalKind.CLI),
                    targets[0],
                    None,
                    running_agg,
                ),
            ),
            requested_count=1,
            applied_count=1,
            skipped_count=0,
            failed_count=0,
        ),
    )

    res = task_ops.cancel_tasks(tmp_path, (_TID_OBJ,))
    item = res.items[0]
    assert seen_readers == [fake_reader]
    assert item.details["pending_termination"] is True
    assert item.details["unsupervised_attempt_id"] == _AID
    assert item.message == f"Pending termination: {_TID} (running)."
    assert len(item.message) <= 48

    rendered = views_task.render_batch_mutation(res, _PLAIN)
    assert f"Pending termination: {_TID} (running)." in rendered
    assert f"--supersede-attempt {_AID}" in rendered


# ---------------------------------------------------------------------------
# A10 view: satisfied depends_on_task_ids never render as blockers
# ---------------------------------------------------------------------------


def test_a10_summary_row_note_ignores_satisfied_depends_on_task_ids() -> None:
    note, _ = views_task._summary_row_note(
        {"phase": "queued", "depends_on_task_ids": ["111111111111"]},
        phase="queued",
        style=_STYLE,
    )
    assert "after 111111111111" not in note


# ---------------------------------------------------------------------------
# A4: unreadable lease sidecar skips hint; explicit task_ids bounded by limit
# ---------------------------------------------------------------------------


def test_a4_unreadable_lease_sidecar_skips_hint_and_bounds_task_ids(tmp_path: Path) -> None:
    shared_root = tmp_path / "proj" / ".qexp"
    shared_root.mkdir(parents=True)
    expired_claim = SimpleNamespace(
        authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
        attempt_id=_AID_OBJ,
        fencing_token=kernel.FencingToken(7),
        initial_lease_expires_at="2020-01-01T00:00:00Z",
    )
    active_task = SimpleNamespace(
        task_id=_TID_OBJ,
        phase="claimed",
        active_claim=expired_claim,
        current_attempt=SimpleNamespace(phase="claimed"),
    )
    seen_ids: list[str] = []

    class _Reader:
        def read_project_schema(self) -> Any:
            return SimpleNamespace(format=7)

        def read_project_identity(self) -> Any:
            return SimpleNamespace(project_id=kernel.ProjectId("0123456789abcdef"))

        def read_mount_qualification(self) -> Any:
            return SimpleNamespace(qualified=True)

        def read_task(self, tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
            seen_ids.append(tid.value)
            return active_task

    verified = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=kernel.ProofVerdict.VERIFIED)

    class _ObsStore:
        def dashboard_summary(self, **_kw: Any) -> Any:
            return SimpleNamespace(phase_counts={"claimed": 1}, total_tasks=1, active_sample=(), coverage=verified)

        def explain_task_readiness(self, target: Any) -> Any:
            return SimpleNamespace(
                task_id=str(target),
                found=True,
                phase="claimed",
                paused=False,
                group_name=None,
                group_dispatch_state=None,
                lane=None,
                ready=False,
                reasons=(),
                blocking_dependencies=(),
                satisfied_dependencies=(),
                coverage=verified,
            )

    def _boom_lease(*_a: Any, **_k: Any) -> None:
        raise OSError("corrupt lease")

    orig_list_machines = q_summary._list_registered_machines_readonly
    orig_read_lease = q_summary.read_task_lease
    q_summary._list_registered_machines_readonly = lambda *_a, **_k: ((), (), ())
    q_summary.read_task_lease = _boom_lease
    try:
        view = q_summary.inspect_project_status(
            _fake_facade(shared_root, reader=_Reader(), obs_store=_ObsStore()),
            shared_root=shared_root,
            task_ids=(_TID, "abcdef012345"),
            readiness_limit=1,
        )
    finally:
        q_summary._list_registered_machines_readonly = orig_list_machines
        q_summary.read_task_lease = orig_read_lease

    assert seen_ids == [_TID]
    assert not any("admin unstick" in h.command for h in view.hints)
