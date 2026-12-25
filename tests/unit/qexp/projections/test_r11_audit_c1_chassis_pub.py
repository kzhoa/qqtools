"""Regression tests for Round-11 Wave 11 Card C1 (chassis bump_on_existing, guard re-raise, publisher)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage.publisher import _classify_dep_intent
from qqtools.plugins.qexp.storage.errors import (
    IoBoundaryViolationError,
    LockOrderViolationError,
    ReadOnlyViolationError,
)

_UTC = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
_UTC_STR = "2026-12-25T00:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r11-c1")
_MACHINE_A = kernel.MachineName("m1")


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.CLI,
        machine_name=_MACHINE_A,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.CLI),
        runtime_id=None,
        executor_epoch=None,
        registration_generation=None,
    )


def _live_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE_A,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _setup_project(tmp_path: Path):
    durable = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    actor = _live_actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    pub = _cov.MonotonicProjectionPublisher(
        store,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
    )
    return durable, store, fences, pub, actor


class _NoopLeafApplier:
    def apply_to_leaf(
        self,
        manifest: dict | None,
        deltas: tuple[_cov.MonotonicDelta, ...],
        *,
        clear_all_floors: bool,
    ) -> _cov.LeafApplyResult:
        return _cov.LeafApplyResult(changed=False, view_root=None, view_root_digest=None)


def test_create_group_retry_same_tx_id_bumps_scope_fence_rev(tmp_path: Path) -> None:
    _, store, fences, _, _ = _setup_project(tmp_path)
    actor = _cli_actor()
    gname = kernel.GroupName("grp-retry-create")
    scope = kernel.ScopeKey(f"ready:group.{gname.value}")
    tx_id = kernel.TxId("tx-grp-create-retry")

    # First attempt fails at CAS after mark_pending_pre_write so the intent stays pending.
    groups = store._services().group_control_service._rt.deps.groups
    cell = groups.cell(gname)
    with (
        patch.object(cell, "cas_publish", return_value=storage.Lost(winner_rev=1, winner_tx_id="tx-other")),
        patch.object(groups, "cell", return_value=cell),
        pytest.raises(kernel.ConflictError),
    ):
        store.create_group(gname, actor=actor, tx_id=tx_id, updated_at=_UTC)

    first = fences.read_scope_fence(scope, ensure_durable=True)
    assert first is not None

    # Retrying with the same tx_id must bump ScopeFence.rev so stale expected_fence_rev=first.rev fails.
    store.create_group(gname, actor=actor, tx_id=tx_id, updated_at=_UTC)
    second = fences.read_scope_fence(scope, ensure_durable=True)
    assert second is not None
    assert second.rev.value > first.rev.value


def test_publish_group_locked_retry_same_tx_id_bumps_scope_fence_rev(tmp_path: Path) -> None:
    _, store, fences, _, _ = _setup_project(tmp_path)
    actor = _cli_actor()
    gname = kernel.GroupName("grp-retry-pub")
    scope = kernel.ScopeKey(f"ready:group.{gname.value}")
    store.create_group(gname, actor=actor, tx_id=kernel.TxId("tx-grp-init"), updated_at=_UTC)
    current = store.reader.read_group(gname, ensure_durable=True)
    assert current is not None

    tx_id = kernel.TxId("tx-grp-pub-retry")
    group_rt = store._services().group_control_service._rt

    def _run_once() -> None:
        with store.locks.acquire_specs(
            [
                project.LockSpec(store.locks.schema_key(), mode="shared", create=False),
                project.LockSpec(store.locks.group_key(gname), mode="exclusive"),
                project.LockSpec(store.locks.scope_key(scope), mode="exclusive"),
            ]
        ):
            cell = group_rt.deps.groups.cell(gname)
            with (
                patch.object(cell, "cas_publish", return_value=storage.Lost(winner_rev=1, winner_tx_id="tx-other")),
                patch.object(group_rt.deps.groups, "cell", return_value=cell),
            ):
                group_rt.publish_group_locked(
                    current,
                    tx_id=tx_id,
                    op_kind="pause_group",
                    updated_at=_UTC_STR,
                    actor=actor,
                    fence=None,
                    updates={"dispatch_state": "paused", "dispatch_epoch": current.dispatch_epoch + 1},
                )

    _run_once()
    first = fences.read_scope_fence(scope, ensure_durable=True)
    assert first is not None

    _run_once()
    second = fences.read_scope_fence(scope, ensure_durable=True)
    assert second is not None
    assert second.rev.value > first.rev.value


def test_cleanup_remove_edges_retry_same_tx_id_bumps_dep_graph_fence_rev(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.dependency_graph import dependency_shard_index

    _, store, fences, _, actor = _setup_project(tmp_path)
    dep_graph_scope = kernel.ScopeKey("dep:graph")
    prereq = kernel.TaskId.from_entropy(b"prereq01")
    gname = kernel.GroupName("grp-clean")
    store.create_group(gname, actor=_cli_actor(), tx_id=kernel.TxId("tx-grp-clean"), updated_at=_UTC)

    shard_key = f"{dependency_shard_index(prereq):02x}"

    class _FakeCursor:
        ref = "page-1"
        digest = kernel.Digest(storage.canonical_json_digest({"page": 1}))

    class _FakeGraph:
        graph_rev = 1
        edge_shards = {shard_key: _FakeCursor()}

    class _FakeEntry:
        task_id = prereq
        depends_on = ()

    class _FakePage:
        items = (_FakeEntry(),)
        prev_page = None

    cleanup_svc = store._services().cleanup_service
    tx_id = kernel.TxId("tx-cleanup-retry")
    with (
        patch.object(cleanup_svc._deps, "read_dependency_graph", return_value=_FakeGraph()),
        patch.object(cleanup_svc._deps, "read_dependency_edge_page", return_value=_FakePage()),
        patch.object(cleanup_svc._deps, "remove_task_edges_locked", return_value=(None, None)),
    ):
        cleanup_svc._remove_edges_and_push_fences(
            prereq,
            previous_ready_owner=kernel.ScopeKey(f"ready:group.{gname.value}"),
            final_task_rev=kernel.Revision(1),
            tx_id=tx_id,
            cleaned_at_str=_UTC_STR,
            actor=actor,
            fence=None,
        )
    first = fences.read_scope_fence(dep_graph_scope, ensure_durable=True)
    assert first is not None

    with (
        patch.object(cleanup_svc._deps, "read_dependency_graph", return_value=_FakeGraph()),
        patch.object(cleanup_svc._deps, "read_dependency_edge_page", return_value=_FakePage()),
        patch.object(cleanup_svc._deps, "remove_task_edges_locked", return_value=(None, None)),
    ):
        cleanup_svc._remove_edges_and_push_fences(
            prereq,
            previous_ready_owner=kernel.ScopeKey(f"ready:group.{gname.value}"),
            final_task_rev=kernel.Revision(1),
            tx_id=tx_id,
            cleaned_at_str=_UTC_STR,
            actor=actor,
            fence=None,
        )
    second = fences.read_scope_fence(dep_graph_scope, ensure_durable=True)
    assert second is not None
    assert second.rev.value > first.rev.value


@pytest.mark.parametrize(
    ("exc_cls", "exc_factory"),
    [
        (LockOrderViolationError, lambda msg: LockOrderViolationError(msg)),
        (IoBoundaryViolationError, lambda msg: IoBoundaryViolationError(Path("/tmp/x"), "forbidden", msg)),
        (ReadOnlyViolationError, lambda msg: ReadOnlyViolationError(msg)),
    ],
)
def test_dispatch_committed_events_reraises_storage_guard_violations(
    tmp_path: Path,
    exc_cls: type[Exception],
    exc_factory,
) -> None:
    _, store, _, _, _ = _setup_project(tmp_path)
    tx: ProjectTx = store._services().project_tx
    tx_id = kernel.TxId("tx-guard-1")
    ev = project.GroupUpdatedEvent(
        group_name=kernel.GroupName("grp-guard"),
        group_rev=kernel.Revision(1),
        tx_id=tx_id,
        group_epoch_digest=kernel.Digest(storage.canonical_json_digest({"k": "v"})),
    )

    class _RaisingSink:
        def on_committed_events(self, events) -> None:
            raise exc_factory("sink guard violation")

    with (
        patch.object(tx, "_projection_sink", _RaisingSink()),
        pytest.raises(exc_cls, match="sink guard violation"),
    ):
        tx.dispatch_committed_events((ev,), tx_id=tx_id, updated_at=_UTC_STR)

    with (
        patch(
            "qqtools.plugins.qexp.project.tx.write_activity_hint_monotonic",
            side_effect=exc_factory("hint guard violation"),
        ),
        pytest.raises(exc_cls, match="hint guard violation"),
    ):
        tx.dispatch_committed_events((), tx_id=tx_id, updated_at=_UTC_STR, emit_hint_on_empty=True)


def test_classify_dep_intent_requires_expected_graph_rev_when_present() -> None:
    graph = project.DependencyGraphSnapshot(
        graph_rev=3,
        latest_tx_ref=None,
        unmaterialized_tx_refs=(),
        updated_at=_UTC_STR,
        cell_incarnation=kernel.Incarnation("dep-inc-1"),
    )
    # min_source_rev (1) < graph_rev (3) < expected_graph_rev (5) must NOT be at_or_past.
    intent_behind = project.PendingTxIntent(
        tx_id=kernel.TxId("tx-dep-behind"),
        entity_kind="dependency",
        subject_kind=None,
        subject_id="dep:graph",
        min_source_rev=1,
        expected_graph_rev=5,
        op_kind="submit_graph",
        permanent_delete=False,
        registered_at=_UTC_STR,
    )
    won, at_or_past = _classify_dep_intent(intent_behind, graph)
    assert won is False
    assert at_or_past is False

    # When graph_rev >= expected_graph_rev, at_or_past is True.
    intent_reached = project.PendingTxIntent(
        tx_id=kernel.TxId("tx-dep-reached"),
        entity_kind="dependency",
        subject_kind=None,
        subject_id="dep:graph",
        min_source_rev=1,
        expected_graph_rev=3,
        op_kind="submit_graph",
        permanent_delete=False,
        registered_at=_UTC_STR,
    )
    assert _classify_dep_intent(intent_reached, graph) == (False, True)

    # When expected_graph_rev is None, falls back to min_source_rev.
    intent_fallback = project.PendingTxIntent(
        tx_id=kernel.TxId("tx-dep-fallback"),
        entity_kind="dependency",
        subject_kind=None,
        subject_id="dep:graph",
        min_source_rev=2,
        expected_graph_rev=None,
        op_kind="submit_graph",
        permanent_delete=False,
        registered_at=_UTC_STR,
    )
    assert _classify_dep_intent(intent_fallback, graph) == (False, True)


def test_dependency_wakeup_clears_with_empty_deltas_without_task_delta_builder(tmp_path: Path) -> None:
    _, store, fences, pub, actor = _setup_project(tmp_path)
    scope = kernel.ScopeKey("ready:group.grp-wake-settled")
    prereq = kernel.TaskId.from_entropy(b"wakeset1")
    tx_id = kernel.TxId("wake-tx-settled")
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            (project.ScopeTouch(scope, "dependency", prereq.value, 2, "dependency_wakeup"),),
            tx_id,
            updated_at=_UTC,
        ),
        actor=actor,
    )

    class _FakeAgg:
        rev = kernel.Revision(2)

    builder_called = False

    def _forbidden_task_delta_builder(*args, **kwargs):
        nonlocal builder_called
        builder_called = True
        raise AssertionError("task_delta_builder must not be called for dependency_wakeup")

    with patch.object(store.reader, "read_task", return_value=_FakeAgg()):
        res = pub.reconcile_stalled_pending(
            scope,
            actor=actor,
            applier=_NoopLeafApplier(),
            task_delta_builder=_forbidden_task_delta_builder,
        )
    assert not builder_called
    assert len(res) == 1
    assert res[0].resolution_decision is kernel.TxDecisionStatus.COMMITTED
    assert res[0].deltas_count == 0
    after = fences.read_scope_fence(scope, ensure_durable=True)
    assert after is not None and after.pending_empty

    # Tombstone case also clears directly without calling task_delta_builder.
    tx_id2 = kernel.TxId("wake-tx-tomb")
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            (project.ScopeTouch(scope, "dependency", prereq.value, 5, "dependency_wakeup"),),
            tx_id2,
            updated_at=_UTC,
        ),
        actor=actor,
    )
    with (
        patch.object(store.reader, "read_task", return_value=None),
        patch.object(store.reader, "read_task_tombstone", return_value=object()),
    ):
        res2 = pub.reconcile_stalled_pending(
            scope,
            actor=actor,
            applier=_NoopLeafApplier(),
            task_delta_builder=_forbidden_task_delta_builder,
        )
    assert not builder_called
    assert len(res2) == 1
    assert res2[0].resolution_decision is kernel.TxDecisionStatus.TASK_CLEANED
    assert res2[0].deltas_count == 0
    after2 = fences.read_scope_fence(scope, ensure_durable=True)
    assert after2 is not None and after2.pending_empty
