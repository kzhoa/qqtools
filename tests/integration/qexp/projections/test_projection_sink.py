"""Integration tests for ``qexp_v2.projections.sink.ProjectionSinkImpl`` (G2-PR11)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.submission import SubmissionItemInput
from qqtools.plugins.qexp.projections.coverage import CoverageVerifier
from qqtools.plugins.qexp.projections.dependencies import (
    DependencyIndex,
    dependency_shard_hex,
    dependency_shard_scope_key,
)
from qqtools.plugins.qexp.projections.observation import (
    ObservationIndex,
    observation_shard_hex,
    observation_shard_scope_key,
)
from qqtools.plugins.qexp.projections.ready import ReadyIndex
from qqtools.plugins.qexp.projections.sink import ProjectionErrorRecord, ProjectionSinkImpl

_UTC = datetime(2026, 12, 21, 21, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T21:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-sink-int")
_MACHINE_A = kernel.MachineName("gpu-01")
_GROUP_1 = kernel.GroupName("grp-one")
_GROUP_2 = kernel.GroupName("grp-two")
_RUNTIME_ID = kernel.RuntimeId("c" * 64)
_CATALOG_SCOPE = kernel.ScopeKey("ready:catalog")


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_MACHINE_A,
        capabilities=caps,
        runtime_id=_RUNTIME_ID if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


class _ForwardingSink:
    """Late-binding forwarder mounting ``ProjectionSinkImpl`` onto its own ``ProjectStore``."""

    def __init__(self) -> None:
        self.target: project.ProjectionSink | None = None

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        if self.target is not None:
            self.target.on_committed_events(events)


def _setup_project(
    tmp_path: Path,
    *,
    ready_index: Any = None,
    observation_index: Any = None,
    dependency_index: Any = None,
    on_error: Any = None,
) -> tuple[project.ProjectStore, ProjectionSinkImpl, storage.DurableStore, kernel.VerifiedActor, kernel.VerifiedActor]:
    store = storage.DurableStore()
    fwd = _ForwardingSink()
    proj_store = project.ProjectStore(
        tmp_path / "shared" / ".qexp",
        storage=store,
        projection_sink=fwd,
        now_fn=lambda: _UTC,
    )
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    op = _actor(kernel.PrincipalKind.CLI)
    proj_store.initialize_project(actor=agent, project_id=_PROJECT_ID, updated_at=_UTC)
    proj_store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME_ID,
            shared_root=proj_store.layout.shared_root,
            host_id=kernel.HostId("host-1"),
            registration_generation=kernel.Incarnation("reg-gen-1"),
            now_utc=_UTC,
        ),
        actor=agent,
    )
    sink = ProjectionSinkImpl(
        proj_store,
        default_actor=agent,
        ready_index=ready_index,
        observation_index=observation_index,
        dependency_index=dependency_index,
        storage=store,
        locks=proj_store.locks,
        on_error=on_error,
    )
    fwd.target = sink
    return proj_store, sink, store, agent, op


def _find_colliding_task_id(
    target_shard: kernel.ScopeKey,
    *,
    exclude: kernel.TaskId,
) -> kernel.TaskId:
    for seed in range(1, 10_000):
        candidate = kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))
        if candidate != exclude and dependency_shard_scope_key(candidate) == target_shard:
            return candidate
    raise AssertionError(f"Could not find colliding TaskId for {target_shard.value}")


def _submit_tasks(
    proj_store: project.ProjectStore,
    actor: kernel.VerifiedActor,
    *,
    group: kernel.GroupName,
    count: int = 1,
    names: tuple[str, ...] | None = None,
    depends_on: tuple[kernel.TaskId, ...] = (),
    task_ids: tuple[kernel.TaskId, ...] | None = None,
) -> tuple[kernel.TaskId, ...]:
    items = tuple(
        SubmissionItemInput(
            command=("python3", "-c", "pass"),
            working_directory="/tmp",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=(names[i] if names is not None else f"{group.value}-t{i}"),
            task_id=(task_ids[i] if task_ids is not None else None),
            placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP),
            depends_on_task_ids=depends_on if i == 0 else (),
        )
        for i in range(count)
    )
    req = project.SubmissionRequest(
        items=items,
        target_group=group,
        create_group=True,
        worker_delta={_MACHINE_A.value: {"role": "primary", "state": "active", "gpu_limit_gpus": 4}},
    )
    prepared = proj_store.prepare_submission(req, actor=actor, updated_at=_UTC)
    result = proj_store.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=actor,
        updated_at=_UTC,
    )
    return result.task_ids


def _ready_task_ids(ready_index: ReadyIndex, owner_scope: kernel.ScopeKey) -> set[kernel.TaskId]:
    manifest = ready_index.read_owner_manifest(owner_scope)
    if manifest is None:
        return set()
    return {
        entry.task_id
        for bucket_name in manifest.buckets
        for entry in ready_index.iter_bucket_entries(owner_scope, bucket_name, manifest=manifest)
    }


def _obs_rows_by_id(obs_index: ObservationIndex, task_id: kernel.TaskId) -> dict[str, Any]:
    rows = obs_index.read_shard_rows(observation_shard_hex(task_id))
    return {row.task_id: row for row in rows}


def _run_task_to_terminal(
    proj_store: project.ProjectStore,
    actor: kernel.VerifiedActor,
    task_id: kernel.TaskId,
    *,
    terminal_phase: str = "succeeded",
) -> kernel.AttemptId:
    acq_id = kernel.AcquisitionId(f"acq-{task_id.value[-8:]}")
    boot_id = kernel.BootId("00000000-0000-4000-8000-000000000001")
    host_id = kernel.HostId("host-1")
    clock_obs = kernel.ClockObservation(
        observation_id=f"clk-{task_id.value[-8:]}",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=_UTC,
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.05,
    )
    claim = proj_store.commit_claim(
        project.CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId(f"tx-claim-{task_id.value[-8:]}"),
            machine_name=_MACHINE_A,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            clock_observation=clock_obs,
            machine_view=kernel.MachineView(machine_name=_MACHINE_A, group_usage_known=True),
            updated_at=_UTC,
        ),
        actor=actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    active = claim.active_claim
    launch_id = kernel.LaunchId(f"launch-{task_id.value[-8:]}")
    auth = proj_store.authorize_launch(
        project.AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=kernel.TxId(f"tx-auth-{task_id.value[-8:]}"),
            attempt_id=active.attempt_id,
            fencing_token=active.fencing_token,
            machine_name=_MACHINE_A,
            acquisition_id=acq_id,
            launch_id=launch_id,
            caller_clock=clock_obs,
            updated_at=_UTC,
        ),
        actor=actor,
    )
    assert auth.status == "authorized"
    claimant = kernel.LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=kernel.Incarnation("reg-gen-1"),
        acquisition_id=acq_id,
        attempt_id=active.attempt_id,
        fencing_token=active.fencing_token,
        launch_id=launch_id,
        runner_nonce=kernel.Nonce("a" * 16),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=4026531836,
        wrapper_pid=4242,
        wrapper_start_ticks=99,
    )
    runner_actor = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.RUNNER,
        machine_name=_MACHINE_A,
        capabilities=kernel.PrincipalCapabilities.CONSUME_LAUNCH_GATE,
        runtime_id=_RUNTIME_ID,
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )
    consumed = proj_store.consume_launch(claimant, actor=runner_actor, updated_at=_UTC)
    assert consumed.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    proc = kernel.ProcessIdentity(
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=4026531836,
        wrapper_pid=4242,
        wrapper_start_ticks=99,
        process_group_id=4242,
        process_group_start_ticks=99,
    )
    sync = proj_store.sync_running_attempt(
        project.SyncRunningRequest(
            task_id=task_id,
            attempt_id=active.attempt_id,
            fencing_token=active.fencing_token,
            process_identity=proc,
            launch_claimant=claimant,
            running_at=_UTC,
        ),
        actor=actor,
    )
    assert sync.status == "committed"
    term = proj_store.commit_terminal(
        project.CommitTerminalRequest(
            task_id=task_id,
            attempt_id=active.attempt_id,
            fencing_token=active.fencing_token,
            terminal_phase=terminal_phase,  # type: ignore[arg-type]
            completed_at=_UTC,
            exit_code=0 if terminal_phase == "succeeded" else 1,
            process_identity=proc,
        ),
        actor=actor,
    )
    assert term.status == "committed"
    return active.attempt_id


def test_sink_conforms_to_protocol(tmp_path: Path) -> None:
    _, sink, _, _, _ = _setup_project(tmp_path)
    assert isinstance(sink, project.ProjectionSink)
    assert sink.error_count == 0
    assert sink.recent_errors == ()


def test_end_to_end_submission_lifecycle_dependencies_and_cleanup(tmp_path: Path) -> None:
    proj_store, sink, _, agent, op = _setup_project(tmp_path)
    g1_scope = kernel.ScopeKey(f"ready:group.{_GROUP_1.value}")
    g2_scope = kernel.ScopeKey(f"ready:group.{_GROUP_2.value}")

    # 1. Batch submit two tasks in grp-one (same tx_id must fan out ALL tasks).
    t_a, t_b = _submit_tasks(proj_store, op, group=_GROUP_1, count=2, names=("alpha", "beta"))
    assert {t_a, t_b}.issubset(_ready_task_ids(sink.ready_index, g1_scope))
    assert _obs_rows_by_id(sink.observation_index, t_a)[t_a.value].phase == "queued"
    assert _obs_rows_by_id(sink.observation_index, t_b)[t_b.value].phase == "queued"

    # 2. Submit downstream task in grp-two depending on t_a via edit_dependencies.
    (t_down,) = _submit_tasks(proj_store, op, group=_GROUP_2, count=1, names=("down",))
    proj_store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_down, depends_on_task_ids=(t_a,)),
        actor=op,
    )
    targets = sink.dependency_index.resolve_wakeup_targets(t_a)
    assert targets.fallback_bump_catalog is False
    assert t_down in targets.dependent_task_ids
    assert g2_scope in targets.ready_scope_keys

    # 3. Pause / resume t_b updates both ObservationIndex and ReadyIndex.
    proj_store.pause_tasks((t_b,), actor=op, updated_at=_UTC)
    assert _obs_rows_by_id(sink.observation_index, t_b)[t_b.value].paused is True
    assert t_b not in _ready_task_ids(sink.ready_index, g1_scope)
    assert t_a in _ready_task_ids(sink.ready_index, g1_scope)

    proj_store.resume_tasks((t_b,), actor=op, updated_at=_UTC)
    assert _obs_rows_by_id(sink.observation_index, t_b)[t_b.value].paused is False
    assert t_b in _ready_task_ids(sink.ready_index, g1_scope)

    # 4. Predecessor t_a transitions to terminal -> leaves ReadyIndex, updates Obs, wakes grp-two fence.
    g2_fence_before = proj_store.reader.read_scope_fence(g2_scope)
    assert g2_fence_before is not None
    attempt_a = _run_task_to_terminal(proj_store, agent, t_a, terminal_phase="succeeded")
    assert _obs_rows_by_id(sink.observation_index, t_a)[t_a.value].phase == "succeeded"
    assert t_a not in _ready_task_ids(sink.ready_index, g1_scope)
    g2_fence_after = proj_store.reader.read_scope_fence(g2_scope)
    assert g2_fence_after is not None and g2_fence_after.rev.value > g2_fence_before.rev.value

    # 5. Clean t_down (no dependents) -> TaskCleanedEvent removes it from Obs & Ready with tombstone_bit=1.
    attempt_down = _run_task_to_terminal(proj_store, agent, t_down, terminal_phase="succeeded")
    prep = proj_store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=t_down,
            participating_machines=(_MACHINE_A,),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt_down})},
            due_at=_UTC,
        ),
        actor=op,
    )
    proj_store.record_cleanup_ack(
        project.CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=t_down,
            machine_name=_MACHINE_A,
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-down-1",
            receipt_digest=_digest("rcpt-down-1"),
            verified_attempt_ids=frozenset({attempt_down}),
            acknowledged_at=_UTC_STR,
        ),
        actor=agent,
    )
    step = proj_store.finalize_task_cleanup_step(
        project.FinalizeTaskCleanupStepRequest(
            obligation_id=prep.obligation_id,
            task_id=t_down,
            cleaned_at=_UTC,
        ),
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(items_limit=64, soft_deadline_ms=5_000), clock_ns=time.monotonic_ns
        ),
        actor=agent,
    )
    assert step.status == "completed"
    assert t_down.value not in _obs_rows_by_id(sink.observation_index, t_down)
    assert t_down not in _ready_task_ids(sink.ready_index, g2_scope)
    assert sink.error_count == 0
    assert attempt_a is not None


def test_corrupt_dependency_index_escalates_wakeup_to_catalog(tmp_path: Path) -> None:
    proj_store, sink, _, agent, op = _setup_project(tmp_path)
    (t_pre,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("pre",))
    (t_dep,) = _submit_tasks(proj_store, op, group=_GROUP_2, count=1, names=("dep",))
    proj_store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_dep, depends_on_task_ids=(t_pre,)),
        actor=op,
    )

    # Corrupt the dependency shard manifest on disk so resolve_wakeup_targets returns fallback_bump_catalog=True.
    dep_scope = dependency_shard_scope_key(t_pre)
    dep_fence = proj_store.reader.read_scope_fence(dep_scope)
    assert dep_fence is not None and dep_fence.view_root is not None
    manifest_path = proj_store.layout.dependency_shards_dir / dependency_shard_hex(t_pre) / dep_fence.view_root
    manifest_path.write_text("{corrupt", encoding="utf-8")

    catalog_before = proj_store.reader.read_scope_catalog()
    _run_task_to_terminal(proj_store, agent, t_pre, terminal_phase="succeeded")
    catalog_after = proj_store.reader.read_scope_catalog()
    assert catalog_after.rev.value > catalog_before.rev.value


def test_wakeup_exception_records_error_and_bumps_catalog(tmp_path: Path) -> None:
    class _ExplodingDepIndex:
        def resolve_wakeup_targets(self, prereq_task_id: Any) -> Any:
            raise RuntimeError("dependency index exploded")

    recorded: list[tuple[ProjectionErrorRecord, BaseException]] = []
    proj_store, sink, _, agent, op = _setup_project(
        tmp_path,
        dependency_index=_ExplodingDepIndex(),
        on_error=lambda rec, exc: recorded.append((rec, exc)),
    )
    (t_pre,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("pre-boom",))
    catalog_before = proj_store.reader.read_scope_catalog()
    _run_task_to_terminal(proj_store, agent, t_pre, terminal_phase="succeeded")
    catalog_after = proj_store.reader.read_scope_catalog()
    assert catalog_after.rev.value > catalog_before.rev.value
    assert sink.error_count >= 1
    assert any(rec.event_type == "TaskUpsertedEvent.wakeup" for rec, _ in recorded)


def test_task_cleaned_tombstone_bit_suppresses_older_or_equal_upsert(tmp_path: Path) -> None:
    proj_store, sink, store, actor, op = _setup_project(tmp_path)
    g1_scope = kernel.ScopeKey(f"ready:group.{_GROUP_1.value}")
    (task_id,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("clean-me",))
    agg = proj_store.reader.read_task(task_id)
    assert agg is not None and agg.rev is not None
    obs_scope = observation_shard_scope_key(task_id)
    final_rev = agg.rev

    # Keep a stale older tx pending alongside the cleanup tx so deletion_floors stay active.
    tx_clean = kernel.TxId("tx-clean-tomb")
    tx_stale = kernel.TxId("tx-stale-upsert")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=obs_scope,
                    entity_kind="task",
                    subject_id=task_id.value,
                    min_source_rev=final_rev.value,
                    op_kind="task_cleanup",
                    permanent_delete=True,
                ),
                project.ScopeTouch(
                    scope_key=g1_scope,
                    entity_kind="task",
                    subject_id=task_id.value,
                    min_source_rev=final_rev.value,
                    op_kind="task_cleanup",
                    permanent_delete=True,
                ),
            ),
            tx_id=tx_clean,
            updated_at=_UTC,
        ),
        actor=actor,
    )
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=obs_scope,
                    entity_kind="task",
                    subject_id=task_id.value,
                    min_source_rev=final_rev.value,
                    op_kind="stale_upsert",
                ),
                project.ScopeTouch(
                    scope_key=g1_scope,
                    entity_kind="task",
                    subject_id=task_id.value,
                    min_source_rev=final_rev.value,
                    op_kind="stale_upsert",
                ),
            ),
            tx_id=tx_stale,
            updated_at=_UTC,
        ),
        actor=actor,
    )

    # TaskCleanedEvent emits tombstone_bit=1 delete at (final_rev, 1).
    sink.on_committed_events(
        (
            project.TaskCleanedEvent(
                task_id=task_id,
                final_task_rev=final_rev,
                tx_id=tx_clean,
                previous_ready_owner=g1_scope,
            ),
        )
    )
    assert task_id.value not in _obs_rows_by_id(sink.observation_index, task_id)
    assert task_id not in _ready_task_ids(sink.ready_index, g1_scope)

    # Delayed same-rev upsert at (final_rev, 0) must be suppressed by (final_rev, 1) tombstone floor.
    sink.on_committed_events(
        (
            project.TaskUpsertedEvent(
                task_id=task_id,
                task_rev=final_rev,
                tx_id=tx_stale,
                previous_ready_owner=g1_scope,
                current_ready_owner=g1_scope,
                entered_terminal=False,
                snapshot=agg,
            ),
        )
    )
    assert task_id.value not in _obs_rows_by_id(sink.observation_index, task_id)
    assert task_id not in _ready_task_ids(sink.ready_index, g1_scope)
    assert sink.error_count == 0


def test_injected_projection_failure_does_not_break_committed_truth(tmp_path: Path) -> None:
    class _FailingReadyIndex:
        def apply_ready_deltas(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected ready failure")

    recorded: list[ProjectionErrorRecord] = []
    proj_store, sink, _, _agent, op = _setup_project(
        tmp_path,
        ready_index=_FailingReadyIndex(),
        on_error=lambda rec, _exc: recorded.append(rec),
    )
    (task_id,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("survives",))
    # Authoritative ProjectStore truth must be intact and ObservationIndex must still update!
    saved = proj_store.reader.read_task(task_id)
    assert saved is not None and saved.phase == "queued"
    assert _obs_rows_by_id(sink.observation_index, task_id)[task_id.value].phase == "queued"
    assert sink.error_count >= 1
    assert any(rec.event_type == "ReadyIndex.apply_ready_deltas" for rec in recorded)
    assert sink.recent_errors[-1].error_type == "RuntimeError"


def test_on_committed_events_raises_lock_order_violation_when_any_lock_held(tmp_path: Path) -> None:
    proj_store, sink, _, _, _ = _setup_project(tmp_path)
    locks = proj_store.locks
    with locks.shared(locks.schema_key(), create=False):
        with pytest.raises(storage.LockOrderViolationError):
            sink.on_committed_events(())

    local_lock = storage.LockKey("local", 80, tmp_path / "local-test.lock")
    with locks.hierarchy.exclusive(local_lock, create=True):
        with pytest.raises(storage.LockOrderViolationError):
            sink.on_committed_events(())


def test_guard_errors_propagate_from_sink(tmp_path: Path) -> None:
    class _ReadOnlyObsIndex:
        def apply_task_deltas(self, *args: Any, **kwargs: Any) -> Any:
            raise storage.ReadOnlyViolationError("read-only guard tripped")

    proj_store, sink, _, _agent, op = _setup_project(tmp_path)
    (task_id,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("ro-trip",))
    agg = proj_store.reader.read_task(task_id)
    assert agg is not None and agg.rev is not None
    g1_scope = kernel.ScopeKey(f"ready:group.{_GROUP_1.value}")
    sink._observation_index = _ReadOnlyObsIndex()  # type: ignore[assignment]
    with pytest.raises(storage.ReadOnlyViolationError):
        sink.on_committed_events(
            (
                project.TaskUpsertedEvent(
                    task_id=task_id,
                    task_rev=agg.rev,
                    tx_id=kernel.TxId("tx-ro-trip"),
                    previous_ready_owner=g1_scope,
                    current_ready_owner=g1_scope,
                    entered_terminal=False,
                    snapshot=agg,
                ),
            )
        )


def test_group_gather_catalog_and_standalone_submission_events(tmp_path: Path) -> None:
    proj_store, sink, store, actor, op = _setup_project(tmp_path)
    (task_id,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("meta-task",))
    g1_scope = kernel.ScopeKey(f"ready:group.{_GROUP_1.value}")
    gather_scope = kernel.ScopeKey(f"ready:gather.{_MACHINE_A.value}")

    # GroupUpdatedEvent updates domain_meta["group_epoch_digest"].
    tx_grp = kernel.TxId("tx-grp-meta")
    new_digest = _digest("epoch-2")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=g1_scope,
                    entity_kind="group",
                    subject_id=_GROUP_1.value,
                    min_source_rev=1,
                    op_kind="group_update",
                ),
            ),
            tx_id=tx_grp,
            updated_at=_UTC,
        ),
        actor=actor,
    )
    sink.on_committed_events(
        (
            project.GroupUpdatedEvent(
                group_name=_GROUP_1,
                group_rev=kernel.Revision(2),
                group_epoch_digest=new_digest,
                tx_id=tx_grp,
            ),
        )
    )
    g1_after = proj_store.reader.read_scope_fence(g1_scope)
    assert g1_after is not None and g1_after.domain_meta.get("group_epoch_digest") == new_digest.value
    assert g1_after.pending_empty is True

    # GatherSlotUpdatedEvent updates ready:gather.<machine>.
    tx_gather = kernel.TxId("tx-gather-meta")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=gather_scope,
                    entity_kind="gather",
                    subject_id=_MACHINE_A.value,
                    min_source_rev=1,
                    op_kind="gather_arm",
                ),
            ),
            tx_id=tx_gather,
            updated_at=_UTC,
        ),
        actor=actor,
    )
    sink.on_committed_events(
        (
            project.GatherSlotUpdatedEvent(
                machine_name=_MACHINE_A,
                gather_rev=kernel.Revision(3),
                tx_id=tx_gather,
                phase="ACTIVE",
                affected_task_ids=(),
            ),
        )
    )
    gather_after = proj_store.reader.read_scope_fence(gather_scope)
    assert gather_after is not None and gather_after.domain_meta.get("gather_rev") == 3
    assert gather_after.pending_empty is True

    # ScopeCatalogChangedEvent updates ready:catalog.
    tx_cat = kernel.TxId("tx-cat-meta")
    owner_digest = _digest("owners-2")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=_CATALOG_SCOPE,
                    entity_kind="catalog",
                    subject_id=_CATALOG_SCOPE.value,
                    min_source_rev=1,
                    op_kind="catalog_update",
                ),
            ),
            tx_id=tx_cat,
            updated_at=_UTC,
        ),
        actor=actor,
    )
    sink.on_committed_events(
        (
            project.ScopeCatalogChangedEvent(
                catalog_rev=kernel.Revision(2),
                owner_keys_digest=owner_digest,
                tx_id=tx_cat,
            ),
        )
    )
    cat_after = proj_store.reader.read_scope_catalog()
    assert cat_after.domain_meta.get("owner_keys_digest") == owner_digest.value
    assert tx_cat.value not in cat_after.pending

    # Verify unused imports / sanity of clean CoverageVerifier read.
    verifier = CoverageVerifier(
        proj_store.layout,
        project_id=_PROJECT_ID,
        reader=proj_store.reader,
        storage=store,
        locks=proj_store.locks.hierarchy,
    )
    status, vec, _ = verifier.capture_vector("observation", (observation_shard_scope_key(task_id),))
    assert status.value == "verified" and vec is not None
    assert sink.error_count == 0


def test_precise_wakeup_bump_failure_escalates_to_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[ProjectionErrorRecord] = []
    proj_store, sink, _, agent, op = _setup_project(
        tmp_path,
        on_error=lambda rec, _exc: recorded.append(rec),
    )
    g2_scope = kernel.ScopeKey(f"ready:group.{_GROUP_2.value}")
    (t_pre,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("pre-prec",))
    (t_dep,) = _submit_tasks(proj_store, op, group=_GROUP_2, count=1, names=("dep-prec",))
    proj_store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_dep, depends_on_task_ids=(t_pre,)),
        actor=op,
    )
    targets = sink.dependency_index.resolve_wakeup_targets(t_pre)
    assert targets.fallback_bump_catalog is False and g2_scope in targets.ready_scope_keys

    real_bump = proj_store.bump_scope_fences
    seen_calls: list[tuple[kernel.TxId, tuple[kernel.ScopeKey, ...]]] = []

    def _fail_precise_once(req: project.BumpScopeFencesRequest, *, actor: kernel.VerifiedActor, **kwargs: Any) -> Any:
        scopes = tuple(t.scope_key for t in req.touches)
        seen_calls.append((req.tx_id, scopes))
        if g2_scope in scopes:
            raise RuntimeError("precise wakeup bump failed")
        return real_bump(req, actor=actor, **kwargs)

    monkeypatch.setattr(proj_store, "bump_scope_fences", _fail_precise_once)
    catalog_before = proj_store.reader.read_scope_catalog()
    _run_task_to_terminal(proj_store, agent, t_pre, terminal_phase="succeeded")
    catalog_after = proj_store.reader.read_scope_catalog()

    assert len(seen_calls) == 2
    assert seen_calls[0][1] == (g2_scope,)
    assert seen_calls[1][1] == (_CATALOG_SCOPE,)
    assert seen_calls[0][0] != seen_calls[1][0]
    assert catalog_after.rev.value > catalog_before.rev.value
    assert any(rec.event_type == "TaskUpsertedEvent.bump_scope_fences" for rec in recorded)

    # Guard errors on precise bump must propagate without swallowing.
    def _guard_fail(req: project.BumpScopeFencesRequest, *, actor: kernel.VerifiedActor, **kwargs: Any) -> Any:
        raise storage.ReadOnlyViolationError("read-only during wakeup")

    monkeypatch.setattr(proj_store, "bump_scope_fences", _guard_fail)
    agg = proj_store.reader.read_task(t_pre)
    assert agg is not None and agg.rev is not None
    with pytest.raises(storage.ReadOnlyViolationError):
        sink.on_committed_events(
            (
                project.TaskUpsertedEvent(
                    task_id=t_pre,
                    task_rev=agg.rev,
                    tx_id=kernel.TxId("tx-wake-guard"),
                    previous_ready_owner=kernel.ScopeKey(f"ready:group.{_GROUP_1.value}"),
                    current_ready_owner=kernel.ScopeKey(f"ready:group.{_GROUP_1.value}"),
                    entered_terminal=True,
                    snapshot=agg,
                ),
            )
        )


def test_unrelated_or_stale_delta_does_not_rebind_pending_submission_create(tmp_path: Path) -> None:
    import hashlib

    store = storage.DurableStore()
    captured: list[tuple[project.DomainEvent, ...]] = []

    class _CaptureOnly:
        def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
            captured.append(events)

    proj_store = project.ProjectStore(
        tmp_path / "shared" / ".qexp",
        storage=store,
        projection_sink=_CaptureOnly(),
        now_fn=lambda: _UTC,
    )
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    op = _actor(kernel.PrincipalKind.CLI)
    proj_store.initialize_project(actor=agent, project_id=_PROJECT_ID, updated_at=_UTC)
    sink = ProjectionSinkImpl(proj_store, default_actor=agent, storage=store, locks=proj_store.locks)

    req = project.SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("python3", "-c", "pass"),
                working_directory="/tmp",
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                name="guarded-sub",
                placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP),
            ),
        ),
        target_group=_GROUP_1,
        create_group=True,
        worker_delta={_MACHINE_A.value: {"role": "primary", "state": "active", "gpu_limit_gpus": 2}},
    )
    prep = proj_store.prepare_submission(req, actor=op, updated_at=_UTC)
    captured.clear()
    res = proj_store.continue_submission(
        prep.operation_id, kernel.ExpectedRevision(prep.prepared_rev), actor=op, updated_at=_UTC
    )
    (task_id,) = res.task_ids
    commit_events = captured[-1]
    agg = proj_store.reader.read_task(task_id)
    assert agg is not None and agg.rev is not None
    obs_scope = observation_shard_scope_key(task_id)
    g1_scope = kernel.ScopeKey(f"ready:group.{_GROUP_1.value}")
    raw_sub = f"{prep.operation_id.value}\x1f{task_id.value}".encode()
    sub_tx = f"sub-task-{hashlib.sha256(raw_sub).hexdigest()[:24]}"

    def _still_pending() -> bool:
        of = proj_store.reader.read_scope_fence(obs_scope)
        gf = proj_store.reader.read_scope_fence(g1_scope)
        return of is not None and gf is not None and sub_tx in of.pending and sub_tx in gf.pending

    assert _still_pending()

    # (a) Unrelated TaskUpsertedEvent must NOT consume sub-task pending intent.
    sink.on_committed_events(
        (
            project.TaskUpsertedEvent(
                task_id=task_id,
                task_rev=agg.rev,
                tx_id=kernel.TxId("tx-unrelated-mut"),
                previous_ready_owner=g1_scope,
                current_ready_owner=g1_scope,
                entered_terminal=False,
                snapshot=agg,
            ),
        )
    )
    assert _still_pending()

    # (b) TaskCleanedEvent (delete) must NOT consume sub-task pending intent.
    sink.on_committed_events(
        (
            project.TaskCleanedEvent(
                task_id=task_id,
                final_task_rev=agg.rev,
                tx_id=kernel.TxId("tx-unrelated-clean"),
                previous_ready_owner=g1_scope,
            ),
        )
    )
    assert _still_pending()

    # (c) SubmissionCommittedEvent with wrong task_rev (2 != 1) must NOT consume sub-task pending intent.
    commit_tx = f"sub-commit-{hashlib.sha256(prep.operation_id.value.encode()).hexdigest()[:24]}"
    sink.on_committed_events(
        (
            project.TaskUpsertedEvent(
                task_id=task_id,
                task_rev=kernel.Revision(2),
                tx_id=kernel.TxId(commit_tx),
                previous_ready_owner=None,
                current_ready_owner=g1_scope,
                entered_terminal=False,
                snapshot=agg,
            ),
            project.SubmissionCommittedEvent(
                operation_id=prep.operation_id,
                group_name=_GROUP_1,
                task_ids=(task_id,),
                tx_id=kernel.TxId(commit_tx),
            ),
        )
    )
    assert _still_pending()

    # (d) Forged SubmissionCommittedEvent with wrong operation_id must NOT consume sub-task pending intent.
    fake_op = kernel.OperationId("sub_000000000000000000000000")
    fake_tx = f"sub-commit-{hashlib.sha256(fake_op.value.encode()).hexdigest()[:24]}"
    sink.on_committed_events(
        (
            project.TaskUpsertedEvent(
                task_id=task_id,
                task_rev=agg.rev,
                tx_id=kernel.TxId(fake_tx),
                previous_ready_owner=None,
                current_ready_owner=g1_scope,
                entered_terminal=False,
                snapshot=agg,
            ),
            project.SubmissionCommittedEvent(
                operation_id=fake_op,
                group_name=_GROUP_1,
                task_ids=(task_id,),
                tx_id=kernel.TxId(fake_tx),
            ),
        )
    )
    assert _still_pending()

    # (e) Genuine committed submission batch reconciles cleanly and clears sub-task pending intent.
    sink.on_committed_events(commit_events)
    assert not _still_pending()
    assert task_id in _ready_task_ids(sink.ready_index, g1_scope)
    assert _obs_rows_by_id(sink.observation_index, task_id)[task_id.value].phase == "queued"
    assert sink.error_count == 0


def test_mixed_fallback_and_precise_wakeup_failure_retries_catalog_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.projections.coverage import CoverageEnvelope, CoverageState
    from qqtools.plugins.qexp.projections.dependencies import WakeupTargets

    g2_scope = kernel.ScopeKey(f"ready:group.{_GROUP_2.value}")

    class _MixedDepIndex:
        def resolve_wakeup_targets(self, prereq_task_id: kernel.TaskId) -> WakeupTargets:
            return WakeupTargets(
                prereq_task_id=prereq_task_id,
                dependent_task_ids=(),
                ready_scope_keys=(g2_scope,),
                fallback_bump_catalog=True,
                coverage=CoverageEnvelope(CoverageState.INCOMPLETE, kernel.ProofVerdict.INCOMPLETE),
            )

    recorded: list[ProjectionErrorRecord] = []
    proj_store, sink, _, agent, op = _setup_project(
        tmp_path,
        dependency_index=_MixedDepIndex(),
        on_error=lambda rec, _exc: recorded.append(rec),
    )
    (t_pre,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("pre-mixed",))
    real_bump = proj_store.bump_scope_fences
    calls: list[tuple[kernel.TxId, tuple[kernel.ScopeKey, ...]]] = []

    def _fail_when_precise_present(
        req: project.BumpScopeFencesRequest, *, actor: kernel.VerifiedActor, **kwargs: Any
    ) -> Any:
        scopes = tuple(t.scope_key for t in req.touches)
        calls.append((req.tx_id, scopes))
        if g2_scope in scopes:
            raise RuntimeError("precise scope failed in mixed batch")
        return real_bump(req, actor=actor, **kwargs)

    monkeypatch.setattr(proj_store, "bump_scope_fences", _fail_when_precise_present)
    catalog_before = proj_store.reader.read_scope_catalog()
    _run_task_to_terminal(proj_store, agent, t_pre, terminal_phase="succeeded")
    catalog_after = proj_store.reader.read_scope_catalog()

    assert len(calls) == 2
    assert set(calls[0][1]) == {_CATALOG_SCOPE, g2_scope}
    assert calls[1][1] == (_CATALOG_SCOPE,)
    assert calls[0][0] != calls[1][0]
    assert catalog_after.rev.value > catalog_before.rev.value
    assert any(rec.event_type == "TaskUpsertedEvent.bump_scope_fences" for rec in recorded)

    # Guard errors must still propagate even for mixed fallback+precise targets.
    def _guard_fail(req: project.BumpScopeFencesRequest, *, actor: kernel.VerifiedActor, **kwargs: Any) -> Any:
        raise storage.ReadOnlyViolationError("read-only during mixed wakeup")

    monkeypatch.setattr(proj_store, "bump_scope_fences", _guard_fail)
    agg = proj_store.reader.read_task(t_pre)
    assert agg is not None and agg.rev is not None
    with pytest.raises(storage.ReadOnlyViolationError):
        sink.on_committed_events(
            (
                project.TaskUpsertedEvent(
                    task_id=t_pre,
                    task_rev=agg.rev,
                    tx_id=kernel.TxId("tx-mixed-guard"),
                    previous_ready_owner=kernel.ScopeKey(f"ready:group.{_GROUP_1.value}"),
                    current_ready_owner=kernel.ScopeKey(f"ready:group.{_GROUP_1.value}"),
                    entered_terminal=True,
                    snapshot=agg,
                ),
            )
        )


def _prepare_same_shard_cleanup(tmp_path: Path):
    from qqtools.plugins.qexp.projections import dependencies as _dep

    proj_store, sink, _, agent, op = _setup_project(tmp_path)
    t_pre_id = kernel.TaskId.from_entropy((1).to_bytes(8, "big"))
    pre_shard = _dep.dependency_shard_scope_key(t_pre_id)
    t_dep_id = _find_colliding_task_id(pre_shard, exclude=t_pre_id)
    t_pre, t_dep = _submit_tasks(
        proj_store,
        op,
        group=_GROUP_1,
        count=2,
        names=("pre-same", "dep-same"),
        task_ids=(t_pre_id, t_dep_id),
    )
    assert _dep.dependency_shard_scope_key(t_pre) == pre_shard
    assert _dep.dependency_shard_scope_key(t_dep) == pre_shard

    proj_store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_dep, depends_on_task_ids=(t_pre,)),
        actor=op,
    )
    _run_task_to_terminal(proj_store, agent, t_pre, terminal_phase="succeeded")
    attempt_dep = _run_task_to_terminal(proj_store, agent, t_dep, terminal_phase="succeeded")
    prep = proj_store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=t_dep,
            participating_machines=(_MACHINE_A,),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt_dep})},
            due_at=_UTC,
        ),
        actor=op,
    )
    proj_store.record_cleanup_ack(
        project.CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=t_dep,
            machine_name=_MACHINE_A,
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-same-1",
            receipt_digest=_digest("rcpt-same-1"),
            verified_attempt_ids=frozenset({attempt_dep}),
            acknowledged_at=_UTC_STR,
        ),
        actor=agent,
    )
    return proj_store, sink, agent, t_pre, t_dep, prep, pre_shard


@pytest.mark.parametrize("stop", ["after_tombstone", "after_graph", "other_pending"])
def test_cleanup_resume_after_lost_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    from qqtools.plugins.qexp.projections import ObligationRunner, RunnerContext

    store, sink, actor, pre, tid, prep, shard = _prepare_same_shard_cleanup(tmp_path)
    service = store._services().cleanup_service

    def budget():
        return kernel.WorkBudget(
            kernel.WorkBudgetPolicy(soft_deadline_ms=5000, bytes_limit=2**22), clock_ns=time.monotonic_ns
        )

    def crash(*args, **kwargs):
        raise RuntimeError("power loss")

    req = project.FinalizeTaskCleanupStepRequest(prep.obligation_id, tid, cleaned_at=_UTC)
    # A failed final proof must not publish a tombstone.
    denied = service.finalize_task_cleanup_step(
        req,
        budget=budget(),
        actor=actor,
        verify_reverse_coverage=lambda _: project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT),
    )
    assert denied.status == "waiting" and store.reader.read_task_tombstone(tid) is None
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="power loss"):
        patch.setattr(
            service, "_remove_edges_and_push_fences" if stop == "after_tombstone" else "_clean_task_directories", crash
        )
        service.finalize_task_cleanup_step(req, budget=budget(), actor=actor)
    tomb = store.reader.read_task_tombstone(tid)
    assert tomb is not None
    if stop == "other_pending":
        locks = store.locks
        with locks.acquire_specs(
            (
                project.LockSpec(locks.schema_key(), "shared", create=False),
                project.LockSpec(locks.scope_key(shard), "exclusive"),
            )
        ):
            store._services().scope_fences.mark_pending_pre_write(
                project.ScopeTouch(
                    scope_key=shard,
                    entity_kind="dependency",
                    subject_id=shard.value,
                    min_source_rev=1,
                    op_kind="edit_dependencies",
                ),
                tx_id=kernel.TxId("other-write"),
                actor=actor,
                updated_at=_UTC,
            )
    monkeypatch.setattr(DependencyIndex, "prove_dependents_for_cleanup", lambda *_: pytest.fail("authorized twice"))
    ctx = RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _UTC,
        locks=store.locks.hierarchy,
    )
    for _ in range(10):
        record = store.reader.read_obligation_item(prep.obligation_id)
        if record.state == "COMPLETED":
            break
        ObligationRunner().advance_step(ctx, budget(), actor=actor, expected_key=record.key)
    assert record.state == "COMPLETED" and dict(record.cursor) == {}
    assert store.reader.read_task_tombstone(tid) == tomb
    assert not store.layout.task_dir(tid).exists()
    assert tid.value not in _obs_rows_by_id(sink.observation_index, tid)
    for scope in (
        observation_shard_scope_key(tid),
        kernel.ScopeKey("ready:group.grp-one"),
        kernel.ScopeKey("dep:graph"),
    ):
        assert store.reader.read_scope_fence(scope).pending_empty
    fence = store.reader.read_scope_fence(shard)
    if stop == "other_pending":
        assert set(fence.pending) == {"other-write"} and fence.covered_rev < fence.rev.value
    else:
        assert fence.pending_empty
        assert tid not in sink.dependency_index.resolve_wakeup_targets(pre).dependent_task_ids


def test_task_cleaned_with_outgoing_same_shard_dep_updates_graph_without_rebuild(tmp_path: Path) -> None:
    """P1 #8: DependencyGraphUpdatedEvent takes precedence over TaskCleanedEvent on overlapping (dep_shard, tx)."""
    proj_store, sink, agent, t_pre, t_dep, prep, pre_shard = _prepare_same_shard_cleanup(tmp_path)
    step = proj_store.finalize_task_cleanup_step(
        project.FinalizeTaskCleanupStepRequest(
            obligation_id=prep.obligation_id,
            task_id=t_dep,
            cleaned_at=_UTC,
        ),
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(items_limit=64, soft_deadline_ms=5_000), clock_ns=time.monotonic_ns
        ),
        actor=agent,
    )
    assert step.status == "completed"

    graph = proj_store.reader.read_dependency_graph(ensure_durable=True)
    shard_fence = proj_store.reader.read_scope_fence(pre_shard, ensure_durable=True)
    assert shard_fence is not None
    assert shard_fence.pending_empty is True
    assert shard_fence.domain_meta.get("covered_graph_rev") == graph.graph_rev
    locks = proj_store.locks
    specs = (
        project.LockSpec(locks.schema_key(), "shared", create=False),
        project.LockSpec(locks.dependency_graph_key(), "exclusive"),
    )
    with locks.acquire_specs(specs):
        assert sink.dependency_index.prove_dependents_for_cleanup(t_pre) == ()


def test_catalog_read_failure_isolated_and_interrupted_wake_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 #11: catalog read error in SubmissionCommittedEvent is guarded and interrupted wake clears on rebuild."""
    recorded: list[ProjectionErrorRecord] = []
    proj_store, sink, _, agent, op = _setup_project(tmp_path, on_error=lambda rec, _exc: recorded.append(rec))
    (t_pre,) = _submit_tasks(proj_store, op, group=_GROUP_1, count=1, names=("pre-iso",))
    (t_dep,) = _submit_tasks(proj_store, op, group=_GROUP_2, count=1, names=("dep-iso",))
    proj_store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_dep, depends_on_task_ids=(t_pre,)),
        actor=op,
    )

    real_read_fence = sink._reader.read_scope_fence

    def _boom_catalog(sc: kernel.ScopeKey, **kwargs: Any) -> Any:
        if sc == _CATALOG_SCOPE:
            raise RuntimeError("catalog fence unreadable")
        return real_read_fence(sc, **kwargs)

    monkeypatch.setattr(sink._reader, "read_scope_fence", _boom_catalog)
    agg_pre = proj_store.reader.read_task(t_pre, ensure_durable=True)
    assert agg_pre is not None and agg_pre.rev is not None
    g2_scope = kernel.ScopeKey(f"ready:group.{_GROUP_2.value}")
    g2_before = proj_store.reader.read_scope_fence(g2_scope, ensure_durable=True)
    assert g2_before is not None
    sink.on_committed_events(
        (
            project.SubmissionCommittedEvent(
                operation_id=kernel.OperationId("sub-iso-boom"),
                tx_id=kernel.TxId("sub-commit-iso"),
                group_name=_GROUP_1,
                task_ids=(t_pre,),
            ),
            project.TaskUpsertedEvent(
                task_id=t_pre,
                task_rev=agg_pre.rev,
                tx_id=kernel.TxId("tx-iso-wake"),
                previous_ready_owner=kernel.ScopeKey(f"ready:group.{_GROUP_1.value}"),
                current_ready_owner=kernel.ScopeKey(f"ready:group.{_GROUP_1.value}"),
                entered_terminal=True,
                snapshot=agg_pre,
            ),
        )
    )
    monkeypatch.setattr(sink._reader, "read_scope_fence", real_read_fence)
    assert any(rec.event_type == "SubmissionCommittedEvent.catalog" for rec in recorded)
    g2_after = proj_store.reader.read_scope_fence(g2_scope, ensure_durable=True)
    assert g2_after is not None and g2_after.rev.value > g2_before.rev.value and g2_after.pending_empty is True

    monkeypatch.setattr(sink, "_clear_wake", lambda *_a, **_kw: None)
    _run_task_to_terminal(proj_store, agent, t_pre, terminal_phase="succeeded")
    g2_stuck = proj_store.reader.read_scope_fence(g2_scope, ensure_durable=True)
    assert g2_stuck is not None and not g2_stuck.pending_empty
    sink.ready_index.rebuild_owner(g2_scope, actor=op)
    g2_fixed = proj_store.reader.read_scope_fence(g2_scope, ensure_durable=True)
    assert g2_fixed is not None and g2_fixed.pending_empty is True


def test_failed_dep_graph_sync_preserves_overlapping_cleanup_pending_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 P1 #6: if _sync_dep_event raises, overlapping TaskCleanedEvent must NOT clear the pending dep shard tx."""
    from qqtools.plugins.qexp.projections import dependencies as _dep

    recorded: list[ProjectionErrorRecord] = []
    proj_store, sink, _, agent, op = _setup_project(tmp_path, on_error=lambda rec, _exc: recorded.append(rec))
    t_pre_id = kernel.TaskId.from_entropy((1).to_bytes(8, "big"))
    pre_shard = _dep.dependency_shard_scope_key(t_pre_id)
    t_dep_id = _find_colliding_task_id(pre_shard, exclude=t_pre_id)
    t_pre, t_dep = _submit_tasks(
        proj_store,
        op,
        group=_GROUP_1,
        count=2,
        names=("pre-fail", "dep-fail"),
        task_ids=(t_pre_id, t_dep_id),
    )
    assert _dep.dependency_shard_scope_key(t_pre) == pre_shard
    assert _dep.dependency_shard_scope_key(t_dep) == pre_shard

    proj_store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_dep, depends_on_task_ids=(t_pre,)),
        actor=op,
    )
    _run_task_to_terminal(proj_store, agent, t_pre, terminal_phase="succeeded")
    attempt_dep = _run_task_to_terminal(proj_store, agent, t_dep, terminal_phase="succeeded")
    prep = proj_store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=t_dep,
            participating_machines=(_MACHINE_A,),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt_dep})},
            due_at=_UTC,
        ),
        actor=op,
    )
    proj_store.record_cleanup_ack(
        project.CleanupAckRequest(
            obligation_id=prep.obligation_id,
            task_id=t_dep,
            machine_name=_MACHINE_A,
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-fail-1",
            receipt_digest=_digest("rcpt-fail-1"),
            verified_attempt_ids=frozenset({attempt_dep}),
            acknowledged_at=_UTC_STR,
        ),
        actor=agent,
    )
    # Fail _sync_dep_event before graph delta application during cleanup finalization.
    monkeypatch.setattr(
        sink, "_sync_dep_event", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("dep sync boom"))
    )
    step = proj_store.finalize_task_cleanup_step(
        project.FinalizeTaskCleanupStepRequest(obligation_id=prep.obligation_id, task_id=t_dep, cleaned_at=_UTC),
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(items_limit=64, soft_deadline_ms=5_000), clock_ns=time.monotonic_ns
        ),
        actor=agent,
    )
    assert step.status == "completed"
    assert any(rec.event_type == "DependencyGraphUpdatedEvent" for rec in recorded)
    shard_fence = proj_store.reader.read_scope_fence(pre_shard, ensure_durable=True)
    assert shard_fence is not None
    # Pending intent MUST be preserved so dep shard never masks an unapplied graph update!
    assert shard_fence.pending_empty is False


def test_group_updated_event_catalog_precedence_and_zero_write_noop(tmp_path: Path) -> None:
    """GroupUpdatedEvent catalog cleanup preserves ScopeCatalogChangedEvent metadata and skips writes when unneeded."""
    proj_store, sink, _, agent, _ = _setup_project(tmp_path)
    cat_scope = kernel.ScopeKey("ready:catalog")

    # 1. GroupUpdatedEvent with NO pending intent on ready:catalog performs zero writes to ready:catalog.
    before = proj_store.reader.read_scope_fence(cat_scope, ensure_durable=True)
    assert before is not None
    noop_tx = kernel.TxId("tx-group-noop-catalog")
    sink.on_committed_events(
        (
            project.GroupUpdatedEvent(
                group_name=_GROUP_1,
                group_rev=kernel.Revision(1),
                group_epoch_digest=_digest("grp-noop"),
                tx_id=noop_tx,
            ),
        )
    )
    after_noop = proj_store.reader.read_scope_fence(cat_scope, ensure_durable=True)
    assert after_noop is not None
    assert (after_noop.rev, after_noop.cell_incarnation) == (before.rev, before.cell_incarnation)

    # 2. GroupUpdatedEvent BEFORE ScopeCatalogChangedEvent for the same tx_id preserves owner_keys_digest!
    cat_tx = kernel.TxId("tx-group-and-catalog")
    new_digest = _digest("owner-keys-after-group")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(project.ScopeTouch(cat_scope, "catalog", cat_scope.value, 1, "group_catalog"),),
            tx_id=cat_tx,
        ),
        actor=agent,
    )
    sink.on_committed_events(
        (
            project.GroupUpdatedEvent(
                group_name=_GROUP_1,
                group_rev=kernel.Revision(2),
                group_epoch_digest=_digest("grp-with-cat"),
                tx_id=cat_tx,
            ),
            project.ScopeCatalogChangedEvent(
                catalog_rev=kernel.Revision(2),
                owner_keys_digest=new_digest,
                tx_id=cat_tx,
            ),
        )
    )
    after_cat = proj_store.reader.read_scope_fence(cat_scope, ensure_durable=True)
    assert after_cat is not None and after_cat.pending_empty
    assert after_cat.domain_meta.get("owner_keys_digest") == new_digest.value


@pytest.mark.parametrize("drop_prepare", [False, True])
def test_admin_clean_publishes_prepare_and_recovers_lost_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop_prepare: bool
) -> None:
    from qqtools.plugins.qexp.app.commands import admin_ops

    store, sink, _, agent, cli = _setup_project(tmp_path)
    (tid,) = _submit_tasks(store, cli, group=_GROUP_1, count=1, names=("failed-clean",))
    attempt = _run_task_to_terminal(store, agent, tid, terminal_phase="failed")
    scopes = (observation_shard_scope_key(tid), kernel.ScopeKey(f"ready:group.{_GROUP_1.value}"))
    with monkeypatch.context() as patch:
        if drop_prepare:
            patch.setattr(ProjectionSinkImpl, "on_committed_events", lambda *_: None)
        prepared = admin_ops.clean_project(
            store.layout.shared_root, task_ids=(tid,), machine_name=_MACHINE_A, actor=cli, prepare_only=True
        )
    oid = kernel.OperationId(prepared["prepared_obligations"][0])
    for scope in scopes:
        fence = store.reader.read_scope_fence(scope)
        assert fence.pending_empty is not drop_prepare
        if drop_prepare:
            assert [item.op_kind for item in fence.pending.values()] == ["prepare_task_cleanup"]
    ack = store.record_cleanup_ack(
        project.CleanupAckRequest(
            obligation_id=oid,
            task_id=tid,
            machine_name=_MACHINE_A,
            proof_kind="cleanup_receipt",
            receipt_id="ack-failed",
            receipt_digest=_digest("ack-failed"),
            verified_attempt_ids=frozenset({attempt}),
            acknowledged_at=_UTC_STR,
        ),
        actor=agent,
    )
    assert ack.all_required_acknowledged
    step = store.finalize_task_cleanup_step(
        project.FinalizeTaskCleanupStepRequest(oid, tid, cleaned_at=_UTC),
        budget=kernel.WorkBudget(kernel.WorkBudgetPolicy(soft_deadline_ms=5000), clock_ns=time.monotonic_ns),
        actor=agent,
    )
    assert step.status == "completed"
    for scope in scopes:
        fence = store.reader.read_scope_fence(scope)
        assert fence.pending_empty and fence.covered_rev == fence.rev.value
    assert tid.value not in _obs_rows_by_id(sink.observation_index, tid)
    assert tid not in _ready_task_ids(sink.ready_index, scopes[1])
