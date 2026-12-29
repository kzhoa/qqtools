"""End-to-end Queue Priority scheduling, sparse rollback boundary, and L2 upgrade qualification.

Covers:
1. Real end-to-end scheduling order via ``ProjectStore``, ``ReadyIndex``, ``QueueEngine``,
   ``ObservationQueryStore``, and ``app.commands`` (``create_group``, ``set_group_config``,
   ``expedite_tasks``, ``submit_tasks``, ``clone_task``):
   - ``expedited`` (in ``low`` group) > ``high`` > ``normal`` / standalone > ``low``;
   - intra-band ``queue_rank`` ordering (``--front`` / ``--back``);
   - exact dispatch order verified via real ``QueueEngine.select_next()`` ->
     ``ProjectStore.commit_claim()`` admission path and ``ReadyIndex`` updates;
   - ``primary`` (``low``) always beats ``borrow`` (``expedited``);
   - First-Fit dispatches narrow ``low`` tasks when wide ``high``/``expedited`` tasks do not fit;
   - Gather quota draining and surplus admission remain intact under ``expedited`` competition;
   - changing ``Group.priority`` reorders queued tasks immediately with 0 member Task rev bumps;
   - ``retry`` preserves ``expedited=True``; ``clone_task`` defaults to ``expedited=False`` unless
     explicitly overridden with ``expedited=True``.
2. L2 all-stopped upgrade qualification from genuine ``1.5.3`` and ``1.5.1`` Format-7 snapshots:
   - ALWAYS runs against genuine frozen Format-7 on-disk snapshots extracted directly from the
     ``v1.5.3`` and ``v1.5.1`` git tags (shallow-clone CI safe, 0 skips, no HEAD writers used);
   - when git tags ``v1.5.3`` / ``v1.5.1`` exist locally, also extracts them via ``git archive``
     and generates real pre-priority Format-7 project state in an isolated ``python -I`` subprocess
     (explicitly inserting the extracted ``src`` onto ``sys.path`` and asserting ``__file__`` and
     ``__version__``) before cutting over to the current code;
   - verifies running detached Attempt offline exit settlement through ``plan_attempt_reconciliation``
     -> ``MarkExitAwaitingShared`` -> ``SubmitSharedSync(CommitTerminalRequest)`` ->
     ``MarkSharedSettled``;
   - verifies byte-identical terminal Task ``shared_proof_digest`` and interrupted cleanup receipt
     convergence through ``EvidenceCleanupCoordinator`` across restart -> ``CleanupReadyForAck`` ->
     ``record_cleanup_ack`` -> ``RetireResponsibility``;
   - verifies pre-upgrade ``COMMITTED`` submission replay, undisclosed ``PREPARED`` draft
     ``await_disclosure`` preservation plus explicit recovery, and immediate post-cutover
     ``group priority`` / ``task expedite`` dispatch.
3. Sparse Format-7 rollback boundary:
   - default (``priority="normal"``, ``expedited=False``) Group, Task, Submission plan item, and
     ``PersistedBucketAddress`` omit ``"priority"`` and ``"expedited"`` keys on disk;
   - non-default values emit those keys and fail closed on corrupt values.
"""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.commands import (
    CommandStoreOptions,
    clone_task,
    create_group,
    expedite_tasks,
    set_group_config,
    submit_tasks,
)
from qqtools.plugins.qexp.execution.cleanup import EvidenceCleanupCoordinator
from qqtools.plugins.qexp.execution.evidence import (
    attempt_evidence_dir,
    read_exit,
    read_launch_intent,
    read_registration,
)
from qqtools.plugins.qexp.execution.ports import (
    CleanupPendingProgress,
    CleanupReadyForAck,
    CompletedTransitionEvent,
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
    TransitionSubmitOutcome,
)
from qqtools.plugins.qexp.execution.ports import CommitTerminalRequest as ExecCommitTerminalRequest
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult
from qqtools.plugins.qexp.execution.reconciliation import (
    EvidenceBundle,
    SharedAttemptObservation,
    SubmitResponsibilityTransition,
    SubmitSharedSync,
    plan_attempt_reconciliation,
)
from qqtools.plugins.qexp.machine import (
    BusyLockYield,
    CensusSnapshot,
    LocalResponsibilityRecord,
    MarkLocalExited,
    MarkSharedSettled,
    RecordUnlinked,
    ResponsibilityTransition,
    RetireResponsibility,
    TransitionApplied,
    validate_and_apply_transition,
)
from qqtools.plugins.qexp.project.group_cell import GroupAggregate, compute_group_epoch_digest
from qqtools.plugins.qexp.project.submission_pages import SubmissionTaskPlanItem
from qqtools.plugins.qexp.project.task_cell import TaskAggregate, TaskCellStore, TaskSchedulingState
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import CoverageVerifier, MonotonicDelta
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationQueryStore, ObservationRow
from qqtools.plugins.qexp.projections.ready import QueueEngine, ReadyIndex
from qqtools.plugins.qexp.projections.ready.layout import PersistedBucketAddress
from qqtools.plugins.qexp.storage.codec import StrictJsonCodec, canonical_json_digest, decode_strict_json

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(os.path.abspath(__file__)).parents[4]
_UTC = datetime(2026, 12, 29, 4, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-29T04:00:00Z"
_PID = kernel.ProjectId("proj-queue-prio-l2")
_M1 = kernel.MachineName("gpu-01")
_RT = kernel.RuntimeId("a" * 64)
_REG_GEN = kernel.Incarnation("reg-prio-0001")
_BOOT_ID = kernel.BootId("11111111-2222-3333-4444-555555555555")
_HOST_ID = kernel.HostId("host-gpu-01")
_CODEC = StrictJsonCodec(max_depth=16)
_LIVE_CAPS = kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT)


def _absent_probe(_arg: Any) -> ProcessProbeResult:
    return ProcessProbeResult(ProbeVerdict.ABSENT, kernel.ReasonRef("execution", "process_absent"), "exited_absent")


def _clock_obs(obs_id: str, observed_at: datetime, mono: float) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=observed_at,
        monotonic_observed_at=mono,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.01,
    )


_G_HIGH = kernel.GroupName("grp-high")
_G_NORM = kernel.GroupName("grp-normal")
_G_LOW = kernel.GroupName("grp-low")
_G_BORROW = kernel.GroupName("grp-borrow")
_G_CUTOVER = kernel.GroupName("grp-cutover")


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_M1)


def _agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_M1,
        runtime_id=_RT,
        executor_epoch=kernel.Epoch(1),
        registration_generation=_REG_GEN,
    )


def _mv(
    *,
    visible: tuple[int, ...] = (0, 1, 2, 3),
    cpus: int = 16,
    usage: dict[kernel.GroupName, int] | None = None,
) -> kernel.MachineView:
    return kernel.MachineView(
        machine_name=_M1,
        visible_gpus=visible,
        draining_gpus=(),
        reserved_gpus=(),
        external_busy_gpus=(),
        external_vram_policy=kernel.ExternalVramPolicy.SKIP_BUSY,
        unreserved_gpu_capacity=len(visible),
        unreserved_cpu_capacity=cpus,
        group_gpu_usage={} if usage is None else dict(usage),
    )


def _ctx(
    free_capacity: int = 4,
    *,
    role: kernel.AdmissionRole = kernel.AdmissionRole.PRIMARY,
    lane: kernel.Lane = kernel.Lane.GPU,
    usage: dict[kernel.GroupName, int] | None = None,
) -> kernel.SelectionContext:
    return kernel.SelectionContext(_M1, lane, role, None, free_capacity, {} if usage is None else dict(usage))


class _QueueEnv:
    """Real Format-7 ProjectStore + ReadyIndex + ObservationQueryStore + QueueEngine harness."""

    def __init__(self, tmp_path: Path, *, shared_root: Path | None = None, init_project: bool = True) -> None:
        self.store = storage.DurableStore(codec=_CODEC)
        self.root = (tmp_path / "proj" / ".qexp") if shared_root is None else shared_root
        self.rt = tmp_path / "rt"
        self.proj = project.ProjectStore(self.root, storage=self.store)
        if init_project:
            self.proj.initialize_project(actor=_cli_actor(), project_id=_PID, updated_at=_UTC)
        self.layout = self.proj.layout
        self.locks = self.proj.locks
        self.fences = project.ScopeFenceStore(self.layout, project_id=_PID, storage=self.store, locks=self.locks)
        self.tasks = TaskCellStore(self.layout, storage=self.store, locks=self.locks)
        self.groups = project.GroupCellStore(self.layout, storage=self.store, locks=self.locks)
        self.ptx = ProjectTx(
            self.layout,
            project_id=_PID,
            storage=self.store,
            locks=self.locks,
            scope_fences=self.fences,
        )
        self.ready = ReadyIndex(
            self.layout,
            project_id=_PID,
            storage=self.store,
            locks=self.locks,
            project_store=self.proj,
        )
        self.obs_idx = ObservationIndex(
            self.layout,
            project_id=_PID,
            storage=self.store,
            locks=self.locks,
            project_store=self.proj,
        )
        self.obs_qs = ObservationQueryStore(
            self.obs_idx,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks,
        )
        self.verifier = CoverageVerifier(
            self.layout,
            project_id=_PID,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks.hierarchy,
        )
        self.engine = QueueEngine(
            self.ready,
            obs_query_store=self.obs_qs,
            verifier=self.verifier,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks,
        )
        self.ensure_clean_scope(kernel.ScopeKey("ready:catalog"), "cat-init")
        self.ensure_clean_scope(kernel.ScopeKey(f"ready:gather.{_M1.value}"), "gth-init")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.ensure_clean_scope(kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-init-{idx:02x}")

    def register_m1(self) -> None:
        self.proj.register_machine(
            project.RegisterMachineRequest(
                machine_name=_M1,
                runtime_id=_RT,
                shared_root=self.root,
                host_id=_HOST_ID,
                registration_generation=_REG_GEN,
                now_utc=_UTC,
            ),
            actor=_cli_actor(),
        )

    def ensure_clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                if cur is None:
                    self.proj.commit_scope_rebuild(
                        project.CommitScopeRebuildRequest(
                            scope_key=scope,
                            expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                            tx_id=kernel.TxId(tx),
                            covered_rev=1,
                            scope_incarnation=kernel.Incarnation(f"inc-{tx}"),
                            updated_at=_UTC,
                        ),
                        actor=_agent_actor(),
                    )
                    return
                if cur.pending_empty and cur.covered_rev == cur.rev.value:
                    return
                clear_ids = tuple(it.tx_id for it in self.fences.iter_pending_intents(scope))
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=kernel.ExpectedRevision(cur.rev),
                        tx_id=kernel.TxId(tx),
                        covered_rev=cur.rev.value + 1,
                        scope_incarnation=cur.scope_incarnation,
                        clear_tx_ids=clear_ids,
                        view_root=cur.view_root,
                        view_root_digest=cur.view_root_digest,
                        updated_at=_UTC,
                    ),
                    actor=_agent_actor(),
                )

    def sync_all_projections(
        self, task_ids: list[kernel.TaskId], group_names: list[kernel.GroupName], tag: str
    ) -> None:
        for tid in task_ids:
            t = self.proj.reader.read_task(tid, ensure_durable=True)
            assert t is not None and t.rev is not None
            sk = project.observation_shard_scope_key(t.task_id)
            tx = kernel.TxId(f"obs-{t.task_id.value}-{tag}")
            touch = project.ScopeTouch(
                sk, "task", t.task_id.value, t.rev.value, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
            )
            self.proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _UTC), actor=_agent_actor())
            row = ObservationRow(
                task_id=t.task_id.value,
                source_task_rev=t.rev.value,
                tombstone_bit=0,
                submission_op_id=None if t.submission_op_id is None else t.submission_op_id.value,
                name=t.name,
                group_name=None if t.group_name is None else t.group_name.value,
                phase=t.phase,
                paused=t.scheduling.paused,
                phase_changed_at=t.phase_changed_at,
                lane=t.spec_ref.lane.value,
                requested_gpus=t.spec_ref.requested_gpus,
                requested_cpus=t.spec_ref.requested_cpus,
                queue_rank=t.scheduling.queue_rank,
                claim_machine=None if t.active_claim is None else t.active_claim.machine_name.value,
                current_attempt_id=None if t.current_attempt is None else t.current_attempt.attempt_id.value,
                created_at=t.created_at,
            )
            delta = MonotonicDelta(tx, t.task_id.value, (row.source_task_rev, 0), "upsert", 0, row.to_dict())
            assert self.obs_idx.apply_task_deltas(sk, tx, (delta,), actor=_agent_actor()) == "published"

        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.ensure_clean_scope(kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-{idx:02x}-{tag}")
        scopes = [kernel.ScopeKey(f"ready:group.{g.value}") for g in group_names]
        scopes.append(kernel.ScopeKey(f"ready:machine.{_M1.value}"))
        for sk in scopes:
            self.ready.rebuild_owner(sk, actor=_agent_actor(), updated_at=_UTC)
            self.ensure_clean_scope(sk, f"cln-{sk.value.replace(':', '-')}-{tag}")
        self.ensure_clean_scope(kernel.ScopeKey("ready:catalog"), f"cat-{tag}")
        self.ensure_clean_scope(kernel.ScopeKey(f"ready:gather.{_M1.value}"), f"gth-cln-{tag}")

    def submit_one(
        self,
        name: str,
        *,
        group: kernel.GroupName | None = None,
        gpus: int = 1,
        position_intent: str = "back",
        expedited: bool = False,
        idempotency_key: str | None = None,
        placement: kernel.TaskPlacement | None = None,
    ) -> kernel.TaskId:
        eff_placement = (
            placement
            if placement is not None
            else (
                kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
                if group is not None
                else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_M1,))
            )
        )
        req = project.SubmissionRequest(
            items=(
                project.SubmissionItemInput(
                    command=(sys.executable, "-c", f"print({name!r})"),
                    working_directory="/tmp",
                    lane=kernel.Lane.GPU,
                    requested_gpus=gpus,
                    name=name,
                    placement=eff_placement,
                    expedited=expedited,
                ),
            ),
            target_group=group,
            position_intent=position_intent,  # type: ignore[arg-type]
            idempotency_key=idempotency_key,
        )
        res = submit_tasks(
            req,
            shared_root=self.root,
            runtime_root=self.rt,
            actor=_cli_actor(),
            activate=False,
            disclosure_stream=io.StringIO(),
            project_store=self.proj,
        )
        assert res.outcome == "committed" and len(res.task_ids) == 1
        return kernel.TaskId(res.task_ids[0])

    def put_gather_slot(self, slot: project.GatherSlotSnapshot) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.gather_key(slot.machine_name)):
                cell = storage.VersionedCasCell(
                    self.layout.gather_dir(slot.machine_name),
                    storage.StagingArea(self.layout.tmp_dir, "test", "gather"),
                    max_bytes=project.GATHER_SLOT_MAX_BYTES,
                    lock_key=self.locks.gather_key(slot.machine_name),
                )
                cur = cell.read_latest(ensure_durable=True)
                exp = 0 if isinstance(cur, storage.CellReadEmpty) else cur.snapshot.rev
                target_rev = exp + 1
                cell.cas_publish(
                    exp,
                    slot.to_payload(),
                    tx_id=f"gth-{slot.machine_name.value}-{target_rev}",
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target_rev, n),
                )
        self.ensure_clean_scope(kernel.ScopeKey(f"ready:gather.{slot.machine_name.value}"), f"gth-{slot.generation}")

    def select_id(
        self,
        mv: kernel.MachineView | None = None,
        *,
        usage: dict[kernel.GroupName, int] | None = None,
        role: kernel.AdmissionRole = kernel.AdmissionRole.PRIMARY,
    ) -> kernel.TaskId:
        eff_mv = _mv(usage=usage) if mv is None else mv
        sel = self.engine.select_next(_ctx(eff_mv.unreserved_gpu_capacity, role=role, usage=usage), eff_mv)
        assert isinstance(sel.outcome, kernel.Selected), f"Expected Selected, got {sel.outcome!r}"
        return sel.outcome.candidate.task_id

    def select_primary_then_borrow(self, mv: kernel.MachineView) -> tuple[kernel.AdmissionRole, kernel.TaskId]:
        prim = self.engine.select_next(_ctx(mv.unreserved_gpu_capacity, role=kernel.AdmissionRole.PRIMARY), mv)
        if isinstance(prim.outcome, kernel.Selected):
            return kernel.AdmissionRole.PRIMARY, prim.outcome.candidate.task_id
        assert isinstance(prim.outcome, kernel.Exhausted), f"Unexpected primary outcome: {prim.outcome!r}"
        borrow = self.engine.select_next(_ctx(mv.unreserved_gpu_capacity, role=kernel.AdmissionRole.BORROW), mv)
        assert isinstance(borrow.outcome, kernel.Selected), f"Expected borrow Selected, got {borrow.outcome!r}"
        return kernel.AdmissionRole.BORROW, borrow.outcome.candidate.task_id


# ---------------------------------------------------------------------------
# 1. Real end-to-end Queue Priority scheduling & lifecycle
# ---------------------------------------------------------------------------


def test_e2e_priority_dispatch_order_roles_first_fit_gather_and_lifecycle(tmp_path: Path) -> None:
    env = _QueueEnv(tmp_path)
    env.register_m1()
    opts = CommandStoreOptions(actor=_cli_actor(), store=env.proj)

    # Create groups with low/normal/high priorities and a borrow group via app.commands.
    prim_workers = {_M1.value: {"state": "active", "role": "primary", "gpu_limit_gpus": 4}}
    borrow_workers = {_M1.value: {"state": "active", "role": "borrow", "gpu_limit_gpus": 4}}
    create_group(env.root, _G_HIGH, workers=prim_workers, priority="high", options=opts)
    create_group(env.root, _G_NORM, workers=prim_workers, priority="normal", options=opts)
    create_group(env.root, _G_LOW, workers=prim_workers, priority="low", options=opts)
    create_group(env.root, _G_BORROW, workers=borrow_workers, priority="low", options=opts)

    t_low = env.submit_one("low-task", group=_G_LOW, gpus=1)
    t_norm_back = env.submit_one("norm-back", group=_G_NORM, gpus=1, position_intent="back")
    t_norm_front = env.submit_one("norm-front", group=_G_NORM, gpus=1, position_intent="front")
    t_standalone = env.submit_one("standalone", group=None, gpus=1, position_intent="back")
    t_high = env.submit_one("high-task", group=_G_HIGH, gpus=1)
    t_low_exp = env.submit_one("low-exp", group=_G_LOW, gpus=1, expedited=False)
    t_borrow_exp = env.submit_one("borrow-exp", group=_G_BORROW, gpus=1, expedited=True)

    # Expedite t_low_exp via app.commands.expedite_tasks (cross-group jump above high).
    exp_res = expedite_tasks(env.root, [t_low_exp], expedited=True, activate=False, options=opts)
    assert exp_res.applied_count == 1
    assert tuple(it.task_id for it in exp_res.items if it.status == "applied") == (t_low_exp,)

    all_tasks = [t_low, t_norm_back, t_norm_front, t_standalone, t_high, t_low_exp, t_borrow_exp]
    all_groups = [_G_HIGH, _G_NORM, _G_LOW, _G_BORROW]
    env.sync_all_projections(all_tasks, all_groups, "s1")

    # 1a. Verify exact priority band order via real select_next() -> commit_claim() admission path:
    #     expedited(low) > high > normal(front) > normal(back) > standalone(back) > low > borrow(expedited).
    expected_order = [t_low_exp, t_high, t_norm_front, t_norm_back, t_standalone, t_low, t_borrow_exp]
    observed_order: list[kernel.TaskId] = []
    for step, exp_tid in enumerate(expected_order):
        role, picked = env.select_primary_then_borrow(_mv(visible=(0, 1, 2, 3)))
        observed_order.append(picked)
        assert picked == exp_tid, f"step {step}: expected {exp_tid.value}, got {picked.value}"
        expected_role = kernel.AdmissionRole.BORROW if picked == t_borrow_exp else kernel.AdmissionRole.PRIMARY
        assert role is expected_role
        claim = env.proj.commit_claim(
            project.CommitClaimRequest(
                task_id=picked,
                tx_id=kernel.TxId(f"tx-dispatch-claim-{step}"),
                machine_name=_M1,
                acquisition_id=kernel.AcquisitionId(f"acq-dispatch-{step}"),
                assigned_gpus=(step % 4,),
                assigned_cpus=0,
                clock_observation=_clock_obs(f"obs-dispatch-{step}", _UTC + timedelta(seconds=step), 10.0 + step),
                machine_view=_mv(visible=(0, 1, 2, 3)),
                group_gpu_limit=4,
                lease_ttl_seconds=60.0,
                updated_at=_UTC + timedelta(seconds=step),
                now_monotonic=10.0 + step,
                admitted_as_borrow=(role is kernel.AdmissionRole.BORROW),
            ),
            actor=_agent_actor(),
        )
        assert claim.status == "committed" and claim.active_claim is not None
        env.sync_all_projections([picked], all_groups, f"c-{step}")
    assert observed_order == expected_order

    # 1b. Submit fresh tasks for role priority, First-Fit, Group priority bump, and Gather checks.
    t_role_low = env.submit_one("role-low", group=_G_LOW, gpus=1)
    t_role_borrow_exp = env.submit_one("role-borrow-exp", group=_G_BORROW, gpus=1, expedited=True)
    env.sync_all_projections([t_role_low, t_role_borrow_exp], all_groups, "role")
    assert env.select_primary_then_borrow(_mv(visible=(0, 1, 2, 3))) == (kernel.AdmissionRole.PRIMARY, t_role_low)

    # First-Fit: wide high/expedited task (4 GPUs) does not block narrow low task (1 GPU) when 2 GPUs are free.
    t_wide_exp = env.submit_one("wide-exp", group=_G_HIGH, gpus=4, expedited=True)
    env.sync_all_projections([t_wide_exp], all_groups, "ff")
    assert env.select_id(_mv(visible=(0, 1))) == t_role_low
    assert env.select_id(_mv(visible=(0, 1, 2, 3))) == t_wide_exp

    # 1c. Group priority change reorders queued tasks immediately with 0 member Task rev bumps.
    t_norm_cmp = env.submit_one("norm-cmp", group=_G_NORM, gpus=1)
    env.proj.pause_tasks((t_wide_exp,), actor=_cli_actor())
    rev_before_low = env.proj.reader.read_task(t_role_low, ensure_durable=True)
    assert rev_before_low is not None and rev_before_low.rev is not None
    updated_low_grp = set_group_config(env.root, _G_LOW, priority="high", options=opts)
    assert updated_low_grp.priority is kernel.GroupPriority.HIGH
    rev_after_low = env.proj.reader.read_task(t_role_low, ensure_durable=True)
    assert rev_after_low is not None and rev_after_low.rev == rev_before_low.rev
    env.sync_all_projections([t_norm_cmp, t_wide_exp], all_groups, "grp-bump")
    assert env.select_id(_mv(visible=(0, 1, 2, 3))) == t_role_low

    # 1d. Gather barrier/surplus remains intact even when a competing task is expedited.
    t_low_exp_g = env.submit_one("low-exp-gather", group=_G_LOW, gpus=1, expedited=True)
    t_gather_target = env.submit_one("gather-target", group=_G_LOW, gpus=3)
    cur_gt = env.proj.reader.read_task(t_gather_target, ensure_durable=True)
    assert cur_gt is not None and cur_gt.rev is not None
    g_id = kernel.GatherId("gth-prio-1")
    gt_with_bind = TaskAggregate(
        **{
            **{f: getattr(cur_gt, f) for f in cur_gt.__dataclass_fields__ if f not in {"rev", "scheduling"}},
            "scheduling": TaskSchedulingState(
                ready_generation=cur_gt.scheduling.ready_generation + 1,
                queue_rank=cur_gt.scheduling.queue_rank,
                paused=False,
                gather=kernel.GatherBinding(g_id, _M1, kernel.Generation(1)),
            ),
        }
    )
    env.tasks.publish_task_via_tx(
        env.ptx,
        t_gather_target,
        expected_rev=kernel.ExpectedRevision(cur_gt.rev),
        tx_id=kernel.TxId("bind-gather-prio-1"),
        build_update=lambda _c: (gt_with_bind, lambda: None, ()),
        actor=_cli_actor(),
        updated_at=_UTC_STR,
    )
    env.put_gather_slot(
        project.GatherSlotSnapshot(
            machine_name=_M1,
            phase="ACTIVE",
            generation=1,
            op_id=kernel.OperationId("gthop-prio-1"),
            gather_id=g_id,
            active_target=project.GatherTargetRef(t_gather_target, _G_LOW, g_id, kernel.Generation(1)),
            requested_gpus=3,
            updated_at=_UTC_STR,
        )
    )
    env.sync_all_projections([t_gather_target, t_low_exp_g], all_groups, "gth")
    # With usage=2 and limit=4, same-group expedited 1-GPU task is blocked by LOCAL_QUOTA_DRAINING,
    # while cross-group normal 1-GPU task is admitted.
    sel_drain = env.engine.select_next(_ctx(4, usage={_G_LOW: 2}), _mv(visible=(0, 1, 2, 3), usage={_G_LOW: 2}))
    assert isinstance(sel_drain.outcome, kernel.Selected)
    assert sel_drain.outcome.candidate.task_id == t_norm_cmp
    assert sel_drain.gather_decision is not None
    assert sel_drain.gather_decision.state is kernel.GatherPolicyState.LOCAL_QUOTA_DRAINING
    # With usage=0 and limit=4, 1-GPU same-group expedited surplus IS admitted (0+1+3 <= 4).
    sel_surplus = env.engine.select_next(_ctx(4, usage={_G_LOW: 0}), _mv(visible=(0, 1, 2, 3), usage={_G_LOW: 0}))
    assert isinstance(sel_surplus.outcome, kernel.Selected)
    assert sel_surplus.outcome.candidate.task_id == t_low_exp_g
    assert sel_surplus.gather_decision is not None
    assert sel_surplus.gather_decision.state is kernel.GatherPolicyState.RUNNABLE

    # 1e. Clone defaults to expedited=False unless expedited=True is passed; retry preserves expedited=True.
    cloned_default = clone_task(
        t_low_exp_g,
        shared_root=env.root,
        runtime_root=env.rt,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        project_store=env.proj,
    )
    assert cloned_default.outcome == "committed"
    cloned_default_task = env.proj.reader.read_task(kernel.TaskId(cloned_default.task_ids[0]), ensure_durable=True)
    assert cloned_default_task is not None and cloned_default_task.scheduling.expedited is False

    cloned_exp = clone_task(
        t_low_exp_g,
        shared_root=env.root,
        runtime_root=env.rt,
        actor=_cli_actor(),
        expedited=True,
        activate=False,
        disclosure_stream=io.StringIO(),
        project_store=env.proj,
    )
    assert cloned_exp.outcome == "committed"
    cloned_exp_tid = kernel.TaskId(cloned_exp.task_ids[0])
    cloned_exp_task = env.proj.reader.read_task(cloned_exp_tid, ensure_durable=True)
    assert cloned_exp_task is not None and cloned_exp_task.scheduling.expedited is True

    # Claim -> fail -> retry on cloned_exp_tid and confirm expedited=True is preserved.
    claim = env.proj.commit_claim(
        project.CommitClaimRequest(
            task_id=cloned_exp_tid,
            tx_id=kernel.TxId("tx-claim-retry-exp"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-retry-exp"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            clock_observation=_clock_obs("obs-retry-exp", _UTC + timedelta(seconds=20), 100.0),
            machine_view=_mv(visible=(0, 1, 2, 3)),
            group_gpu_limit=4,
            lease_ttl_seconds=60.0,
            updated_at=_UTC + timedelta(seconds=20),
            now_monotonic=100.0,
        ),
        actor=_agent_actor(),
    )
    assert claim.status == "committed" and claim.active_claim is not None
    term = env.proj.commit_terminal(
        project.CommitTerminalRequest(
            task_id=cloned_exp_tid,
            attempt_id=claim.active_claim.attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            terminal_phase="failed",
            completed_at=_UTC + timedelta(seconds=25),
            exit_code=1,
            reason="simulated_failure",
        ),
        actor=_agent_actor(),
    )
    assert term.status == "committed"
    retried = env.proj.retry_task(cloned_exp_tid, actor=_cli_actor(), updated_at=_UTC + timedelta(seconds=30))
    assert retried.phase == "queued"
    assert retried.scheduling.expedited is True


# ---------------------------------------------------------------------------
# 2 & 3. L2 Upgrade Qualification (genuine frozen v1.5.3 / v1.5.1 + live tags)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _LegacySnapshot:
    source: str
    qqtools_version: str
    snapshot_now_utc: str
    shared_root: Path
    runtime_root: Path
    running_task_id: kernel.TaskId
    running_attempt_id: kernel.AttemptId
    running_fencing_token: kernel.FencingToken
    running_acquisition_id: kernel.AcquisitionId
    running_launch_id: kernel.LaunchId
    running_runner_nonce: kernel.Nonce
    terminal_task_id: kernel.TaskId
    terminal_attempt_id: kernel.AttemptId
    terminal_acquisition_id: kernel.AcquisitionId
    terminal_fencing_token: kernel.FencingToken
    terminal_shared_proof_digest: str
    cleanup_obligation_id: kernel.OperationId
    cleanup_receipt_id: str
    cleanup_receipt_digest: kernel.Digest
    committed_op_id: kernel.OperationId
    committed_idem_key: str
    committed_task_ids: tuple[str, ...]
    prepared_op_id: kernel.OperationId
    prepared_rev: int
    prepared_idem_key: str
    queued_task_a: kernel.TaskId
    queued_task_b: kernel.TaskId
    group_name: kernel.GroupName
    group_epoch_digest: str


def _snapshot_from_meta(source: str, data: dict[str, Any], shared_root: Path, runtime_root: Path) -> _LegacySnapshot:
    return _LegacySnapshot(
        source=source,
        qqtools_version=data["qqtools_version"],
        snapshot_now_utc=data["now_utc"],
        shared_root=shared_root,
        runtime_root=runtime_root,
        running_task_id=kernel.TaskId(data["running_task_id"]),
        running_attempt_id=kernel.AttemptId.parse(data["running_attempt_id"]),
        running_fencing_token=kernel.FencingToken(data["running_fencing_token"]),
        running_acquisition_id=kernel.AcquisitionId(data["running_acquisition_id"]),
        running_launch_id=kernel.LaunchId(data["running_launch_id"]),
        running_runner_nonce=kernel.Nonce(data["running_runner_nonce"]),
        terminal_task_id=kernel.TaskId(data["terminal_task_id"]),
        terminal_attempt_id=kernel.AttemptId.parse(data["terminal_attempt_id"]),
        terminal_acquisition_id=kernel.AcquisitionId(data["terminal_acquisition_id"]),
        terminal_fencing_token=kernel.FencingToken(data["terminal_fencing_token"]),
        terminal_shared_proof_digest=data["terminal_shared_proof_digest"],
        cleanup_obligation_id=kernel.OperationId(data["cleanup_obligation_id"]),
        cleanup_receipt_id=data["cleanup_receipt_id"],
        cleanup_receipt_digest=kernel.Digest(data["cleanup_receipt_digest"]),
        committed_op_id=kernel.OperationId(data["committed_op_id"]),
        committed_idem_key=data["committed_idem_key"],
        committed_task_ids=tuple(data["committed_task_ids"]),
        prepared_op_id=kernel.OperationId(data["prepared_op_id"]),
        prepared_rev=int(data["prepared_rev"]),
        prepared_idem_key=data["prepared_idem_key"],
        queued_task_a=kernel.TaskId(data["queued_task_a"]),
        queued_task_b=kernel.TaskId(data["queued_task_b"]),
        group_name=kernel.GroupName(data["group_name"]),
        group_epoch_digest=data["group_epoch_digest"],
    )


def _git_tag_exists(tag: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", os.fspath(_REPO_ROOT), "rev-parse", "--verify", f"{tag}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


_LEGACY_SUBPROCESS_SCRIPT = r"""
import json, pathlib, sys
from datetime import datetime, timedelta, timezone

# python -I ignores PYTHONPATH, so explicitly prepend the extracted tag src directory.
extracted_src = pathlib.Path(sys.argv[2]).resolve()
expected_version = sys.argv[3]
sys.path.insert(0, str(extracted_src))

import qqtools
from qqtools.version import __version__ as _qq_version

qq_file = pathlib.Path(qqtools.__file__).resolve()
assert qq_file.is_relative_to(extracted_src), f"Expected qqtools under {extracted_src}, got {qq_file}"
assert _qq_version == expected_version, f"Expected qqtools {expected_version}, got {_qq_version}"

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.execution.cleanup import EvidenceCleanupCoordinator
from qqtools.plugins.qexp.execution.evidence import (
    PROGRESS_MAILBOX_FILENAME,
    ExitRecord,
    LaunchIntentRecord,
    RegistrationRecord,
    attempt_evidence_dir,
    write_exit,
    write_launch_intent,
    write_registration,
)
from qqtools.plugins.qexp.execution.ports import (
    CleanupPendingProgress,
    LocalCleanupIntent,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
)
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult
from qqtools.plugins.qexp.machine import (
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    RecordUnlinked,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    TransitionApplied,
    validate_and_apply_transition,
)

root = pathlib.Path(sys.argv[1])
runtime_root = pathlib.Path(sys.argv[4])
runtime_root.mkdir(parents=True, exist_ok=True)
now = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(seconds=10)
now_iso = now.strftime("%Y-%m-%dT%H:%M:%S.000000Z")
exit_iso = (now + timedelta(seconds=3)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")
live_caps = kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT)
pid = kernel.ProjectId("proj-queue-prio-l2")
m1 = kernel.MachineName("gpu-01")
rt = kernel.RuntimeId("a" * 64)
reg_gen = kernel.Incarnation("reg-prio-0001")
boot_id = kernel.BootId("11111111-2222-3333-4444-555555555555")
host_id = kernel.HostId("host-gpu-01")
grp_name = kernel.GroupName("grp-cutover")


def make_clock(obs_id, observed_at, mono):
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=observed_at,
        monotonic_observed_at=mono,
        boot_id=boot_id,
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.01,
    )


cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=m1)
agent_actor = kernel.VerifiedActor.for_principal(
    kernel.PrincipalKind.LIVE_AGENT,
    machine_name=m1,
    runtime_id=rt,
    executor_epoch=kernel.Epoch(1),
    registration_generation=reg_gen,
)

store = project.ProjectStore(root, storage=storage.DurableStore())
store.initialize_project(actor=cli_actor, project_id=pid, updated_at=now)
store.register_machine(
    project.RegisterMachineRequest(
        machine_name=m1,
        runtime_id=rt,
        shared_root=root,
        host_id=host_id,
        registration_generation=reg_gen,
        now_utc=now,
    ),
    actor=cli_actor,
)
grp = store.create_group(
    grp_name,
    worker_set={m1.value: project.GroupWorkerEntry("active", "primary", 4, 0)},
    actor=cli_actor,
    updated_at=now,
)


def submit_committed(name, idem_key, cmd="print(1)"):
    req = project.SubmissionRequest(
        items=(project.SubmissionItemInput(
            command=("/usr/bin/python3", "-c", cmd),
            working_directory="/tmp",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=name,
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
        ),),
        target_group=grp_name,
        idempotency_key=idem_key,
    )
    prep = store.prepare_submission(req, actor=cli_actor, updated_at=now)
    cont = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.manifest.rev),
        actor=cli_actor,
        updated_at=now,
    )
    assert cont.manifest.state == "COMMITTED"
    return cont.operation_id.value, [t.value for t in cont.task_ids]


# 1. Running detached Attempt (will exit while agents are stopped).
_, run_tids = submit_committed("legacy-running", "idem-legacy-running")
run_tid = kernel.TaskId(run_tids[0])
claim_run = store.commit_claim(
    project.CommitClaimRequest(
        task_id=run_tid,
        tx_id=kernel.TxId("tx-legacy-run-claim"),
        machine_name=m1,
        acquisition_id=kernel.AcquisitionId("acq-legacy-run"),
        assigned_gpus=(0,),
        assigned_cpus=0,
        clock_observation=make_clock("obs-legacy-run", now, 10.0),
        machine_view=kernel.MachineView(
            machine_name=m1,
            visible_gpus=(0, 1, 2, 3),
            unreserved_gpu_capacity=4,
            unreserved_cpu_capacity=8,
        ),
        group_gpu_limit=4,
        lease_ttl_seconds=120.0,
        updated_at=now,
        now_monotonic=10.0,
    ),
    actor=agent_actor,
)
assert claim_run.active_claim is not None
launch_id = kernel.LaunchId("lch-legacy-run-1")
store.authorize_launch(
    project.AuthorizeLaunchRequest(
        task_id=run_tid,
        tx_id=kernel.TxId("tx-legacy-auth-run"),
        attempt_id=claim_run.active_claim.attempt_id,
        fencing_token=claim_run.active_claim.fencing_token,
        machine_name=m1,
        acquisition_id=claim_run.active_claim.acquisition_id,
        launch_id=launch_id,
        caller_clock=make_clock("obs-legacy-auth", now + timedelta(milliseconds=500), 10.5),
        updated_at=now + timedelta(milliseconds=500),
        now_monotonic=10.5,
        launch_handoff_timeout_seconds=60.0,
    ),
    actor=agent_actor,
)
claimant = kernel.LaunchClaimant(
    runtime_id=rt,
    project_id=pid,
    binding_gen=reg_gen,
    acquisition_id=claim_run.active_claim.acquisition_id,
    attempt_id=claim_run.active_claim.attempt_id,
    fencing_token=claim_run.active_claim.fencing_token,
    launch_id=launch_id,
    runner_nonce=kernel.Nonce("a1b2c3d4e5f60718a1b2c3d4e5f60718"),
    host_id=host_id,
    boot_id=boot_id,
    pid_ns=4026531836,
    wrapper_pid=424242,
    wrapper_start_ticks=998877,
)
runner_actor = kernel.VerifiedActor.for_principal(
    kernel.PrincipalKind.RUNNER,
    machine_name=m1,
    runtime_id=rt,
    executor_epoch=kernel.Epoch(1),
    registration_generation=reg_gen,
)
store.consume_launch(claimant, actor=runner_actor, updated_at=now + timedelta(milliseconds=700))
proc_id = kernel.ProcessIdentity(
    host_id=host_id,
    boot_id=boot_id,
    pid_ns=4026531836,
    wrapper_pid=424242,
    wrapper_start_ticks=998877,
    process_group_id=424242,
    process_group_start_ticks=998877,
)
store.sync_running_attempt(
    project.SyncRunningRequest(
        task_id=run_tid,
        attempt_id=claim_run.active_claim.attempt_id,
        fencing_token=claim_run.active_claim.fencing_token,
        process_identity=proc_id,
        launch_claimant=claimant,
        running_at=now + timedelta(seconds=1),
    ),
    actor=agent_actor,
)

# 2. Terminal Task with shared_proof_digest and interrupted cleanup obligation.
_, term_tids = submit_committed("legacy-terminal", "idem-legacy-terminal")
term_tid = kernel.TaskId(term_tids[0])
claim_term = store.commit_claim(
    project.CommitClaimRequest(
        task_id=term_tid,
        tx_id=kernel.TxId("tx-legacy-term-claim"),
        machine_name=m1,
        acquisition_id=kernel.AcquisitionId("acq-legacy-term"),
        assigned_gpus=(1,),
        assigned_cpus=0,
        clock_observation=make_clock("obs-legacy-term", now, 11.0),
        machine_view=kernel.MachineView(
            machine_name=m1,
            visible_gpus=(0, 1, 2, 3),
            unreserved_gpu_capacity=4,
            unreserved_cpu_capacity=8,
        ),
        group_gpu_limit=4,
        lease_ttl_seconds=120.0,
        updated_at=now,
        now_monotonic=11.0,
    ),
    actor=agent_actor,
)
assert claim_term.active_claim is not None
term_res = store.commit_terminal(
    project.CommitTerminalRequest(
        task_id=term_tid,
        attempt_id=claim_term.active_claim.attempt_id,
        fencing_token=claim_term.active_claim.fencing_token,
        terminal_phase="succeeded",
        completed_at=now + timedelta(seconds=5),
        exit_code=0,
    ),
    actor=agent_actor,
)
assert term_res.status == "committed" and term_res.task is not None
cln_prep = store.prepare_task_cleanup(
    project.CleanupPrepareRequest(
        task_id=term_tid,
        participating_machines=(m1,),
        expected_attempt_ids_by_machine={m1.value: frozenset((claim_term.active_claim.attempt_id,))},
        due_at=now + timedelta(seconds=6),
    ),
    actor=cli_actor,
    updated_at=now + timedelta(seconds=6),
)
term_persisted = store.reader.read_task(term_tid, ensure_durable=True)
assert term_persisted is not None
term_digest = storage.canonical_json_digest(term_persisted.to_payload())

# 3. Pre-upgrade COMMITTED submission for idempotency replay.
committed_op_id, committed_tids = submit_committed("legacy-committed", "idem-legacy-committed", cmd="print(42)")

# 4. Pre-upgrade undisclosed PREPARED submission draft.
prep_req = project.SubmissionRequest(
    items=(project.SubmissionItemInput(
        command=("/usr/bin/python3", "-c", "print(99)"),
        working_directory="/tmp",
        lane=kernel.Lane.GPU,
        requested_gpus=1,
        name="legacy-prepared",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
    ),),
    target_group=grp_name,
    idempotency_key="idem-legacy-prepared",
)
prep_only = store.prepare_submission(prep_req, actor=cli_actor, updated_at=now)
assert prep_only.manifest.state == "PREPARED"

# 5. Two queued tasks for post-cutover priority & expedite dispatch.
_, qa_tids = submit_committed("legacy-queued-a", "idem-legacy-qa")
_, qb_tids = submit_committed("legacy-queued-b", "idem-legacy-qb")

# 6. Pre-upgrade machine-local offline exit evidence & interrupted cleanup receipt in runtime_root.
run_intent = LaunchIntentRecord(
    claimant=claimant,
    task_id=run_tid,
    attempt_number=claim_run.active_claim.attempt_id.attempt_number,
    assigned_gpus=(0,),
    is_cpu_only=False,
    command=("/usr/bin/python3", "-c", "print(1)"),
    working_directory="/tmp",
    consume_winner_proof={"cell_incarnation": "inc-run", "rev": 1, "tx_id": "tx-run", "commit_nonce": "n-run"},
    created_at=now_iso,
)
write_launch_intent(runtime_root, run_intent)
write_registration(
    runtime_root,
    RegistrationRecord(
        project_id=pid,
        task_id=run_tid,
        attempt_id=claim_run.active_claim.attempt_id,
        attempt_number=claim_run.active_claim.attempt_id.attempt_number,
        acquisition_id=claim_run.active_claim.acquisition_id,
        fencing_token=claim_run.active_claim.fencing_token,
        launch_id=launch_id,
        runner_nonce=claimant.runner_nonce,
        machine_name=m1,
        process_identity=proc_id,
        assigned_gpus=(0,),
        is_cpu_only=False,
        command=("/usr/bin/python3", "-c", "print(1)"),
        working_directory="/tmp",
        process_created_at=now_iso,
        created_at=now_iso,
    ),
)
write_exit(
    runtime_root,
    ExitRecord(
        project_id=pid,
        task_id=run_tid,
        attempt_id=claim_run.active_claim.attempt_id,
        attempt_number=claim_run.active_claim.attempt_id.attempt_number,
        acquisition_id=claim_run.active_claim.acquisition_id,
        fencing_token=claim_run.active_claim.fencing_token,
        launch_id=launch_id,
        runner_nonce=claimant.runner_nonce,
        process_identity=proc_id,
        observed_exit_code=0,
        signal=None,
        observed_at=exit_iso,
    ),
)
run_rec = LocalResponsibilityRecord(
    schema_version=2,
    acquisition_id=claim_run.active_claim.acquisition_id,
    rev=3,
    state=LocalResponsibilityState.LIVE,
    capacity_held=True,
    identity=ResponsibilityIdentity(
        runtime_id=rt,
        project_id=pid,
        shared_root=str(root),
        machine_name=m1,
        binding_generation=reg_gen,
        task_id=run_tid,
        group_name=grp_name,
        attempt_id=claim_run.active_claim.attempt_id,
        attempt_number=claim_run.active_claim.attempt_id.attempt_number,
        fencing_token=claim_run.active_claim.fencing_token,
    ),
    resources=ResponsibilityResources(
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        borrow_grant_id=None,
        gpu_limit_gpus=4,
        group_worker_set_epoch=1,
        worker_state_epoch=None,
    ),
    send_gate=ResponsibilitySendGate(),
    execution=ResponsibilityExecution(
        launch_id=launch_id,
        launch_claimant=claimant,
        process_identity=proc_id,
        process_created_at=now_iso,
        evidence_dir_created=True,
    ),
    settlement=ResponsibilitySettlement(),
    cleanup_receipt=None,
    created_at=now_iso,
    updated_at=now_iso,
)

term_nonce = kernel.Nonce("c1c2c3d4e5f60718c1c2c3d4e5f60718")
term_launch_id = kernel.LaunchId("lch-legacy-term-1")
term_claimant = kernel.LaunchClaimant(
    runtime_id=rt,
    project_id=pid,
    binding_gen=reg_gen,
    acquisition_id=claim_term.active_claim.acquisition_id,
    attempt_id=claim_term.active_claim.attempt_id,
    fencing_token=claim_term.active_claim.fencing_token,
    launch_id=term_launch_id,
    runner_nonce=term_nonce,
    host_id=host_id,
    boot_id=boot_id,
    pid_ns=4026531836,
    wrapper_pid=525252,
    wrapper_start_ticks=887766,
)
term_proc_id = kernel.ProcessIdentity(
    host_id=host_id,
    boot_id=boot_id,
    pid_ns=4026531836,
    wrapper_pid=525252,
    wrapper_start_ticks=887766,
    process_group_id=525252,
    process_group_start_ticks=887766,
)
write_launch_intent(
    runtime_root,
    LaunchIntentRecord(
        claimant=term_claimant,
        task_id=term_tid,
        attempt_number=claim_term.active_claim.attempt_id.attempt_number,
        assigned_gpus=(1,),
        is_cpu_only=False,
        command=("/usr/bin/python3", "-c", "print(1)"),
        working_directory="/tmp",
        consume_winner_proof={"cell_incarnation": "inc-term", "rev": 1, "tx_id": "tx-term", "commit_nonce": "nt"},
        created_at=now_iso,
    ),
)
write_registration(
    runtime_root,
    RegistrationRecord(
        project_id=pid,
        task_id=term_tid,
        attempt_id=claim_term.active_claim.attempt_id,
        attempt_number=claim_term.active_claim.attempt_id.attempt_number,
        acquisition_id=claim_term.active_claim.acquisition_id,
        fencing_token=claim_term.active_claim.fencing_token,
        launch_id=term_launch_id,
        runner_nonce=term_nonce,
        machine_name=m1,
        process_identity=term_proc_id,
        assigned_gpus=(1,),
        is_cpu_only=False,
        command=("/usr/bin/python3", "-c", "print(1)"),
        working_directory="/tmp",
        process_created_at=now_iso,
        created_at=now_iso,
    ),
)
write_exit(
    runtime_root,
    ExitRecord(
        project_id=pid,
        task_id=term_tid,
        attempt_id=claim_term.active_claim.attempt_id,
        attempt_number=claim_term.active_claim.attempt_id.attempt_number,
        acquisition_id=claim_term.active_claim.acquisition_id,
        fencing_token=claim_term.active_claim.fencing_token,
        launch_id=term_launch_id,
        runner_nonce=term_nonce,
        process_identity=term_proc_id,
        observed_exit_code=0,
        signal=None,
        observed_at=exit_iso,
    ),
)
term_ev_dir = attempt_evidence_dir(runtime_root, pid, claim_term.active_claim.attempt_id)
(term_ev_dir / PROGRESS_MAILBOX_FILENAME).write_text('{"step": 1}', encoding="utf-8")

term_rec = LocalResponsibilityRecord(
    schema_version=2,
    acquisition_id=claim_term.active_claim.acquisition_id,
    rev=5,
    state=LocalResponsibilityState.SHARED_SETTLED,
    capacity_held=False,
    identity=ResponsibilityIdentity(
        runtime_id=rt,
        project_id=pid,
        shared_root=str(root),
        machine_name=m1,
        binding_generation=reg_gen,
        task_id=term_tid,
        group_name=grp_name,
        attempt_id=claim_term.active_claim.attempt_id,
        attempt_number=claim_term.active_claim.attempt_id.attempt_number,
        fencing_token=claim_term.active_claim.fencing_token,
    ),
    resources=ResponsibilityResources(
        lane="gpu",
        gpu_ids=(1,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        borrow_grant_id=None,
        gpu_limit_gpus=4,
        group_worker_set_epoch=1,
        worker_state_epoch=None,
    ),
    send_gate=ResponsibilitySendGate(),
    execution=ResponsibilityExecution(
        launch_id=term_launch_id,
        launch_claimant=term_claimant,
        process_identity=term_proc_id,
        process_created_at=now_iso,
        evidence_dir_created=True,
        local_exited_at=exit_iso,
        local_exit_proof={"exit_digest": "e" * 64},
    ),
    settlement=ResponsibilitySettlement(
        shared_outcome="succeeded",
        shared_proof_kind="terminal_attempt",
        shared_proof_ref=f"tasks/{term_tid.value}",
        shared_proof_digest=kernel.Digest(term_digest),
        shared_settled_at=exit_iso,
    ),
    cleanup_receipt=None,
    created_at=now_iso,
    updated_at=exit_iso,
)


class _LegacySink:
    def __init__(self, path, durable, locks, initial):
        self._path = path
        self._storage = durable
        self._locks = locks
        self._records = {r.acquisition_id.value: r for r in initial}
        self._flush()

    def _flush(self):
        self._storage.atomic_replace_json(
            self._path,
            {"records": {k: v.to_dict() for k, v in self._records.items()}},
            max_bytes=262_144,
        )

    def read_census(self, *, max_records=4096, blocking=False):
        raise NotImplementedError

    def iter_responsibilities(self):
        yield from self._records.values()

    def read_responsibility(self, acquisition_id):
        return self._records.get(acquisition_id.value)

    def submit_transition(self, acquisition_id, expected_rev, transition, *, capabilities, op_id, request_id=None):
        del request_id
        rec = self._records.get(acquisition_id.value)
        if rec is None:
            return TransitionRejectedImmediate(op_id, acquisition_id, kernel.ReasonRef("machine", "not_found"))
        assert rec.rev == expected_rev.value.value
        nxt = validate_and_apply_transition(rec, transition, capabilities=capabilities, updated_at=exit_iso)
        if nxt is None:
            del self._records[acquisition_id.value]
            self._flush()
            return TransitionAppliedImmediate(op_id, RecordUnlinked(acquisition_id, rec.rev))
        self._records[acquisition_id.value] = nxt
        self._flush()
        return TransitionAppliedImmediate(op_id, TransitionApplied(nxt))

    def poll_completed_transitions(self):
        return ()


def _absent_probe(_arg):
    return ProcessProbeResult(ProbeVerdict.ABSENT, kernel.ReasonRef("execution", "process_absent"), "exited_absent")


cln_locks = storage.LockHierarchy()
cln_storage = storage.DurableStore()
sink = _LegacySink(runtime_root / "ledger.json", cln_storage, cln_locks, [run_rec, term_rec])
coord = EvidenceCleanupCoordinator(
    machine_root=runtime_root,
    locks=cln_locks,
    storage=cln_storage,
    responsibilities=sink,
    probe_wrapper_fn=_absent_probe,
    probe_pgid_fn=_absent_probe,
    scope_fn=lambda: (host_id, boot_id),
)
cln_intent = LocalCleanupIntent(
    obligation_id=cln_prep.obligation_id,
    task_id=term_tid,
    cleanup_revision=kernel.Revision(1),
    required_local_machine=m1,
    expected_attempt_ids=(claim_term.active_claim.attempt_id,),
    shared_proof_kind="task_terminal",
    shared_proof_ref=f"tasks/{term_tid.value}",
    shared_proof_digest=kernel.Digest(term_digest),
)
s1 = coord.advance_local_cleanup_intent(
    pid,
    cln_intent,
    runtime_id=rt,
    binding_generation=reg_gen,
    capabilities=live_caps,
    principal="live_agent",
    now_utc=exit_iso,
    cold_census_complete=True,
    shared_ack_committed=False,
)
assert isinstance(s1, CleanupPendingProgress) and s1.detail == "cleanup_receipt_issued"
issued = sink.read_responsibility(claim_term.active_claim.acquisition_id)
assert issued is not None and issued.cleanup_receipt is not None
rcpt_id = issued.cleanup_receipt.receipt_id
rcpt_digest = issued.cleanup_receipt.digest().value
s2 = coord.advance_local_cleanup_intent(
    pid,
    cln_intent,
    runtime_id=rt,
    binding_generation=reg_gen,
    capabilities=live_caps,
    principal="live_agent",
    now_utc=exit_iso,
    cold_census_complete=True,
    shared_ack_committed=False,
    max_files=2,
)
assert isinstance(s2, CleanupPendingProgress)

print(json.dumps({
    "qqtools_version": _qq_version,
    "qqtools_file": str(qq_file),
    "now_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "running_task_id": run_tid.value,
    "running_attempt_id": claim_run.active_claim.attempt_id.value,
    "running_fencing_token": claim_run.active_claim.fencing_token.value,
    "running_acquisition_id": claim_run.active_claim.acquisition_id.value,
    "running_launch_id": launch_id.value,
    "running_runner_nonce": claimant.runner_nonce.value,
    "terminal_task_id": term_tid.value,
    "terminal_attempt_id": claim_term.active_claim.attempt_id.value,
    "terminal_acquisition_id": claim_term.active_claim.acquisition_id.value,
    "terminal_fencing_token": claim_term.active_claim.fencing_token.value,
    "terminal_shared_proof_digest": term_digest,
    "cleanup_obligation_id": cln_prep.obligation_id.value,
    "cleanup_receipt_id": rcpt_id,
    "cleanup_receipt_digest": rcpt_digest,
    "committed_op_id": committed_op_id,
    "committed_idem_key": "idem-legacy-committed",
    "committed_task_ids": committed_tids,
    "prepared_op_id": prep_only.operation_id.value,
    "prepared_rev": prep_only.manifest.rev.value,
    "prepared_idem_key": "idem-legacy-prepared",
    "queued_task_a": qa_tids[0],
    "queued_task_b": qb_tids[0],
    "group_name": grp_name.value,
    "group_epoch_digest": grp.group_epoch_digest.value,
}))
"""


# Genuine pre-priority Format-7 on-disk snapshots generated directly by real v1.5.3 and v1.5.1 tags
# via ``git archive`` + isolated ``python -I`` (zlib-compressed JSON {meta, files}, base64-encoded).
_FROZEN_V153_SNAPSHOT_B64 = (
    "eNrsvdtyXDmyJfgv+TRjlpTguCPfxqaPjfVD97S1nXnpqjKaA3BIrKRIFkllpros/32WRwTJIBlBBi8hUUroWJ0kgzv2xgYc7mst"
    "AO7//mkcHcvFT7/8+ye+vJRPZ5cX77+UaNJvXyz97up7ehfYB2trDhyqdKnv/nlxevLTLz/9++8/cfvX56OLo8uj05PDo/73n35Z"
    "fHRwLB+4fTm4lPNPf//pZ3x23j4e/Sb9kC8X11hj4wHZA1v+08RfrP2FzP9aXnhxcfThBBe2s88XuNSsf/Zh+dnf6B/66bKxV09d"
    "b/LB6m8HtLzn6sqTz5+qnONqwofyx9HlYTvtsnrIkJN2dPLh8PL0VzlZXTOOTvgYPw8+vhD8/uvRyeoVV3dcvdbiKcf8+aR9xC1P"
    "Lj5/kr72tdVfFg09+Xx8fPPR73xxiB9uvnJ5/lm/8Ylx3xM5POFPsngg3vzALN/mk1xy50vG5//+E7+ffeSL5UUXn1sTjE9fXHd2"
    "ftrk4gKPlZPLo8svNw8/F8b43fx+0T7KJz4cp+efFsOT9DP0+OLdV9dc8sWvm7p68SgdZnTVwgjO5eLz8eXaF48+ycUlfzrTkYPB"
    "tGPGJ9sNwQQYgr7X5R9Xz1vd/vgwNmY2tVGouXRublCtrWV84aeff6rHp/XiPVvp5CyNhGupUPS+pkLVF9MNJ2tKb9Xih+YKZ2tS"
    "iiOnHFyIzffkbtn2ryenvx9L/yCf0IcXVz0uf+jg4x1Ww7T2hzNpl4uXu7LNi8P65eq6ZQdcDeUvf9tutP/4c80i5ey0fVxZ5Ifz"
    "089na2ZxfnbQPl+e/qZmvW6gi+Fqx8InuPzsmE9WJnpxebhxNpzW46MPvD6LV18+uDfYZ+fy29Hp5wuMNPcvh6e/nyzusjCr/uWX"
    "RQvf3W3YucBNnN/usr/d9MU/tlnh5/rpCLMfzTo9u2oZPjwc1sTM3VofTLB5kCk+9L4yx622qmayMEDYyXLqfktXt7MDWzR5aT27"
    "NqJ/OrpcWCIM8PT8/PT3NX/01Xwsf778eHoO33P4aelo//5TPf18Ag91COu6kNXLnbZfD2FT8FNtNUcWVx1eCDxjX7TwnbELK72Q"
    "899umSk+uvfy8Hx6t6VVto/npydfli5lk49fzqh+dHHGl/DIV5PNXP/p99PzX+Ucjbm8NROPTjAI8EmLFznEzId5X2wZc7/0ao84"
    "9nP5cHRxeb58vQ+CabX4cTW3PhycnR+dHhhzdfXnE3Wt10bwwn/3/HiXdnRxdB0mlu4NrVsO0LVL3hh9tvX1tXtaGPTToudzQuV1"
    "oFtr8O0gucnpPBzqnhqVFuZ9sGa5F++XLXy/ZroYzDVHU09Pr6ccrf4dWPw7cPh34PHvIKz9W3bg6e+wUsFUP1+bOAeYOfQYoOA/"
    "Dvv50bg8hMHJcraZ5bdOT04vT0+O2uGy/VdOjXDFo9MR77S4/e2vbov426bt2ueIHecfjk5uuwXaMoifz842dId+YedB0QH+rkaF"
    "dhiVayf5Fodl4XAxFDfg4f1v5uofrY1Fk+PjFZzET4dHJ43PT268ZZHekmnZSmgI52Ioco/dKBDswsuhaaefECMPT06XUefvP7ks"
    "3gAFVheC+JA4C5fuUhjZy7DLYbl+G33DM/5yfMoIVB/Zhri4SRx1RGszu5yaBDuyS84km3o0Lvfsa0kcC5dkezWZK1rWKvCplRrF"
    "l2uIhZD0AcD5BkgvPsT/VsFp+RPdckkNDu9SDhfdeNBDyBJkFGsHXJNPwXshm5buedX0K1BxeXq+/PEhk0QAgk8/W9AC9eFH9wPR"
    "VahofKIjs7TCyufnR3K+gBX/WPb82bEoOvl49EE9uxoln/+6erONsfj6Q3CJS1nhnsur6LGM1Ivrb/oNg5EVHdaaW6/kXS4lpORD"
    "5CSxRObQoiFJ4gL+EDHqzVZDgQArE/x4uI2pFw9ZUTAFOTC7S51pxytm8/H08uoNr/9yeH56ernWL1uR+wmCK2bEv67x+M0kPjs9"
    "Pmpfls84xhsfYuZ9OFdqd42qTsdYDaucdI26N8D5YZr3+QxUcgcncAOC7pCY5c+Hx0c6l1bY0S/M89MpOuDwLrFYa0v/fKxNPT89"
    "Xr4EzAtWsHQuG0d58eGNVfz5562G3aCzPx/1JXbfvqTUYiREsT7XlNzo0Uebs/Hsik817eZLWGyGZY5GRUz3TFWoGhg0nIxJgt+d"
    "l+DElEyljtZj6YlK9DlU9m2DL8EQWxNqaVWi5FqDM4N8Sy5U6yru6J04zILmRbLkmHqt1GKHa0o8fKnx5qY3Hmj5k73li2CBB2qN"
    "B+wrCHZIvnb0mffNE/wpmemH3rgfsq/th/59FaH64eodrkH+bXaPTipJo6/gpxwxA0s1gNnL0T/mk8XrrPcwZoVkG7z0kJxNqVRM"
    "VXElhlwkplBGsq70UjOCLlW9oLVAZnSryP2KLlycHv921brDW++41lb0zqEsxoJWv8EWzq/m8cohdTleSXR/Tte77nrdvl0vfFhh"
    "trEZ20qXZIKU0asfuYYYktnJ9cJJd7bZwJokOW97Bhr0Akxou+06U7u31AKLwH4K3BtgVuo2FspSPW10vQBjxNEHaiPDCw9TKQ04"
    "AOfgga1j711xrQTP0riUQTF2MgkfwV5dsnddr712ve6e68XbTc/7jTzvv5/mz/iDHLZT9OGVOe7NwT3guf58e+Fiwta7vtPv23cm"
    "LgH244JPxPgBTDYRfFNruBPx2Ml3mgbH6yR7zykbF0B8C7gomwiLzb260gaJAz32YaSBpzQ8kQux7zGUstl3elixbWiOHZi6FTcY"
    "qY6Ua0/AvIOBj5214my18JiCaYEJDi8OAl57znd9p7v2nX4zbHU9xjJslxhDG47GSNFg8k7nOZ3n6ztP982w9oMraRt7s8CpmG5z"
    "k0IwC0OZbR+6shp7F9+C+EiemhncBHbhdBE2dAJ4anE4fh7Wtnc63U6s/Wi8CHuXOSLDBQO0GotJlIkQMQR+mSKQrKXd4gXXDhdN"
    "NpjsQ2BvWqtFWhi2tDzESqyNa0h2DPh1+JwW4Xfg42OMNji3MV70bIxkUxrlPqqNUZE37uUrALqPXuXZJsQ5jMBRyHkEmAyQHfOI"
    "taS78cJfx4uwEWvPcDHDxc7h4ud/P80L79TqV3HLD/jbNxjkJkO46/Hjvj1+b8FUUyxRz/CV7MkJIoD3Ugal5nby+NUK3CUbtlzt"
    "8A7UgEh6aQn26AhRILhgebDzmHFknDUi3ThXybGYzQzB5VYHnoALxeY4wgDvwOsME0ah5pkHZoJLw0UTRynipLlGPTZEg7TiNmse"
    "P1x7/LiZIVBBUKGRxSTLYDOtS80c+3T50+VPl790+f6b8ZpkRvKYmGLJuqaS6mixJ7ed18AR+Wg5Jy48LP5j4aBUQjXWFvG2w0/5"
    "lEPJwXuSDLzrKbTcAxXg3/w8XuPudLqbvObRKJf2roO5GBESDBEH2EwumD/w7o6qYYfot1OU676U0WBPpjhYoysFfIYsxYz/hVQR"
    "kZr1sLGGUFQS2eqYggxnpGCCps3Lt0kQ5UBpaqxcY9Yv9qzPbGMgOMMJm0RN8AdMdETXUpxjGwvevdvAd6NcvI5yaSOvmUFuBrkf"
    "PMjdb/XDsWOnVr9KMHkgSrzB0DzZ2N04lfcdp2yF8YP3dCqUHUxp2OijCaV4MdHGneJUbpwCB9eM8WF000zk4HN2XEIoEQHJ1sDS"
    "id0obBODU4H3hRDxkGzNxjgVyaUycD/fWNeuNZC2BILYB5Npw/kgYuEKnBtjxEgtm4GYRrYkTIh2N06l6ziVN7OxKngiJn2h1BNm"
    "vuSQ8ApzsXsGqhmovutAFb4Zh7RdBK60dAdXZal5SbqTuzzAIUfBfMNE8zYZRzZ270qzuIdu78kFJmE6Y7B7j67rrk5dJsnoyx4k"
    "mvE8DunvdLqfHPLR2Fz2HZsFDtc036quJ9mK6BQYfqxiusOR0W6xGe7bge/CTvAoFmejiZ4z+2E6gZ2mDh9bWgcEgCsxOTB+7zCm"
    "2kLquW9WSskbgh2bEAiRPYGPtp5rHwbmbl12tXjuo1TwV8Z0NxzxBRecU1WW7+1Dy9exuWzkkDM0z9A8Q/MbDM33W/1wxNut1a8R"
    "Ah+IbW8QUEzmeye6ktl3dKXhYVnN6XYRyckhQJFu2TY1l2p93im6OopkoilVCvxUZUdllNh69I4GgisJHE7rXU/2Whhobda0UAUB"
    "nByo98boOnylkuG5uyaUsM5LBLdlBP6O6Vw8wf1mwTz2jOsMGx4MrJA8UbW5urvRtdwc9jObqa9FeK3MYNWm4Q5i4OFSNDO+zvg6"
    "4+uMr189vsZvRtibSS0YBn8xGKUiVCTZ+hBhp2jENhhCci5nEoFVMSYcnD7mG+gORTUSkJbgYytqwcNw0BPc2bUUnkfYw51OD5Ow"
    "Pwop9n/+v5RiW2qUhimjwgUPQYioo0vLzpXdFn1BuwMcnkXUR/RpyecG7u+srs4a6hHe1jkQ4u4ZYWn4BD8OizWN4cnN5oNjIghS"
    "aoih1cTdl9C6HuQKeLksDeHfdTa2umEijLIg9JCQTzRMDyPLvTO7awkEaCNln5BiQooJKSakeCVIcb/VD0fqnVr9KqH7gZj8BoHQ"
    "X1JoQEi5vHi/+PbR5Zc1FCC/ycnlLTtZfnL55ewqweB/8sWv/98ZRgBd8x/6x2WuQb3laozSTX9iBFf9vExfdHomh7/Kl9WttqY3"
    "1BteIpA17f81uHcTVRF6cb0mVDzoFUQfM6iGnFJMDUF2OX0eGz+i/7VMKHbU5dPZ6aWctC/vb4zj4j1Mm8hlJkfFwtfGqodxqER4"
    "92CtETjRMfJwPo8qtthihhmx1J49ZtKts0IrsP2YLaFz1ifkS1twO2Ku5X5ce+Vl7qqzVW68nWPOOf9+qDko0dT1Fvvq1DH77Duz"
    "DPjskiol6d17l+CpSx7GIxwCvsFfqaxT4Fe64q8Sut2aQ+4CnwDZtFte1rkBxKf7NYYLOafYi9U8LDCshC6T0iq8k2mudm8EHUQE"
    "WOdKtTYk9bIPDb/l0vQMEmKK7gmJtmaE9BAQcVyOprVi4eKHQafD6jAmKbMmjwmEH8etvKfPHP6XtuBlw++LMRgazgGgPfWK+D1s"
    "zOmh4S8BYz+sYEoaA1MB3LXB9VSrZvIb2fHoPiGSFGA6VzNpIp9kO2sSnVHyk4ZfwhgjWFh6L4SIhFhVMgBl554dGAIjQJEB1gTY"
    "D3Ux7Iivnlskal3Sw8PvCWbLmG0BWB09Payl6jk6ikP0BWOihP7PIEQVQLAExyTGFPCD0oRfPvwvbcHLhv9BnLxt9hvdiJRKlFol"
    "abIQULXYMxXuGCgbAIAIBjEMNQx/KmoheCExw/XQnzb8lrIDQUtDUicTve7Y8hk94jXRUquYCzXio+JgDLom60cNxuQQgJCcLhc/"
    "NPyhw9nWAKP1YQQKpaLB4CvKGgFHMTGy1X3G1Eb0HVYd2eDPHLwTQWNePvwvbcHLhv9BOLll+BtnMi5I7qaVIMG4JrXo6aNOMFPM"
    "VxoO8N0lQOvY2qgG8SQbFxEqRqMnDT8GOtmRAsgiNWsA0mFr8FURANXZ6tFBmqmA9ewSPBnmDHdMfUcMpA1v8fDwt2bQ4FoD7uVT"
    "opyB1A3rZjvBJHMuYOaBtyY9dYX5B0gPdxdqyga0KfWXD/9LW/Cy4X+QuW0ZfqenviJ4cXMameEI4GjZJ5NMFAtOUYvupPc2gtpH"
    "B7IJ7hPhmY3mjy3xibNfMKsxrOCx4KhoLnUpvTfGhxVdYp0zpcDOLGJAsmU4/NI0KVDyg/3Dw9+jNt97GVExUOEAG+UhpgBx6I79"
    "hGAF/jaoKstvefhcqxW4YN3fb18+/C9twcuG/0EKvGX4U0uljCQuw7dHYTEE3ABcCpJbhbi3hlBduwPQk+QkU3cpq7JQvbTenzT8"
    "2QT1Is3AKQKiUm3UFpn80B0ef6hARRmhRzfJ9Ny5NtsIGNS2jj5iWQ3/SZc/BMMtSg6XVqAkRRVTPvv4vFypjgx7QxgPgBz0RdXV"
    "S8F/rbAZ2W/WSis6mKwMdFmqSRS/d3zbRpdUOA07aaV+KPILQfS9A7BuNI5AHWqxEnJFeBZgCmJ4yZyGRzAepTLgsWBuwpu+KFeq"
    "5u8+QE8eLPpug67ZlN1hJtx8uZ9+4qNlr90MwaIRy78cammG219e3PyqJfoI/Xwcn/5+TVvN+ocLieNcxtqbLGWA62IP56f/lHZ5"
    "QyxP/3kA0/4sy+zgx7cYySY+e3f4ffc9+sCCSBd88bEUZgxCcdQNpuvqfisqfPXuv6w67Qm6w29H8vu6hrL+0e3x+3Pd1tfkkytj"
    "N/GZWYEzsEiJ2XjTNJlSolhrlJK86YrOtqS4YABbkiqdEfSzopdoRljk8mxN2k6WjvjRQuy2qx5f64hNEjhAt94xoLHjXJ2UiEsC"
    "Vfiy4eGSwBdAZByF0V9k6arpa07zA7aM2dpBODr12BFhTOqxuEeN39w2/rUx2WT9LzTznRqsly3LmhxuiBqLVl0X41ifg6vHfdJ8"
    "1aefz5usTe/Ts033OlxGxOUI6FLDiUpMXXQNYk3sWSbvX/TZYzMB916fw49qF1fXrxq3nCL78AVAPQnAHMBklMHOVB9j74jQ8PQO"
    "f9rgC2AKv5j4FhyB3bcj8Lpl1SZdqAMfT96O0nxiVcDJV7tbrpsgCHLdmc4eJIPG8ATYWRhghSxQH5xBWWCZofqQ9Z515dMAiySM"
    "Qti8n9fYZgbAZPeKYmIvaajQBpsC0fY2t1IyPJgFzHW6y6kGeC5PSisxsdLOKX0v/1jPIn+wqkoyfcd35jt+3jaSmzpG+/LpXWLv"
    "dMlqMq2es6/euFes487b323H9KL3vKjbtxfNlMGzbI+VM4smww2jlFgqeBjVsFuRBVAC55o14ElgcT10yiAhlhx4Ajo+6mHG6kbt"
    "4HNZRgpJmTdn56m4tCXD5CigpFYdZ0ML62jAYK3kHrN3St0EfC2nBuTn2Q/nhVNQcSC0YmqmsGt23l3qxkyX+v251MeH9fX8q7vT"
    "P9cPX5XheoXuuapS9mQfe78tM+J8zxHnyhD2FHH8viNOTM73Ygo8l1WlyqbcJOsCFb4b+44EPkeHHgYB0L7Wch56GN4EY4KMzgxC"
    "UIIpHdN+pNYUZbMQ68bBXOz6kbl1zRzoPhWAdxAJahEovboOMjDEIYYJfIYuREn3CD5sHW4ZEx7HvXSlEWbXnMaPbj94W/Hm0ea+"
    "ntfwd7yGPprP5XC9fOZr+FJ6ri/VdujGmIU9fvp8uer1P3+eYXmG5RmW/8phmV49LNfn6eoDbxURFDWBf9b6uZld88kORhzsqz2t"
    "98LyyN7oDrFsE9xXZ90528hbKVk3bu52gK8UEvAzWmyIbwYYAOxv5Jg0bKDrm8u9IvQjsibQtB6M7aB2w7poo3thtb1rBzwQwV0J"
    "BaGbgAacda6AecY3S+S2N/gHixgP7gr6aro6sKGmmG2wTGbPCDuLDSZNqiXEarfNEdRvpQjV5+nqz3QEtkbGlCziRmgC5FJ1Susq"
    "mfUAwrvlsOreZ6pAzoUGw6EUkWpEGOg5+ZH0SLKnHgI5oADdVgMEX9gFA+sAXt+Iz32IcQwDYN6C1h/RdMcgDJ4znHhX1cpZrxVg"
    "R8OMMs2aIvDrumfEuyHl6br6+eeTNy6rT9exk6y+NpDfO5iyYNr/xFyieMnfDkx91z7U7duHwmWS9d3ofiuSntoo8HIpVkNJatnt"
    "6KKNwY/cbAA3Cn3ENqovmuOvsu2W/JCQnWiNO5taz8EAUUUaaTjdHrFeYml9Y1jRRPHNOAZh4wYnDefpuqfEphgvvsPT66bA0EpM"
    "pUoIzGKDwwsRUdxZVb+eevz58uOy+Ph0od+zC70Zx/0RdH3G6fnR/5bDY/580j5+Sy96vy0zpMyQsi2k+H2HFA6xFVtsLnDO3Ymm"
    "rek5czCShwuy22l4LdPUuAQw71FdaMG2qiJ59oHh33NDsHFZd7/jr8kDU2vy8g4A3fXQwObT8KEgQjF5o1dl41sSIPXFdvqWTSb8"
    "fSS4nQwMjueUMciHApohyYAa7Cqbt+ODxBXo3yc9zOudZk9/WzFlYxP3J4+305OLz5/errOcIXaG2BliZ4h9nRAb9h1iwdI6olRw"
    "mQbXnqSBv3nNLtcKJbvbXqiOeAeSV6qWJh+CcCpxtNEFMTt0Q6E1a/V8o1BFYNVjFQnxk10RR8aZLXuhUu6LwzBGT6RZMkky+KCj"
    "HH3jHutIcK8DxM/UalREwzu0SHpe0fW2c/XELyftELPuRNMH6DHLKi2FXHMxY1HLRM/bzqA7g+53H3R3tPTXM6Nwt4/WGvAa3ROf"
    "aUSPrUNPTDIxyfeMSeKrY5L+vGX5XrWgcYSHaUMQlSUi4Dv46JCGpnnajElChs/Oo7jqS2tGinOWA2tegtTaKp3Go7vlArtoXEOP"
    "ZiMRmIFMo8qpjtxD5WBy8x3whFvKrgYf4Umb5kRIXY+hvs6yvLE2hGDC8D4bW0UFaJFOb1YY3t7gHyyAPnhc/6styztAlRqBjzUd"
    "mNHEHJ5LtZl9CwNwepsj6N+KnPTnLcs/zxHYXKrOeOAbrh6EwHr0FOwRVKe7vhs5cQA3I6RqA4WaRmxRK7KX6EoeQD6NHQXrcixq"
    "BxzNAKYKGBfQiQJXPLYsy3Mh3NVpAkxrM3Hpgu+ZofXee6QagK2MVZrTggVGAyfD2ztvNTF33nVZ/npeaqngHMDTuNdsUi8Nk7RV"
    "Px3Jd+dIft5pWH+wXnowPcZ0t9vc7XhmQg0bK8HpNO8seRdL81ZEE3l0wz5uO6UAxuxbXKQEdlaaib1oXo4Q0D+edsNdtmly11Cb"
    "8yFETYJkAG4N9xZjFPFSPKfBthmumuPOOE3CE30dJiU49dfBXQXzkSyZMqINehRC8Fqu9jfrLrc3+AdzBA9myfpqjsD7YCqrPXIS"
    "D4pRqvEqIkZNxOXtNkcw9ukIjk/br+uZdZZpYd7px5j11xd84MuPeMX3y6yp9/98L4H5vUvWczi9OGXnQzd/cULIh27+4nSDD938"
    "xcnsHrr5i1OlPXTzFyfiunvzVUb1rQZ3k5T34t7fVhP3oJ2ejKMP9/58zie/HqzUp8sv9/+88DTnW+69nO4bPl6EzrUEVcbschHt"
    "cpHd5SK3y0V+l4vCLhfFXS5Ku1yUd7mo7HLRTsNSd7mo7XJR3+Ui2eWiscNFm93y6rp1FLfd8G5dRTtdZXe6yu10ld/pqrDTVXGn"
    "q9JOV+Wdrio7XcU7XVV3uqrtdFXf6SrZ6aqtdrhIAf6+8SUfn354+KJ7ecIfvvzikk867npyv4UKUS/er2vnWy4pbMclfwy/Of/r"
    "lkv+eVlLMif+0tG2u/z+28Wv/zr58E9/Zs63XLJ+vG7tkjux6ip2rTMnBuE5anyspGWB+5f47O8/vb/8dPb+X8DSB4g7cnLwG70L"
    "79wB//5PQKL22yKWvX+nFyzp045ZKj+eXlwDV/35YK0gyUPFSm6VJfn7T/zCf1tzRe4EZv/c0Lfr0fl5NDVa50ZOImPQoBxGA+gD"
    "DxcGVmwcN9PUVLQYRJLUNW1tcI5LCsbYBEAPwrmbKohrF3VngcEA2qLXqrYpmpE5AauSlsqlEbSUQ8gAaMPp+WbNxltyLabWF9FU"
    "9NxB0VOYMRceQMO5x69V1eZ1jP+aPa4bweIvx3yhhPdEft9hbhwLX8ghbnp0LhfLq69o60MzY3cCut68Q7yXnN9Yn47Cgj6q0a6u"
    "vjy6vuuqIcvPPikTxoS/WC+B8bVmqFaqWJTCANMH1D6qx6sKFp/B0i+ko8X1y+23W7Vwt7mtk3sNxL8/upRPF+9XqQcO1j3t86Y5"
    "+5JaGZpWNhsZtnrvQQvL8BwEv2yZ5poKVhNP6owDN1UC6QqmOG6hCWJ3U6Ns6UZLXmvOJPD7CNZDoYfGqXtJpNlmbQbxKt4XC+9T"
    "peRsm/UmpdTDi6Y5+nSVQwL8kDMxJryYnrzri7LY96WoR0LK1Xnr9vn8YukZ/rz+7dbqhCcXB7sQqoug1ESgpx20OEmOvkjxo/rR"
    "LA1J+MiRaQa+L1IDUYQLXEpd53y02ClyY3O/XJ5/VgWof5ZH23jLHLVfjvqxHFYN1Uv1a3Wva0+yXtsFBrjMtHyn3ou6t/tWeffS"
    "26krbqXQuO1efz05/f1Y+ofF9L646k/5Q/eEYBiuAt7NH1Yy22rbCNp0oTNvdd2dWjZ/u50D4GD1pQP87R96twEusejeq0Iz+tli"
    "V8qi2TcbsZa1wbbW+lk43KsWnXzWwl7rFYvQ43UlQCLq4ZeL92ylk1ZPSvA6pDWrvFalq74YTBYtb9VbtfihYb5li5kQEaVzcEGr"
    "ya7KdNyUM1wzvJfe+Xq6HZ1+vjhcwNLD099PFm/0QPWbxfz71+eF714btL/djMY/fr4ldD6hUthiMDbmdFhM348IYMtX/52PLnU8"
    "YVYXq/dYFVZaX+K7Dib46+m4FWbOv9ySkLdFguXj/sd//Pf/8l//+/+zauL5B9meeGLXLA76AocLRrAuSq4HhtPPl/X0j/daGuvi"
    "/dkyDrxLNhibS3NRCgef3mkRr97y+urwIqKsast9Jb/y2q7j4vgUg3Z6cbT26GcNx/1u/sdVubHFStDt4V8Ts7eMxrNCcjIF4bdZ"
    "iTEEBEnEgpp6whCGoQtiWzYLW+IWKoJwjdnWGmrHta231FJt3HdD3r5HMEBAaZ/qWFSxhpcgXRt2Y0iPhqINUgoXzbHOHG2ioBnX"
    "vVgp9euG5GXBsMPF6K9X+doUtpYDslaA7Y7J2NU4X9dx+/emMnN6wdVUWasU0YRa7x29bnIsITUJrYdsubciPAigKLVhqh6VxUsV"
    "56kF/MmTVm5ZbrHWtaBd5tg9Y7yKH0+Z+Tez5vr1ri39Ynn3tYUx7fjFis51PISRBisWocGlwabVEUc3wZMVDJuz7B8of3CMQK1D"
    "oqHkev4sJtBV7YaLW9UrHlqifv+JT44GBuJ5Uw3jUILhzskldg1s1emKP6YAi+5n2bIHDgPu8PgQMrWIXh6ZxFgPXBft2LG2vJeQ"
    "mwHAxf/0dDb4LqBg1omWrSvJx0BSbCxejIslVvwlwrRASxGU83jxWuwql9mBFvc0oPmta5L5QWiI7xp2vdeD4nXTxKunWjDvHul6"
    "fVLMxwgeiwipyxH6/z7IzfOWI3N5hxUukfq9StA3IvGmpdglkNP6jneesbZ8c73cqJ9d7b/91/bCVFe2+czCJLu6n1SZam/kcgkw"
    "IdhGcAXjCBqX2Fh2sVf1Ssa7Zu0C2QUQDKkEtxpXwE5RwL2H7eBnlt7knvO4Z5MbHcte641eOfdFJd2TValbAMCriXPGt6t3/Bh1"
    "YG4jn//5H//j//qf//Ff1qHP1bS4T1YuTy9XBOdi1SVPrBm6Vpr8Fd253bc712xfbRTN14PhrcbUnOELCVgIoMvvlgBUE/aHDvCF"
    "uyCyR8oBIZ4SSQ/RmyIVn1mgstpKjZKTw9AamHKEKdXhNp9kth0ToWhd71A0C1JLsC8OwYfRu2ASAJghRgxuBW/citaJ4gWEw8QZ"
    "9ik7GZfdsjUavMUosNh8c11Q+KaY8L3A8IDpvlKw+Pcj9Y1nHJlx5BXiyLlcnB7/tthMphZ4q0b0mvV+o3Dzf/+//+2//df//M/v"
    "Kd7cN8INosjCF1wcnt4S7FZ2t/bHlRq1+No/bnmJ0zGW9bTNemHwq4mvzKof8JVo1xYa1C3/eX3L6zLgq179c2FvcIm3nnBxJm3V"
    "yn8vdcXbbT46OVanrJddbbP8BOPoS1nu/eeL8/f16OT92ZfLj6cny2l90K599uX/Qf/nUrSTk9+uvPDtvNVwDoinmHZwGWOIr2Sq"
    "EmTnnDHeD9FMnAi7LpvsLScjFjS5BSFjcPnVvsnjo4ZAvXrKwoeefJRzfHTdDQxzWvbC3alwFTrgFq4jz7UYiYbCytqyhvm1yHf1"
    "+aq2OV315C2HAoJWCsJ6Dq5rwmDPZHr04loG83SGBqkQg9kR2VeHmByS55R9INC6a+tVja0fnYuGyi/Xi3yrs31rqub6mv3KPW6K"
    "EGrGq+jwtLCwQdW68RrPnVSLnWMYh6sdE+sAbr0Y+3Ww3PRKy0gvt7f4PuX1HnLbNwL+FiV3Fbcf7oBtJaVfKEpoQnciPaGfPOmx"
    "fwC9RAUfhqKJgrfof4SADRxLAInOtpFztoFVuUdA8Wa3DeJumBBT5y4+d0BAzVvAg3PmZhzmsbdD02ICD1TfBuPiwm4EzVkccrHt"
    "1UQJzVY34D1kDGdkiItoQXbWS3QA2X2KEg+CyStY8gJI+WC99F0hJeBEjqycLMlIscdiwqImKEmULllr6PTsQnEIER3hAJ8CdGa1"
    "JwCjNwgpNSlG96py6nE0YxvDB2lSfcsR08Vh7gI/V7Y+26InWELEK2pxxzC0oONrQsrvrDz99yFNbHXqbwAq3prW3wVULOUvixVr"
    "cyazwHw8iGcrKRLAXCKqvocmViUq+LxuAq6yCNocMvxIk4rZA9L9ZKzo/gWY8OlXEMyTZ2DFx/39S7DitoOYL4VKADa1wBJSk1iy"
    "5VDwf5LFspY52bJ7KYwOLwV3ySHicsDI2FysBigjDljfbus3gUd1IyXDLMFViaDtoSLGOYq+xGZLYA6sZQYSd+XMVBPcLhi1S62/"
    "GlSCg82AS7plS0wPMSbwk4xWZGsTQuuESg9Cpes2vAArPXjMeFesVPXL0dOwtcCyusd4Lo5lUbTZVz0t1MVaZ61Eiq5E2LdxPbeS"
    "4TW5vUH5zTsfLefEmgcL/7EGuKiObKwt4m134M8ph5KD9yR5ZPIUWu6BirGrrGivhJWch7+NNgCeDef0FBZwCftkEjAn5omrBd6z"
    "acFGaYBs5IHlIoCMaSK9xCdhJUtCeDeKiF2d1DqoS+m9MT6sUVV6Z0pxEi0gU7JlwFtJs461GMHV4vnbx0pP8ep2/14d8ICNYWWu"
    "dZQGnKBfohCKz3G3PammaBq7ZMgjKANsjIKZh1DRM9fSSy4mZwNqniSzEXZ5wMW6VgWRvYMabK6/DGyDO2gJOtD5qCkn0EvZpIzX"
    "i5gJiBENto+oUAzJIhRlUzOQNuBzbs9YxtkWFN70Mo5b017ct1/GcXeWcdyfM5zMcPKK4eSVV3NeOeq83dWcrWHnDVD02/P/u+Do"
    "3v5lOTrB0+XWs0fU5xENpnR2muODgu/qNTlYT7Ekl6jUkGLpaThfdNtG9EmezNHXT08+naM/Hhj2wtGftJ7jnr+e8/DrPb6e4x5Z"
    "z3GPdMC2vK0vFCkynHKxFZG3w2iqtw3xahClxQ6h1Ymee3AWiNkH/D1EYW4jInLrZqYuKszATnesfxhYBV/AT99SG71ruo/kusWt"
    "SFcwgxbqMZpviWk4BNQQciXpDLyQw+ut5zTcXgteOi8tkVPhxNcadYs5JzJTpHgQVa7n5X0epnwwJ/GumNLH6hxnTRCeeuyUpQQg"
    "LpWapIIiuagpw6vviSKiBKZui3qICBbobX6LmLIaKxkwTnpIDuYJJ29FgIZDLhJTKEM3xHVNxmIyVb2gtUCggFZrBdNrYkqPeQgg"
    "WaJoOvZWMNWVKGbSKt/WW9DYQjY4zQ6dXE1FV3w4OjHDdczjJ0oUIKOYhUNSJ6OpVQlRkJL1oMy5gR/4Cg7pi3M6Q7P1o8JR5BC8"
    "0UML34tE8RSfbvft0xe5+EFcRnShoS+HBIB1ZtEzAKaO3Y7NBg84Bpyla+8c2XZYJF4RmAWvCBuN+DvpWitc/CijNV8LE6YnYVQ3"
    "+vTFTlPnSQ/Zd8+UhIKqDyPgqd3njvdkPY7KET7bd9KKPaTCtuBLYcTwDIliW0h40xIFrcEJ+vYSBd2RKOjPGUxmMHm1YPLqAsWr"
    "xpy3K1BsDTpvQKC4VeJh7jadu03X1InbBRieqk48HhVeok5snVNPUifo+erEw6/3uDpBj6gT9EgHbEvO+kJ1IqSgUSF0ANiSjDpc"
    "MT4lAFrNuNS25XnKtVQLUKg7WCKmoOvAiwoLE2xyt+qPJgNE68LUaJlHQkSyXGOjlnEH5tbjoIHJXW2kICF1xCbvUm3DmFrk9bZQ"
    "DPIxp1g7x6Zb4zgBbiQJweinmnp6qhMPHV2qL8CSD+Yc3nmxy8OC0oCvB94BObJaHdR4kIoYS86miR7Ap6ZVudzoEjSlborBJbAQ"
    "6+Lbw5IUEaaadz4hbmUSGXDsAJMdEUFisExRV8NalOBjK80MHoZ1P7amT0/hNbFk4wwkHiRr/mVMROPQn4V8CIvKOKKp11Q61LNE"
    "Elsb1YTes3GRZYxGTxImAAeTHSmEEgiT0QO8Liq3xqgZ5aqWgh2AkVp2Lhd4uji4cwNXYEsDffG9CBNPced23+48M1eWErU1pRYD"
    "Wl9iBl3oZGMJu+2IGwETrUkCsYh1VGbb4MetJjf2NpEFDINpMnUSLTXSQDeCXcxDwftvTNsHHqOTVbScvMUPpgD3cDRJc2dhKuSu"
    "0vgwQTTpCbqwNc18XSpmfhDTs3uGMLEtGrxpYSKsIYnw7YWJcEeYCH/OODLjyGvEkVfWJF453LxdTWJrvHk7R2DrFCWmKHFPlFjP"
    "Sf10UeLxsPASUWLrpHqSKBGeL0o8/HqPixLhEVEiPNIB29IzvlCUMEQ+BQdEF4HrCnHNoZvkEXhzkdUa1j0UqxvZHPkaO2aWFgOp"
    "TcNdi62ys3a3FHiJR2oE8Idu9FpnpXtGlPdE1aQiZiA8puoBAthb0nKVwKSIsgWou9YrOegVRAmtw2eDZ93yMTTri54n6q6FkJ0E"
    "66co8SCYvKoj/AJI+WDu0V0hpQxPafQCvkKx2MDF8bCKMiLQBafmui25kTRX84jRe2rJ5OiG8z1HfnuQsmRwum4zPDymKfx9ZtuH"
    "JpCNvYtHDPOR8BaAkmCDAMeaa1aFQc5N85m86jJXdbr712ePUCSj8CipUtLiZd4lEN+Sh/G1NTswrQMmqS3AvD207pUkP0ma0J2+"
    "HEbMrQ4XMjhiL7Zimgp3OJ4ipVUgZ4OR7N6IwHFR58VRWBvSKp3MdyBNPMWp23079ZaFHNg3viM+eeUDHEgYbzvEhR33wRHGzGU2"
    "emYvso3eFl1eBoSPFe59kXoH3MOQCfh/Q3Oo4pGgACPKcJuliQJ7LqwahLTYYyQwRWuzqcKaDHUEBGVlC7gzqBSMUBMNZWVXvmqp"
    "p2dIE9tiwpuWJuwanrDfXpqwd6QJ++eMJjOavF40eWWB4pWDztsVKLZGnTcgUNya/lOgmALFA5UHnihQPB4WXiJQbJ1UTxIo7PMF"
    "iodf73GBwj4iUFjtgFUlSy21uSjG+y1Lit1q5Q61cbX9+oL9Myb8hztVN5+nnnQbtWKWjyExIV6IdNObocqa2j/2LRWmteqzdYAQ"
    "XjPNVgQ8HqybMjDdr8ruPga0qQypOeXsE6ISN93M1/3QSgY+JRgDJlsyxfpMlBrBq5CzziQazelJlRerJ4v+e8rW4leHw1rr5cta"
    "oL8px6Wz5XpoVzXm/lhMotWraA2AtV+fUxGOrqtG7WJUdt9GBY4CemXAtWrT8/O5MZiPZo7SouOm7JpqRasKuA7zBGfzQ/fWim0t"
    "Zq0pDIyYHTOCWfECxBtstQJ3kwhIKLkimxeWPevuXKq+ljiMReRroztvWxVxWv3Kgy7COMnLAFc1MRhcGxKlUIN/0sLyov+fwt3e"
    "ilHab2GUbt9GWUq3rMuLgfSLWU+BGk1kRtaYVnbb7eAyAY23rmumMUqIrlbWTXDeR+eKtbXUlEv1Jg2j+8ikGcse4MMGIKi40Si1"
    "qmGXoA0pnXNqmtLbA8BUWwYsFKHTBgJsYZNUBW5WTwVqzksHbiD3En7bW2cjNxjlU/JEvBWjdN/CKP3ejdI7Ji1XnjRpGDBsNb4B"
    "OFU3fGs7FhVJnLrWFLceaLdoLSCTS9G0VK5pGK6RYGEwo2hD0BX4MbqMqpX8gnGDNutcrYIqaPQeo9QBI5euQhdLblaz5NeIiO9d"
    "lYE37iGrwIW3gFnF1t24a5TuVgLWDUb5lBz0b8Uo/bcwyrBvo8QFCFa2j46Q1Xlx9EbPCOfkpde82zZfPUfmbQAQ63G4quUPQ1C9"
    "1HiB0WvNnOJEAo0AQ5eSavZeCVkHEw1xbDRKQEyxXAcwo/40wPZih/v1MHvqrrZokx5mSR4QNPvusx7eL4KwvlglvWuU/taS6Aaj"
    "fMqusLdilGGPRrkqT70qdv3MvedkYxjOlBxgYrCxyl6oa7Zf6Ux1i6fUQGg1rWjDwMcQdf/SyA2kIxaXdsOU0rtVJ5uqtYOq09mU"
    "m+ZYFg/aYLPXBeCUmyPb4M4wYWKGZ8syeIxVDqrnEpWjk6PLg0XFxINV/20qOKoi3C3Vsp9+4qOTm3KLy1Kgiw8PP8lSZgP/1pqM"
    "KmJf3IK7IyAEMMFlV6CHZhycdA2jsBMg3iDAHFx9z0LwCVqeBN1CFIFEgGT8ysy1SeP49PdbxRCvP1xIu7cVXznpy8p/C21oBzq8"
    "sbre4kOY2z0DKk6PjQXEiWakp+gtXgUmwK3iLbxZ3U+/eqXqLwtVXnf7ExTN347k9yv5YPV+1x/dtoKd54rd91yB500U0mLlC6EU"
    "9huyyVojhlltfqe5ksHYCTNi9EqDM7o6krrSOjpjAgnYdgGg6ODYQRzm4wAYVl2/DdiV480njmOCz5eRJYJUYV7FCCxirCYmJg/s"
    "DBCUmo2wyw6AjehhAQvwoK5JNv2TkqKpGR6wpopKAY3ErAdKb54yetD8+FNvp05YasSqnt0U2lwp2OvldTest2mEuTj9fN5kjXWc"
    "nh1uFEGvWrVoIczuROutdjmWxfrEVXx7QhVx3Hzdp9xdwLj68+3ioSrvLqz80+fL1RT7czqoDQ7K7dtBVTBPrSqQRirJL1CcRAcQ"
    "GAoQ1oqRPCoQlQqAJ4HjsFnrZScTjWOAAyno+KaYLcBRwfKdB5XxLg9qKdrizHC0mfYQ7qllJbpmytHNwEKxAjXH4HOxrrmmaR8D"
    "/peN0xQ6JkVKDB8L7pVLeAoXV6M8GM0UVwJ8HJOM7qxzwOYbVcvpoP6CDurnnWxlUzfdvN/T+4q299VySWR/XfXoqds7fbf0bNON"
    "33fjft9uPGZRjQZuT3rAl8ikUG3IgGolNKm7cbJSTI45qlyguT5rFnHCkQqIt+uW2AfuRkuoZdNbra2ZpHsdtKbilW57T+eX4ksu"
    "0mNtOaRBHAXkz6GR1kQ96OYRBloZDMddOlECbCUG4cOP1pinqFd4u788zHy4D17RibvtjgltkPMjPj763/KGHfmMdzPezXi3l3gX"
    "9k5bRukeszWXaKsfIC8siC16CGSAXey2WsOZcQ9LLlUt8ukoFWpDHz1cbDGNOHojr7neao7FxFyLMVIsjWh7s5vjXWkpGOLQpQXn"
    "XNTix4hrGERd3jPWw8PAoJpgeAfuLuw5hGyDoxqie4owvvBgrsdYhhZRiaGBTaEzooHpzoA3A96GgLfdXF6xq/z3HPAmLpi4YOKC"
    "veCCuG9cID6MYdk14Yq4lEdztlEeVWuLC++4YJ49V5d4UROchhakEdwkNVe5K9IwybnWCE3MhJ43PnYXfa4yQI/j5vUW+N0xAniy"
    "ayN6h/jnktQB6GFDj6XhDWPr8DMuCJh3tBKdRtaMpwEalLu4IFzjgrhZzmTLKdXeuXfqWiHTgazH4iYumLhg4oKJC/aKC7Y7nx8M"
    "Fzx4vmITLpjoaaKnZ6KntG/01PxopQCADMJ/rCmpV9+aNYKQEIPfLT++FzeGhMIxe6vryIYx+YtNjtDbbjR0vS5tA5DVAixkE8VA"
    "I2vdsBI3b8zmHgSzQ0+gVxs9F1taiDWgxZKGtbEUtFZPzHgH/JE9uYpnemYVWgzfRU/xGj2ljasIU1S5/DqIIHzv4GnCzAkzJ8yc"
    "MHPCzAkzfwyYmfcOM1un0dgEI3VYn4vvgg5LWgBJt5LstufQ0HB4bs3kFAwZTVMssSQKXXIVkwEAA1WKUfc0dz2O4itH8ux6SH0z"
    "zLSJKbKtBlA0SHZZz1uV7iWPMayiY9sAv4rhGguHGIKNgK/kxMbu7x21StcwM29evKMSiYF9tQIVpyZNe4L1ONDEmRNnTpz5bAC1"
    "fWK9YlfF7x5nTjg+4fiE4xOOTzj+ZuF42fteOq+VH0mAkEviFHMOUq3uG7elYQB3O6OYAYCNbvJ2Rmu0N0DpDG8J827eAEVjlngJ"
    "BcHGYqLA7oE8jeupUrPdb14zDxntyM0HTQwC+B6dJmyx0WRXk9MEjJYSG/zgTedahmFyALGYnEQh3TujmK/heNm8Zm6s5mUwYXif"
    "gXMFjWYBFJ5wfMLxCccnHJ9wfMLx7weOb49mPxjQTJpnBo5FLFnXPEsbLfbkdoLjk7RM0jJJy+uSFjL7Ji2hKivQsoYM4NyzCzYF"
    "bok8/kerqf/oRl/fU6FRvBYs5F5dM91y6IYUbTfjJfsRU9CS6VopQaKaf9Qa7eAadTNp4aTZB8BGKFArEW8WYEEgUrVohXXOmQvb"
    "wiFpzqRW+qg54cG1jYRn39uqUm6SGJmNe1XmGsLl18GX6UcgLZPeTXo36d2kd5PeTXo36d2kd5PeTXr3ZHq39xyzWpYiDh7ZJ1w7"
    "nE3dkfXdO61f4HZLEc82mmhT7D2FYrmPVtloeasWNbMxJgnoXXMptyZOcvIYlFTMkNSDDW7LFjHuXtPIG01SNIJyTy2I5XjU1hvH"
    "0XqpXUroyVIaw1AD8wm+uOSklH4vb+ZaklravEmsagU+SlwoaUbcKDmk7NhMgjcJ3iR4k+BNgjcJ3iR4PxTBeyTuv2I35cmDJw+e"
    "PHjy4MmDn86D914/ItrCVXO0u2J8QdTMzo9RkgkmmVbGbifyixZWMYNN97FUTHvnhK1lMs3bIMloratYdBnV51KJgqvDtNzB/4rZ"
    "nJ49AASK1WYM5zFqlpvhmLXyT/ejg7n7MJJWgrTqkEELU/Jg8yCIw45M93jwTQEJspt3ZxZl6SEHXarNmlKgYYa36icPnjx48uDJ"
    "gycPnjx48uDJgycPnjx4K8PbDiJ/sF6C95VSfOlOtIxS85KSViqeasFUC6Za8C3Ugr0Xc+vGm8zOGoEtj26itMKB8b1a4Ap2O8kp"
    "nIuJJLloyWHDOVfcDI62sG2l5BiK0YTFWn1BtOICnup117RvA1w/bK426W00oxbKtfuk/iTqIvyotfleNDWywezBU0R1ioh3DUai"
    "ShO4xNt7iVXoppobuY27ouei+RQLplgwxYJv11NfhbaUKatMWWXKKlNWmbLKlFWmrDJllSmrTFnlryWr7L24sgznsjE9tORqTLBt"
    "diX7nIOJJu0oqwQiqSMUoeBIXB7eqLrhLbs4pPlQve8+O9ISlmWYTLh5sYAwcDN5VXvhrqzSrCvwtNU5PQbPlZ1HTA9wK6ELFYc4"
    "VRGsEOZtztzwTDzX9VRa5ZaK3JNVbqork998GGFZLpNNG6ZZzbPr4cOimbrK1FWmrjJ1lamrTF3lu2PC22PaK3bT4qDf1J+m/jT1"
    "p6k/Tf1p6k9Tf5r609Sfvn/9Kexbf0rVd2FVgTBbPeY6vGMp+E+nkprbTX+yBL+aS4zJuV5i07rjIoFS7GbU1Do7idRIKAPemRb8"
    "yNY0rQZqShe7ORkGiXGjFuuL5FKq54SXyi5a+JZiqFvBNAo5IrrDxKiJmOiyNCAjIMf7+pO/0Z/ClkNACBBkMZ9HtHDwlSUyuzqz"
    "HU79aepPU3+a+tPUn6b+NPWnqT9N/WnqT1N/+mr601Za8oP1UjOpBcNgNCZ33c5QJNm6o/40Vbqp0k2Vbqp030Cli/tW6UpJvTYh"
    "3XYVwXT80KywlFnrg4eWdlLpQJDECDsHi/bwjNbXYE3zmUyFn3TGRU2eY1MK1peM5pHJMdhCnMnZzal6vCCkEaCNaxljRsGYJI0x"
    "gK4F77l4Jq1jLi4YDGayJfaIpscaOcF53VPpwo1KFzcevpubxKZIt7ug8nXoL009c+qZU8+ceubUM6eeOfXMqWdOPXPqmVPPnHrm"
    "1DOnnjn1zKlnvmU9cxGt360FwPdnjG+9P1uqm++89BIDTM+Y7kus7wKx8bWUNdXz6FI+XeAxf3tFDH7Hkpbmc3hzt7eFA25plett"
    "PeghZAkyirWDQvUpeCBMm4Ad/nElfmqP3/TFA6Z2217uDR3u+YwxpnfkKcZBlnuEW2B+x9m3YqPZ7xh/txLjU4tl3x1odOGasmwp"
    "N296qD0DP/rqrcvVZHEguSUnCSYXojwAKkMTMwoZzm5IbVKZrvLd484r6Xj5y64zeIVhv7LNWZiYw2uJAyv1w5b4jgaHGlrar82F"
    "H8rmttP8R2yOJI3gQ+g2ZEAJmJexfoDYOfbD2+6pVZt9ZW7eaybFmqgT1+RDtnjXh23uMY/ybWzOvbOLBS8fe++lBDQGwFFTQ479"
    "2pz7oWxuu2byiM0NzwU+cowKBAurcurghnTfUtdlQgu7S1Y4ZXIGztC0kEx3KVEqWq7zYZt7zKN8G5vz73TF1iUbMVF1iZfeJaDv"
    "kuq+8RP9UEb3wLLvw0bngkiEqZWeBAyq5kqIsj2N0grX1h0CL4I2qLlDuDY+mhFN4xGqlZQtP2x0j7mUr2d019sRzBMq6DqKUlyg"
    "0jPoYTK1YsZEO8JolDjnzdsRQjCpmhrEApsMxJASc0p67CZlZaa75QI2w3eTNO3vUChjgZoyc0jgbBJDEY/Zi9b43kxM4vF7630I"
    "N8vixqbtCFdL5jfbCdYK4D4LoD+8o8DsvKNg8aBDOTttH9e3FMSsZL7W3Dr4KpxXCQkBNjJMtSBohhYNArW4gD/EEKTZaigQPGXi"
    "5l5jS8GOPfHLX5bY7UciEFMcImAecQCIudxg8lzhOLwtrnLeKhFs8BDfViy48Tt2336HegT4hCun1Mio2ymWKlxPFRvr6hzhY36n"
    "qIvqJbN4Hq2WATiiFcFdHq3Vxg7IBrf3JByAJGLKMpIJwQXPYYzNybKyD3Z4U7rNXeAZU25BARJecIzsOsAMl2jrUN3NtBYMJhdA"
    "TTSgZS7Ye9ugrv2W3Zwq6wEMNn3W9FlziXO69td07W7frt1ZXb4JIErZ9GJLwxfA+iz3UHIyu51Dh+uFiYNLNpBK9L8YcTbF5iLI"
    "ggkjD6B+YEi3yH/oTKPYjWWyZVCl3jeXl3CjDPajVqeOpRZxcOsSgU07uKkmboySSmmju1YBUou2IcdsQCGk3zuHflNdwm0+hb59"
    "sWa69unap2t/+raMufz5VZc/f8QA6PcdACNXyRg8k5vXBCnBtA5yM1yNhsF7dkvEMlpoIBapcmFjqrEpp06+BjQHUbAECx6SQKKo"
    "RPCg5DT2GW7WZqG8OQAWx711SgmEyMO+tGp0RcBk8hhdqiA0sSLCBvE5i48wvGZaRVMW1hjuBsCbPMD+qfLyjH8z/s19+BMpTKQw"
    "kcJbRQph30ih2t4xfUvuxgfYqYbaYlMVQeAdaTekEEJx+FqpMeXcOBbiGrqJsToBmw0guDXiX0tsukkEvkwk0sB4m+9tcyVGLUGA"
    "93AmByAQ8OTmgB2MJA1fwTBu73zm6nGz5sCTqRkeLRfmkWt2d5HCTca22wnbLv84OJYP3L4cnH8+OWjHfPRpgoMJDiY4mOBggoNv"
    "AQ5+3uKTN/WLduXLrWcVFVfP2VdnWBD/f1YjFC95s+HcbsdESbuipLj3BYUWMU+r9zyccd4wvFtsMQG+OKZV1efHUNKwLnv2USLu"
    "I2gB4I91aI2TjHZICc0aN+ziWEbm3oBmREqkFGoxtm5eUBgcQ/HRmVLLEM7RRgZYKItlhpBsybgbOfzUtMRScriMmSOG3uba76Kk"
    "m4wZcfNa8QN7RCdmmphpYqZ5vnpCywktJ7Sc0PJHgJZp39AyN5/gzsZwLpVcbW0lmpZr66brluXdoGUQgSfkMmKMrozqJfQ8TG3S"
    "ipbp9LqGlzJAoKux28xeNz7yAL6sHLYs1XGttnMKLqjTba24mGp1AJLZeSYzqjMWiBY4CCi0Y9AzAxHboifE7kPLeA0t0+a9KtuP"
    "X09oOaHlhJYTWk5o+Y2h5cyQMTNkTAA+AfjXA+B573vlgmebrM8B0NVFhxgJhDsK8FfxJe+2Ag5/KCrCtszZkmvJZOt7a94DjDuA"
    "7myjKI4zJROwpC/Wo2FoYE+YNW5zOuSqSYHTaECiwln3s8cWXLPGe2o0TCRDsfUSOOrxolDdqBWodbQCFnEvHXK6BuD5qcf/J/6e"
    "+Htm951MZTKVyVQmU5lMZTKVyVQmU7nNVMq+mYrJZAN6S5ytwPqhSRfXgIhD9o3LbksF6MXF/hNnGCQHX3c1NgHc7j1aJ7a0VFIv"
    "JYmV7otPPThLBixDXMpbCreYQUXgQmyvxjW2NoURfdTzQZp0rkc8BBE96ZHZhK7SI7UgKnhQqqWOe0wlXzOVsmWvLmz/09ysO9nJ"
    "ZCeTnUx2MtnJZCeTnUx28tdjJz9vA4Xfe098KdGk375Y+t3VydNekaeR2TdPs3aRaXb0wKWKY+CEatgVQ5btGG4nnkYtO5AlcXGw"
    "GeBRjVr1IiPbHLXIiRBoSYvZ1wKX4Uy0QZLVDVtUR9h8ptIOk3LgVq3YHoka5ZZ7H0PI9xTJSCoygnFwtNU2qj6nJq63XDPlXO/y"
    "tHKTEdPcJmqYEkcnfHwIJ8ZsagNPyaWDDQ2qtbU8WdtkbZO1TdY2WdtkbZO1Tdb2l2FtjwOj12Mud3349cP58lI+nV2+QveQeSZ7"
    "ud+WSWonqf0RSe3VFNkrqd17mQbQJ1c7e3jy4il2sBfwTHQh+i3n5HcitRFhxHUPZmmH5GwSFapcWvGjZxLQ2EIhx6ErkrjGgEMT"
    "mdrBf/GnHjeS2iRZqks2J5Bbj2ilUSsyyJ131ZjOMWSiUGzpFIPtZuTiXE0eTNfDHu+lS1+r83C70AMuQt8fC58cACd5KpqdPacU"
    "U6vMY3LayWlXNvCYobyeI79LPvTRfC6Hi+YtmvAqvUT03Dg/qf+k/pP6T+o/qf+k/pP6T+o/qf+k/n8Z6k9fgfrvvVIaI9qlRDFV"
    "JZvZ12ZtKLFnM4i6320923pne2opGG91BbpbzwmozPIolDzn7ke2zeQYTRVrmFpOtXkXpbVuzUbqX5NFu50WNTCOrRgeJhZvQgDT"
    "clxNRdzO4F6l8uDRLXx2ccPF7Bt5X+5R/5tSabSlVtoDdbkn+Z/kf5L/Sf4n+f/mrHa7l37FrorfPfmfGsnUSKZGMjWSqZFMjWRq"
    "JFMj+WH3/O+95HAYMXXWcDfg1Sk4H9CLrZrhWqtxt+0Rw7RaAzsiKmSIW+NiUxKtt9iT7mFg3bBfUzAcCSHHO+ejxy8lel82Z5FC"
    "c4r0Lomb5xqEs5OeEb9ErB+uW/JdawsDBrLLJecqBiOfBY0vbeWu1zWSm5rDtKXosLE2BITG4X02tgpCJJ7WaWokUyOZGsnUSKZG"
    "MjWSqZFMjeQvqJFsh0Y/GPtPZiQPxyKWrAPylDZa7MntpJFMJWkqSVNJmkrSVJKmkvTGlCS/byVJyvCcQ8mRnITYm17MPsZeeqBM"
    "u2X5I3G2WwOYQeTJhNCTeIqJko2csk+CeNG5UC+W+mjFsQTTyHmw8Lp5t00GVjGl4boklEz30s1gCr5XcZJsS90mqVJI2KTQsyhq"
    "rnh166uj+7tt3I2S5DdmJJ+bbaaQNIWkVxSSvgrnTz+CkDQltym5TcltSm5TcpuS25TcpuQ2JbcpuU3JbUpuU3L76pJb2HsJwNZr"
    "K1r8rybgzKGV9qrhGOIo7ErbSXJLBqA1teCb4Va4uiE9IMxUS66nkogxHkOLbgTTCnlrh5PgyLmcR/GbC2s44N5SqVCG8214AuBw"
    "yaUmq2gP0SgQVTG9O47SXICzDq273GV4KuFeYY2Fzrb6MWw+4FaFXEJnFUo95RYlh5Qdm6m5Tc1tam5Tc5ua29TcpuY2NbepuU3N"
    "bWs3bQeRr9hNeUqTU5qc0uSUJqc0OaXJKU1OafLrS5Nx39Jk7STeuFx9DIlqcjYZydF2T0X9/U7SZGMZEQ7TkWINdlwxBtXqHsMQ"
    "ZODpaJWrwRdJpAm14Fjx2JSsAXVyfqM0GWLTTYmUaxguDT3qmoZPhMCeu+cSQ4VnDsShtlyyxB4HqBdHEYlJ7p8rDTfSZNx8rrSI"
    "A5DMwXGvGRigNLxPq/67lSZpizSJhqxX7aLcvOnozwy46Ku3sAeTxTUtrpwkmFyI8gCGDE3MKGQ4uyG1obuvdoye8Qe59dzFB8vH"
    "LX+5eH+2tOp3XjqGD0DEmO5LrO8wisbXsqxwvertddl0KoJTEZyK4FQEpyI4FcGpCE5FcCqCUxHcpyK4nQj8YL0E7yuleLAzscFS"
    "8wJShveduunUTaduOnXTqZtO3fR71E3T3msWUBipgNsF4eFsdc1Jc9UWuL/GabdT1LnQEK7F45umjZrr6KVSxgypNRhwRmpEHWgW"
    "cMSZMZx3frSeTEyWetucjy+lxI4tIpVL0fmWPUU9di252jBMz8MhCIFQRBsTQJEVWwuuDpiR3tt7umm80U3TxlPUP9yOTruTbIob"
    "j+BD6DZkAAIiAGo/8PaOPeZO99Sqzb4yN0yv5kHfqBNXrXFhMS3uy6b2IdmU3hEGMg6y3CPwA/M7zr4VG82UTWcWvCkGvsme+iqy"
    "RJmy6ZRNp2w6ZdMpm07ZdMqmUzadsumUTadsOmXTKZtO2fQpsmnet2xqwFf8sM4LAEZyjiM+MSB9uIUvJe6WfHL4HEIyqbiEhzdu"
    "2bRGpTkTzTDB4PZpZG+pc+likzWBgEMAa6sWat0om1oGEI5klTSE2j27kU01zD1LSExeDBFHolFw/1har1wcIjh7SmO9NsqaVrr6"
    "MW8+CW/xxAr33YZpVsuieCCBaL5f3dTtpJsOzxhp8NYKUIAZ5HSf6ZDuW+pMAc+wPVnhlMmZ2jG2GOuuFYJTwaim+7qpe0g3te84"
    "4w1JHFgybK/EdwRTraGlqZu+im461cCpBk418Nt00/YY8po5RMxUTadqOlXTqZpO1XSqplM1narpVE2najpV06maTtXUGCr7Vk2d"
    "JXbGcisA50qCfSW2rSWA0JzsbptNqUhqnBBb/JBRaw6UY3KVtIpOMt5a0hPgGmMddc5az0d84NAbkEzljaqpWB5eCYOW+RkBIdoi"
    "LgdyOfUwSmh4x0KuthzGCNZQs7VE0R2RmYy9X7In36imZcshfcAssoiKI1rApMoSmV39fmv2+J1UUxdEYkU473ha5pp1n3DoaRRN"
    "Btu6Mz3QyBhkJ4CRPv7/7V3ZbiPJlf2XevIAJSn2xW8Dux4aMAbGeDwP020QsUrsokgVl1qmoH/3jdyYyUySKYqsllShho1iZjAZ"
    "GXGXc05sKArkTOSWBKmI6aum7JBqSq8JQY4pJrz38KICXQP0opHQmFXTs6imWQvMWmDWArMWmLXArAVmLTBrgUfA7RtrJYek4yit"
    "fUPKcx0SOyF2pBaYFdOsmGbFNCumWTHNimlWTF+fYkrQpRVTgE8isOi4CUhKH7wS2FEoH10IBo87cQnRgA0WwHs4loDpiaVCGiIY"
    "F+mUJAYhkAhvg/AMfkghJKLTBIiS45EHrQYV0xiQd05o5G3ExBOljRPRUooR0lrbNB8yzVnFgP1YSKedExw4xgCTBFZG9hRT3Sim"
    "BA0uz39z00z5KMEUUeEDoohESSDZQTsrb1TAikOf8WBl5EQCpvLRA1pPigDkfU2iQl6kNfp9wZQfEkzZdUgnZEki4FHBG4yvJUAJ"
    "LW3e1TQLplkwzYJpFkyzYJoF0yyYZsE0C6ZZMM2CaRZMs2CaBdMsmGbB9GcVTO/NTfVCbT20CG3Hf69RL2VpANP7zf0kvUhYTjr3"
    "5ua+FEU/gQklx1tP04VUiWRcq5u2Ad/MglmFa9yqUHGlNM7KmYcs/6q6d1XORnWzhfs4CcvlYjmxi83cT1bBLeZ+lXTFa0SaIgu7"
    "CsvPRe/Vj4VLrTBRvmyYO8Dsk/XiY6h7v6jXBN5pugyrPc3FmuYqS6/Cp+rb98bdTedh0rTO7cPmCpWVX4Z5+DKiCwocPxgFHve0"
    "biOBIzxeAndRAq7BnLF0UJPXSCqJnPUMc62Blw9L4IQESSVH2EZkCA5CWmE49UYY+DzyZK8Cm1NPNPdYeWsZ9jwwriNiGCUl1UhM"
    "BPGeeWXhlks6Skp0CDAU1nZAAq98oyVho+2c3+Epv/shR0/BNm49/RzqAFP/GFxdLMsCh/odAg6Y2YOZlc0+m5bWUHpMWas60YMt"
    "r5eLutfMPHVcacQQdpuS73fuLQNEtlXj3XWRUn/tfbO6vNWM6whdJdc1RPvNfN66V9RsZPxwm+Uyxf8mQde/60P6RXC4b51Ug5pb"
    "qwm8ip0tbCWEd75X3KwcIzn7r/8qbq1NGiCazFLnVL+4qiT7+l59eSeI3hUffv3XYysMFCMNVZ3KsYdtd+6E7/L21u/7iXVmVtAK"
    "SzCLz6H7RkVtISHdQoBZtdq/+bFtlJrXisI8fG3adDLf3NtUj9K9yn6EnyhiUfX69esNFGg3RGHod2Ughkie8qMvbTZdnLg7M78d"
    "0ellabCQYkSi8cWZceE+FIMcWxdpeu9+4UNbi3ms8nE53leNAJn1XfGm9SPNZpVq2LRZeaFj98VbTJZm/rFqoSINT24h+i7r6Icf"
    "t8m/k9VWgIa24z59a5zOZ8nNU7F6bOseEE+q0q+/vbvZrJY3djq/efi2vlvMS63hyjVRYP0n/B+/vUsvH+afa2DWGceDQEei1k4w"
    "KnyMgVkMcN97TymFiM9iQFil+fJUIcWAWaJAgomOB4wQFK8x3WzqIGxXv/JYVBwaEi41rW7AmstG37XH2jBmgOTqWFYlsDrOuIfN"
    "atso2+u35XVct2R7hDIqj7XGEquULoDGMIORFyxQpyBxUYQjJhhMRkMuYZYap7lkRirGsSJlWyZ1K9myh+Scgm+Js27W9w+NzFVz"
    "uTrsjWBd+xNumTh8cNP0zFXd5TPfjN6h99UFCADh62CQ+T6a5p6Wbafzh826a0TeAWQOPkqwFUGIltyYEDUl3ngLhuWc8crJtPoD"
    "OiVozgwXKnghMLPlTkbHKfJis4YKhxYCX1fRY5t2R4uURVlwpaJLv5/Uk4+PBfIfhayPIylyaSQVEIH+pMxaZSk2AkUHtAIjpoMw"
    "UY+bTOCFkdpZhyx22EGXgg8RzEN0XnuogrZMRM0AbUkBVSQAriC8pLkLFAcU6OBkAqU8MhSl3al8Ej7TmauBCg1Bx4HLKpPWjEGI"
    "Cp5YxQ22AStFAb9Joa22vDeZYDuXoIPEBnn7MexVXPm0AYdsg3u4tAvujS8tcmJWwBWAMnxp5Q0DpnU730Yy1L5WRbFfUYrU48nJ"
    "YHqGMHu3WCbu3UTegrgk1FIyoC2t+TxN+KgiRXvozThiA9E8PWxZmufdcjH/VrbsEOMpsYyfrh7M2t0NoKDkrkD/VmHd3MRF3IEu"
    "MLPJ0xjTYYaUNIIyS3cTdnGvpO6J5fQRNLT0M//KaF9h4FSBOuy3UuJJiL9Ep7cFELpEtd8qcfj+bOebmc0cLLrywf/fec/qbhFY"
    "zHzgBmT8zX0HblZ3ABb7RYyT1I+QBVte2n1Cu/m2MLv4wRpnLxcOUNckeX5S6Lbl07NXa3P/UKOO8lvH0trrYlr4tTAtcl6m1f7B"
    "N061SKZamWplqvXWqNahYbfTqE6vbakESmEUIlhzHJySODDkow7QhAL5ND+DgmNKSYyOWBMTkXYEWBDGDggL67Vtb7jqWLOS44NN"
    "u405kpuMxjVDgH0v9DwvA6aXZsAMkxh1jNQZB380RCCxaesPw6iHLh/FgB3RJEIgk95HD2GZOwKuGAQBSuopYsn/kDbgyswYr7Hl"
    "JiosPSLEoMD98LbNkAEopAaLonGIGjA5EhEXAjFhgyFOWu0MDRBENUTUEElQxEUlqPMyqt5pd6QxKbqHASeMWprH2yfAdxDEQzWA"
    "N8x/q6D+g9hqPdydmWlmpn8sMz1Qi0uwVYGu0Q5bhU/urp3X8ZZ2lMBgbZbrhrucl74+vWEy4c2ENxPeTHgz4c2E9wcS3i1aH2za"
    "UcSm17QyDahFA53GifBCAqmSJh1fAnVBaeY4ItpbxH1aB8w0g44gWEQFFiW1GOC7TRKdlFl1VMvSoZYdfFKX9z6L0R5DIFlv+An0"
    "BnZpvcHhtNWp8ERFSghkBxaJI/B/xFkEHTtKb4jSWCogtDqwD6k50hA+U2hjgnHKONidZkJIyZgL4MvCWUEQhHmprcCRD+oNkImV"
    "Jj4Nr1tDDY4CS0SNT3ZMUiLT3HgGrxoQBF1nhFMQI7SAxCcltXFXb6CNSbGO3uBmV1B9oTWT2kTCKDdZcMiCww8THBINqGhOFhte"
    "ldhwgVQDZKZgj7dhn1nbtMihehCu/q4I/F0BZaFXDP6ueOtvbwa7W6yaB6V/X7UsdIz6MfWTAqEzaDBOgSWJ0UtMSpNvZSGDLXHU"
    "s8AjAGmsdj9fzKG/LM3DA1TloXgoI+m/1uVC2Jmsp+5jelOtFaSWx0F9ab3c/CTyUv/1sxyV5agsR2U5KstRe+SoQYoxyNJH0bEe"
    "SzcSA+Oh0MI8DeZiaM1gECbesMiFBfolIwouGKUoMkwQA22vnDAhYBasGmDpRWR/ikbCXqxGksXALAZmMTCLga9eDOSXFgMNJAzq"
    "AkVCMukQpKl0hhHVKnrnjR23kFkr5rH0aVtQcM10bryOlnjrpUnHjkdGHBibppCCTDAMKWTAZcGcDKR+Q/WwGEgIcwARJKGRE620"
    "oE5CqnRaECa4I1xaABZBpl1oDLBGE5XyXKUNSaESbFcMZI1J8e5C6G9zV0sVk4iws/ASXFmlwUU4o9ASQmZ5MMuDeT5SlgizRJgl"
    "whciEXbEm75C+P1EozhkAHt7t/jxMs53m6x7b6jhTm/uFyp+vm+6Zn85kUXSLJJmkTSLpFkkzSJpFknfukg6UmIYbO1RAk2/tbWR"
    "FkMYAbAUoD9lOiyDMOfBC7giJEb4snPURKw5VRZDV9h0krFU2EUp+q3deoVRDc3HbVx6XrvfC0WzVp216qxVn6pVi65WrQ2Ja3PH"
    "P1P28bRNNxUnSjIMHWS1J9YimXbhtwZSASfwYsNaNaAhKmzQEEEjEoo6bBnRAXPDOEMjtWqPQozGKi8dl5gRDykoRG6c4YpLAdbi"
    "HIBG7wUHIMAxtZbJNNs0cpW2hT/Pppv794zPm27mTTfHs2x2IZZd7oF5ZfKum89g2SzvuplZ9rFzM9osu51YL7Ay7vBBJael2x4K"
    "s0AktFDA0Kky3HDuNU1HEjKGAHJZI8F8goAHEwqkz/t0pp+CnOygaZA2+kXzvP09eeKw/+9rqyWaszXA3NOglI8MSIWKSiHmgnXA"
    "7pwMSmHPgIo4OgylOAAagaEk9445JnUwgkN3OC+9omzkGiCDoiHBBySFcvCcQJyz8GgNxNSyKMF3oAYW6hOZU1RERIEScbhoERjS"
    "maDU3kOKMpTKUGo8lOKXhVI2Q6lnQCmeoVSGUscOamtDqXZivQSUOngy3mnptgelEKMBae6DUJL6GABWYYIAcBBrIyMES6S0DFJJ"
    "uKqcBAilTJBRAmbDVpkXDaX29+SJUOrL59XHT/Pb39kDWp4GpQg1guqgoZe8ZoRKY6LmgYJzJunQDkMp8GmNiQrGYQX/9BpAj2ee"
    "E4mQZsaOglIYellLK50jDlnkSaQqAnoWEQOYium0cq9jlCqEQNJAGREcO6cN90pE688DpfafipmhVIZS46EUvRCU6kanjKVOw1L0"
    "hWEpRn5aMIWZNcp5xZSLJgpkBFE0AQrMmY+WpuEQhoWWVGJt0/CEl5EyrSHoCybD88DUwbOB22CqnVovAKYOH8Z8WsLtgykXHCDU"
    "CICLSc8QNhEh55kKkGR9sIpipiRP00O0pcFKrl3USCkVhfDVDJOXCqb29+SJYKp92OSTTi1sf/EypxampPxKji3sHtm5r3lPwqrR"
    "RmA2IUCocEBFIDowhaUJ3hpsZQUIe64TA7UGvCTGSEm0TsPXZcQKyBuQGcbHrfYxynrrI5AajpAAcAzkByNBqEhzqxwHv5SEBWsh"
    "SkHoptwKzwUTAFUtcmeS/fafJ52xasaq47EquRBWrac6Zaj6DKhKsuyXZT/AN5EgoYwnhAFMBHiIAehx7+2RjHt2pLo/6Qwi1VHp"
    "todUlWXUKIYRlgrogVZWpym2SPuAfQxwLbiAgCIQAHyBWJdGZm0kxnEAtS98BHV/T54DqZ50buFpUMpHFSgNPICzQxfYAD2EHXCy"
    "iBTGKI6CUhxpqdI0XmAlyhlusRLaknQgg4Y4EZymUCUnBRWMSc0NQ5E4YD0iGIHJ8LmFzICtgdFIYjEOKHoNLxYdoSGAY2KvIxgw"
    "gQ+aAa/B6T0dgDnPWbQELPXp5xamXHe2gwsbfP/8hdJ4YKH0AYLyAk4ubF4+H12YF2S/wQXZT/W+fHTh21oV+geyrbws9FS6lZeF"
    "ZrqV6dabo1vv90H44VGXMXynP+pCZYxeEkesEGl1lsQxGmWoR9IBuQJ7JZ5yZuG5UjpBmfRARLCm2nnG3Qtck7XlJ6OhzY/YQGwP"
    "D6YXH1KIhGjForQRCSPBZZSyzqnELtOS4nEziSkEbsvANKlyXCZW6ozkQQmKU3jDMTmfp4Y7iIaYCE4wtygdRwi1tMOnF4ILG6oJ"
    "isjpKB0C5yZQT6DNXCDCgfRaJAk4N/GIQN7QDCtFeZA+Eg1mOfr0wnpRq3ApUFsHVVPaG0cjBApoissOSWRy8rOMbFwKa7doWnmh"
    "+bwTVvB1WvtBiFXccBt8sEV0qSQQMOXm+8Wn1U31O+Of0nJfbbkxNoATechZEjtNqaOKKBEB4ChsmCTIKYg5DO4T6yE/RQZ4gSvG"
    "jKfDcO3lEIjVxrkAb/+UERuMMoXIFCJTiEwhXg6FOI5+hlt6DG7stbRn0TFrExPRjhHuOfbQiFoDZLRpNR58H1wWejtGSVNjgwGA"
    "1TvHAEPS/pT4wR1JTtpjY8TeJlXWfX6yrZ90nqRbP+2syffZBKlSYL+Y1QT+0dtTsWnuwYya2e3rZrcF0DnObtml2W1AimiLKbYe"
    "W0gbWAvPAAxYCOdBqDCK3RqUNr3mMR2Up7CQXGAORiEYBxsQMXBEmebIci5sjDh6LoPFGGpKwHAIHh7l9TY6yO6aRgNxNngvpdfF"
    "eXuQZyjwXOpYwNQ6CwmdRk28ET7tIBUQYcKMPSsPigDFSOTsylsJtgtvzpWUAizcmPhGp9s1V656+KRPVLsRKfPUzFMzT808NfPU"
    "zFOP8tSj2XXP/ngjUMnAziw0WoYdZkZTR0J0xiqUdoCkaY9Ebx2Hp0RgrTwSzFIVqNSYARJxiHjUQ6up8mYZyrxSpcXT90QdS1TD"
    "1xTuQrelF3Y2ve1MqtqbvyH6dPJk6c2QA0jwGFh+lGCDWGPBmIXXt0wjjwzEcO2dBccijgLSJwg6KSoJNsuFY17SbXIofqG9De0z"
    "n9z4GBj39rVxdxPXLHRkoSMLHVnoyELH6xI6cCl0PL5/dw+UCyq+5aLtnPbuz4MZ7d37pjgAnzB9qLsNymNPrZIk5XxiZcIU3uHk"
    "FxqsHQKHUNpxQznEEc6U8ilKKYRZFFa6wNTAs4t6LF1qEQVhHRNpLCJSQcLyUksJQMQyySTH6ct1N6a5kfeTj+EbfDn982p3OX+n"
    "cBGUoeShda2dL9S0FpB2Z6Uy4OmKZxbEdNswQqUAb61y3mJGlQY8KRkXaZs6LYzhDnwiyABNw6XgSYOxCHMMmUFCuOfv3rfoLTyv"
    "RW7h1nzxZQLGDNeHSD4UqGDT3map77eLthsFYAOCWG8UYHsuAbYxE4lQsl0enCbZ57tPn9aLxWw1idNZqmkCxDefgAZcLQPwnqvP"
    "EC2v6ZX58rtVwn1OEfVmBf+rvnYzmaQp4pPJ9cO3d9uHwXum9JlMLH093SmWnpU9ATbc2chw57aF2+3NeeB2c1xKx2GhXHcn5HbJ"
    "xmeLZh7aDblVuuO3RbPUd5pZvvCY3V2rWw9on0yUqnXkXKLWNyvb3KllkjWbJHrgpVOhTtn2aw8Hqnbx/ns3t1Z3hZkAuVvErWM8"
    "V6hs//j2zTvx6vF9I+Ylm1ylgFevm7jpHwx1M9y5N+HrdN3Sfs+9i/bgXPSh8N+kolShsYdklUtADomB6rrUt/+vWz79COD/gqij"
    "n/XYp0seJlYpP1WAq2HH9LYQ3Jp5/XvPRUnjFScY83S+hv5rm/PBEx87RpkPnssHz52qNdan2XyZFu9fJIMDI2jwuTGhHq+YN7eG"
    "dm0AglLcHjcS0gl+01USFSeL+exbS95t4m7pO/ud9+AhRgdVw9N8ub0A7ukJ6hInvZ5qHE/rpiGXPtJ17aYa6+aHhw7LpPPEmuck"
    "+iOS6MX8cBgGj8ip+Cw59QQZ4aUn1UJDukBWddh1jGX38w/Kqpyk//b6SPIQIX5sVm2MqJ9W14dyavm9Pzap9sZXLuDMJyXVrWde"
    "YluAN5BVW37+E6TVxu0PpdXS+U8PGZeMjOf3xFnwt2HZcigotlj6VZP3Ovh0PL905sG4tGPGXZi1BjJ2xOTW5KunWVb4Gtymip/t"
    "mUp3YPeL5dQVXL32izrapEaoTbh3MHcm0ZlEj2mfqshmDk44jVNjZ1DzIlf2tjIcKro7D2q2AFstRb0aJfTu7MxhyhznCefDD+wE"
    "05kX2i6w2zfde70po8XMqU5jPpOlt4LE4T1z9u//s3ey5ZHsPs65z+6m1RBENTHqt6NjU6lqN9epwJHTqR8LwLxabJaunviYtpIq"
    "p3wsF7NQvem0HCo+ttNUeSFNup2vu9OKAYWtZot1a8IbNGw9wbaQbtLn2TRB+gp7smNbMvXm1tXl1mlicV2yNsHWLI1B5TrMAfUW"
    "s2q2kwF2Q0qZThfLzsO3k/e6HvO1OwUbar+etaZyVrNJJ34DdY2xMazq61WXb8f6u9fbo1F7blYwd+hWZzpmdaesX/d9t7PV0pDk"
    "4t4CaijavJmrXbR10Ql/++V/PxS9cHw1/jbelttM7fCQJygJu/CpNsQ+frqEOvG86NTUvbKE0WNcw0xntRn/hKq0/TY5uD5+8VC9"
    "wfGJguNCYzM1omySMZMjLhdTB6PAoHedaVnKkHfumyLW99bfBpb3HJ95+2UJuGi5moDlh5VL6Kslspwd1FRILoVRiCcmhRMIlv15"
    "Wg+3gH6MXaX6lKCvfbe+Mtaaa3Az/MDHx9dGm7JO+mZ10jENdHnm9L2cg9EOcOGZf9UqiB4XO+69WTMbbz5/KE27GBDKNO3h2HEY"
    "L4Km4R9H08SrpWm7iwBfI6IcYoTHA/lTyOJf/vbhP//rn3+f/PeHv3z45e//M/nlH//454e/jqOPrV99LJa9pw2lVzd1RKqWOl/1"
    "/f5qOIJdp++/+/O75kllVj3hAY+P/wZka5GP"
)

_FROZEN_V151_SNAPSHOT_B64 = (
    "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"
)

_FROZEN_SNAPSHOT_BLOBS: dict[str, str] = {
    "1.5.3": _FROZEN_V153_SNAPSHOT_B64,
    "1.5.1": _FROZEN_V151_SNAPSHOT_B64,
}


def _build_legacy_snapshot_from_git_tag(tag: str, base_dir: Path) -> _LegacySnapshot:
    shared_root = base_dir / "proj" / ".qexp"
    runtime_root = base_dir / "rt"
    expected_version = tag.removeprefix("v")
    with tempfile.TemporaryDirectory(prefix=f"qexp-arc-{tag}-") as arc_tmp:
        extract = Path(arc_tmp)
        arc = subprocess.run(
            ["git", "-C", os.fspath(_REPO_ROOT), "archive", tag, "src/qqtools"],
            capture_output=True,
            check=True,
        )
        subprocess.run(["tar", "-x", "-C", os.fspath(extract)], input=arc.stdout, check=True)
        extracted_src = (extract / "src").resolve()
        run = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _LEGACY_SUBPROCESS_SCRIPT,
                os.fspath(shared_root),
                os.fspath(extracted_src),
                expected_version,
                os.fspath(runtime_root),
            ],
            env={"PATH": os.environ.get("PATH", "")},
            capture_output=True,
            text=True,
            check=True,
        )
    data = json.loads(run.stdout.strip().splitlines()[-1])
    assert data["qqtools_version"] == expected_version
    assert Path(data["qqtools_file"]).resolve().is_relative_to(extracted_src)
    return _snapshot_from_meta(f"git-tag:{tag}", data, shared_root, runtime_root)


def _build_frozen_legacy_format7_snapshot(base_dir: Path, *, version_label: str) -> _LegacySnapshot:
    """Materialize genuine pre-priority Format-7 files from embedded tag bytes (no HEAD writers)."""
    shared_root = base_dir / "proj" / ".qexp"
    runtime_root = base_dir / "rt"
    raw = zlib.decompress(base64.b64decode(_FROZEN_SNAPSHOT_BLOBS[version_label]))
    bundle = json.loads(raw.decode("utf-8"))
    meta: dict[str, Any] = bundle["meta"]
    assert meta["qqtools_version"] == version_label
    files: dict[str, str] = bundle["files"]
    for rel, content in files.items():
        dst = shared_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    runtime_files: dict[str, str] = bundle["runtime_files"]
    for rel, content in runtime_files.items():
        dst = runtime_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    return _snapshot_from_meta(f"frozen:{version_label}", meta, shared_root, runtime_root)


class _DurableResponsibilitySink:
    """Minimal durable-backed ResponsibilitySink for offline cleanup receipt convergence."""

    def __init__(
        self,
        ledger_path: Path,
        durable: storage.DurableStore,
        locks: storage.LockHierarchy,
        *,
        now_utc: str,
        initial: Sequence[LocalResponsibilityRecord] = (),
    ) -> None:
        self._path = ledger_path
        self._storage = durable
        self._locks = locks
        self._now_utc = now_utc
        self.submitted: list[ResponsibilityTransition] = []
        self._records: dict[str, LocalResponsibilityRecord] = {r.acquisition_id.value: r for r in initial}
        if initial or not self._path.exists():
            self._flush()

    def _flush(self) -> None:
        self._storage.atomic_replace_json(
            self._path,
            {"records": {k: v.to_dict() for k, v in self._records.items()}},
            max_bytes=262_144,
        )

    def reload_from_disk(self) -> None:
        raw = self._storage.read_json_limited(self._path, max_bytes=262_144, record_type="ledger")
        self._records = {key: LocalResponsibilityRecord.from_dict(val) for key, val in raw["records"].items()}

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> CensusSnapshot | BusyLockYield:
        raise NotImplementedError

    def iter_responsibilities(self) -> Iterator[LocalResponsibilityRecord]:
        yield from self._records.values()

    def read_responsibility(self, acquisition_id: kernel.AcquisitionId) -> LocalResponsibilityRecord | None:
        return self._records.get(acquisition_id.value)

    def submit_transition(
        self,
        acquisition_id: kernel.AcquisitionId,
        expected_rev: kernel.ExpectedRevision,
        transition: ResponsibilityTransition,
        *,
        capabilities: kernel.PrincipalCapabilities,
        op_id: kernel.OperationId,
        request_id: kernel.RequestId | None = None,
    ) -> TransitionSubmitOutcome:
        del request_id
        assert self._locks.held_locks() == (), f"locks held during submit_transition: {self._locks.held_locks()}"
        self.submitted.append(transition)
        rec = self._records.get(acquisition_id.value)
        if rec is None:
            return TransitionRejectedImmediate(op_id, acquisition_id, kernel.ReasonRef("machine", "not_found"))
        assert rec.rev == expected_rev.value.value
        nxt = validate_and_apply_transition(rec, transition, capabilities=capabilities, updated_at=self._now_utc)
        if nxt is None:
            del self._records[acquisition_id.value]
            self._flush()
            return TransitionAppliedImmediate(op_id, RecordUnlinked(acquisition_id, rec.rev))
        self._records[acquisition_id.value] = nxt
        self._flush()
        return TransitionAppliedImmediate(op_id, TransitionApplied(nxt))

    def poll_completed_transitions(self) -> Sequence[CompletedTransitionEvent]:
        return ()


def _verify_l2_cutover(tmp_path: Path, snap: _LegacySnapshot) -> None:
    """Reopen a pre-priority Format-7 project + machine-local runtime tree with current code."""
    del tmp_path
    env = _QueueEnv(snap.shared_root.parent.parent, shared_root=snap.shared_root, init_project=False)
    opts = CommandStoreOptions(actor=_cli_actor(), store=env.proj)
    t_base = kernel.parse_utc_strict(snap.snapshot_now_utc)
    t_now_dt = max(_UTC, t_base + timedelta(seconds=10))
    t_now_str = t_now_dt.strftime("%Y-%m-%dT%H:%M:%S.000000Z")
    t_later_str = (t_now_dt + timedelta(seconds=2)).strftime("%Y-%m-%dT%H:%M:%S.000000Z")

    # 1. Default group epoch digest is byte-identical after cutover and omits "priority".
    reloaded_grp = env.proj.reader.read_group(snap.group_name, ensure_durable=True)
    assert reloaded_grp is not None
    assert reloaded_grp.priority is kernel.GroupPriority.NORMAL
    assert reloaded_grp.group_epoch_digest.value == snap.group_epoch_digest
    assert "priority" not in reloaded_grp.to_payload()

    # 2. Load pre-upgrade machine-local offline exit evidence & ledger directly from disk
    #    (produced by v1.5.3 / v1.5.1, never constructed by HEAD) and settle via reconciliation.
    cln_locks = storage.LockHierarchy()
    cln_storage = storage.DurableStore()
    ledger_path = snap.runtime_root / "ledger.json"
    pre_sink = _DurableResponsibilitySink(ledger_path, cln_storage, cln_locks, now_utc=t_now_str)
    pre_sink.reload_from_disk()

    run_intent = read_launch_intent(snap.runtime_root, _PID, snap.running_attempt_id)
    run_reg = read_registration(snap.runtime_root, _PID, snap.running_attempt_id)
    run_exit = read_exit(snap.runtime_root, _PID, snap.running_attempt_id)
    assert run_intent is not None and run_reg is not None and run_exit is not None
    run_rec = pre_sink.read_responsibility(snap.running_acquisition_id)
    assert run_rec is not None
    run_bundle = EvidenceBundle(intent=run_intent, registration=run_reg, exit_record=run_exit)

    plan_live = plan_attempt_reconciliation(
        run_rec,
        evidence=run_bundle,
        wrapper_probe=_absent_probe(None),
        pgid_probe=_absent_probe(None),
        shared_obs=SharedAttemptObservation(observed=True, task_phase="running"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=t_now_str,
    )
    assert any(
        isinstance(a, SubmitResponsibilityTransition) and isinstance(a.transition, MarkLocalExited)
        for a in plan_live.actions
    ), f"Expected MarkLocalExited, got {plan_live.actions!r}"
    tr_exit = next(
        a.transition
        for a in plan_live.actions
        if isinstance(a, SubmitResponsibilityTransition) and isinstance(a.transition, MarkLocalExited)
    )
    run_rec_awaiting = validate_and_apply_transition(run_rec, tr_exit, capabilities=_LIVE_CAPS, updated_at=t_now_str)
    assert run_rec_awaiting is not None

    plan_await = plan_attempt_reconciliation(
        run_rec_awaiting,
        evidence=run_bundle,
        wrapper_probe=_absent_probe(None),
        pgid_probe=_absent_probe(None),
        shared_obs=SharedAttemptObservation(observed=True, task_phase="running"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=t_now_str,
    )
    sync_term_req = next(
        a.request
        for a in plan_await.actions
        if isinstance(a, SubmitSharedSync) and isinstance(a.request, ExecCommitTerminalRequest)
    )
    assert sync_term_req.terminal_status == "succeeded"
    assert sync_term_req.exit_code == 0

    settled = env.proj.commit_terminal(
        project.CommitTerminalRequest(
            task_id=sync_term_req.task_id,
            attempt_id=sync_term_req.attempt_id,
            fencing_token=sync_term_req.fencing_token,
            terminal_phase=sync_term_req.terminal_status,
            completed_at=t_now_dt,
            exit_code=sync_term_req.exit_code,
        ),
        actor=_agent_actor(),
    )
    assert settled.status == "committed" and settled.task is not None
    assert settled.task.phase == "succeeded"
    assert settled.task.scheduling.expedited is False
    assert "expedited" not in settled.task.to_payload()["scheduling"]
    settled_digest = kernel.Digest(canonical_json_digest(settled.task.to_payload()))
    plan_settled = plan_attempt_reconciliation(
        run_rec_awaiting,
        evidence=run_bundle,
        wrapper_probe=_absent_probe(None),
        pgid_probe=_absent_probe(None),
        shared_obs=SharedAttemptObservation(
            observed=True,
            task_phase="succeeded",
            shared_settled=True,
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref=f"tasks/{settled.task.task_id.value}",
            shared_proof_digest=settled_digest,
        ),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=t_later_str,
    )
    assert any(
        isinstance(a, SubmitResponsibilityTransition)
        and isinstance(a.transition, MarkSharedSettled)
        and a.transition.shared_proof_digest == settled_digest
        for a in plan_settled.actions
    ), f"Expected MarkSharedSettled with digest {settled_digest.value}, got {plan_settled.actions!r}"

    # 3. Persisted terminal Task shared_proof_digest is byte-identical & pre-upgrade interrupted
    #    cleanup receipt (issued + partially deleted by v1.5.3 / v1.5.1) converges through HEAD's
    #    EvidenceCleanupCoordinator -> CleanupReadyForAck -> record_cleanup_ack -> RetireResponsibility.
    reloaded_term = env.proj.reader.read_task(snap.terminal_task_id, ensure_durable=True)
    assert reloaded_term is not None
    reloaded_digest = canonical_json_digest(reloaded_term.to_payload())
    assert reloaded_digest == snap.terminal_shared_proof_digest
    assert "expedited" not in reloaded_term.to_payload()["scheduling"]

    ev_dir = attempt_evidence_dir(snap.runtime_root, _PID, snap.terminal_attempt_id)
    assert ev_dir.exists(), "Expected pre-upgrade partially deleted evidence directory on disk"
    issued = pre_sink.read_responsibility(snap.terminal_acquisition_id)
    assert issued is not None and issued.cleanup_receipt is not None
    assert issued.cleanup_receipt.receipt_id == snap.cleanup_receipt_id
    assert issued.cleanup_receipt.digest() == snap.cleanup_receipt_digest

    cln_intent = LocalCleanupIntent(
        obligation_id=snap.cleanup_obligation_id,
        task_id=snap.terminal_task_id,
        cleanup_revision=kernel.Revision(1),
        required_local_machine=_M1,
        expected_attempt_ids=(snap.terminal_attempt_id,),
        shared_proof_kind="task_terminal",
        shared_proof_ref=f"tasks/{snap.terminal_task_id.value}",
        shared_proof_digest=kernel.Digest(reloaded_digest),
    )
    restarted_coord = EvidenceCleanupCoordinator(
        machine_root=snap.runtime_root,
        locks=cln_locks,
        storage=cln_storage,
        responsibilities=pre_sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
        scope_fn=lambda: (_HOST_ID, _BOOT_ID),
    )
    ready_ack = restarted_coord.advance_local_cleanup_intent(
        _PID,
        cln_intent,
        runtime_id=_RT,
        binding_generation=_REG_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=t_later_str,
        cold_census_complete=True,
        shared_ack_committed=False,
        max_files=8,
    )
    assert isinstance(ready_ack, CleanupReadyForAck)
    assert isinstance(ready_ack.evidence, LocalCleanupAckEvidence)
    assert ready_ack.evidence.receipt_id == snap.cleanup_receipt_id
    assert ready_ack.evidence.receipt_digest == snap.cleanup_receipt_digest
    assert not ev_dir.exists()

    # Commit the real LocalCleanupAckEvidence to shared store before retiring local responsibility.
    ev = ready_ack.evidence
    ack = env.proj.record_cleanup_ack(
        project.CleanupAckRequest(
            obligation_id=ev.obligation_id,
            task_id=ev.task_id,
            machine_name=ev.machine_name,
            proof_kind=ev.proof_kind,
            receipt_id=ev.receipt_id,
            receipt_digest=ev.receipt_digest,
            verified_attempt_ids=frozenset(ev.verified_attempt_ids),
            acknowledged_at=ev.completed_at,
        ),
        actor=_agent_actor(),
    )
    assert ack.status in {"recorded", "already_recorded"}
    retired = restarted_coord.advance_local_cleanup_intent(
        _PID,
        cln_intent,
        runtime_id=_RT,
        binding_generation=_REG_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=t_later_str,
        cold_census_complete=True,
        shared_ack_committed=True,
    )
    assert isinstance(retired, CleanupPendingProgress) and retired.detail == "retired"
    assert pre_sink.read_responsibility(snap.terminal_acquisition_id) is None
    assert pre_sink.submitted == [RetireResponsibility(snap.cleanup_receipt_id, snap.cleanup_receipt_digest)]

    # 4. Pre-upgrade COMMITTED submission replays idempotently with identical op_id and task_ids.
    replay_req = project.SubmissionRequest(
        items=(
            project.SubmissionItemInput(
                command=("/usr/bin/python3", "-c", "print(42)"),
                working_directory="/tmp",
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                name="legacy-committed",
                placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
            ),
        ),
        target_group=snap.group_name,
        idempotency_key=snap.committed_idem_key,
    )
    replayed = submit_tasks(
        replay_req,
        shared_root=snap.shared_root,
        runtime_root=snap.runtime_root,
        actor=_cli_actor(),
        activate=False,
        disclosure_stream=io.StringIO(),
        project_store=env.proj,
    )
    assert replayed.outcome == "committed"
    assert replayed.operation_id == snap.committed_op_id.value
    assert replayed.task_ids == snap.committed_task_ids

    # 5. Undisclosed PREPARED draft MUST remain await_disclosure under background submission_finalize.
    budget = kernel.WorkBudget(kernel.WorkBudgetPolicy(items_limit=8, operations_limit=8), clock_ns=time.monotonic_ns)
    fin = env.proj.finalize_submission_step(
        project.FinalizeSubmissionStepRequest(operation_id=snap.prepared_op_id, updated_at=t_now_dt),
        budget=budget,
        actor=_agent_actor(),
    )
    assert fin.status == "waiting"
    assert fin.next_phase == "await_disclosure"
    still_prep = env.proj.reader.read_submission_manifest(snap.prepared_op_id, ensure_durable=True)
    assert still_prep is not None and still_prep.state == "PREPARED"

    # Explicit continue_submission recovers the PREPARED draft cleanly to COMMITTED.
    recovered = env.proj.continue_submission(
        snap.prepared_op_id,
        kernel.ExpectedRevision(kernel.Revision(snap.prepared_rev)),
        actor=_cli_actor(),
        updated_at=t_now_dt,
    )
    assert recovered.manifest.state == "COMMITTED"

    # 6. Immediate post-cutover group priority & task expedite dispatch cleanly in priority order.
    updated_grp = set_group_config(env.root, snap.group_name, priority="high", options=opts)
    assert updated_grp.priority is kernel.GroupPriority.HIGH
    exp_res = expedite_tasks(env.root, [snap.queued_task_b], expedited=True, activate=False, options=opts)
    assert exp_res.applied_count == 1
    assert tuple(it.task_id for it in exp_res.items if it.status == "applied") == (snap.queued_task_b,)

    env.sync_all_projections([snap.queued_task_a, snap.queued_task_b], [snap.group_name], "post-cutover")
    assert env.select_id(_mv(visible=(0, 1, 2, 3))) == snap.queued_task_b


def test_l2_cutover_from_v153_frozen_fallback_always_runs(tmp_path: Path) -> None:
    snap = _build_frozen_legacy_format7_snapshot(tmp_path, version_label="1.5.3")
    _verify_l2_cutover(tmp_path, snap)


def test_l2_cutover_from_v153_live_tag_or_frozen_fallback(tmp_path: Path) -> None:
    if _git_tag_exists("v1.5.3"):
        snap = _build_legacy_snapshot_from_git_tag("v1.5.3", tmp_path)
    else:
        snap = _build_frozen_legacy_format7_snapshot(tmp_path, version_label="1.5.3")
    _verify_l2_cutover(tmp_path, snap)


def test_l2_cutover_from_v151_cleanup_boundary_frozen_fallback_always_runs(tmp_path: Path) -> None:
    snap = _build_frozen_legacy_format7_snapshot(tmp_path, version_label="1.5.1")
    _verify_l2_cutover(tmp_path, snap)


def test_l2_cutover_from_v151_cleanup_boundary_live_tag_or_frozen_fallback(tmp_path: Path) -> None:
    if _git_tag_exists("v1.5.1"):
        snap = _build_legacy_snapshot_from_git_tag("v1.5.1", tmp_path)
    else:
        snap = _build_frozen_legacy_format7_snapshot(tmp_path, version_label="1.5.1")
    _verify_l2_cutover(tmp_path, snap)


# ---------------------------------------------------------------------------
# 4. Sparse Format-7 rollback boundary check
# ---------------------------------------------------------------------------


def test_sparse_format7_rollback_boundary_and_corrupt_value_rejection(tmp_path: Path) -> None:
    env = _QueueEnv(tmp_path)
    opts = CommandStoreOptions(actor=_cli_actor(), store=env.proj)

    # Default Group omits "priority" on disk and in payload.
    norm_grp = create_group(env.root, _G_NORM, priority="normal", options=opts)
    assert norm_grp.priority is kernel.GroupPriority.NORMAL
    assert "priority" not in norm_grp.to_payload()
    norm_digest_default = compute_group_epoch_digest(
        group_name=norm_grp.name,
        dispatch_state=norm_grp.dispatch_state,
        dispatch_epoch=norm_grp.dispatch_epoch,
        worker_set_epoch=norm_grp.worker_set_epoch,
        worker_set=norm_grp.worker_set,
        cancellation_barriers=norm_grp.cancellation_barriers,
    )
    assert norm_grp.group_epoch_digest == norm_digest_default

    # Non-default Group emits "priority" and rejects corrupt values on decode.
    high_grp = create_group(env.root, _G_HIGH, priority="high", options=opts)
    high_payload = high_grp.to_payload()
    assert high_payload["priority"] == "high"
    bad_group_payload = dict(high_payload, priority="urgent")
    bad_snap = storage.CellSnapshot(
        cell_incarnation=high_grp.cell_incarnation,
        rev=high_grp.rev.value if high_grp.rev is not None else 1,
        prev_rev=0,
        prev_digest=None,
        tx_id="tx-bad-priority",
        commit_nonce="0" * 32,
        payload_sha256=canonical_json_digest(bad_group_payload),
        payload=bad_group_payload,
        envelope_sha256="0" * 64,
    )
    with pytest.raises((kernel.ValidationError, kernel.FailClosedError)):
        GroupAggregate.from_cell_snapshot(bad_snap)

    # Default Task & Submission plan item omit "expedited"; non-default emits True and rejects corrupt values.
    default_tid = env.submit_one("sparse-default", group=_G_NORM, expedited=False)
    default_task = env.proj.reader.read_task(default_tid, ensure_durable=True)
    assert default_task is not None
    default_payload = default_task.to_payload()
    assert "expedited" not in default_payload["scheduling"]
    # Verify on-disk cell JSON omits "expedited".
    task_rev_files = sorted((env.layout.tasks_dir / default_tid.value).glob("v*.json"))
    assert task_rev_files
    on_disk_task = decode_strict_json(
        task_rev_files[-1].read_bytes(), max_bytes=project.TASK_MAX_BYTES, record_type="task"
    )
    assert "expedited" not in on_disk_task["payload"]["scheduling"]

    exp_tid = env.submit_one("sparse-expedited", group=_G_NORM, expedited=True)
    exp_task = env.proj.reader.read_task(exp_tid, ensure_durable=True)
    assert exp_task is not None
    assert exp_task.to_payload()["scheduling"]["expedited"] is True
    bad_sched = dict(exp_task.to_payload()["scheduling"], expedited="yes")
    with pytest.raises(kernel.ValidationError):
        TaskSchedulingState.from_dict(bad_sched)

    # SubmissionTaskPlanItem sparse encoding.
    assert exp_task.submission_op_id is not None
    assert default_task.submission_op_id is not None
    pages = project.SubmissionPagesStore(env.layout, storage=env.store, locks=env.locks)
    def_man = pages.read_manifest(default_task.submission_op_id, ensure_durable=True)
    exp_man = pages.read_manifest(exp_task.submission_op_id, ensure_durable=True)
    assert def_man is not None and exp_man is not None
    def_item = list(pages.iter_plan_items(def_man, ensure_durable=True))[0]
    exp_item = list(pages.iter_plan_items(exp_man, ensure_durable=True))[0]
    assert "expedited" not in def_item.to_dict()
    assert exp_item.to_dict()["expedited"] is True
    with pytest.raises((kernel.ValidationError, kernel.FailClosedError)):
        SubmissionTaskPlanItem.from_dict(dict(exp_item.to_dict(), expedited=1))

    # PersistedBucketAddress sparse encoding & corrupt value rejection.
    addr_def = PersistedBucketAddress(
        owner_key=f"group.{_G_NORM.value}",
        eligibility_key="any",
        lane="gpu",
        width=1,
        expedited=False,
    )
    assert "expedited" not in addr_def.to_dict()
    addr_exp = PersistedBucketAddress(
        owner_key=f"group.{_G_NORM.value}",
        eligibility_key="any",
        lane="gpu",
        width=1,
        expedited=True,
    )
    assert addr_exp.to_dict()["expedited"] is True
    with pytest.raises((kernel.ValidationError, kernel.FailClosedError)):
        PersistedBucketAddress.from_dict(dict(addr_exp.to_dict(), expedited="true"))
