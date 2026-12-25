"""Regression unit tests for Astra High final audit Track F4 (R1, R5, R6, R8, R9)."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp.agent.dispatch import DispatchCoordinator, RegistrationRenewalHealth, _SnapTrack
from qqtools.plugins.qexp.agent.idle_controller import IdleController
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitCompletion, LocalCommitKind
from qqtools.plugins.qexp.agent.reactor import AgentReactor
from qqtools.plugins.qexp.agent.state import (
    BindingRuntimeState,
    IdleCommitKey,
    LaneQuiescence,
    PrimaryEmptinessProof,
    QuiescenceLane,
    ReactorState,
)
from qqtools.plugins.qexp.agent.working_set import WorkingSetManager
from qqtools.plugins.qexp.isolation import (
    BindingKey,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PortEvent,
    PublishMachineSnapshotResponsePayload,
    ValidateAndRenewRegistrationResponsePayload,
)
from qqtools.plugins.qexp.machine import (
    IdleInstanceId,
    LeaseOwnerIdentity,
    PreemptibleLease,
    PreemptibleLeaseObservation,
    PreemptibleLeaseSlot,
    PreemptiblePrepareCommitted,
    PreemptibleStopRecord,
    PreemptibleTransitionCommitted,
    ProjectBinding,
)
from qqtools.plugins.qexp.storage import DurableStore
from qqtools.qexp import progress as _progress

_RID = _k.RuntimeId("a" * 64)
_INST = _k.InstanceId("b" * 32)
_HOST = _k.HostId("host-f4")
_BOOT = _k.BootId("550e8400-e29b-41d4-a716-446655440000")
_GEN_1 = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d01")
_GEN_2 = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d02")
_DIG_1 = _k.Digest("1" * 64)
_MACH = _k.MachineName("node-f4")
_UTC = "2026-12-24T00:00:00Z"


def _binding(name: str, *, gen: _k.Incarnation = _GEN_1) -> ProjectBinding:
    return ProjectBinding(
        project_id=_k.ProjectId(name),
        shared_root=f"/shared/{name}",
        machine_name=_MACH,
        enabled=True,
        binding_generation=gen,
        runtime_id=_RID,
        runtime_root="/var/lib/qexp/runtime",
    )


def _bk(name: str, *, gen: _k.Incarnation = _GEN_1) -> BindingKey:
    return BindingKey(_RID, _k.ProjectId(name), gen)


def _make_state(*bindings: ProjectBinding) -> ReactorState:
    st = ReactorState(
        runtime_id=_RID,
        instance_id=_INST,
        startup_sequence=1,
        host_id=_HOST,
        boot_id=_BOOT,
        pid=1234,
        start_ticks=10,
        executor_epoch=_k.Epoch(1),
        agent_mode="daemon",
        loop_interval_s=5.0,
        registry_revision=_k.Revision(1),
        local_wake_turn=0,
        cold_census_complete=True,
    )
    for b in bindings:
        bk = BindingKey(b.runtime_id, b.project_id, b.binding_generation)
        st.bindings[bk] = BindingRuntimeState(
            b,
            validated_registry_rev=st.registry_revision,
            local_wake_turn=st.local_wake_turn,
        )
    return st


# ---------------------------------------------------------------------------
# R1: Retired binding completions ignored & _snaps/_rhealth pruned directly
# ---------------------------------------------------------------------------


def test_r1_retired_binding_completions_ignored_and_pruned() -> None:
    live_b = _binding("live-proj")
    old_b = _binding("retired-proj")
    st = _make_state(live_b)
    old_bk = BindingKey(old_b.runtime_id, old_b.project_id, old_b.binding_generation)
    live_bk = BindingKey(live_b.runtime_id, live_b.project_id, live_b.binding_generation)

    coord = DispatchCoordinator.__new__(DispatchCoordinator)
    coord._st = st  # noqa: SLF001
    coord._roster = OrderedDict([(live_bk, None)])  # noqa: SLF001
    coord._rhealth = {live_bk: RegistrationRenewalHealth(live_bk)}  # noqa: SLF001
    coord._snaps = {live_bk: _SnapTrack()}  # noqa: SLF001
    coord._arb = SimpleNamespace(  # noqa: SLF001
        record_failure=lambda *_a, **_kw: 999.0,
        record_success=lambda *_a, **_kw: None,
        reconcile_bindings=lambda *_a, **_kw: None,
    )
    coord._renewed = []  # noqa: SLF001
    coord._faults = None  # noqa: SLF001

    stale_snap_ev = PortEvent(
        request_id=_k.RequestId("req-old-snap"),
        tx_id=_k.TxId("tx-old-snap"),
        operation_kind=OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        binding_key=old_bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        authority_status=_k.AuthorityStatus.STALE_FENCED,
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=PublishMachineSnapshotResponsePayload(
            machine_name=_MACH,
            accepted_snapshot_seq=_k.Revision(1),
        ),
    )
    coord._on_snapshot(stale_snap_ev, 10.0)  # noqa: SLF001
    assert old_bk not in coord._snaps  # noqa: SLF001

    stale_ren_ev = PortEvent(
        request_id=_k.RequestId("req-old-ren"),
        tx_id=_k.TxId("tx-old-ren"),
        operation_kind=OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
        binding_key=old_bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        effect_status=_k.EffectStatus.COMMITTED,
        authority_status=_k.AuthorityStatus.CURRENT,
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=ValidateAndRenewRegistrationResponsePayload(
            action="renew",
            machine_name=_MACH,
            registration_gen=_GEN_1,
            registration_revision=_k.Revision(1),
            eligible=True,
        ),
    )
    coord._on_renewal(stale_ren_ev, 10.0)  # noqa: SLF001
    assert old_bk not in coord._rhealth  # noqa: SLF001
    assert coord._renewed == []  # noqa: SLF001

    # Even if stale entries somehow exist outside _roster, _sync_roster prunes them independently.
    coord._snaps[old_bk] = _SnapTrack()  # noqa: SLF001
    coord._rhealth[old_bk] = RegistrationRenewalHealth(old_bk)  # noqa: SLF001
    assert old_bk not in coord._roster  # noqa: SLF001
    coord._sync_roster()  # noqa: SLF001
    assert old_bk not in coord._snaps  # noqa: SLF001
    assert old_bk not in coord._rhealth  # noqa: SLF001
    assert live_bk in coord._snaps and live_bk in coord._rhealth  # noqa: SLF001


# ---------------------------------------------------------------------------
# R5: Registry revision advance while BEGIN_PREEMPTIBLE_LEASE is pending
# ---------------------------------------------------------------------------


def test_r5_late_begin_completion_reconciled_to_stop_and_release_only() -> None:
    idle_id = IdleInstanceId("idle-late-r5")
    commit_key = IdleCommitKey(idle_id)
    op_id = _k.OperationId("op-begin-r5")

    empty_slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(1),
        demand_revision=_k.Revision(0),
        lease=None,
        retry_receipt=None,
    )
    empty_obs = PreemptibleLeaseObservation(
        present=True,
        valid=True,
        slot=empty_slot,
        reason=None,
        matches_bound_generation=True,
    )

    ctrl = IdleController.__new__(IdleController)
    ctrl._rid = _RID  # noqa: SLF001
    ctrl._rgen = 1  # noqa: SLF001
    ctrl._iid = _INST  # noqa: SLF001
    ctrl._epoch = _k.Epoch(1)  # noqa: SLF001
    ctrl._reg_rev = _k.Revision(1)  # noqa: SLF001
    ctrl._acfg_rev = _k.Revision(1)  # noqa: SLF001
    ctrl._mode = "daemon"  # noqa: SLF001
    ctrl._mono = lambda: 100.0  # noqa: SLF001
    ctrl._wall = lambda: 1_700_000_000.0  # noqa: SLF001
    ctrl._last_mono = 100.0  # noqa: SLF001
    ctrl._orphans = []  # noqa: SLF001
    ctrl._cold_done = True  # noqa: SLF001
    ctrl._pend = (op_id, commit_key)  # noqa: SLF001
    ctrl._retiring_pend = None  # noqa: SLF001
    ctrl._run = SimpleNamespace(  # noqa: SLF001
        idle_id=idle_id,
        rev=_k.Revision(1),
        lease=None,
        prep=object(),
        proc=None,
        ready_pi=None,
        ready_fd=None,
        go_gate=None,
        cfg=object(),
    )
    ctrl._idle_since = 95.0  # noqa: SLF001
    ctrl._retry_mono = None  # noqa: SLF001
    ctrl._retry_utc = None  # noqa: SLF001
    ctrl._blocked = None  # noqa: SLF001
    ctrl._last_retry = None  # noqa: SLF001
    ctrl._ddetail = None  # noqa: SLF001
    ctrl._writer = None  # noqa: SLF001
    ctrl._last_reset = None  # noqa: SLF001
    ctrl._last_stop = None  # noqa: SLF001
    ctrl._fails = 0  # noqa: SLF001
    ctrl._last_exit = None  # noqa: SLF001
    ctrl._seq = 0  # noqa: SLF001
    ctrl._phase = "preparing"  # noqa: SLF001
    ctrl._reason = "preparing"  # noqa: SLF001
    ctrl._drev = _k.Revision(0)  # noqa: SLF001
    ctrl._ledger = SimpleNamespace(observe_preemptible_lease_readonly=lambda: empty_obs)  # noqa: SLF001
    ctrl.close = lambda: None  # type: ignore[method-assign]
    ctrl._publish = lambda *_a, **_kw: None  # type: ignore[method-assign]  # noqa: SLF001

    # Registry revision advances before the lane persists the PREPARING lease.
    st_after_rev = ctrl.tick(
        training_signal="quiet",
        config=None,
        gpu_probe=None,
        registry_revision=_k.Revision(2),
        now_mono=101.0,
    )
    assert ctrl._run is None  # noqa: SLF001
    assert ctrl._pend is None  # noqa: SLF001
    assert ctrl._retiring_pend == (op_id, commit_key, _INST, _k.Epoch(1), _k.Revision(1))  # noqa: SLF001
    assert ctrl.has_pending_commit() is True
    assert st_after_rev.phase == "waiting"
    assert st_after_rev.reason == "preparing"

    # Now the previously admitted BEGIN completes and persists a PREPARING lease.
    late_lease = PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=idle_id,
        owner_instance_id=_INST,
        owner_identity=LeaseOwnerIdentity(
            host_id=_HOST.value,
            boot_id=_BOOT,
            pid_ns=1,
            pid=1234,
            start_ticks=10,
        ),
        phase="PREPARING",
        created_at=_UTC,
        updated_at=_UTC,
        resolved_gpu_ids=(0,),
        idle_config_revision=_k.Revision(1),
        agent_config_revision=_k.Revision(1),
        gpu_policy_revision=_k.Revision(1),
        gpu_policy_fingerprint=_k.Digest("3" * 64),
        demand_revision_at_prepare=_k.Revision(0),
        handoff_membership_rev=0,
        config_digest=_k.Digest("4" * 64),
        stop_timeout_seconds=10.0,
        process_identity=None,
        command_started_at=None,
        command_witness_digest=None,
        stop=None,
    )
    late_slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(2),
        demand_revision=_k.Revision(0),
        lease=late_lease,
        retry_receipt=None,
    )
    comp = LocalCommitCompletion(
        op_id=op_id,
        commit_key=commit_key,
        kind=LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE,
        expected_rev=_k.ExpectedRevision(_k.Revision(1)),
        binding_key=None,
        owner_instance_id=_INST,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        outcome="committed",
        new_rev=_k.Revision(2),
        payload=PreemptiblePrepareCommitted(slot=late_slot),
    )
    assert ctrl.ingest_completion(comp) is True
    assert ctrl._retiring_pend is None  # noqa: SLF001
    assert ctrl._run is not None  # noqa: SLF001
    assert ctrl._run.idle_id == idle_id  # noqa: SLF001
    assert ctrl._run.stopping is True  # noqa: SLF001
    assert ctrl._run.stopped_by_controller is True  # noqa: SLF001
    assert ctrl._run.sealed is True  # noqa: SLF001
    assert ctrl._run.cfg is None  # noqa: SLF001 — never launches obsolete run!
    assert ctrl._run.stop_reason is not None and ctrl._run.stop_reason.code == "generation_changed"  # noqa: SLF001

    # Drive the late-persisted PREPARING lease through actual tick() -> STOP -> RELEASE without launching.
    submitted_ops: list[Any] = []
    spawned = False

    def _forbid_spawn(*_a: Any, **_kw: Any) -> None:
        nonlocal spawned
        spawned = True
        raise AssertionError("obsolete run must never be launched")

    ctrl._caps = frozenset()  # noqa: SLF001
    ctrl._boot_id = _BOOT  # noqa: SLF001
    ctrl._bbase = 1.0  # noqa: SLF001
    ctrl._bmax = 10.0  # noqa: SLF001
    ctrl._store = DurableStore()  # noqa: SLF001
    ctrl._spawn = _forbid_spawn  # type: ignore[method-assign]  # noqa: SLF001
    ctrl._paths = SimpleNamespace(  # noqa: SLF001
        idle_job_exit_receipt_file=lambda _iid: Path("/nonexistent/exit.json"),
        idle_job_instances_dir=Path("/nonexistent/instances"),
    )
    ctrl._lane = SimpleNamespace(  # noqa: SLF001
        submit=lambda *_a, op=None, **_kw: (submitted_ops.append(op), True)[1]
    )
    st_stop = ctrl.tick(
        training_signal="quiet",
        config=None,
        gpu_probe=None,
        now_mono=101.5,
    )
    assert st_stop.phase == "stopping"
    assert len(submitted_ops) == 1
    assert submitted_ops[0].kind is LocalCommitKind.REQUEST_PREEMPTIBLE_STOP
    assert ctrl._pend is not None  # noqa: SLF001
    stop_op_id, stop_ck = ctrl._pend  # noqa: SLF001

    stopping_lease = PreemptibleLease(
        lease_kind=late_lease.lease_kind,
        idle_instance_id=late_lease.idle_instance_id,
        owner_instance_id=late_lease.owner_instance_id,
        owner_identity=late_lease.owner_identity,
        phase="STOPPING",
        created_at=late_lease.created_at,
        updated_at=_UTC,
        resolved_gpu_ids=late_lease.resolved_gpu_ids,
        idle_config_revision=late_lease.idle_config_revision,
        agent_config_revision=late_lease.agent_config_revision,
        gpu_policy_revision=late_lease.gpu_policy_revision,
        gpu_policy_fingerprint=late_lease.gpu_policy_fingerprint,
        demand_revision_at_prepare=late_lease.demand_revision_at_prepare,
        handoff_membership_rev=late_lease.handoff_membership_rev,
        config_digest=late_lease.config_digest,
        stop_timeout_seconds=late_lease.stop_timeout_seconds,
        process_identity=None,
        command_started_at=None,
        command_witness_digest=None,
        stop=PreemptibleStopRecord(
            reason="generation_changed",
            requester="agent",
            requested_at=_UTC,
            grace_deadline_mono=111.5,
            grace_deadline_boot_id=_BOOT,
            origin_phase="PREPARING",
        ),
    )
    stopping_slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(3),
        demand_revision=_k.Revision(0),
        lease=stopping_lease,
        retry_receipt=None,
    )
    assert ctrl.ingest_completion(
        LocalCommitCompletion(
            op_id=stop_op_id,
            commit_key=stop_ck,
            kind=LocalCommitKind.REQUEST_PREEMPTIBLE_STOP,
            expected_rev=_k.ExpectedRevision(_k.Revision(2)),
            binding_key=None,
            owner_instance_id=_INST,
            executor_epoch=_k.Epoch(1),
            registry_revision=_k.Revision(2),
            outcome="committed",
            new_rev=_k.Revision(3),
            payload=PreemptibleTransitionCommitted(operation="stop", slot=stopping_slot),
        )
    )
    ctrl.tick(training_signal="quiet", config=None, gpu_probe=None, now_mono=101.6)
    assert len(submitted_ops) == 2
    assert submitted_ops[1].kind is LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE
    assert ctrl._pend is not None  # noqa: SLF001
    rel_op_id, rel_ck = ctrl._pend  # noqa: SLF001

    released_slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(4),
        demand_revision=_k.Revision(0),
        lease=None,
        retry_receipt=None,
    )
    assert ctrl.ingest_completion(
        LocalCommitCompletion(
            op_id=rel_op_id,
            commit_key=rel_ck,
            kind=LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE,
            expected_rev=_k.ExpectedRevision(_k.Revision(3)),
            binding_key=None,
            owner_instance_id=_INST,
            executor_epoch=_k.Epoch(1),
            registry_revision=_k.Revision(2),
            outcome="committed",
            new_rev=_k.Revision(4),
            payload=PreemptibleTransitionCommitted(operation="release", slot=released_slot),
        )
    )
    assert spawned is False
    assert ctrl._run is None  # noqa: SLF001
    assert ctrl._pend is None  # noqa: SLF001
    assert ctrl.has_pending_commit() is False

    # Repeated revision bump while _retiring_pend is already set must not overwrite/clear it.
    ctrl._pend = (op_id, commit_key)  # noqa: SLF001
    ctrl._retiring_pend = None  # noqa: SLF001
    ctrl._run = SimpleNamespace(  # noqa: SLF001
        idle_id=idle_id,
        rev=_k.Revision(1),
        lease=None,
        prep=object(),
        proc=None,
        ready_pi=None,
        ready_fd=None,
        go_gate=None,
        cfg=object(),
    )
    # Invalid observation during _reload_slot must still preserve _retiring_pend.
    ctrl._ledger = SimpleNamespace(  # noqa: SLF001
        observe_preemptible_lease_readonly=lambda: PreemptibleLeaseObservation(
            present=False, valid=False, slot=None, reason=None, matches_bound_generation=None
        )
    )
    ctrl.tick(
        training_signal="quiet",
        config=None,
        gpu_probe=None,
        registry_revision=_k.Revision(3),
        now_mono=102.0,
    )
    assert ctrl._retiring_pend == (op_id, commit_key, _INST, _k.Epoch(1), _k.Revision(2))  # noqa: SLF001
    # Subsequent revision bump preserves _retiring_pend.
    ctrl.tick(
        training_signal="quiet",
        config=None,
        gpu_probe=None,
        registry_revision=_k.Revision(4),
        now_mono=103.0,
    )
    assert ctrl._retiring_pend == (op_id, commit_key, _INST, _k.Epoch(1), _k.Revision(2))  # noqa: SLF001
    # Cancelled/busy_yield retiring op clears _retiring_pend without creating _run.
    cancel_comp = LocalCommitCompletion(
        op_id=op_id,
        commit_key=commit_key,
        kind=LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE,
        expected_rev=_k.ExpectedRevision(_k.Revision(1)),
        binding_key=None,
        owner_instance_id=_INST,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(2),
        outcome="busy_yield",
        new_rev=None,
        payload=None,
    )
    assert ctrl.ingest_completion(cancel_comp) is True
    assert ctrl._retiring_pend is None  # noqa: SLF001
    assert ctrl._run is None  # noqa: SLF001
    assert ctrl.has_pending_commit() is False


# ---------------------------------------------------------------------------
# R6: Failed / unverified / dropped scheduler observation invalidates borrow proof
# ---------------------------------------------------------------------------


def test_r6_unverified_and_dropped_scheduler_observation_denies_borrow() -> None:
    b = _binding("proj-r6")
    bk = BindingKey(b.runtime_id, b.project_id, b.binding_generation)
    st = _make_state(b)
    ws = WorkingSetManager(state=st)
    entry = st.bindings[bk]
    entry.scope_vector_digest = _DIG_1
    entry.primary_emptiness_proof = PrimaryEmptinessProof(
        binding_key=bk,
        registry_revision=st.registry_revision,  # type: ignore[arg-type]
        local_wake_turn=st.local_wake_turn,
        scope_vector_digest=_DIG_1,
        lane=_k.Lane.GPU,
        observed_mono=1.0,
    )
    entry.lane_states[QuiescenceLane.SCHEDULER] = LaneQuiescence(state="quiescent", updated_mono=1.0)

    coord = DispatchCoordinator.__new__(DispatchCoordinator)
    coord._st = st  # noqa: SLF001
    assert coord.can_admit_borrow(_k.Lane.GPU) is True

    # Direct working_set unknown mark invalidates proof and digest.
    ws.mark_lane_state(b.project_id, QuiescenceLane.SCHEDULER, "unknown", now_mono=2.0)
    assert entry.primary_emptiness_proof is None
    assert entry.scope_vector_digest is None
    assert coord.can_admit_borrow(_k.Lane.GPU) is False

    # Restore proof and verify UNVERIFIED observation event in reactor clears it too.
    entry.scope_vector_digest = _DIG_1
    entry.primary_emptiness_proof = PrimaryEmptinessProof(
        binding_key=bk,
        registry_revision=st.registry_revision,  # type: ignore[arg-type]
        local_wake_turn=st.local_wake_turn,
        scope_vector_digest=_DIG_1,
        lane=_k.Lane.GPU,
        observed_mono=3.0,
    )
    assert coord.can_admit_borrow(_k.Lane.GPU) is True

    reactor = AgentReactor.__new__(AgentReactor)
    reactor._state = st  # noqa: SLF001
    reactor._working_set = ws  # noqa: SLF001
    reactor._pending_cold_probes = {bk: _k.RequestId("req-probe-r6")}  # noqa: SLF001
    reactor._obs_req_lanes = {}  # noqa: SLF001
    reactor._obs_req_scopes = {}  # noqa: SLF001
    reactor._obs_continuations = {}  # noqa: SLF001
    reactor._cand_unverified_backoff = {}  # noqa: SLF001
    reactor._cand_yield_for_adv = set()  # noqa: SLF001
    reactor._obs_fail_count = {}  # noqa: SLF001
    reactor._obs_backoff_until = {}  # noqa: SLF001
    reactor._req_turns = {}  # noqa: SLF001

    unverified_ev = PortEvent(
        request_id=_k.RequestId("req-probe-r6"),
        tx_id=_k.TxId("tx-probe-r6"),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        authority_status=_k.AuthorityStatus.CURRENT,
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=ObserveScopeStateResponsePayload(
            scope_kind="scope_fence",
            verdict=_k.ProofVerdict.UNVERIFIED,
            scope_vector_digest=None,
            quiescent=None,
            has_demand=None,
        ),
    )
    reactor._observe_ws(unverified_ev, 4.0)  # noqa: SLF001
    assert entry.primary_emptiness_proof is None
    assert entry.scope_vector_digest is None
    assert coord.can_admit_borrow(_k.Lane.GPU) is False

    # Verified empty primary_demand observation restores can_admit_borrow() == True!
    reactor._obs_req_lanes[_k.RequestId("req-empty-r6")] = "gpu"  # noqa: SLF001
    reactor._primary_demand = {}  # noqa: SLF001
    reactor._confirmed_primary_demand = {}  # noqa: SLF001
    reactor._clear_binding_scan_state = lambda _bk: None  # type: ignore[method-assign]  # noqa: SLF001
    empty_ev = PortEvent(
        request_id=_k.RequestId("req-empty-r6"),
        tx_id=_k.TxId("tx-empty-r6"),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        authority_status=_k.AuthorityStatus.CURRENT,
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=ObserveScopeStateResponsePayload(
            scope_kind="primary_demand",
            verdict=_k.ProofVerdict.VERIFIED,
            scope_vector_digest=_DIG_1,
            quiescent=False,
            has_demand=False,
        ),
    )
    reactor._observe_ws(empty_ev, 5.0)  # noqa: SLF001
    assert entry.primary_emptiness_proof is not None
    assert entry.scope_vector_digest == _DIG_1
    assert coord.can_admit_borrow(_k.Lane.GPU) is True

    # Payloadless failed non-cold OBSERVE_SCOPE_STATE revokes borrow proof too.
    failed_ev = PortEvent(
        request_id=_k.RequestId("req-fail-r6"),
        tx_id=_k.TxId("tx-fail-r6"),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        effect_status=_k.EffectStatus.UNKNOWN,
        authority_status=_k.AuthorityStatus.CURRENT,
        reason=_k.ReasonRef("worker", "io_error"),
        worker_slot=0,
        latency_ms=1.0,
        payload=None,
    )
    reactor._observe_ws(failed_ev, 6.0)  # noqa: SLF001
    assert entry.primary_emptiness_proof is None
    assert entry.scope_vector_digest is None
    assert coord.can_admit_borrow(_k.Lane.GPU) is False


# ---------------------------------------------------------------------------
# R8: Throttled fast-slot update snapshots caller metrics dict immediately
# ---------------------------------------------------------------------------


def test_r8_fast_slot_snapshots_metrics_without_eager_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    progress_file = tmp_path / "progress.json"
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(progress_file))
    monkeypatch.setenv("QEXP_PROGRESS_DETAIL", "1")
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL", "5.0")

    capture_calls = 0
    real_capture = _progress.capture_metrics

    def _counting_capture(*args: Any, **kwargs: Any) -> Any:
        nonlocal capture_calls
        capture_calls += 1
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(_progress, "capture_metrics", _counting_capture)

    rep = _progress._Reporter(progress_file, interval_seconds=5.0, detail=True)  # noqa: SLF001
    assert rep.offer(
        stage="train", current=1, total=10, unit="steps", message=None, metrics={"loss": 1.0}, overall=None
    )
    # Wait for initial frame to flush so _next_due is pushed into the future.
    deadline = time.monotonic() + 3.0
    while not progress_file.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert progress_file.exists()
    calls_before_fast = capture_calls

    # Build a dict with 35 entries (> MAX_METRICS=32), then mutate it right after offer().
    mutable_metrics: dict[str, Any] = {f"m{i}": float(i) for i in range(35)}
    mutable_metrics["m0"] = 0.42
    assert rep.offer(
        stage="train",
        current=2,
        total=10,
        unit="steps",
        message=None,
        metrics=mutable_metrics,
        overall=None,
    )
    # capture_metrics must NOT have run synchronously on the fast-slot accept path.
    assert capture_calls == calls_before_fast

    # Caller reuses and mutates dict immediately after update().
    mutable_metrics["m0"] = 999.0
    mutable_metrics.clear()

    rep.close(timeout=3.0)
    data = json.loads(progress_file.read_text(encoding="utf-8"))
    assert data["activity"]["current"] == 2
    assert data["metrics"]["m0"] == 0.42
    assert len(data["metrics"]) == 32
    assert data["completeness"]["omitted_metrics"] == 3
    assert "metric_limit" in data["completeness"]["reasons"]
    assert capture_calls > calls_before_fast


# ---------------------------------------------------------------------------
# R9: _phase2 prunes _cand_req_caps alongside _cand_req_lanes and _cand_req_roles
# ---------------------------------------------------------------------------


def test_r9_phase2_prunes_cand_req_caps_against_live_request_ids() -> None:
    st = _make_state()
    live_id = _k.RequestId("req-live")
    dead_id = _k.RequestId("req-dead")

    reactor = AgentReactor.__new__(AgentReactor)
    reactor._state = st  # noqa: SLF001
    reactor._supervisor = None  # noqa: SLF001
    reactor._live_attempts_loader = None  # noqa: SLF001
    reactor._has_live_attempts = False  # noqa: SLF001
    reactor._req_turns = {live_id: (st.registry_revision, 0), dead_id: (st.registry_revision, 0)}  # noqa: SLF001
    reactor._obs_req_lanes = {}  # noqa: SLF001
    reactor._obs_req_scopes = {}  # noqa: SLF001
    reactor._cand_req_lanes = {live_id: "gpu", dead_id: "gpu"}  # noqa: SLF001
    reactor._cand_req_roles = {live_id: "primary", dead_id: "primary"}  # noqa: SLF001
    reactor._cand_req_caps = {live_id: ((0,), 4), dead_id: ((1,), 2)}  # noqa: SLF001
    reactor._adv_req_gather_maint = {}  # noqa: SLF001
    reactor._pending_cold_probes = {}  # noqa: SLF001
    reactor._periodic_hooks = ()  # noqa: SLF001
    reactor._sync_lanes_and_dormancy = lambda *_a, **_kw: True  # type: ignore[method-assign]  # noqa: SLF001
    reactor._enqueue_cold_probes = lambda *_a, **_kw: None  # type: ignore[method-assign]  # noqa: SLF001
    reactor._stamp_turns = lambda: None  # type: ignore[method-assign]  # noqa: SLF001
    reactor._dispatch = SimpleNamespace(  # noqa: SLF001
        can_observe_candidates=lambda: False,
        renewal_health=lambda _bk: None,
        run_tick=lambda **_kw: SimpleNamespace(errors=()),
        live_port_request_ids=lambda: frozenset({live_id}),
    )

    errs: list[str] = []
    reactor._phase2(10.0, 1_700_000_000.0, errs)  # noqa: SLF001
    assert reactor._cand_req_lanes == {live_id: "gpu"}  # noqa: SLF001
    assert reactor._cand_req_roles == {live_id: "primary"}  # noqa: SLF001
    assert reactor._cand_req_caps == {live_id: ((0,), 4)}  # noqa: SLF001
