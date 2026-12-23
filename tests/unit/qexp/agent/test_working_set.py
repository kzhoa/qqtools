"""Pure unit tests for ``qexp_v2.agent.working_set`` (ZERO subprocess/multiprocessing)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp.agent.state import LaneQuiescence, MachineTimer, QuiescenceLane, ReactorState
from qqtools.plugins.qexp.agent.working_set import (
    ALL_QUIESCENCE_LANES,
    DAEMON_COLD_RESCAN_SECONDS,
    DORMANT_COLD_PROBES_PER_CYCLE,
    ON_DEMAND_COLD_RESCAN_SECONDS,
    IdleExitProof,
    QuiescenceProof,
    TrainingSignal,
    WorkingSetManager,
)
from qqtools.plugins.qexp.execution import ExecutionQuiescenceSummary
from qqtools.plugins.qexp.isolation import BindingKey
from qqtools.plugins.qexp.machine import (
    HandoffFenceSnapshot,
    IdleInstanceId,
    LeaseOwnerIdentity,
    LocalResponsibilityState,
    PreemptibleLease,
    PreemptibleLeaseObservation,
    PreemptibleLeaseSlot,
    ProjectBinding,
)

_WORKING_SET_PATH = Path(__file__).parents[4] / "src/qqtools/plugins/qexp/agent/working_set.py"
_RID = _k.RuntimeId("a" * 64)
_INST = _k.InstanceId("b" * 32)
_HOST = _k.HostId("host-unit-01")
_BOOT = _k.BootId("550e8400-e29b-41d4-a716-446655440000")
_EPOCH = _k.Epoch(7)
_DIGEST_1 = _k.Digest("1" * 64)
_DIGEST_2 = _k.Digest("2" * 64)
_GEN_1 = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d01")
_GEN_2 = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d02")
_MACHINE = _k.MachineName("node-01")
_IDLE_INST = IdleInstanceId("idle-unit-01")
_UTC = "2026-12-21T00:00:00Z"


def _binding(
    name: str,
    *,
    enabled: bool = True,
    gen: _k.Incarnation = _GEN_1,
) -> ProjectBinding:
    return ProjectBinding(
        project_id=_k.ProjectId(name),
        shared_root=f"/shared/{name}",
        machine_name=_MACHINE,
        enabled=enabled,
        binding_generation=gen,
        runtime_id=_RID,
        runtime_root="/var/lib/qexp/runtime",
    )


def _all_quiescent_lanes(now_mono: float = 1.0) -> dict[QuiescenceLane, LaneQuiescence]:
    return {lane: LaneQuiescence(state="quiescent", updated_mono=now_mono) for lane in ALL_QUIESCENCE_LANES}


def _make_dormant(
    mgr: WorkingSetManager,
    name: str,
    *,
    digest: _k.Digest = _DIGEST_1,
    now_mono: float = 0.0,
) -> QuiescenceProof:
    pid = _k.ProjectId(name)
    for lane in ALL_QUIESCENCE_LANES:
        mgr.mark_lane_state(pid, lane, "quiescent", scope_vector_digest=digest, now_mono=now_mono)
    proof = mgr.try_transition_dormant(
        pid,
        local_wake_turn=mgr.local_wake_turn,
        scope_vector_digest=digest,
        outbox_more=False,
        idle_blocking=False,
        now_mono=now_mono,
    )
    assert proof is not None
    return proof


def _clean_exec_summary(**overrides: object) -> ExecutionQuiescenceSummary:
    kwargs: dict[str, object] = {
        "quiescent": True,
        "total_records": 0,
        "hot_count": 0,
        "exit_awaiting_shared_count": 0,
        "shared_settled_count": 0,
        "cleanup_receipt_issued_count": 0,
        "pending_handoff_count": 0,
        "launch_unverifiable_count": 0,
        "state_counts": {},
    }
    kwargs.update(overrides)
    return ExecutionQuiescenceSummary(**kwargs)  # type: ignore[arg-type]


def _clean_exit_kwargs(**overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "cold_census_complete": True,
        "execution_quiescence": _clean_exec_summary(),
        "pending_local_cleanups": (),
        "handoff_snapshot": HandoffFenceSnapshot(membership_rev=1, pending_count=0),
        "in_flight_local_commit_count": 0,
        "port_has_unfinished_work": False,
        "preemptible_lease": None,
        "admission_degraded": False,
        "machine_timers": (),
        "instance_id": _INST,
        "executor_epoch": _EPOCH,
        "expected_registry_revision": _k.Revision(1),
        "expected_local_wake_turn": 0,
        "pending_wake": False,
        "now_mono": 10.0,
    }
    kwargs.update(overrides)
    return kwargs


def _active_lease_obs(phase: str = "RUNNING") -> PreemptibleLeaseObservation:
    owner = LeaseOwnerIdentity(host_id=_HOST.value, boot_id=_BOOT, pid_ns=1, pid=1234, start_ticks=100)
    pi = _k.ProcessIdentity(
        host_id=_HOST,
        boot_id=_BOOT,
        pid_ns=1,
        wrapper_pid=None,
        wrapper_start_ticks=None,
        process_group_id=2345,
        process_group_start_ticks=200,
    )
    lease = PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=_IDLE_INST,
        owner_instance_id=_INST,
        owner_identity=owner,
        phase=phase,  # type: ignore[arg-type]
        created_at=_UTC,
        updated_at=_UTC,
        resolved_gpu_ids=(0,),
        idle_config_revision=_k.Revision(1),
        agent_config_revision=_k.Revision(1),
        gpu_policy_revision=_k.Revision(1),
        gpu_policy_fingerprint=_DIGEST_1,
        demand_revision_at_prepare=_k.Revision(0),
        handoff_membership_rev=0,
        config_digest=_DIGEST_2,
        stop_timeout_seconds=10.0,
        process_identity=None if phase == "PREPARING" else pi,
        command_started_at=_UTC if phase == "RUNNING" else None,
        command_witness_digest=_DIGEST_1 if phase == "RUNNING" else None,
    )
    slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(1),
        demand_revision=_k.Revision(0),
        lease=lease,
        retry_receipt=None,
    )
    return PreemptibleLeaseObservation(present=True, valid=True, slot=slot, reason=None, matches_bound_generation=True)


def _released_lease_obs() -> PreemptibleLeaseObservation:
    slot = PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(2),
        demand_revision=_k.Revision(0),
        lease=None,
        retry_receipt=None,
    )
    return PreemptibleLeaseObservation(present=True, valid=True, slot=slot, reason=None, matches_bound_generation=True)


# ---------------------------------------------------------------------------
# Hygiene & constants
# ---------------------------------------------------------------------------


def test_working_set_has_no_locks_io_or_forbidden_imports() -> None:
    source = _WORKING_SET_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_modules = {"threading", "os", "pathlib", "subprocess", "multiprocessing", "fcntl", "json", "io"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in forbidden_modules
    assert "fmt: skip" not in source
    assert "LockHierarchy" not in source
    assert "QuiescenceProof" not in dir(_k)


def test_constants_match_contract() -> None:
    assert DORMANT_COLD_PROBES_PER_CYCLE == 4
    assert DAEMON_COLD_RESCAN_SECONDS == 5.0
    assert ON_DEMAND_COLD_RESCAN_SECONDS == 60.0


# ---------------------------------------------------------------------------
# QuiescenceProof validation & 4-lane resident -> dormant transition
# ---------------------------------------------------------------------------


def test_quiescence_proof_valid_and_rejects_violations() -> None:
    lanes = _all_quiescent_lanes()
    proof = QuiescenceProof(
        runtime_id=_RID,
        project_id=_k.ProjectId("proj-a"),
        binding_gen=_GEN_1,
        registry_revision=_k.Revision(3),
        local_wake_turn=2,
        scope_vector_digest=_DIGEST_1,
        lane_states=lanes,
        outbox_more=False,
        idle_blocking=False,
        verified_at_mono=4.5,
    )
    assert proof.is_quiescent is True
    bkey = BindingKey(runtime_id=_RID, project_id=_k.ProjectId("proj-a"), binding_gen=_GEN_1)
    assert proof.matches(
        binding_key=bkey,
        registry_revision=_k.Revision(3),
        local_wake_turn=2,
        scope_vector_digest=_DIGEST_1,
    )
    assert not proof.matches(
        binding_key=BindingKey(runtime_id=_RID, project_id=_k.ProjectId("proj-a"), binding_gen=_GEN_2),
        registry_revision=_k.Revision(3),
        local_wake_turn=2,
        scope_vector_digest=_DIGEST_1,
    )

    with pytest.raises(_k.ValidationError, match="outbox_more"):
        QuiescenceProof(
            runtime_id=_RID,
            project_id=_k.ProjectId("proj-a"),
            binding_gen=_GEN_1,
            registry_revision=_k.Revision(3),
            local_wake_turn=2,
            scope_vector_digest=_DIGEST_1,
            lane_states=lanes,
            outbox_more=True,
            idle_blocking=False,
            verified_at_mono=4.5,
        )

    with pytest.raises(_k.ValidationError, match="idle_blocking"):
        QuiescenceProof(
            runtime_id=_RID,
            project_id=_k.ProjectId("proj-a"),
            binding_gen=_GEN_1,
            registry_revision=_k.Revision(3),
            local_wake_turn=2,
            scope_vector_digest=_DIGEST_1,
            lane_states=lanes,
            outbox_more=False,
            idle_blocking=True,
            verified_at_mono=4.5,
        )

    missing_one = dict(lanes)
    del missing_one[QuiescenceLane.PUBLICATION]
    with pytest.raises(_k.ValidationError, match="Missing quiescence lanes"):
        QuiescenceProof(
            runtime_id=_RID,
            project_id=_k.ProjectId("proj-a"),
            binding_gen=_GEN_1,
            registry_revision=_k.Revision(3),
            local_wake_turn=2,
            scope_vector_digest=_DIGEST_1,
            lane_states=missing_one,
            outbox_more=False,
            idle_blocking=False,
            verified_at_mono=4.5,
        )

    active_one = dict(lanes)
    active_one[QuiescenceLane.OBLIGATIONS] = LaneQuiescence(state="active", updated_mono=1.0)
    with pytest.raises(_k.ValidationError) as exc_info:
        QuiescenceProof(
            runtime_id=_RID,
            project_id=_k.ProjectId("proj-a"),
            binding_gen=_GEN_1,
            registry_revision=_k.Revision(3),
            local_wake_turn=2,
            scope_vector_digest=_DIGEST_1,
            lane_states=active_one,
            outbox_more=False,
            idle_blocking=False,
            verified_at_mono=4.5,
        )
    assert exc_info.value.code == "non_quiescent_lanes"


def test_all_four_lanes_and_tail_proof_required_for_dormant_transition() -> None:
    mgr = WorkingSetManager()
    mgr.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(1))
    pid = _k.ProjectId("proj-a")

    # Missing publication lane blocks dormant transition.
    for lane in (QuiescenceLane.SCHEDULER, QuiescenceLane.AUTHORITY, QuiescenceLane.OBLIGATIONS):
        mgr.mark_lane_state(pid, lane, "quiescent", scope_vector_digest=_DIGEST_1, now_mono=1.0)
    assert (
        mgr.try_transition_dormant(
            pid,
            local_wake_turn=0,
            scope_vector_digest=_DIGEST_1,
            outbox_more=False,
            idle_blocking=False,
            now_mono=1.0,
        )
        is None
    )
    assert mgr.resident_count == 1
    assert mgr.dormant_count == 0

    # Any single non-quiescent lane blocks transition.
    mgr.mark_lane_state(pid, QuiescenceLane.PUBLICATION, "active", scope_vector_digest=_DIGEST_1, now_mono=2.0)
    assert (
        mgr.try_transition_dormant(
            pid,
            local_wake_turn=0,
            scope_vector_digest=_DIGEST_1,
            outbox_more=False,
            idle_blocking=False,
            now_mono=2.0,
        )
        is None
    )

    # All 4 lanes quiescent, but outbox_more=True or idle_blocking=True blocks transition.
    mgr.mark_lane_state(pid, QuiescenceLane.PUBLICATION, "quiescent", scope_vector_digest=_DIGEST_1, now_mono=3.0)
    assert (
        mgr.try_transition_dormant(
            pid,
            local_wake_turn=0,
            scope_vector_digest=_DIGEST_1,
            outbox_more=True,
            idle_blocking=False,
            now_mono=3.0,
        )
        is None
    )
    assert (
        mgr.try_transition_dormant(
            pid,
            local_wake_turn=0,
            scope_vector_digest=_DIGEST_1,
            outbox_more=False,
            idle_blocking=True,
            now_mono=3.0,
        )
        is None
    )

    # All 4 lanes quiescent + outbox_more=False + idle_blocking=False succeeds.
    proof = mgr.try_transition_dormant(
        pid,
        local_wake_turn=0,
        scope_vector_digest=_DIGEST_1,
        outbox_more=False,
        idle_blocking=False,
        now_mono=4.0,
    )
    assert isinstance(proof, QuiescenceProof)
    assert mgr.has_valid_proof(pid) is True
    assert mgr.dormant_count == 1
    assert mgr.resident_count == 0


# ---------------------------------------------------------------------------
# Immediate invalidation on wake_turn / registry_revision / binding_gen / digest
# ---------------------------------------------------------------------------


def test_immediate_proof_invalidation_on_authority_changes() -> None:
    mgr = WorkingSetManager()
    b_a = _binding("proj-a", gen=_GEN_1)
    b_b = _binding("proj-b", gen=_GEN_1)
    mgr.sync_registry_bindings([b_a, b_b], registry_revision=_k.Revision(1))
    pid_a, pid_b = _k.ProjectId("proj-a"), _k.ProjectId("proj-b")

    _make_dormant(mgr, "proj-a")
    _make_dormant(mgr, "proj-b")
    assert mgr.dormant_count == 2

    # 1. local_wake_turn advance invalidates stale proofs and wakes targeted/all bindings.
    mgr.invalidate_on_wake_turn(1, project_ids=[pid_a])
    assert mgr.has_valid_proof(pid_a) is False
    assert mgr.has_valid_proof(pid_b) is False
    assert mgr.resident_count == 2

    with pytest.raises(_k.ValidationError) as exc_info:
        mgr.invalidate_on_wake_turn(0)
    assert exc_info.value.code == "wake_turn_regression"

    # Re-establish dormant proofs at wake_turn=1.
    _make_dormant(mgr, "proj-a")
    _make_dormant(mgr, "proj-b")
    assert mgr.dormant_count == 2

    # 2. registry_revision advance invalidates all proofs and wakes bindings.
    mgr.sync_registry_bindings([b_a, b_b], registry_revision=_k.Revision(2))
    assert mgr.has_valid_proof(pid_a) is False
    assert mgr.has_valid_proof(pid_b) is False
    assert mgr.dormant_count == 0

    # 3. binding_gen bump invalidates old proof even at same registry_revision.
    _make_dormant(mgr, "proj-a")
    _make_dormant(mgr, "proj-b")
    old_proof_a = mgr.get_proof(pid_a)
    assert old_proof_a is not None
    b_a_v2 = _binding("proj-a", gen=_GEN_2)
    mgr.sync_registry_bindings([b_a_v2, b_b], registry_revision=_k.Revision(2))
    assert mgr.has_valid_proof(pid_a) is False
    assert mgr.has_valid_proof(pid_b) is True
    assert not old_proof_a.matches(
        binding_key=BindingKey(runtime_id=_RID, project_id=pid_a, binding_gen=_GEN_2),
        registry_revision=_k.Revision(2),
        local_wake_turn=1,
        scope_vector_digest=_DIGEST_1,
    )

    # 4. scope_vector_digest change invalidates proof and wakes binding.
    mgr.mark_lane_state(pid_b, QuiescenceLane.SCHEDULER, "quiescent", scope_vector_digest=_DIGEST_2, now_mono=5.0)
    assert mgr.has_valid_proof(pid_b) is False
    assert mgr.get_binding_state(pid_b).residency == "resident"  # type: ignore[union-attr]

    # 5. enabled -> disabled removes binding from dormant roster and invalidates proof.
    _make_dormant(mgr, "proj-b", digest=_DIGEST_2)
    mgr.sync_registry_bindings([b_a_v2, _binding("proj-b", enabled=False)], registry_revision=_k.Revision(2))
    assert mgr.has_valid_proof(pid_b) is False
    assert mgr.dormant_keys == ()


# ---------------------------------------------------------------------------
# Dormant 4/cycle fair cold-probe rotation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "interval"),
    [("daemon", DAEMON_COLD_RESCAN_SECONDS), ("on_demand", ON_DEMAND_COLD_RESCAN_SECONDS)],
)
def test_dormant_cold_probe_covers_ten_bindings_in_three_cycles(mode: str, interval: float) -> None:
    mgr = WorkingSetManager()
    bindings = [_binding(f"proj-{idx:02d}") for idx in range(10)]
    mgr.sync_registry_bindings(bindings, registry_revision=_k.Revision(1), now_mono=0.0)
    for idx in range(10):
        _make_dormant(mgr, f"proj-{idx:02d}", now_mono=0.0)

    # Not overdue before interval elapses.
    assert mgr.pick_dormant_cold_probes(interval - 0.1, mode=mode) == ()  # type: ignore[arg-type]

    # Exactly ceil(10 / 4) = 3 cycles cover all 10 dormant bindings without starvation.
    seen: list[str] = []
    round_sizes: list[int] = []
    for _ in range(math.ceil(10 / DORMANT_COLD_PROBES_PER_CYCLE)):
        picked = mgr.pick_dormant_cold_probes(interval, mode=mode)  # type: ignore[arg-type]
        round_sizes.append(len(picked))
        seen.extend(key.project_id.value for key in picked)

    assert round_sizes == [4, 4, 2]
    assert len(set(seen)) == 10
    assert set(seen) == {f"proj-{idx:02d}" for idx in range(10)}
    # All 10 have been probed in this window; next immediate call yields empty.
    assert mgr.pick_dormant_cold_probes(interval, mode=mode) == ()  # type: ignore[arg-type]
    assert mgr.cold_probe_count == 10


def test_sync_at_same_revision_preserves_dormant_rotation_cursor() -> None:
    mgr = WorkingSetManager()
    bindings = [_binding(f"proj-{idx:02d}") for idx in range(6)]
    mgr.sync_registry_bindings(bindings, registry_revision=_k.Revision(1))
    for idx in range(6):
        _make_dormant(mgr, f"proj-{idx:02d}", now_mono=0.0)

    first = mgr.pick_dormant_cold_probes(5.0, mode="daemon")
    assert [k.project_id.value for k in first] == ["proj-00", "proj-01", "proj-02", "proj-03"]

    # No-op sync at same registry_revision preserves cursor position.
    mgr.sync_registry_bindings(bindings, registry_revision=_k.Revision(1))
    second = mgr.pick_dormant_cold_probes(5.0, mode="daemon")
    assert [k.project_id.value for k in second] == ["proj-04", "proj-05"]


# ---------------------------------------------------------------------------
# IdleExitProof: all 8 conditions individually + full allow case
# ---------------------------------------------------------------------------


def test_idle_exit_proof_allows_when_all_eight_conditions_pass() -> None:
    mgr = WorkingSetManager()
    mgr.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(1))
    _make_dormant(mgr, "proj-a", now_mono=5.0)

    proof = mgr.collect_idle_exit_proof(
        **_clean_exit_kwargs(preemptible_lease=_released_lease_obs()),  # type: ignore[arg-type]
    )
    assert proof.can_exit is True
    assert proof.blocking_reasons == ()
    assert proof.registry_revision == _k.Revision(1)
    assert proof.local_wake_turn == 0
    assert proof.matches_lifecycle(
        instance_id=_INST,
        registry_revision=_k.Revision(1),
        local_wake_turn=0,
        executor_epoch=_EPOCH,
    )
    assert not proof.matches_lifecycle(
        instance_id=_INST,
        registry_revision=_k.Revision(2),
        local_wake_turn=0,
    )
    assert not proof.matches_lifecycle(
        instance_id=_INST,
        registry_revision=_k.Revision(1),
        local_wake_turn=1,
    )


def test_idle_exit_proof_blocks_on_each_of_eight_conditions() -> None:
    def _ready_mgr() -> WorkingSetManager:
        mgr = WorkingSetManager()
        mgr.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(1))
        _make_dormant(mgr, "proj-a", now_mono=5.0)
        return mgr

    # 1a. cold_census_complete=False
    p1a = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(cold_census_complete=False))  # type: ignore[arg-type]
    assert not p1a.can_exit and not p1a.cold_census_complete

    # 1b. Non-capacity-held and unverifiable execution states block even if quiescent=True was forged.
    for field_name in (
        "exit_awaiting_shared_count",
        "shared_settled_count",
        "cleanup_receipt_issued_count",
        "launch_unverifiable_count",
        "pending_handoff_count",
    ):
        summary = _clean_exec_summary(quiescent=True, **{field_name: 1})
        p1b = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(execution_quiescence=summary))  # type: ignore[arg-type]
        assert not p1b.can_exit and not p1b.cold_census_complete, field_name

    # 1c. Every one of the 10 LocalResponsibilityState entries in state_counts blocks exit.
    for resp_state in LocalResponsibilityState:
        summary = _clean_exec_summary(quiescent=True, state_counts={resp_state.value: 1})
        p1c = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(execution_quiescence=summary))  # type: ignore[arg-type]
        assert not p1c.can_exit and f"responsibility_state:{resp_state.value}" in p1c.blocking_reasons

    # 2. pending_local_cleanups non-empty
    p2 = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(pending_local_cleanups=("c1",)))  # type: ignore[arg-type]
    assert not p2.can_exit and not p2.no_pending_local_cleanups

    # 3. handoff_snapshot pending or missing
    p3a = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(handoff_snapshot=None))  # type: ignore[arg-type]
    assert not p3a.can_exit and not p3a.no_handoff_in_flight
    p3b = _ready_mgr().collect_idle_exit_proof(
        **_clean_exit_kwargs(handoff_snapshot=HandoffFenceSnapshot(membership_rev=2, pending_count=1))  # type: ignore[arg-type]
    )
    assert not p3b.can_exit and not p3b.no_handoff_in_flight

    # 4. in_flight_local_commits > 0 or admission_degraded=True
    p4a = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(in_flight_local_commit_count=1))  # type: ignore[arg-type]
    assert not p4a.can_exit and not p4a.no_in_flight_local_commits
    p4b = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(admission_degraded=True))  # type: ignore[arg-type]
    assert not p4b.can_exit and not p4b.no_in_flight_local_commits

    # 5. port_has_unfinished_work=True
    p5 = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(port_has_unfinished_work=True))  # type: ignore[arg-type]
    assert not p5.can_exit and not p5.no_unfinished_port_work

    # 6. Active/invalid/malformed/unverified/foreign preemptible lease
    for phase in ("PREPARING", "ARMED", "RUNNING"):
        p6 = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(preemptible_lease=_active_lease_obs(phase)))  # type: ignore[arg-type]
        assert not p6.can_exit and not p6.no_active_preemptible_lease
    for bad_obs, expected_reason in (
        (
            PreemptibleLeaseObservation(present=True, valid=False, slot=None, reason=None),
            "preemptible_lease_invalid",
        ),
        (
            PreemptibleLeaseObservation(
                present=True, valid=True, slot=None, reason=None, matches_bound_generation=True
            ),
            "preemptible_lease_missing_slot",
        ),
        (
            PreemptibleLeaseObservation(
                present=True,
                valid=True,
                slot=_released_lease_obs().slot,
                reason=None,
                matches_bound_generation=None,
            ),
            "preemptible_lease_generation_unverified",
        ),
        (
            PreemptibleLeaseObservation(
                present=True,
                valid=True,
                slot=_released_lease_obs().slot,
                reason=None,
                matches_bound_generation=False,
            ),
            "preemptible_lease_generation_unverified",
        ),
        (
            PreemptibleLeaseObservation(
                present=False,
                valid=False,
                slot=None,
                reason=_k.ReasonRef(namespace="machine", code="capacity_uncertain"),
            ),
            "preemptible_lease_invalid",
        ),
        (
            PreemptibleLeaseObservation(
                present=False,
                valid=True,
                slot=None,
                reason=_k.ReasonRef(namespace="machine", code="capacity_uncertain"),
            ),
            "preemptible_lease_uncertain",
        ),
    ):
        p6_bad = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(preemptible_lease=bad_obs))  # type: ignore[arg-type]
        assert not p6_bad.can_exit and not p6_bad.no_active_preemptible_lease
        assert expected_reason in p6_bad.blocking_reasons
    absent_valid = PreemptibleLeaseObservation(present=False, valid=True, slot=None, reason=None)
    p6_absent = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(preemptible_lease=absent_valid))  # type: ignore[arg-type]
    assert p6_absent.can_exit and p6_absent.no_active_preemptible_lease

    # 7a. Enabled binding not dormant
    mgr7a = WorkingSetManager()
    mgr7a.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(1))
    p7a = mgr7a.collect_idle_exit_proof(**_clean_exit_kwargs())  # type: ignore[arg-type]
    assert not p7a.can_exit and not p7a.all_enabled_bindings_quiescent

    # 7b. outbox_more / idle_blocking unconfirmed on dormant binding
    mgr7b = _ready_mgr()
    mgr7b.mark_lane_state(
        _k.ProjectId("proj-a"), QuiescenceLane.OBLIGATIONS, "quiescent", outbox_more=True, idle_blocking=False
    )
    p7b = mgr7b.collect_idle_exit_proof(**_clean_exit_kwargs())  # type: ignore[arg-type]
    assert not p7b.can_exit and not p7b.all_enabled_bindings_quiescent

    mgr7c = _ready_mgr()
    mgr7c.mark_lane_state(
        _k.ProjectId("proj-a"), QuiescenceLane.OBLIGATIONS, "quiescent", outbox_more=False, idle_blocking=True
    )
    p7c = mgr7c.collect_idle_exit_proof(**_clean_exit_kwargs())  # type: ignore[arg-type]
    assert not p7c.can_exit and not p7c.all_enabled_bindings_quiescent

    # 7c. Blocking machine timer
    timer = MachineTimer(name="local_retry", due_mono=20.0, idle_blocking=True)
    p7d = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(machine_timers=(timer,)))  # type: ignore[arg-type]
    assert not p7d.can_exit and not p7d.all_enabled_bindings_quiescent

    # 8. Registry revision drift, wake turn drift, pending wake, and unknown revision
    p8a = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(expected_registry_revision=_k.Revision(2)))  # type: ignore[arg-type]
    assert not p8a.can_exit and not p8a.no_pending_wake_or_registry_drift
    p8b = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(expected_local_wake_turn=1))  # type: ignore[arg-type]
    assert not p8b.can_exit and not p8b.no_pending_wake_or_registry_drift
    p8c = _ready_mgr().collect_idle_exit_proof(**_clean_exit_kwargs(pending_wake=True))  # type: ignore[arg-type]
    assert not p8c.can_exit and not p8c.no_pending_wake_or_registry_drift
    p8d = WorkingSetManager().collect_idle_exit_proof(**_clean_exit_kwargs(expected_registry_revision=None))  # type: ignore[arg-type]
    assert not p8d.can_exit and not p8d.no_pending_wake_or_registry_drift


def test_idle_exit_proof_rejects_inconsistent_can_exit() -> None:
    with pytest.raises(_k.ValidationError) as exc_info:
        IdleExitProof(
            cold_census_complete=True,
            no_pending_local_cleanups=True,
            no_handoff_in_flight=True,
            no_in_flight_local_commits=True,
            no_unfinished_port_work=True,
            no_active_preemptible_lease=True,
            all_enabled_bindings_quiescent=True,
            no_pending_wake_or_registry_drift=True,
            can_exit=True,
            blocking_reasons=("still_blocked",),
        )
    assert exc_info.value.code == "inconsistent_idle_exit_proof"


# ---------------------------------------------------------------------------
# TrainingSignal strict isolation
# ---------------------------------------------------------------------------


def test_training_signal_isolates_maintenance_timeout_and_infeasible_gather() -> None:
    mgr = WorkingSetManager()
    mgr.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(1))
    mgr.mark_lane_state(_k.ProjectId("proj-a"), QuiescenceLane.OBLIGATIONS, "active")
    mgr.mark_lane_state(_k.ProjectId("proj-a"), QuiescenceLane.PUBLICATION, "active")
    mgr.get_binding_state(_k.ProjectId("proj-a")).snapshot_overdue = True  # type: ignore[union-attr]

    sig = mgr.compute_training_signal(
        cold_census_complete=True,
        handoff_snapshot=HandoffFenceSnapshot(membership_rev=0, pending_count=0),
        has_maintenance_obligations=True,
        has_snapshot_timeout=True,
        has_infeasible_gather=True,
        has_publication_pending=True,
        now_mono=12.0,
    )
    assert isinstance(sig, TrainingSignal)
    assert sig.state == "idle"
    assert sig.is_idle and not sig.is_busy and not sig.is_unknown


@pytest.mark.parametrize(
    "busy_override",
    [
        {"capacity_held_count": 1},
        {"handoff_snapshot": HandoffFenceSnapshot(membership_rev=1, pending_count=1)},
        {"has_primary_demand": True},
        {"has_active_borrow_demand": True},
        {"has_trainable_candidates": True},
    ],
)
def test_training_signal_reports_busy_for_real_training_work(busy_override: dict[str, object]) -> None:
    mgr = WorkingSetManager()
    mgr.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(1))
    kwargs: dict[str, object] = {
        "cold_census_complete": False,  # Confirmed busy work wins over unknown.
        "handoff_snapshot": HandoffFenceSnapshot(membership_rev=0, pending_count=0),
    }
    kwargs.update(busy_override)
    sig = mgr.compute_training_signal(**kwargs)  # type: ignore[arg-type]
    assert sig.state == "busy"
    assert sig.is_busy


@pytest.mark.parametrize(
    "unknown_override",
    [
        {"cold_census_complete": False},
        {"registry_converged": False},
        {"handoff_snapshot": None},
        {"gpu_probe_unknown": True},
        {"local_capacity_unknown": True},
        {"admission_degraded": True},
        {"unreconciled_enabled_binding_count": 1},
        {"observation_error": "probe_timeout"},
    ],
)
def test_training_signal_fails_closed_as_unknown(unknown_override: dict[str, object]) -> None:
    mgr = WorkingSetManager()
    mgr.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(1))
    kwargs: dict[str, object] = {
        "cold_census_complete": True,
        "handoff_snapshot": HandoffFenceSnapshot(membership_rev=0, pending_count=0),
    }
    kwargs.update(unknown_override)
    sig = mgr.compute_training_signal(**kwargs)  # type: ignore[arg-type]
    assert sig.state == "unknown"
    assert sig.is_unknown


def test_working_set_shares_reactor_state_without_split_brain() -> None:
    rstate = ReactorState(
        runtime_id=_RID,
        instance_id=_INST,
        startup_sequence=1,
        host_id=_HOST,
        boot_id=_BOOT,
        pid=100,
        start_ticks=200,
        executor_epoch=_EPOCH,
    )
    mgr = WorkingSetManager(state=rstate)
    mgr.sync_registry_bindings([_binding("proj-a")], registry_revision=_k.Revision(4))
    assert rstate.registry_revision == _k.Revision(4)
    assert len(rstate.bindings) == 1
    _make_dormant(mgr, "proj-a", now_mono=2.0)
    assert next(iter(rstate.bindings.values())).residency == "dormant"

    proof = mgr.collect_idle_exit_proof(
        cold_census_complete=True,
        execution_quiescence=_clean_exec_summary(),
        handoff_snapshot=HandoffFenceSnapshot(membership_rev=0, pending_count=0),
        expected_registry_revision=_k.Revision(4),
        expected_local_wake_turn=0,
    )
    assert proof.can_exit is True
    assert proof.instance_id == _INST
    assert proof.executor_epoch == _EPOCH
