"""Regression tests for Round-3 Audit Fix Track R3-C1 (C3-3, C3-6, C3-7, C3-8, C3-9, R3-1/R3-3)."""

from __future__ import annotations

import os
import signal
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.execution import guardian as guardian_mod
from qqtools.plugins.qexp.project.execution_claim import (
    CommitClaimRequest,
    RenewLeaseRequest,
    _validate_clock_observation_for_lease,
)
from qqtools.plugins.qexp.project.group_cell import GroupCellStore
from qqtools.plugins.qexp.project.lease import LeasePolicyStore, read_task_lease
from qqtools.plugins.qexp.project.obligations import OBLIGATION_OUTBOX_PAGE_MAX_ITEMS, ObligationStore
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore, RetireMachineRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import PlacementMode, SubmissionItemInput, SubmissionRequest, TaskPlacement

_RT_A = "a" * 64
_RT_B = "b" * 64
_GEN_A = "0123456789abcdef0123456789abcdef"
_GEN_B = "fedcba9876543210fedcba9876543210"
_BOOT_SAME = "11111111-1111-4111-8111-111111111111"
_HOST_A = "host-a"


def _setup_store(
    tmp_path: Path,
    *,
    machine_name: str = "gpu-a",
    runtime_id: str = _RT_A,
    reg_gen: str = _GEN_A,
    register: bool = True,
    now_fn=None,
) -> tuple[ProjectStore, kernel.VerifiedActor, kernel.VerifiedActor]:
    shared = tmp_path / "shared"
    dstore = storage.DurableStore()
    proj = ProjectStore(
        shared,
        storage=dstore,
        now_fn=now_fn or (lambda: datetime.now(timezone.utc)),
        require_class_a_for_multiwriter=False,
    )
    mach = kernel.MachineName(machine_name)
    rt = kernel.RuntimeId(runtime_id)
    gen = kernel.Incarnation(reg_gen)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=mach)
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=mach,
        runtime_id=rt,
        executor_epoch=kernel.Epoch(1),
        registration_generation=gen,
    )
    proj.initialize_project(actor=cli_actor, project_id=kernel.ProjectId("proj-r3-c1"))
    if register:
        proj.register_machine(
            RegisterMachineRequest(
                machine_name=mach,
                runtime_id=rt,
                shared_root=proj.layout.shared_root,
                host_id=kernel.HostId(_HOST_A),
                registration_generation=gen,
                lease_ttl_seconds=3600.0,
            ),
            actor=cli_actor,
        )
    return proj, cli_actor, agent_actor


def _make_obs(
    obs_id: str,
    observed_at: datetime,
    *,
    mono: float = 100.0,
    boot_id: str = _BOOT_SAME,
    provider: kernel.ClockProviderKind = kernel.ClockProviderKind.CHRONY,
    err: float = 0.010,
    drift: float = 0.0001,
    margin: float = 0.0,
) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=provider,
        observed_at=observed_at,
        monotonic_observed_at=mono,
        boot_id=kernel.BootId(boot_id),
        lower_error_seconds=-err,
        upper_error_seconds=err,
        max_drift_rate=drift,
        provider_margin_seconds=margin,
    )


def _make_item(
    *,
    machines: tuple[str, ...] = ("gpu-a",),
    command: tuple[str, ...] = ("true",),
    lane: kernel.Lane = kernel.Lane.CPU,
    requested_gpus: int = 0,
    requested_cpus: int = 1,
) -> SubmissionItemInput:
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=tuple(kernel.MachineName(m) for m in machines))
    return SubmissionItemInput(
        command=command,
        working_directory="/tmp",
        lane=lane,
        requested_gpus=requested_gpus,
        requested_cpus=requested_cpus,
        placement=placement,
    )


# ---------------------------------------------------------------------------
# C3-3: Aborting first grouped submission restores provisional Group to absent
# ---------------------------------------------------------------------------


def test_c3_3_aborting_first_grouped_submission_removes_provisional_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj, cli_actor, _ = _setup_store(tmp_path)
    mach_b = kernel.MachineName("gpu-b")
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=mach_b,
            runtime_id=kernel.RuntimeId(_RT_B),
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId("host-b"),
            registration_generation=kernel.Incarnation(_GEN_B),
            lease_ttl_seconds=1.0,
            now_utc=datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        actor=cli_actor,
    )
    group_name = kernel.GroupName("grp-first")
    worker_delta = {"gpu-b": {"scheduling_role": "primary", "gpu_limit_gpus": None}}

    req_fail = SubmissionRequest(
        items=(_make_item(machines=("gpu-b",)),),
        target_group=group_name,
        create_group=True,
        worker_delta=worker_delta,
        idempotency_key="c3-3-first-fail",
    )
    prepared = proj.prepare_submission(req_fail, actor=cli_actor)
    groups = GroupCellStore(proj.layout, storage=proj._storage, locks=proj.locks)

    def _retire_b_on_failpoint(stage: str) -> None:
        if stage == "after_group_pending":
            assert groups.read_group(group_name, ensure_durable=True) is not None
            proj.retire_machine(
                RetireMachineRequest(
                    machine_name=mach_b,
                    expected_generation=kernel.Incarnation(_GEN_B),
                    reason="test_abort_group",
                    now_utc=datetime(2025, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
                    now_monotonic=100.0,
                ),
                reclaimer_clock=_make_obs(
                    "obs-ret-b",
                    datetime(2025, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
                    mono=100.0,
                ),
                actor=cli_actor,
            )

    with pytest.raises(kernel.ConflictError) as exc_info:
        proj._services().submission_service.continue_submission(
            prepared.operation_id,
            kernel.ExpectedRevision(prepared.prepared_rev),
            actor=cli_actor,
            failpoint=_retire_b_on_failpoint,
        )
    assert exc_info.value.code == "unregistered_target_machine"

    # Provisional empty Group cell must be restored to logically absent.
    assert groups.read_group(group_name, ensure_durable=True) is None
    assert not proj.layout.group_dir(group_name).exists()

    # Re-register gpu-b and retry original grouped submission with fresh idempotency key.
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=mach_b,
            runtime_id=kernel.RuntimeId(_RT_B),
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId("host-b"),
            registration_generation=kernel.Incarnation("1234567890abcdef1234567890abcdef"),
            lease_ttl_seconds=3600.0,
        ),
        actor=cli_actor,
    )
    req_retry = SubmissionRequest(
        items=(_make_item(machines=("gpu-b",)),),
        target_group=group_name,
        create_group=True,
        worker_delta=worker_delta,
        idempotency_key="c3-3-retry-ok",
    )
    prepared_retry = proj.prepare_submission(req_retry, actor=cli_actor)
    outcome = proj.continue_submission(
        prepared_retry.operation_id,
        kernel.ExpectedRevision(prepared_retry.prepared_rev),
        actor=cli_actor,
    )
    assert outcome.manifest.state == "COMMITTED"
    grp = groups.read_group(group_name, ensure_durable=True)
    assert grp is not None
    assert "gpu-b" in grp.worker_set


# ---------------------------------------------------------------------------
# C3-6: Retirement rejects stale clock observation & refreshes in-lock clock
# ---------------------------------------------------------------------------


def test_c3_6_validate_reclaimer_clock_rejects_max_age_exceeded() -> None:
    policy = kernel.LeasePolicy(
        ttl_seconds=60,
        max_clock_skew_seconds=5.0,
        clock_observation_max_age_seconds=30.0,
        clock_provider_priority=(kernel.ClockProviderKind.CHRONY,),
        clock_provider_margin_seconds=0.1,
    )
    now_dt = datetime(2025, 1, 1, 0, 1, 0, tzinfo=timezone.utc)
    obs = _make_obs("obs-old", now_dt - timedelta(seconds=31), mono=100.0, err=0.01, drift=1e-6)
    with pytest.raises(kernel.ConflictError) as exc_info:
        RegistrationStore._validate_reclaimer_clock_against_policy(obs, 131.0, policy)
    assert exc_info.value.code == "reclaimer_clock_unhealthy"


def test_c3_6_retire_machine_refreshes_live_clock_after_inventory_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj, cli_actor, _ = _setup_store(tmp_path)
    # Re-register gpu-a with a short already-expired lease using real past UTC.
    past = datetime.now(timezone.utc) - timedelta(hours=2)
    proj.retire_machine(
        RetireMachineRequest(
            machine_name=kernel.MachineName("gpu-a"),
            expected_generation=kernel.Incarnation(_GEN_A),
            reason="test_reregister",
            now_utc=datetime.now(timezone.utc) + timedelta(hours=2),
            now_monotonic=100.0,
        ),
        reclaimer_clock=_make_obs("obs-init-ret", datetime.now(timezone.utc), mono=100.0),
        actor=cli_actor,
    )
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("gpu-a"),
            runtime_id=kernel.RuntimeId(_RT_A),
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId(_HOST_A),
            registration_generation=kernel.Incarnation(_GEN_B),
            lease_ttl_seconds=1.0,
            now_utc=past,
        ),
        actor=cli_actor,
    )

    real_mono = time.monotonic
    mono_calls = {"n": 0}
    base_mono = real_mono()

    def _fake_monotonic() -> float:
        mono_calls["n"] += 1
        # Pre-lock check sees fresh observation; post-inventory check sees expired age (> 30s).
        return base_mono if mono_calls["n"] == 1 else base_mono + 60.0

    monkeypatch.setattr("qqtools.plugins.qexp.project.registration.time.monotonic", _fake_monotonic)
    obs = _make_obs("obs-live-stale", datetime.now(timezone.utc), mono=base_mono, err=0.01, drift=1e-6)
    with pytest.raises(kernel.ConflictError) as exc_info:
        proj.retire_machine(
            RetireMachineRequest(
                machine_name=kernel.MachineName("gpu-a"),
                expected_generation=kernel.Incarnation(_GEN_B),
                reason="test_stale_live",
            ),
            reclaimer_clock=obs,
            actor=cli_actor,
        )
    assert exc_info.value.code == "reclaimer_clock_unhealthy"
    assert mono_calls["n"] >= 2


# ---------------------------------------------------------------------------
# C3-7: Claim clock validation enforces policy provider and margin
# ---------------------------------------------------------------------------


def test_c3_7_validate_clock_for_lease_enforces_provider_and_policy_margin() -> None:
    now_dt = datetime(2025, 1, 1, 0, 0, 5, tzinfo=timezone.utc)
    policy = kernel.LeasePolicy(
        ttl_seconds=60,
        max_clock_skew_seconds=2.0,
        clock_observation_max_age_seconds=30.0,
        clock_provider_priority=(kernel.ClockProviderKind.LINUX_ADJTIMEX,),
        clock_provider_margin_seconds=2.5,
    )
    disallowed_obs = _make_obs("obs-chrony", now_dt - timedelta(seconds=1), mono=100.0, err=0.01, margin=0.0)
    reason, bound = _validate_clock_observation_for_lease(
        disallowed_obs,
        policy,
        now_dt=now_dt,
        now_monotonic=101.0,
        current_boot_id=_BOOT_SAME,
    )
    assert bound is None
    assert reason is not None
    assert reason.code == "clock_provider_disallowed"

    # Allowed provider, small obs margin, but updated policy margin pushes bound > max_clock_skew_seconds.
    allowed_obs = _make_obs(
        "obs-adjtimex",
        now_dt - timedelta(seconds=1),
        mono=100.0,
        provider=kernel.ClockProviderKind.LINUX_ADJTIMEX,
        err=0.01,
        margin=0.05,
    )
    reason2, bound2 = _validate_clock_observation_for_lease(
        allowed_obs,
        policy,
        now_dt=now_dt,
        now_monotonic=101.0,
        current_boot_id=_BOOT_SAME,
    )
    assert bound2 is None
    assert reason2 is not None
    assert reason2.code == "clock_bound_exceeds_policy"


# ---------------------------------------------------------------------------
# C3-8: Renewal rechecks deadline and observation freshness inside before_replace
# ---------------------------------------------------------------------------


def test_c3_8_renew_lease_rejects_expired_in_before_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    clock_state = {"now": t0}
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: clock_state["now"])

    LeasePolicyStore(proj.layout, storage=proj._storage, locks=proj._locks).update_lease_policy(
        lambda _cur: kernel.LeasePolicy(
            ttl_seconds=60,
            max_clock_skew_seconds=5.0,
            clock_observation_max_age_seconds=30.0,
            clock_provider_priority=(kernel.ClockProviderKind.CHRONY,),
            clock_provider_margin_seconds=0.1,
        )
    )
    prepared = proj.prepare_submission(
        SubmissionRequest(
            items=(_make_item(),),
            idempotency_key="c3-8-renew-sub",
        ),
        actor=cli_actor,
    )
    sub_out = proj.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli_actor,
    )
    task_id = sub_out.task_ids[0]
    obs0 = _make_obs("obs-claim", t0, mono=100.0, err=0.01, drift=0.0)
    claim_out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx_claim_renew_1"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c3_8"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs0,
            lease_ttl_seconds=60.0,
            updated_at=t0,
            now_monotonic=100.0,
        ),
        actor=agent_actor,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None

    # Renew starts just before deadline, then stalls across deadline before atomic replace.
    clock_state["now"] = t0 + timedelta(seconds=55)
    orig_replace = proj._storage.atomic_replace_json

    def _stalling_replace(path: Path, data: Any, **kwargs: Any) -> Any:
        clock_state["now"] = t0 + timedelta(seconds=61)
        return orig_replace(path, data, **kwargs)

    monkeypatch.setattr(proj._storage, "atomic_replace_json", _stalling_replace)
    obs_renew = _make_obs("obs-renew", t0 + timedelta(seconds=55), mono=155.0, err=0.01, drift=0.0)
    renew_out = proj.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=task_id,
            attempt_id=claim_out.active_claim.attempt_id,
            fencing_token=claim_out.active_claim.fencing_token,
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c3_8"),
            clock_observation=obs_renew,
            lease_ttl_seconds=60.0,
            renewed_at=t0 + timedelta(seconds=55),
            now_monotonic=155.0,
        ),
        actor=agent_actor,
    )
    assert renew_out.status == "rejected"
    assert renew_out.reason is not None
    assert renew_out.reason.code == "lease_expired"

    lease_after = read_task_lease(
        proj.layout,
        storage=proj._storage,
        task_id=task_id,
        fencing_token=claim_out.active_claim.fencing_token,
    )
    assert lease_after is not None
    assert lease_after.lease_seq == 1


# ---------------------------------------------------------------------------
# C3-9: Guardian sets subreaper before final liveness check and avoids Popen
# ---------------------------------------------------------------------------


def test_c3_9_guardian_skips_popen_when_parent_dies_during_subreaper(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    captured_usr1: dict[str, Any] = {}

    def _fake_signal(signum: int, handler: Any) -> Any:
        if signum == signal.SIGUSR1:
            captured_usr1["handler"] = handler
        return signal.SIG_DFL

    def _fake_subreaper() -> None:
        events.append("set_child_subreaper")
        # Simulate runner dying during subreaper setup.
        captured_usr1["handler"](signal.SIGUSR1, None)

    def _fail_if_popen(*_args: Any, **_kwargs: Any) -> Any:
        events.append("popen")
        raise AssertionError("Popen must not be called after parent_dead")

    monkeypatch.setattr(guardian_mod.signal, "signal", _fake_signal)
    monkeypatch.setattr(guardian_mod.signal, "getsignal", lambda _s: signal.SIG_DFL)
    monkeypatch.setattr(guardian_mod.signal, "pthread_sigmask", lambda _h, _s: set())
    monkeypatch.setattr(guardian_mod, "arm_parent_death_signal", lambda _pid, _sig: True)
    monkeypatch.setattr(guardian_mod, "set_child_subreaper", _fake_subreaper)
    monkeypatch.setattr(guardian_mod, "_ensure_session_leader", lambda: os.getpid())
    monkeypatch.setattr(guardian_mod.os, "getppid", lambda: 4242)
    monkeypatch.setattr(guardian_mod.subprocess, "Popen", _fail_if_popen)

    rc = guardian_mod.run_guardian(
        ("echo", "never"),
        expected_runner_pid=4242,
        working_directory="/tmp",
        target_env={"PATH": "/usr/bin:/bin"},
    )
    assert rc == 128 + int(signal.SIGUSR1)
    assert events == ["set_child_subreaper"]


# ---------------------------------------------------------------------------
# R3-1 (store half) & R3-3: Outbox page hint restoration & pending-sync API
# ---------------------------------------------------------------------------


def test_r3_3_select_due_obligation_seeds_page_hint_from_cursor(tmp_path: Path) -> None:
    t0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    proj, cli_actor, _ = _setup_store(tmp_path, now_fn=lambda: t0)
    ob_store = ObligationStore(proj.layout, storage=proj._storage, locks=proj._locks)

    # Create enough obligations to span multiple pages (> 1 page).
    total = OBLIGATION_OUTBOX_PAGE_MAX_ITEMS + 3
    target_id = kernel.OperationId(f"ob-r3-{total - 1:04d}")
    for i in range(total):
        ob_id = kernel.OperationId(f"ob-r3-{i:04d}")
        is_target = ob_id == target_id
        ob_store.enqueue_obligation(
            obligation_id=ob_id,
            obligation_kind="submission_finalize",
            target_id=f"tgt-{i}",
            tx_id=kernel.TxId(f"tx-enq-r3-{i:04d}"),
            actor=cli_actor,
            due_at=t0 if is_target else (t0 + timedelta(hours=1)),
            created_at=t0,
            payload={"manifest_id": f"m-{i}"},
        )

    sel1 = ob_store.select_due_obligation(now_utc=t0)
    assert sel1.status == "selected"
    assert sel1.record is not None
    assert sel1.record.obligation_id == target_id
    assert sel1.continuation is not None
    assert sel1.continuation.best_slot_pos is not None
    expected_page_pos = sel1.continuation.best_slot_pos[0]
    assert expected_page_pos >= 1

    # Fresh ObligationStore instance has empty _slot_page_hint initially.
    fresh = ObligationStore(proj.layout, storage=proj._storage, locks=proj._locks)
    assert fresh._slot_page_hint == {}
    sel2 = fresh.select_due_obligation(now_utc=t0, cursor=sel1.continuation)
    assert sel2.status == "selected"
    assert sel2.record is not None
    assert sel2.record.obligation_id == target_id
    assert fresh._slot_page_hint.get(target_id.value) == expected_page_pos


def test_c3_3_independent_group_mutation_survives_first_submission_abort(tmp_path: Path) -> None:
    proj, cli_actor, _ = _setup_store(tmp_path)
    mach_b = kernel.MachineName("gpu-b")
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=mach_b,
            runtime_id=kernel.RuntimeId(_RT_B),
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId("host-b"),
            registration_generation=kernel.Incarnation(_GEN_B),
            lease_ttl_seconds=1.0,
            now_utc=datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        ),
        actor=cli_actor,
    )
    group_name = kernel.GroupName("grp-indep")
    req_fail = SubmissionRequest(
        items=(_make_item(machines=("gpu-b",)),),
        target_group=group_name,
        create_group=True,
        worker_delta={"gpu-b": {"scheduling_role": "primary", "gpu_limit_gpus": None}},
        idempotency_key="c3-3-indep-fail",
    )
    prepared = proj.prepare_submission(req_fail, actor=cli_actor)
    groups = GroupCellStore(proj.layout, storage=proj._storage, locks=proj.locks)

    def _mutate_and_retire(stage: str) -> None:
        if stage == "after_group_pending":
            cur = groups.read_group(group_name, ensure_durable=True)
            assert cur is not None and cur.rev.value == 1
            # Independently bump Group rev to 2 (e.g. concurrent update_group_config).
            payload = groups.prepare_group_write(
                group_name=group_name,
                tx_id=kernel.TxId("tx_indep_cfg_1"),
                dispatch_state=cur.dispatch_state,
                dispatch_epoch=cur.dispatch_epoch,
                worker_set_epoch=cur.worker_set_epoch,
                next_seq=cur.next_seq,
                pending_submission=cur.pending_submission,
                member_intervals_hot=cur.member_intervals_hot,
                intervals_root=cur.intervals_root,
                worker_set=cur.worker_set,
                cancellation_barriers=cur.cancellation_barriers,
                completed_high_watermark=cur.completed_high_watermark,
                observation_policy=cur.observation_policy,
                updated_at="2025-01-01T00:05:00Z",
                actor=cli_actor,
                mutation_fence=None,
            )
            cell = groups.cell(group_name)
            with proj.locks.shared(proj.locks.schema_key()), proj.locks.exclusive(proj.locks.group_key(group_name)):
                cell.cas_publish(
                    cur.rev.value,
                    payload,
                    tx_id="tx_indep_cfg_1",
                    commit_nonce="0" * 32,
                    causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                        head_rev, cur.rev.value + 1, nonce
                    ),
                    expected_incarnation=cur.cell_incarnation.value,
                )
            proj.retire_machine(
                RetireMachineRequest(
                    machine_name=mach_b,
                    expected_generation=kernel.Incarnation(_GEN_B),
                    reason="test_indep_abort",
                    now_utc=datetime(2025, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
                    now_monotonic=100.0,
                ),
                reclaimer_clock=_make_obs(
                    "obs-ret-indep",
                    datetime(2025, 1, 1, 1, 0, 0, tzinfo=timezone.utc),
                    mono=100.0,
                ),
                actor=cli_actor,
            )

    with pytest.raises(kernel.ConflictError) as exc_info:
        proj._services().submission_service.continue_submission(
            prepared.operation_id,
            kernel.ExpectedRevision(prepared.prepared_rev),
            actor=cli_actor,
            failpoint=_mutate_and_retire,
        )
    assert exc_info.value.code == "unregistered_target_machine"
    # Group had an independent rev bump (rev=2), so it must NOT be deleted.
    surviving = groups.read_group(group_name, ensure_durable=True)
    assert surviving is not None
    assert surviving.pending_submission is None
    assert surviving.rev.value >= 3


def test_r3_3_indexed_outbox_stream_to_commit_hint_translation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    proj, cli_actor, _ = _setup_store(tmp_path, now_fn=lambda: t0)
    ob_store = ObligationStore(proj.layout, storage=proj._storage, locks=proj._locks)

    from qqtools.plugins.qexp.project.obligations import (
        ObligationOutboxIndexRef,
        ObligationOutboxPage,
        ObligationOutboxPageRef,
        ObligationOutboxSlot,
        ObligationOutboxSnapshot,
    )

    def _ref(idx: int) -> ObligationOutboxPageRef:
        return ObligationOutboxPageRef(
            page_index=idx,
            ref=f"pages/p{idx:03d}.json",
            slot_count=1,
            min_due_at="2025-01-01T00:00:00Z",
            digest=kernel.Digest(f"{idx:064x}"),
        )

    # Newest chunk has refs [2, 3]; oldest chunk has refs [0, 1].
    ref_map = {
        "pages/idx_newest.json": ((_ref(2), _ref(3)), ("pages/idx_oldest.json", "b" * 64)),
        "pages/idx_oldest.json": ((_ref(0), _ref(1)), None),
    }
    outbox = ObligationOutboxSnapshot(
        rev=kernel.Revision(5),
        cell_incarnation=kernel.Incarnation(_GEN_A),
        queue_epoch=kernel.Incarnation(_GEN_A),
        selection_revision=kernel.Revision(1),
        active_slot_count=4,
        next_slot_position=5,
        page_count=4,
        pages=(),
        pages_index_ref=ObligationOutboxIndexRef(
            ref="pages/idx_newest.json",
            digest=kernel.Digest("a" * 64),
            page_count=4,
        ),
    )
    monkeypatch.setattr(
        ob_store,
        "_read_index_page_unlocked",
        lambda page_ref, **_kw: ref_map[page_ref],
    )

    # Record real stream-order hints via select_due_obligation() -> _OutboxPageStream.
    # Place due winner at commit index 1 (pages/p001.json, stream pos 3) so a fallback scan from 0 fails!
    pages_by_ref: dict[str, ObligationOutboxPage] = {}
    for idx in range(4):
        due = "2025-01-01T00:00:00Z" if idx == 1 else "2025-01-01T01:00:00Z"
        slot = ObligationOutboxSlot(
            slot_position=idx + 1,
            obligation_id=kernel.OperationId(f"ob-idx-{idx}"),
            obligation_kind="submission_finalize",
            target_id=f"t-{idx}",
            generation=kernel.Generation(1),
            state="PENDING",
            due_at=due,
            draining_eligible=False,
            idle_blocking=True,
        )
        pages_by_ref[f"pages/p{idx:03d}.json"] = ObligationOutboxPage(page_index=idx, items=(slot,))

    from qqtools.plugins.qexp.project.obligations import ObligationRecord

    win_rec = ObligationRecord(
        rev=kernel.Revision(1),
        cell_incarnation=kernel.Incarnation(_GEN_A),
        obligation_id=kernel.OperationId("ob-idx-1"),
        obligation_kind="submission_finalize",
        target_id="t-1",
        generation=kernel.Generation(1),
        state="PENDING",
        phase="init",
        cursor={},
        cursor_digest=kernel.Digest(storage.canonical_json_digest({})),
        progress_rev=kernel.Revision(1),
        due_at="2025-01-01T00:00:00Z",
        retry_count=0,
        payload={"manifest_id": "m-1"},
        draining_eligible=False,
        idle_blocking=True,
        retirement_proof=None,
        updated_at="2025-01-01T00:00:00Z",
        created_at="2025-01-01T00:00:00Z",
        schema_format=7,
    )
    monkeypatch.setattr(ob_store, "_read_outbox_unlocked", lambda **_kw: outbox)
    monkeypatch.setattr(ob_store, "_read_pending_sync_unlocked", lambda **_kw: None)
    monkeypatch.setattr(ob_store, "_read_page_unlocked", lambda ref, **_kw: pages_by_ref[ref])
    monkeypatch.setattr(ob_store, "_read_item_unlocked", lambda _oid, **_kw: win_rec)

    sel = ob_store.select_due_obligation(now_utc=t0)
    assert sel.status == "selected"
    assert sel.record is not None and sel.record.obligation_id.value == "ob-idx-1"
    assert sel.continuation is not None and sel.continuation.best_slot_pos == (3, 0)
    # Raw stream pos 3 must NEVER be written to _slot_page_hint for an indexed outbox.
    assert "ob-idx-1" not in ob_store._slot_page_hint
    assert ob_store._slot_stream_page_hint["ob-idx-1"] == 3

    # Fresh ObligationStore resuming from sel.continuation translates stream pos 3 -> commit index 1
    # and loads ONLY pages/p001.json during _plan_cow_page_refs()!
    fresh = ObligationStore(proj.layout, storage=proj._storage, locks=proj._locks)
    read_refs: list[str] = []

    def _track_page_read(ref: str, **_kw: Any) -> ObligationOutboxPage:
        read_refs.append(ref)
        return pages_by_ref[ref]

    monkeypatch.setattr(fresh, "_read_outbox_unlocked", lambda **_kw: outbox)
    monkeypatch.setattr(fresh, "_read_pending_sync_unlocked", lambda **_kw: None)
    monkeypatch.setattr(fresh, "_read_index_page_unlocked", lambda page_ref, **_kw: ref_map[page_ref])
    monkeypatch.setattr(fresh, "_read_page_unlocked", _track_page_read)
    monkeypatch.setattr(fresh, "_read_item_unlocked", lambda _oid, **_kw: win_rec)

    sel2 = fresh.select_due_obligation(now_utc=t0, cursor=sel.continuation)
    assert sel2.status == "selected"
    assert fresh._slot_page_hint == {}
    assert fresh._slot_stream_page_hint["ob-idx-1"] == 3
    read_refs.clear()
    ordered_refs = fresh._read_outbox_page_refs_unlocked(outbox, ensure_durable=False)
    assert [r.page_index for r in ordered_refs] == [0, 1, 2, 3]
    assert fresh._stream_to_commit_pos == (2, 3, 0, 1)
    plan = fresh._plan_cow_page_refs(outbox, ordered_refs, win_rec, is_terminal=False, next_slot_position=5)
    assert plan is not None
    assert read_refs == ["pages/p001.json"]


def test_r3_1_reconcile_pending_sync_accepts_budget_and_fence(tmp_path: Path) -> None:
    t0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    proj, cli_actor, _ = _setup_store(tmp_path, now_fn=lambda: t0)
    fence_checks = {"count": 0}

    def _check_fence() -> None:
        fence_checks["count"] += 1

    fence = storage.MutationFence(root=proj.layout.shared_root, before_write=_check_fence)
    budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(operations_limit=64, bytes_limit=262144),
        clock_ns=time.monotonic_ns,
    )
    # Clean outbox returns False via public ProjectStore facade.
    assert proj.reconcile_pending_sync(actor=cli_actor, budget=budget, fence=fence) is False
    assert fence_checks["count"] >= 1

    # Simulate an interrupted enqueue leaving pending-sync.json behind on disk.
    ob_store = ObligationStore(proj.layout, storage=proj._storage, locks=proj._locks)
    ob_id = kernel.OperationId("ob-r3-pending-1")
    ob_store.enqueue_obligation(
        obligation_id=ob_id,
        obligation_kind="submission_finalize",
        target_id="tgt-pending",
        tx_id=kernel.TxId("tx-enq-pending-1"),
        actor=cli_actor,
        due_at=t0,
        created_at=t0,
        payload={"manifest_id": "m-pending"},
    )
    storage.atomic_replace_json(
        proj.layout.obligation_outbox_dir / "pending-sync.json",
        {
            "schema_format": 7,
            "operation": "enqueue",
            "obligation_id": ob_id.value,
            "tx_id": "tx-enq-pending-1",
            "target_item_rev": 1,
            "target_state": "PENDING",
            "updated_at": "2025-01-01T00:00:00Z",
        },
        max_bytes=16384,
    )
    checks_before = fence_checks["count"]
    assert proj.reconcile_pending_sync(actor=cli_actor, budget=budget, fence=fence) is True
    assert fence_checks["count"] > checks_before
    assert not (proj.layout.obligation_outbox_dir / "pending-sync.json").exists()

    # Tiny budget raises public kernel.BudgetExhaustedError (not private _BudgetExhaustedError).
    storage.atomic_replace_json(
        proj.layout.obligation_outbox_dir / "pending-sync.json",
        {
            "schema_format": 7,
            "operation": "enqueue",
            "obligation_id": ob_id.value,
            "tx_id": "tx-enq-pending-2",
            "target_item_rev": 1,
            "target_state": "PENDING",
            "updated_at": "2025-01-01T00:00:00Z",
        },
        max_bytes=16384,
    )
    tiny_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(operations_limit=1, bytes_limit=1),
        clock_ns=time.monotonic_ns,
    )
    with pytest.raises(kernel.BudgetExhaustedError):
        proj.reconcile_pending_sync(actor=cli_actor, budget=tiny_budget, fence=fence)
