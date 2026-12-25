"""Regression tests for R3b store/policy fixes: N01, D04, N04, and D19."""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.commands.machine_ctl import set_project_config
from qqtools.plugins.qexp.kernel import (
    Digest,
    FailClosedError,
    Incarnation,
    LeasePolicy,
    MachineName,
    PrincipalKind,
    RuntimeId,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.config import (
    REQUIRED_CLASS_A_CHECKS,
    LaunchHandoffPolicy,
    MountQualificationRecord,
    ProgressPolicy,
    ProjectConfigStore,
)
from qqtools.plugins.qexp.project.lease import LeasePolicyStore
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.storage import DurableStore


def _runtime_id(machine: str) -> RuntimeId:
    fill = "1" if machine == "node-a" else "2"
    return RuntimeId(fill * 64)


def _actor(machine: str = "node-a") -> VerifiedActor:
    return VerifiedActor.for_principal(
        PrincipalKind.CLI,
        machine_name=MachineName(machine),
        runtime_id=_runtime_id(machine),
    )


def _init_project(tmp_path: Path, *, require_class_a_for_multiwriter: bool = True) -> tuple[Path, ProjectStore]:
    root = tmp_path / "shared"
    root.mkdir(parents=True)
    store = DurableStore()
    pstore = ProjectStore(
        root,
        storage=store,
        require_class_a_for_multiwriter=require_class_a_for_multiwriter,
    )
    pstore.initialize_project(actor=_actor("node-a"), project_id="proj-r3b")
    return root, pstore


def _valid_class_a_cert(shared_root: Path) -> MountQualificationRecord:
    return MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=str(shared_root.resolve()),
        qualified_at="2026-01-01T00:00:00Z",
        endpoints=("host-a", "host-b"),
        report_digest=Digest("a" * 64),
        checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
    )


def _reg_req(root: Path, machine: str, gen: str = "gen-1") -> RegisterMachineRequest:
    return RegisterMachineRequest(
        machine_name=MachineName(machine),
        runtime_id=_runtime_id(machine),
        shared_root=root,
        registration_generation=Incarnation(gen),
        lease_ttl_seconds=3600.0,
        now_utc=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    )


# --- N01: Class A multi-writer qualification enforced inside global reg lock ---


def test_n01_second_machine_rejected_without_class_a_cert(tmp_path: Path) -> None:
    root, pstore = _init_project(tmp_path, require_class_a_for_multiwriter=True)
    pstore.register_machine(_reg_req(root, "node-a"), actor=_actor("node-a"))

    # Re-registering the sole eligible machine does not require Class A cert.
    pstore.register_machine(_reg_req(root, "node-a"), actor=_actor("node-a"))

    with pytest.raises(FailClosedError, match="mount_unqualified|Missing certificate") as exc_info:
        pstore.register_machine(_reg_req(root, "node-b"), actor=_actor("node-b"))
    assert exc_info.value.code == "mount_unqualified"
    assert pstore.reader.read_machine_registration(MachineName("node-b")) is None


def test_n01_concurrent_registration_allows_only_one_without_class_a_cert(tmp_path: Path) -> None:
    root, _ = _init_project(tmp_path, require_class_a_for_multiwriter=True)
    barrier = threading.Barrier(2)
    results: dict[str, str] = {}
    lock = threading.Lock()

    def _worker(machine: str) -> None:
        ps = ProjectStore(root, storage=DurableStore(), require_class_a_for_multiwriter=True)
        barrier.wait()
        try:
            ps.register_machine(_reg_req(root, machine), actor=_actor(machine))
            outcome = "ok"
        except FailClosedError as exc:
            outcome = exc.code
        with lock:
            results[machine] = outcome

    t1 = threading.Thread(target=_worker, args=("node-a",))
    t2 = threading.Thread(target=_worker, args=("node-b",))
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)

    assert sorted(results.values()) == ["mount_unqualified", "ok"]


def test_n01_second_machine_allowed_with_disabled_flag_or_valid_cert(tmp_path: Path) -> None:
    root_a, pstore_disabled = _init_project(tmp_path / "a", require_class_a_for_multiwriter=False)
    pstore_disabled.register_machine(_reg_req(root_a, "node-a"), actor=_actor("node-a"))
    pstore_disabled.register_machine(_reg_req(root_a, "node-b"), actor=_actor("node-b"))
    assert pstore_disabled.reader.read_machine_registration(MachineName("node-b")) is not None

    root_b, pstore_cert = _init_project(tmp_path / "b", require_class_a_for_multiwriter=True)
    pstore_cert.write_mount_qualification(_valid_class_a_cert(root_b), actor=_actor("node-a"))
    pstore_cert.register_machine(_reg_req(root_b, "node-a"), actor=_actor("node-a"))
    pstore_cert.register_machine(_reg_req(root_b, "node-b"), actor=_actor("node-b"))
    assert pstore_cert.reader.read_machine_registration(MachineName("node-b")) is not None


# --- D04: ProgressPolicy enforces sample_interval_seconds >= 1.0 ---


@pytest.mark.parametrize("bad_interval", [0.0, 0.5, 0.999])
def test_d04_progress_policy_rejects_sub_second_interval(bad_interval: float) -> None:
    with pytest.raises(ValidationError) as exc_info:
        ProgressPolicy(sample_interval_seconds=bad_interval)
    assert exc_info.value.code == "invalid_progress_policy"


def test_d04_progress_policy_accepts_one_second() -> None:
    policy = ProgressPolicy(sample_interval_seconds=1.0)
    assert policy.sample_interval_seconds == 1.0


# --- N04: Missing project-config.lock fails closed when initialized or policy exists ---


def test_n01_corrupt_peer_after_eligible_peer_is_not_short_circuited(tmp_path: Path) -> None:
    root, pstore = _init_project(tmp_path, require_class_a_for_multiwriter=True)
    pstore.write_mount_qualification(_valid_class_a_cert(root), actor=_actor("node-a"))
    pstore.register_machine(_reg_req(root, "node-a"), actor=_actor("node-a"))
    pstore.register_machine(_reg_req(root, "node-b"), actor=_actor("node-b"))
    # Corrupt node-b's committed cell so reading it after eligible node-a fails closed.
    corrupt_dir = pstore.layout.machine_registration_dir(MachineName("node-b"))
    json_files = sorted(corrupt_dir.rglob("*.json"))
    assert json_files
    for jf in json_files:
        jf.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(FailClosedError) as exc_info:
        pstore.register_machine(_reg_req(root, "node-c"), actor=_actor("node-c"))
    assert exc_info.value.code == "registration_indeterminate"


def test_n04_missing_config_lock_fails_closed_on_initialized_project(tmp_path: Path) -> None:
    _root, pstore = _init_project(tmp_path)
    pstore.save_progress_policy(ProgressPolicy(enabled=False), actor=_actor("node-a"))
    pstore.save_lease_policy(LeasePolicy(ttl_seconds=240), actor=_actor("node-a"))

    pstore.layout.project_config_lock_file.unlink()

    with pytest.raises(FailClosedError) as prog_exc:
        pstore.read_progress_policy()
    assert prog_exc.value.code == "project_config_lock_unavailable"

    with pytest.raises(FailClosedError) as handoff_exc:
        pstore.read_launch_handoff_policy()
    assert handoff_exc.value.code == "project_config_lock_unavailable"

    with pytest.raises(FailClosedError) as lease_exc:
        pstore.reader.read_lease_policy()
    assert lease_exc.value.code == "lease_policy_lock_unavailable"

    with pytest.raises(FailClosedError) as upd_handoff_exc:
        pstore.update_launch_handoff_policy(lambda cur: cur, actor=_actor("node-a"))
    assert upd_handoff_exc.value.code == "project_config_lock_unavailable"
    assert not pstore.layout.project_config_lock_file.exists()

    with pytest.raises(FailClosedError) as upd_lease_exc:
        pstore.update_lease_policy(lambda cur: cur, actor=_actor("node-a"))
    assert upd_lease_exc.value.code == "lease_policy_lock_unavailable"
    assert not pstore.layout.project_config_lock_file.exists()


def test_n04_missing_config_lock_on_uninitialized_dir_returns_defaults(tmp_path: Path) -> None:
    scratch = tmp_path / "uninit"
    scratch.mkdir()
    store = DurableStore()
    cfg = ProjectConfigStore(scratch, storage=store)
    lease = LeasePolicyStore(scratch, storage=store)

    assert cfg.read_progress_policy() == ProgressPolicy()
    assert cfg.read_launch_handoff_policy() == LaunchHandoffPolicy()
    assert lease.read_lease_policy() == LeasePolicy()


# --- D19: Single-lock atomic RMW for launch_handoff and lease updates ---


def test_d19_concurrent_disjoint_launch_handoff_updates_preserve_both(tmp_path: Path) -> None:
    root, pstore = _init_project(tmp_path)
    pstore.save_launch_handoff_policy(
        LaunchHandoffPolicy(
            handoff_timeout_seconds=30.0,
            max_handoff_timeout_seconds=300.0,
            updated_at="2026-01-01T00:00:00Z",
        ),
        actor=_actor("node-a"),
    )

    entered_first = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()

    def _update_first() -> None:
        def _updater(cur: LaunchHandoffPolicy) -> LaunchHandoffPolicy:
            entered_first.set()
            release_first.wait(timeout=5)
            return LaunchHandoffPolicy(
                handoff_timeout_seconds=45.0,
                max_handoff_timeout_seconds=cur.max_handoff_timeout_seconds,
                updated_at="2026-01-01T00:00:01Z",
            )

        pstore.update_launch_handoff_policy(_updater, actor=_actor("node-a"))

    def _update_second() -> None:
        entered_first.wait(timeout=5)
        second_started.set()
        set_project_config(
            root,
            "launch_handoff",
            {"max_handoff_timeout_seconds": 240.0},
            machine_name="node-a",
        )

    t1 = threading.Thread(target=_update_first)
    t2 = threading.Thread(target=_update_second)
    t1.start()
    t2.start()
    assert second_started.wait(timeout=5)
    # Give t2 time to block on the Rank 69 exclusive lock held by t1.
    threading.Event().wait(0.05)
    release_first.set()
    t1.join(timeout=10)
    t2.join(timeout=10)

    final = pstore.read_launch_handoff_policy()
    assert final.handoff_timeout_seconds == 45.0
    assert final.max_handoff_timeout_seconds == 240.0


def test_d19_concurrent_disjoint_lease_updates_preserve_both(tmp_path: Path) -> None:
    root, pstore = _init_project(tmp_path)
    pstore.save_lease_policy(LeasePolicy(), actor=_actor("node-a"))

    entered_first = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()

    def _update_first() -> None:
        def _updater(cur: LeasePolicy) -> LeasePolicy:
            entered_first.set()
            release_first.wait(timeout=5)
            return replace(cur, ttl_seconds=240)

        pstore.update_lease_policy(_updater, actor=_actor("node-a"))

    def _update_second() -> None:
        entered_first.wait(timeout=5)
        second_started.set()
        set_project_config(
            root,
            "lease",
            {"renew_interval_seconds": 15.0},
            machine_name="node-a",
        )

    t1 = threading.Thread(target=_update_first)
    t2 = threading.Thread(target=_update_second)
    t1.start()
    t2.start()
    assert second_started.wait(timeout=5)
    threading.Event().wait(0.05)
    release_first.set()
    t1.join(timeout=10)
    t2.join(timeout=10)

    final = pstore.reader.read_lease_policy()
    assert final.ttl_seconds == 240
    assert final.renew_interval_seconds == 15.0
