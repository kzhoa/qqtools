"""Integration tests for ``qexp_v2.machine.gpu_policy`` (Card ``G1-M01``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    BootId,
    Digest,
    ExpectedRevision,
    InstanceId,
    MachineName,
    PrincipalCapabilities,
    Revision,
    RuntimeId,
)
from qqtools.plugins.qexp.machine.capacity import (
    CapacityLedger,
    LeaseOwnerIdentity,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRejected,
    PreemptiblePrepareRequest,
)
from qqtools.plugins.qexp.machine.config import AgentConfig, MachineConfigStore
from qqtools.plugins.qexp.machine.errors import MachineReasonCode
from qqtools.plugins.qexp.machine.gpu_policy import (
    GPU_POLICY_MAX_BYTES,
    VISIBLE_GPUS_ENV,
    GpuDiscovery,
    GpuPolicyError,
    GpuPolicyRecord,
    GpuPolicyStore,
    GpuPolicyWarning,
    GpuReservationContext,
    build_gpu_policy_record,
    compute_gpu_policy_fingerprint,
    compute_gpu_policy_transition,
    compute_warning_fingerprint,
    deduplicate_warnings,
    parse_environment_gpu_ids,
    resolve_gpu_policy,
    should_emit_warning,
    validate_gpu_reservation,
)
from qqtools.plugins.qexp.machine.lifecycle import AgentLifecycleStore
from qqtools.plugins.qexp.machine.paths import IdleInstanceId, MachinePaths
from qqtools.plugins.qexp.machine.responsibilities import HandoffFenceSnapshot
from qqtools.plugins.qexp.storage import atomic_replace_json, canonical_json_digest, os_env, read_only_guard

NOW = "2026-12-21T00:00:00Z"
LATER = "2026-12-21T00:05:00Z"
RUNTIME_ID = RuntimeId("a" * 64)
AGENT_INST = InstanceId("1" * 32)
IDLE_INST = IdleInstanceId("idle-gpu-1")
NODE_A = MachineName("node-a")


def _host_local_persistent(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_classify(path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        return os_env.MountClassification(
            fstype="ext4",
            mount_point="/",
            locality="local_persistent",
            is_overlay=False,
        )

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)


def _make_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str = "runtime") -> MachinePaths:
    _host_local_persistent(monkeypatch)
    return MachinePaths.resolve(tmp_path / name)


def _write_record(paths: MachinePaths, record: GpuPolicyRecord) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    atomic_replace_json(paths.gpu_policy_file, record.to_dict(), max_bytes=GPU_POLICY_MAX_BYTES, mode=0o644)


def _make_owner() -> LeaseOwnerIdentity:
    proc = os_env.observe_process_identity(os.getpid())
    assert proc.stat is not None
    return LeaseOwnerIdentity(
        host_id=os_env.read_host_machine_id(),
        boot_id=BootId(os_env.read_boot_id()),
        pid_ns=os_env.read_pid_namespace_inode(),
        pid=os.getpid(),
        start_ticks=proc.stat.start_time_ticks,
    )


def _prepare_ledger_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    name: str,
    record: GpuPolicyRecord | None,
) -> tuple[MachinePaths, CapacityLedger, dict[str, object]]:
    paths = _make_paths(monkeypatch, tmp_path, name=name)
    paths.ensure_layout()
    AgentLifecycleStore(paths).initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(0), now_iso=NOW)
    ledger = CapacityLedger(paths, runtime_id=RUNTIME_ID)
    ledger.initialize_preemptible_lease_slot(capabilities=PrincipalCapabilities.MUTATE_CAPACITY)
    ledger.set_cpu_lane_capacity(4)
    if record is not None:
        _write_record(paths, record)
    MachineConfigStore(paths).save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=NODE_A,
            agent_mode="daemon",
            updated_at=NOW,
        )
    )
    idle_cfg: dict[str, object] = {
        "schema_version": 2,
        "enabled": True,
        "revision": 1,
        "gpu_ids": [-1],
        "command_argv": ["python3", "-c", "pass"],
    }
    atomic_replace_json(paths.idle_job_config_file, idle_cfg, max_bytes=16_384, mode=0o644)
    ledger.run_cold_start_census()
    return paths, ledger, idle_cfg


def test_absent_policy_auto_discovery_and_read_only_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path)
    assert not paths.root.exists()
    store = GpuPolicyStore(
        paths,
        discover_fn=lambda: GpuDiscovery((0, 1, 2, 3), "available"),
        env={},
    )
    with read_only_guard("test_gpu_policy_absent"):
        record = store.load_readonly()
        assert record == GpuPolicyRecord.absent()
        assert record.exists is False
        assert record.mode == "auto"
        assert record.revision == Revision(0)
        assert record.configured_gpu_ids is None

        ctx, view = store.discover_and_resolve()
        assert ctx.environment_status == "unset"
        assert view.mode == "auto"
        assert view.source == "discovery"
        assert view.revision is None
        assert view.policy_fingerprint is None
        assert view.discovered_gpu_ids == (0, 1, 2, 3)
        assert view.visible_gpu_ids == (0, 1, 2, 3)
        assert view.visible_status == "available"
        assert view.unreserved_gpu_ids == (0, 1, 2, 3)
        assert view.draining_gpu_ids == ()
        assert view.warnings == ()

    with pytest.raises(GpuPolicyError) as exc_info:
        compute_gpu_policy_fingerprint(GpuPolicyRecord.absent())
    assert exc_info.value.code == "gpu_policy_absent"

    assert not paths.root.exists()
    assert not paths.locks_dir.exists()


def test_explicit_mode_precedence_over_env_and_empty_allowlist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path)
    rec = build_gpu_policy_record(
        previous=GpuPolicyRecord.absent(),
        mode="explicit",
        configured_gpu_ids=(3, 1),
        expected_revision=ExpectedRevision(Revision(0)),
        now_iso=NOW,
    )
    assert rec.revision == Revision(1)
    assert rec.configured_gpu_ids == (1, 3)
    _write_record(paths, rec)

    store = GpuPolicyStore(
        paths,
        discover_fn=lambda: GpuDiscovery((0, 1, 2), "available"),
        env={VISIBLE_GPUS_ENV: "0,2"},
    )
    with read_only_guard("test_explicit_wins"):
        loaded = store.load_readonly()
        assert loaded == rec
        ctx, view = store.discover_and_resolve(reserved_gpu_ids=(1, 3))

    assert ctx.environment_status == "valid"
    assert ctx.environment_gpu_ids == (0, 2)
    assert view.mode == "explicit"
    assert view.source == "persisted"
    assert view.revision == Revision(1)
    assert view.policy_fingerprint == compute_gpu_policy_fingerprint(rec)
    assert view.configured_gpu_ids == (1, 3)
    assert view.visible_gpu_ids == (1,)
    assert view.undiscovered_configured_gpu_ids == (3,)
    assert view.unreserved_gpu_ids == ()
    assert view.draining_gpu_ids == (3,)
    assert len(view.warnings) == 1
    assert view.warnings[0].reason == "configured_gpu_ids_not_discovered"
    assert view.warnings[0].missing_gpu_ids == (3,)
    assert view.warnings[0].repair_commands[0] == "qexp gpus 1"

    empty_rec = build_gpu_policy_record(
        previous=loaded,
        mode="explicit",
        configured_gpu_ids=(),
        expected_revision=ExpectedRevision(loaded.revision),
        now_iso=LATER,
    )
    _write_record(paths, empty_rec)
    empty_view = store.show_readonly(discovery_context=ctx, reserved_gpu_ids=(0, 2))
    assert empty_view.mode == "explicit"
    assert empty_view.source == "persisted"
    assert empty_view.visible_gpu_ids == ()
    assert empty_view.visible_status == "empty"
    assert empty_view.unreserved_gpu_ids == ()
    assert empty_view.draining_gpu_ids == (0, 2)
    assert empty_view.warnings == ()


def test_env_override_valid_invalid_and_unset_in_auto_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path)
    auto_rec = build_gpu_policy_record(
        previous=GpuPolicyRecord.absent(),
        mode="auto",
        configured_gpu_ids=None,
        now_iso=NOW,
    )
    _write_record(paths, auto_rec)
    store = GpuPolicyStore(
        paths,
        discover_fn=lambda: GpuDiscovery((0, 1, 2, 3), "available"),
        env={VISIBLE_GPUS_ENV: "3,1"},
    )

    _, env_view = store.discover_and_resolve(reserved_gpu_ids=(0, 1))
    assert env_view.mode == "explicit"
    assert env_view.source == "environment"
    assert env_view.revision == Revision(1)
    assert env_view.policy_fingerprint == compute_gpu_policy_fingerprint(auto_rec)
    assert env_view.configured_gpu_ids == (1, 3)
    assert env_view.visible_gpu_ids == (1, 3)
    assert env_view.unreserved_gpu_ids == (3,)
    assert env_view.draining_gpu_ids == (0,)

    ctx_clear, clear_view = store.discover_and_resolve(env_override="")
    assert ctx_clear.environment_status == "unset"
    assert clear_view.mode == "auto"
    assert clear_view.source == "discovery"
    assert clear_view.visible_gpu_ids == (0, 1, 2, 3)

    ctx_bad, bad_view = store.discover_and_resolve(env_override="0, 1", reserved_gpu_ids=(0,))
    assert ctx_bad.environment_status == "invalid"
    assert bad_view.visible_gpu_ids is None
    assert bad_view.visible_status == "unavailable"
    assert bad_view.visible_reason == "invalid_environment"
    assert bad_view.unreserved_gpu_ids is None
    assert bad_view.draining_gpu_ids == ()
    assert bad_view.warnings[0].reason == "gpu_environment_invalid"

    with pytest.raises(GpuPolicyError, match="invalid"):
        validate_gpu_reservation(auto_rec, (0,), ctx_bad)

    assert parse_environment_gpu_ids("bad") == (None, "invalid")
    assert parse_environment_gpu_ids("0,0") == (None, "invalid")
    assert parse_environment_gpu_ids("-1") == (None, "invalid")
    assert parse_environment_gpu_ids("2,0") == ((0, 2), "valid")
    assert parse_environment_gpu_ids("") == (None, "unset")


def test_draining_transition_and_warning_deduplication() -> None:
    ctx = GpuReservationContext(
        discovery=GpuDiscovery((0, 1, 2, 3), "available"),
        environment_gpu_ids=None,
        environment_status="unset",
    )
    prev_rec = build_gpu_policy_record(
        previous=GpuPolicyRecord.absent(),
        mode="explicit",
        configured_gpu_ids=(0, 1, 2),
        now_iso=NOW,
    )
    next_rec = build_gpu_policy_record(
        previous=prev_rec,
        mode="explicit",
        configured_gpu_ids=(0,),
        expected_revision=ExpectedRevision(Revision(1)),
        now_iso=LATER,
    )

    next_view, entered_draining = compute_gpu_policy_transition(
        prev_rec,
        next_rec,
        ctx,
        reserved_gpu_ids=(0, 1, 3),
    )
    assert next_view.visible_gpu_ids == (0,)
    assert next_view.draining_gpu_ids == (1, 3)
    assert entered_draining == (1,)

    w1 = GpuPolicyWarning(
        reason="configured_gpu_ids_not_discovered", message="missing 4", revision=2, missing_gpu_ids=(4,)
    )
    w2 = GpuPolicyWarning(
        reason="configured_gpu_ids_not_discovered", message="missing 4 again", revision=2, missing_gpu_ids=(4,)
    )
    w3 = GpuPolicyWarning(
        reason="configured_gpu_ids_not_discovered", message="missing 5", revision=2, missing_gpu_ids=(5,)
    )
    assert deduplicate_warnings((w1, w2, w3)) == (w1, w3)

    missing_ctx = GpuReservationContext(
        discovery=GpuDiscovery((0,), "available"),
        environment_gpu_ids=None,
        environment_status="unset",
    )
    warn_view = resolve_gpu_policy(prev_rec, missing_ctx)
    emit_first, fp_first = should_emit_warning(None, warn_view)
    assert emit_first is True
    assert fp_first == compute_warning_fingerprint(warn_view)
    emit_second, fp_second = should_emit_warning(fp_first, warn_view)
    assert emit_second is False
    assert fp_second == fp_first

    warn_view_reserved = warn_view.with_reservations((1,))
    emit_after_reserve, fp_after_reserve = should_emit_warning(fp_first, warn_view_reserved)
    assert emit_after_reserve is False
    assert fp_after_reserve == fp_first


def test_build_helpers_cas_and_reservation_validation() -> None:
    prev = build_gpu_policy_record(
        previous=GpuPolicyRecord.absent(),
        mode="explicit",
        configured_gpu_ids=(0, 1),
        now_iso=NOW,
    )
    with pytest.raises(GpuPolicyError) as exc_info:
        build_gpu_policy_record(
            previous=prev,
            mode="auto",
            configured_gpu_ids=None,
            expected_revision=ExpectedRevision(Revision(99)),
            now_iso=LATER,
        )
    assert exc_info.value.code == MachineReasonCode.CAS_CONFLICT.value

    reset = build_gpu_policy_record(
        previous=prev,
        mode="auto",
        configured_gpu_ids=None,
        expected_revision=ExpectedRevision(prev.revision),
        now_iso=LATER,
    )
    assert reset.mode == "auto"
    assert reset.configured_gpu_ids is None
    assert reset.revision == Revision(2)

    ctx = GpuReservationContext(
        discovery=GpuDiscovery((0, 1, 2), "available"),
        environment_gpu_ids=None,
        environment_status="unset",
    )
    validate_gpu_reservation(prev, (0, 1), ctx)
    with pytest.raises(GpuPolicyError, match="not visible"):
        validate_gpu_reservation(prev, (2,), ctx)

    unavail_ctx = GpuReservationContext(
        discovery=GpuDiscovery(None, "unavailable", "nvidia_smi_failed"),
        environment_gpu_ids=None,
        environment_status="unset",
    )
    with pytest.raises(GpuPolicyError, match="unavailable"):
        validate_gpu_reservation(prev, (0,), unavail_ctx)


@pytest.mark.parametrize(
    "raw_text",
    [
        "{not valid json",
        '{"schema_version":1,"revision":1,"mode":"auto","configured_gpu_ids":null,"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":0,"mode":"auto","configured_gpu_ids":null,"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":true,"mode":"auto","configured_gpu_ids":null,"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":1,"mode":"auto","configured_gpu_ids":[0],"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":1,"mode":"explicit","configured_gpu_ids":null,"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":1,"mode":"explicit","configured_gpu_ids":[2,1],"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":1,"mode":"explicit","configured_gpu_ids":[1,1],"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":1,"mode":"explicit","configured_gpu_ids":[true],"updated_at":"2026-12-21T00:00:00Z"}',
        '{"schema_version":2,"revision":1,"mode":"auto","configured_gpu_ids":null,"updated_at":"2026-12-21T00:00:00Z","extra":1}',
        '{"schema_version":2,"revision":1,"mode":"auto","configured_gpu_ids":null}',
        '{"schema_version":2,"revision":1,"mode":"auto","configured_gpu_ids":null,"updated_at":"not-a-timestamp"}',
        '{"schema_version":2,"revision":1,"revision":2,"mode":"auto","configured_gpu_ids":null,"updated_at":"2026-12-21T00:00:00Z"}',
    ],
)
def test_corrupt_or_invalid_schema_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raw_text: str,
) -> None:
    paths = _make_paths(monkeypatch, tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.gpu_policy_file.write_text(raw_text, encoding="utf-8")

    store = GpuPolicyStore(
        paths,
        discover_fn=lambda: GpuDiscovery((0, 1), "available"),
        env={},
    )
    with pytest.raises(GpuPolicyError):
        store.load_readonly()

    _, view = store.discover_and_resolve(reserved_gpu_ids=(0,))
    assert view.source == "unavailable"
    assert view.revision is None
    assert view.visible_gpu_ids is None
    assert view.visible_status == "unavailable"
    assert view.visible_reason == "gpu_policy_invalid"
    assert view.policy_fingerprint is None
    assert view.draining_gpu_ids == ()
    assert view.warnings[0].reason == "gpu_policy_invalid"


def test_symlink_gpu_policy_file_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths = _make_paths(monkeypatch, tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "real-policy.json"
    rec = build_gpu_policy_record(previous=GpuPolicyRecord.absent(), mode="auto", configured_gpu_ids=None, now_iso=NOW)
    target.write_text(json.dumps(rec.to_dict()), encoding="utf-8")
    os.symlink(target, paths.gpu_policy_file)

    store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0,), "available"), env={})
    with pytest.raises(GpuPolicyError):
        store.load_readonly()


def test_absent_policy_parity_with_capacity_ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths, ledger, idle_cfg = _prepare_ledger_env(monkeypatch, tmp_path, name="runtime-absent", record=None)
    assert not paths.gpu_policy_file.exists()

    store = GpuPolicyStore(paths, discover_fn=lambda: GpuDiscovery((0, 1, 2, 3), "available"), env={})
    _, view = store.discover_and_resolve()
    assert view.revision is None
    assert view.policy_fingerprint is None

    # CapacityLedger also treats absent gpu-policy.json as no persisted policy (valid=False, rev=None, fp=None).
    owner = _make_owner()
    fake_fp = Digest(canonical_json_digest(GpuPolicyRecord.absent().to_dict()))
    outcome = ledger.begin_preemptible_lease(
        PreemptiblePrepareRequest(
            idle_instance_id=IDLE_INST,
            owner_instance_id=AGENT_INST,
            owner_identity=owner,
            runtime_generation=1,
            resolved_gpu_ids=(3,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=fake_fp,
            expected_demand_revision=Revision(0),
            handoff_membership_rev=1,
            config_digest=Digest(canonical_json_digest(idle_cfg)),
            stop_timeout_seconds=10.0,
        ),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=1, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(outcome, PreemptiblePrepareRejected)
    assert outcome.reason == MachineReasonCode.IDLE_GO_CONFIG_CHANGED.to_reason_ref()


def test_exact_fingerprint_parity_with_capacity_ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    raw_mapping = {
        "schema_version": 2,
        "revision": 3,
        "visible_gpu_ids": [0, 1, 2, 3],
        "draining_gpu_ids": [2],
    }
    assert compute_gpu_policy_fingerprint(raw_mapping) == Digest(canonical_json_digest(raw_mapping))

    rec = build_gpu_policy_record(
        previous=GpuPolicyRecord.absent(),
        mode="explicit",
        configured_gpu_ids=(0, 1, 2, 3),
        now_iso=NOW,
    )
    expected_fp = compute_gpu_policy_fingerprint(rec)
    assert expected_fp == Digest(canonical_json_digest(rec.to_dict()))

    _, ledger, idle_cfg = _prepare_ledger_env(monkeypatch, tmp_path, name="runtime-persisted", record=rec)
    owner = _make_owner()
    req = PreemptiblePrepareRequest(
        idle_instance_id=IDLE_INST,
        owner_instance_id=AGENT_INST,
        owner_identity=owner,
        runtime_generation=1,
        resolved_gpu_ids=(3,),
        idle_config_revision=Revision(1),
        agent_config_revision=Revision(1),
        gpu_policy_revision=rec.revision,
        gpu_policy_fingerprint=expected_fp,
        expected_demand_revision=Revision(0),
        handoff_membership_rev=1,
        config_digest=Digest(canonical_json_digest(idle_cfg)),
        stop_timeout_seconds=10.0,
    )
    outcome = ledger.begin_preemptible_lease(
        req,
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=1, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(outcome, PreemptiblePrepareCommitted), outcome
    assert outcome.slot.lease is not None
    assert outcome.slot.lease.gpu_policy_fingerprint == expected_fp
    assert outcome.slot.lease.gpu_policy_revision == rec.revision

    _, bad_ledger, bad_idle_cfg = _prepare_ledger_env(monkeypatch, tmp_path, name="runtime-bad-fp", record=rec)
    bad_outcome = bad_ledger.begin_preemptible_lease(
        PreemptiblePrepareRequest(
            idle_instance_id=IdleInstanceId("idle-gpu-2"),
            owner_instance_id=AGENT_INST,
            owner_identity=owner,
            runtime_generation=1,
            resolved_gpu_ids=(3,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=rec.revision,
            gpu_policy_fingerprint=Digest("0" * 64),
            expected_demand_revision=Revision(0),
            handoff_membership_rev=1,
            config_digest=Digest(canonical_json_digest(bad_idle_cfg)),
            stop_timeout_seconds=10.0,
        ),
        capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
        handoff_check=lambda: HandoffFenceSnapshot(membership_rev=1, pending_count=0),
        visible_gpu_ids=(0, 1, 2, 3),
        blocking=True,
    )
    assert isinstance(bad_outcome, PreemptiblePrepareRejected)
