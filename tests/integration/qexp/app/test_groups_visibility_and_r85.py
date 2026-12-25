"""Integration tests for O3=A group visibility/wake and R85 snapshot freshness persistence."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.commands.group_ops import wake_group
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.app.queries.facade import QueryFacade
from qqtools.plugins.qexp.app.queries.groups import (
    is_group_working_set_active,
    list_groups,
    list_groups_page,
    show_group,
)
from qqtools.plugins.qexp.entry.worker import _handle_machine_snapshot
from qqtools.plugins.qexp.isolation import contracts as iso
from qqtools.plugins.qexp.project.registration import MachineSnapshotRequest, RegisterMachineRequest

_OLD_UTC = datetime(2026, 12, 1, 8, 0, 0, tzinfo=timezone.utc)
_T0 = datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(seconds=30)
_PID = kernel.ProjectId("proj-w4f-groups-r85")
_M1 = kernel.MachineName("gpu-01")
_RT1 = kernel.RuntimeId("1" * 64)
_RT2 = kernel.RuntimeId("2" * 64)
_GEN1 = kernel.Incarnation("gen-1-" + "1" * 16)
_GEN2 = kernel.Incarnation("gen-2-" + "2" * 16)
_INST1 = kernel.Incarnation("inst-1-" + "a" * 16)


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_M1)


def _agent_actor(
    *,
    machine: kernel.MachineName = _M1,
    runtime_id: kernel.RuntimeId = _RT1,
    generation: kernel.Incarnation = _GEN1,
) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=generation,
    )


def _init_project(tmp_path: Path) -> tuple[Path, Path, storage.DurableStore, project.ProjectStore]:
    store = storage.DurableStore()
    shared_root = tmp_path / "shared" / ".qexp"
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)
    proj = project.ProjectStore(shared_root, storage=store, require_class_a_for_multiwriter=False)
    proj.initialize_project(actor=_agent_actor(), project_id=_PID, updated_at=_OLD_UTC)
    return shared_root, runtime_root, store, proj


def _register_machine(proj: project.ProjectStore, shared_root: Path) -> None:
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=_M1,
            runtime_id=_RT1,
            shared_root=shared_root,
            registration_generation=_GEN1,
            lease_ttl_seconds=300.0,
            now_utc=_T0,
        ),
        actor=_agent_actor(),
    )


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _capacity_summary_payload(*, snapshot_seq: int, observed_at: datetime) -> dict[str, object]:
    ts = _fmt_utc(observed_at)
    return {
        "instance_id": _INST1.value,
        "snapshot_seq": snapshot_seq,
        "stop_snapshot": False,
        "observed_at": ts,
        "updated_at": ts,
        "usable_gpu_count": 2,
        "usable_gpus": 2,
        "free_gpu_count": 1,
        "usable_cpu_count": 16,
        "free_cpu_count": 8,
        "free_cpus": 8,
        "drain_active": False,
        "visible_gpus": [0, 1],
        "visible_gpu_ids": [0, 1],
        "reserved_gpu_ids": [0],
        "free_gpu_ids": [1],
        "draining_gpu_ids": [],
        "external_busy_gpu_ids": [],
        "external_vram_policy": "default",
        "gpu_policy_revision": None,
        "gpu_policy_source": "default",
        "gpu_discovery_status": "ok",
    }


def _publish_summary(
    proj: project.ProjectStore,
    *,
    snapshot_seq: int,
    observed_at: datetime,
    runtime_id: kernel.RuntimeId = _RT1,
    generation: kernel.Incarnation = _GEN1,
) -> project.registration.SnapshotPublishOutcome:
    return proj.publish_machine_snapshot(
        MachineSnapshotRequest(
            machine_name=_M1,
            runtime_id=runtime_id,
            registration_generation=generation,
            section="summary",
            payload=_capacity_summary_payload(snapshot_seq=snapshot_seq, observed_at=observed_at),
            updated_at=observed_at,
        ),
        actor=_agent_actor(runtime_id=runtime_id, generation=generation),
    )


def _new_budget() -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=8,
            initial_batch_size=4,
            operations_limit=64,
            bytes_limit=65_536,
        ),
        clock_ns=time.monotonic_ns,
    )


def test_old_inactive_group_remains_visible_with_bounded_pagination(tmp_path: Path) -> None:
    shared_root, runtime_root, store, proj = _init_project(tmp_path)
    actor = _cli_actor()
    old_group = kernel.GroupName("settled-old")
    newer_group = kernel.GroupName("settled-newer")
    # Create both groups with timestamps more than 14 days before _T0.
    proj.create_group(old_group, actor=actor, updated_at=_OLD_UTC)
    proj.create_group(newer_group, actor=actor, updated_at=_OLD_UTC + timedelta(days=1))

    qf = QueryFacade(runtime_root, shared_root=shared_root, process_wide_guard=False, store=store)

    all_view = list_groups(qf)
    names = [row["group_name"] for row in all_view.groups]
    assert names == ["settled-newer", "settled-old"]
    for row in all_view.groups:
        assert is_group_working_set_active(row) is True

    # Default page (all_groups=False) and explicit all_groups=True both include >14d-old groups.
    default_page = list_groups_page(qf, page_size=1, all_groups=False)
    assert [row["group_name"] for row in default_page["items"]] == ["settled-newer"]
    assert default_page["has_more"] is True
    assert isinstance(default_page["next_cursor"], str)

    second_page = list_groups_page(qf, page_size=1, cursor=default_page["next_cursor"], all_groups=False)
    assert [row["group_name"] for row in second_page["items"]] == ["settled-old"]
    assert second_page["has_more"] is False

    explicit_all = list_groups_page(qf, page_size=10, all_groups=True)
    assert [row["group_name"] for row in explicit_all["items"]] == ["settled-newer", "settled-old"]

    shown = show_group(qf, old_group.value)
    assert shown.group_name == old_group.value
    assert shown.dispatch_state != "unknown"


def test_wake_group_emits_monotonic_activity_hint_and_activates(tmp_path: Path) -> None:
    shared_root, runtime_root, store, proj = _init_project(tmp_path)
    old_group = kernel.GroupName("settled-old")
    proj.create_group(old_group, actor=_cli_actor(), updated_at=_OLD_UTC)

    hint_path = shared_root / "hints" / "activity.json"
    before_seq = json.loads(hint_path.read_text(encoding="utf-8"))["hint_seq"] if hint_path.is_file() else 0

    activated_paths: list[Path] = []
    res1 = wake_group(
        shared_root,
        old_group.value,
        activate_cb=activated_paths.append,
        allow_volatile_for_test=True,
        runtime_root=runtime_root,
        storage=store,
    )
    assert res1.group_name == old_group.value
    assert res1.activated is True
    assert res1.warning is None
    assert activated_paths == [runtime_root]

    assert hint_path.is_file()
    hint1 = json.loads(hint_path.read_text(encoding="utf-8"))
    assert hint1["hint_seq"] == before_seq + 1
    assert hint1["event_types"] == ["GroupUpdatedEvent"]

    res2 = wake_group(
        shared_root,
        old_group.value,
        activate_cb=activated_paths.append,
        allow_volatile_for_test=True,
        runtime_root=runtime_root,
        storage=store,
    )
    assert res2.activated is True
    assert len(activated_paths) == 2

    hint2 = json.loads(hint_path.read_text(encoding="utf-8"))
    assert hint2["hint_seq"] == hint1["hint_seq"] + 1
    assert hint2["event_types"] == ["GroupUpdatedEvent"]


def test_wake_group_missing_group_raises_group_not_found(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _proj = _init_project(tmp_path)
    called = False

    def _activate(_path: Path) -> None:
        nonlocal called
        called = True

    with pytest.raises(OperationalError) as exc_info:
        wake_group(
            shared_root,
            "does-not-exist",
            activate_cb=_activate,
            allow_volatile_for_test=True,
            runtime_root=runtime_root,
            storage=store,
        )
    assert exc_info.value.code == "group_not_found"
    assert called is False


def test_r85_identical_capacity_snapshots_persist_updated_seq_and_freshness(tmp_path: Path) -> None:
    shared_root, _runtime_root, _store, proj = _init_project(tmp_path)
    _register_machine(proj, shared_root)

    p1 = _capacity_summary_payload(snapshot_seq=1, observed_at=_T0)
    out1 = _publish_summary(proj, snapshot_seq=1, observed_at=_T0)
    assert out1.published is True
    assert out1.digest is not None
    state1 = proj.reader.read_machine_state(_M1, "summary")
    assert state1 is not None
    assert state1["snapshot_seq"] == 1
    assert state1["observed_at"] == _fmt_utc(_T0)

    # Identical capacity fields, newer snapshot_seq and observed_at freshness.
    p2 = _capacity_summary_payload(snapshot_seq=2, observed_at=_T1)
    assert p1["usable_gpus"] == p2["usable_gpus"]
    assert p1["free_cpus"] == p2["free_cpus"]
    assert p1["visible_gpus"] == p2["visible_gpus"]

    out2 = _publish_summary(proj, snapshot_seq=2, observed_at=_T1)
    assert out2.published is True
    assert out2.digest is not None
    assert out2.digest != out1.digest

    state2 = proj.reader.read_machine_state(_M1, "summary")
    assert state2 is not None
    assert state2["snapshot_seq"] == 2
    assert state2["observed_at"] == _fmt_utc(_T1)
    assert state2["updated_at"] == _fmt_utc(_T1)

    # No extra hash-cache sidecar files on disk.
    state_dir = proj.layout.machine_state_file(_M1, "summary").parent
    assert sorted(p.name for p in state_dir.iterdir()) == ["summary.json"]


def test_r85_same_authority_decreasing_seq_is_replaced_without_prior_read(tmp_path: Path) -> None:
    """Characterize current R85 server-side contract: zero prior-snapshot read or seq cache.

    ``RegistrationStore.publish_machine_snapshot`` enforces ``runtime_id`` and
    ``registration_generation`` authority and replaces ``summary.json`` atomically without
    comparing ``snapshot_seq`` against the prior file; monotonic ``snapshot_seq`` ordering
    is maintained sender-side in ``agent/dispatch.py``.
    """
    shared_root, _runtime_root, _store, proj = _init_project(tmp_path)
    _register_machine(proj, shared_root)

    out_newer = _publish_summary(proj, snapshot_seq=5, observed_at=_T1)
    assert out_newer.published is True

    out_lower = _publish_summary(proj, snapshot_seq=3, observed_at=_T0)
    assert out_lower.published is True
    assert out_lower.digest != out_newer.digest

    persisted = proj.reader.read_machine_state(_M1, "summary")
    assert persisted is not None
    assert persisted["snapshot_seq"] == 3
    assert persisted["observed_at"] == _fmt_utc(_T0)

    state_dir = proj.layout.machine_state_file(_M1, "summary").parent
    assert sorted(p.name for p in state_dir.iterdir()) == ["summary.json"]


def test_r85_stale_authority_does_not_overwrite_newer_snapshot(tmp_path: Path) -> None:
    shared_root, _runtime_root, _store, proj = _init_project(tmp_path)
    _register_machine(proj, shared_root)

    ok = _publish_summary(proj, snapshot_seq=2, observed_at=_T1)
    assert ok.published is True

    stale_gen = _publish_summary(proj, snapshot_seq=1, observed_at=_T0, generation=_GEN2)
    assert stale_gen.published is False
    assert stale_gen.digest is None

    stale_rt = _publish_summary(proj, snapshot_seq=1, observed_at=_T0, runtime_id=_RT2)
    assert stale_rt.published is False
    assert stale_rt.digest is None

    persisted = proj.reader.read_machine_state(_M1, "summary")
    assert persisted is not None
    assert persisted["snapshot_seq"] == 2
    assert persisted["observed_at"] == _fmt_utc(_T1)


def test_r85_worker_handle_machine_snapshot_persists_identical_capacity_updates(tmp_path: Path) -> None:
    shared_root, runtime_root, store, proj = _init_project(tmp_path)
    _register_machine(proj, shared_root)
    ctx = SimpleNamespace(
        binding_key=iso.BindingKey(_RT1, _PID, kernel.Incarnation("bind-1-" + "c" * 16)),
        machine_name=_M1,
        registration_generation=_GEN1,
        binding_state=SimpleNamespace(),
        actor=_agent_actor(),
        mutation_fence=storage.MutationFence(root=shared_root, before_write=lambda: None),
        durable=store,
        store=proj,
        runtime_root=runtime_root,
    )

    def _envelope(
        req_id: str, seq: int, observed_at: datetime
    ) -> iso.RequestEnvelope[iso.PublishMachineSnapshotRequestPayload]:
        payload = iso.PublishMachineSnapshotRequestPayload(
            machine_name=_M1,
            instance_id=_INST1,
            snapshot_seq=kernel.Revision(seq),
            stop_snapshot=False,
            observed_at=_fmt_utc(observed_at),
            usable_gpu_count=2,
            free_gpu_count=1,
            usable_cpu_count=16,
            free_cpu_count=8,
            drain_active=False,
            visible_gpu_ids=(0, 1),
            reserved_gpu_ids=(0,),
            free_gpu_ids=(1,),
            draining_gpu_ids=(),
            external_busy_gpu_ids=(),
            external_vram_policy="default",
            gpu_policy_revision=None,
            gpu_policy_source="default",
            gpu_discovery_status="ok",
        )
        return iso.RequestEnvelope(
            protocol_version=iso.PROTOCOL_VERSION,
            runtime_id=_RT1,
            executor_epoch=kernel.Epoch(1),
            request_id=kernel.RequestId(req_id),
            tx_id=kernel.TxId(f"tx-{req_id}"),
            operation_kind=iso.OperationKind.PUBLISH_MACHINE_SNAPSHOT,
            binding_key=ctx.binding_key,
            canonical_shared_root=str(shared_root),
            registry_revision=kernel.Revision(1),
            delegator_principal="live_agent",
            binding_enabled=True,
            source_revisions={},
            deadline_remaining_ms=5_000,
            payload=payload,
        )

    res1 = _handle_machine_snapshot(ctx, _envelope("op-snap-1", 1, _T0), _new_budget())
    assert res1.effect_status is kernel.EffectStatus.COMMITTED
    assert res1.payload is not None
    assert res1.payload.accepted_snapshot_seq == kernel.Revision(1)
    assert res1.payload.superseded is False

    res2 = _handle_machine_snapshot(ctx, _envelope("op-snap-2", 2, _T1), _new_budget())
    assert res2.effect_status is kernel.EffectStatus.COMMITTED
    assert res2.payload is not None
    assert res2.payload.accepted_snapshot_seq == kernel.Revision(2)
    assert res2.payload.superseded is False

    persisted = proj.reader.read_machine_state(_M1, "summary")
    assert persisted is not None
    assert persisted["snapshot_seq"] == 2
    assert persisted["observed_at"] == _fmt_utc(_T1)
    assert persisted["updated_at"] == _fmt_utc(_T1)

    state_dir = proj.layout.machine_state_file(_M1, "summary").parent
    assert sorted(p.name for p in state_dir.iterdir()) == ["summary.json"]
