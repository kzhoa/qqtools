"""End-to-end integration tests for ``qexp_v2.app.queries.{queue,groups}``."""

from __future__ import annotations

import ast
import io
import json
import os
import secrets
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.queries import CoverageState, QueryFacade
from qqtools.plugins.qexp.app.queries.groups import (
    list_group_workers,
    list_groups,
    list_machines,
    machine_detail,
    show_group,
)
from qqtools.plugins.qexp.app.queries.queue import build_queue_view
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    IdleJobConfig,
    LifecycleOwner,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
)
from qqtools.plugins.qexp.project.registration import (
    MachineSnapshotRequest,
    RegisterMachineRequest,
    RegistrationRenewRequest,
)
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import MonotonicDelta
from qqtools.plugins.qexp.projections.observation import ObservationIndex, ObservationRow
from qqtools.plugins.qexp.projections.ready import ReadyIndex

_UTC = datetime(2026, 12, 22, 9, 30, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-22T09:30:00Z"
_PID = kernel.ProjectId("proj-app-queries")
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_G1 = kernel.GroupName("train-grp")
_G2 = kernel.GroupName("eval-grp")
_RT1 = kernel.RuntimeId("1" * 64)
_RT2 = kernel.RuntimeId("2" * 64)


def _actor(
    principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT,
    machine: kernel.MachineName = _M1,
    runtime_id: kernel.RuntimeId = _RT1,
    reg_gen: str = "reg-gen-1",
) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=machine,
        capabilities=caps,
        runtime_id=runtime_id if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation(reg_gen) if needs_claim else None,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _dig(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int]]:
    out: dict[str, tuple[int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            p = Path(dirpath) / name
            st = os.lstat(p)
            out[p.relative_to(root).as_posix()] = (st.st_mode, st.st_ino, st.st_size)
    return out


def _chmod_tree(root: Path, *, writable: bool) -> None:
    paths: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        paths.append(Path(dirpath))
        paths.extend(Path(dirpath) / fn for fn in filenames)
    # Remove write from leaves first when locking down; restore dirs first when unlocking.
    ordered = reversed(paths) if not writable else paths
    for p in ordered:
        mode = stat.S_IMODE(os.lstat(p).st_mode)
        new_mode = (mode | stat.S_IWUSR) if writable else (mode & ~0o222)
        os.chmod(p, new_mode)


class _FixtureEnv:
    def __init__(self, tmp_path: Path) -> None:
        self.store = storage.DurableStore()
        self.shared_root = tmp_path / "shared" / ".qexp"
        self.runtime_root = tmp_path / "machine-runtime"
        self.proj = project.ProjectStore(self.shared_root, storage=self.store)
        self.proj.initialize_project(actor=_actor(), project_id=_PID, updated_at=_UTC)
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
            self.layout, project_id=_PID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.obs_idx = ObservationIndex(
            self.layout, project_id=_PID, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.init_clean_scope(kernel.ScopeKey("ready:catalog"), "cat-init")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.init_clean_scope(kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-init-{idx:02x}")

        # Register two machines + publish snapshots
        reg_actor = _actor(kernel.PrincipalKind.CLI)
        rec1 = self.proj.register_machine(
            RegisterMachineRequest(
                machine_name=_M1,
                runtime_id=_RT1,
                shared_root=self.shared_root,
                host_id=kernel.HostId("h" * 32),
                registration_generation=kernel.Incarnation("reg-gen-1"),
                now_utc=_UTC,
            ),
            actor=reg_actor,
        )
        rec2 = self.proj.register_machine(
            RegisterMachineRequest(
                machine_name=_M2,
                runtime_id=_RT2,
                shared_root=self.shared_root,
                host_id=kernel.HostId("i" * 32),
                registration_generation=kernel.Incarnation("reg-gen-2"),
                now_utc=_UTC,
            ),
            actor=reg_actor,
        )
        for rec, vis, usable, cpus in ((rec1, [0, 1], 2, 8), (rec2, [0], 1, 4)):
            m_actor = _actor(
                machine=rec.machine_name, runtime_id=rec.runtime_id, reg_gen=rec.registration_generation.value
            )
            for section, payload in (
                ("agent", {"updated_at": _UTC_STR, "state": "healthy"}),
                ("gpu", {"updated_at": _UTC_STR, "visible_gpus": vis, "usable_gpus": usable}),
                ("summary", {"updated_at": _UTC_STR, "visible_gpus": vis, "usable_gpus": usable, "free_cpus": cpus}),
            ):
                self.proj.publish_machine_snapshot(
                    MachineSnapshotRequest(
                        machine_name=rec.machine_name,
                        runtime_id=rec.runtime_id,
                        registration_generation=rec.registration_generation,
                        section=section,  # type: ignore[arg-type]
                        payload=payload,
                        updated_at=_UTC,
                    ),
                    actor=m_actor,
                )

        # Create groups
        self.put_group(
            _G1,
            {
                _M1.value: project.GroupWorkerEntry("active", "primary", 4, 2),
                _M2.value: project.GroupWorkerEntry("draining", "borrow", 2, 1),
            },
        )
        self.put_group(
            _G2,
            {_M1.value: project.GroupWorkerEntry("active", "primary", 2, 1)},
            dispatch_state="paused",
        )

        # Tasks: queued GPU, queued CPU, paused queued GPU, succeeded
        self.t_gpu = self.put_task(_tid(1), group=_G1, lane=kernel.Lane.GPU, gpus=1, rank=10)
        self.t_cpu = self.put_task(_tid(2), group=_G1, lane=kernel.Lane.CPU, gpus=0, cpus=2, rank=20)
        self.t_paused = self.put_task(_tid(3), group=_G1, lane=kernel.Lane.GPU, gpus=1, rank=30, paused=True)
        self.t_done = self.put_task(_tid(4), group=_G1, lane=kernel.Lane.GPU, gpus=1, rank=40, phase="succeeded")
        self.publish_obs([self.t_gpu, self.t_cpu, self.t_paused, self.t_done], "init")
        self.clean_all_obs_and_catalog("init")
        self.ready.rebuild_owner(kernel.ScopeKey(f"ready:group.{_G1.value}"), actor=_actor(), updated_at=_UTC)
        self.clean_scope(kernel.ScopeKey(f"ready:group.{_G1.value}"), "grp1-ready-cln")

        # Real MachineRuntime with config, cpu-policy, idle-job config, lifecycle, and telemetry gpu_probe
        self.paths = MachinePaths.resolve(self.runtime_root, allow_volatile_for_test=True)
        storage.ensure_directory(self.paths.root, mode=0o755)
        self.boot_id = storage.read_boot_id()
        proc_info = storage.observe_process_identity(os.getpid())
        assert proc_info.stat is not None
        self.owner_pid = os.getpid()
        self.owner_start_ticks = proc_info.stat.start_time_ticks
        self.inst_id = "a" * 32
        mid = MachineIdentity(self.paths).load_or_initialize(seed="test-seed-q2")
        self.runtime_id = mid.runtime_id
        lc_store = AgentLifecycleStore(self.paths)
        lc_store.initialize_fresh(runtime_id=self.runtime_id, registry_revision=kernel.Revision(1))
        lc_store.enter_starting(
            runtime_id=self.runtime_id,
            owner=LifecycleOwner(
                instance_id=kernel.InstanceId(self.inst_id),
                boot_id=kernel.BootId(self.boot_id),
                pid=self.owner_pid,
                start_ticks=self.owner_start_ticks,
            ),
            registry_revision=kernel.Revision(1),
        )
        cfg_store = MachineConfigStore(self.paths)
        cfg_store.save_config(
            AgentConfig(
                schema_version=2,
                revision=kernel.Revision(1),
                machine_name=_M1,
                agent_mode="daemon",
                loop_interval_s=5.0,
                updated_at=_UTC_STR,
            )
        )
        cfg_store.set_idle_job_config(
            IdleJobConfig(
                schema_version=2,
                revision=kernel.Revision(1),
                enabled=True,
                command="python -m idle_worker",
                gpu_ids=(-1,),
                idle_delay_seconds=30,
                stop_timeout_seconds=10,
            )
        )
        ledger = CapacityLedger(self.paths)
        ledger.set_cpu_lane_capacity(8)
        self.write_telemetry(external_busy_gpu_ids=[1], per_gpu_external_mib={"0": 0, "1": 4096})

    def write_telemetry(
        self,
        *,
        external_busy_gpu_ids: list[int],
        per_gpu_external_mib: dict[str, int],
        gpu_status: str = "available",
        sample_seq: int = 7,
        last_completed_mono: float = 100.0,
    ) -> None:
        diag = self.paths.diagnostics_dir
        storage.ensure_directory(diag, mode=0o755)
        storage.atomic_replace_json(
            self.paths.diagnostics_instance_file,
            {"schema_version": 2, "instance_id": self.inst_id, "runtime_id": self.runtime_id.value},
        )
        storage.atomic_replace_json(
            self.paths.diagnostics_telemetry_file,
            {
                "schema_version": 1,
                "kind": "agent_telemetry",
                "runtime_id": self.runtime_id.value,
                "instance_id": self.inst_id,
                "sample_seq": sample_seq,
                "persisted_at": _UTC_STR,
                "health": {
                    "heartbeat": {"state": "healthy"},
                    "authority": {"state": "healthy"},
                    "state": "healthy",
                    "effective_stale_after_seconds": 15.0,
                    "process": {
                        "boot_id": self.boot_id,
                        "pid": self.owner_pid,
                        "start_ticks": self.owner_start_ticks,
                        "clock_domain": "CLOCK_MONOTONIC",
                    },
                    "reactor": {"state": "healthy", "last_completed_mono": last_completed_mono},
                    "gpu_probe": {
                        "status": gpu_status,
                        "observed_at": _UTC_STR,
                        "visible_gpu_ids": [0, 1],
                        "external_busy_gpu_ids": external_busy_gpu_ids,
                        "idle_excluded_gpu_ids": [],
                        "accounting_mode": "nvml",
                        "per_gpu_external_mib": per_gpu_external_mib,
                    },
                },
                "faults": {"coverage": "complete", "overflow_count": 0, "active": [], "history_ring": []},
            },
        )

    def init_clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                exp = kernel.ExpectedRevision(kernel.Revision(0) if cur is None else cur.rev)
                next_rev = 1 if cur is None else cur.rev.value + 1
                inc = cur.scope_incarnation if cur is not None else kernel.Incarnation(f"inc-{tx}")
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=exp,
                        tx_id=kernel.TxId(tx),
                        covered_rev=next_rev,
                        scope_incarnation=inc,
                        updated_at=_UTC,
                    ),
                    actor=_actor(),
                )

    def clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                assert cur is not None
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=kernel.ExpectedRevision(cur.rev),
                        tx_id=kernel.TxId(tx),
                        covered_rev=cur.rev.value + 1,
                        scope_incarnation=cur.scope_incarnation,
                        clear_tx_ids=tuple(it.tx_id for it in cur.pending.values()),
                        view_root=cur.view_root,
                        view_root_digest=cur.view_root_digest,
                        updated_at=_UTC,
                    ),
                    actor=_actor(),
                )

    def clean_all_obs_and_catalog(self, tag: str) -> None:
        self.clean_scope(kernel.ScopeKey("ready:catalog"), f"cat-{tag}")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            sk = kernel.ScopeKey(f"obs:{idx:02x}")
            cur = self.proj.reader.read_scope_fence(sk, ensure_durable=True)
            if cur is not None and not (cur.pending_empty and cur.covered_rev == cur.rev.value):
                self.clean_scope(sk, f"obs-{idx:02x}-{tag}")

    def mark_dirty(self, scope: kernel.ScopeKey, tx: str) -> None:
        self.proj.bump_scope_fences(
            project.BumpScopeFencesRequest(
                (
                    project.ScopeTouch(
                        scope, "task", "000000000001", 1, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
                    ),
                ),
                kernel.TxId(tx),
                _UTC,
            ),
            actor=_actor(),
        )

    def put_group(
        self,
        name: kernel.GroupName,
        workers: dict[str, project.GroupWorkerEntry],
        *,
        dispatch_state: project.GroupDispatchStateLiteral = "active",
    ) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.group_key(name)):
                cell = self.groups.cell(name)
                cur = cell.read_latest(ensure_durable=True)
                exp_rev = 0 if isinstance(cur, storage.CellReadEmpty) else cur.snapshot.rev
                target_rev = exp_rev + 1
                payload = self.groups.prepare_group_write(
                    group_name=name,
                    tx_id=kernel.TxId(f"grp-{name.value}-{target_rev}"),
                    dispatch_state=dispatch_state,
                    worker_set=workers,
                    next_seq=2,
                    updated_at=_UTC,
                    actor=_actor(kernel.PrincipalKind.CLI),
                )
                cell.cas_publish(
                    exp_rev,
                    payload,
                    tx_id=f"grp-{name.value}-{target_rev}",
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target_rev, n),
                )
        scope = kernel.ScopeKey(f"ready:group.{name.value}")
        if self.proj.reader.read_scope_fence(scope, ensure_durable=True) is None:
            self.init_clean_scope(scope, f"init-{name.value}")

    def put_task(
        self,
        tid: kernel.TaskId,
        *,
        group: kernel.GroupName,
        lane: kernel.Lane,
        gpus: int,
        cpus: int | None = None,
        rank: int = 10,
        phase: str = "queued",
        paused: bool = False,
    ) -> TaskAggregate:
        agg = TaskAggregate(
            task_id=tid,
            name=f"task-{tid.value}",
            group_name=group,
            phase=phase,  # type: ignore[arg-type]
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
            spec_ref=TaskSpecRef(
                lane=lane,
                requested_gpus=gpus,
                requested_cpus=cpus,
                working_directory="/tmp/work",
                spec_digest=_dig(tid.value),
                inline_spec={"cmd": ["echo", tid.value]},
            ),
            actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_M1),
            scheduling=TaskSchedulingState(
                ready_generation=1,
                queue_rank=rank,
                paused=paused,
                paused_at=_UTC_STR if paused else None,
            ),
            phase_changed_at=_UTC_STR,
            created_at=_UTC_STR,
            updated_at=_UTC_STR,
        )
        res = self.tasks.publish_task_via_tx(
            self.ptx,
            tid,
            expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
            tx_id=kernel.TxId(f"put-{tid.value}"),
            build_update=lambda _c: (agg, lambda: None, ()),
            actor=_actor(kernel.PrincipalKind.CLI),
            updated_at=_UTC_STR,
        )
        assert res.task is not None
        return res.task

    def publish_obs(self, tasks: list[TaskAggregate], tag: str) -> None:
        for t in tasks:
            sk = project.observation_shard_scope_key(t.task_id)
            tx = kernel.TxId(f"obs-pub-{t.task_id.value}-{tag}")
            assert t.rev is not None
            touch = project.ScopeTouch(
                sk, "task", t.task_id.value, t.rev.value, "upsert", kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
            )
            self.proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _UTC), actor=_actor())
            row = ObservationRow(
                task_id=t.task_id.value,
                source_task_rev=t.rev.value,
                tombstone_bit=0,
                submission_op_id=None,
                name=t.name,
                group_name=None if t.group_name is None else t.group_name.value,
                phase=t.phase,
                paused=t.scheduling.paused,
                phase_changed_at=t.phase_changed_at,
                lane=t.spec_ref.lane.value,
                requested_gpus=t.spec_ref.requested_gpus,
                requested_cpus=t.spec_ref.requested_cpus,
                queue_rank=t.scheduling.queue_rank,
                claim_machine=None,
                current_attempt_id=None,
                created_at=t.created_at,
            )
            delta = MonotonicDelta(tx, t.task_id.value, (row.source_task_rev, 0), "upsert", 0, row.to_dict())
            assert self.obs_idx.apply_task_deltas(sk, tx, (delta,), actor=_actor()) == "published"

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
        gscope = kernel.ScopeKey(f"ready:gather.{slot.machine_name.value}")
        if self.proj.reader.read_scope_fence(gscope, ensure_durable=True) is None:
            self.init_clean_scope(gscope, f"gth-init-{slot.generation}")
        else:
            self.clean_scope(gscope, f"gth-cln-{slot.generation}")

    def facade(self, *, with_runtime: bool = True) -> QueryFacade:
        return QueryFacade(
            runtime_root=self.runtime_root if with_runtime else None,
            shared_root=self.shared_root,
            process_wide_guard=True,
        )


def test_queue_view_verified_lane_filter_and_idle_telemetry(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    facade = env.facade()

    view = build_queue_view(facade, allow_volatile_for_test=True, now_mono=105.0)
    assert view.coverage.state is CoverageState.VERIFIED
    assert view.paused_queued_task_ids == (env.t_paused.task_id.value,)
    assert len(view.shared_pools) >= 2
    by_machine = {m.machine_name: m for m in view.machines}
    m1 = by_machine[_M1.value]
    assert m1.capacity_known is True
    assert m1.visible_gpus == (0, 1)
    assert m1.usable_gpus == 2
    assert m1.free_cpus == 8
    # R2 #1: quota-limited GPU candidate must NOT be classified runnable when group_usage_known=False.
    gpu_cands = [c for c in m1.candidates if c["task_id"] == env.t_gpu.task_id.value]
    assert len(gpu_cands) == 1
    assert gpu_cands[0]["status"] == "unknown_capacity"
    assert "group_usage_unknown" in gpu_cands[0]["reasons"]
    assert view.idle_summary is not None
    assert view.idle_summary.configured_enabled is True
    assert view.idle_summary.capability_status in ("unknown", "blocked", "degraded", "healthy")
    assert "group_usage_unknown" in view.warnings
    assert view.to_dict()["coverage"]["state"] == "verified"

    # Regression: standalone ProjectTruthReader.read_gather_slot must not self-deadlock on _init_lock.
    standalone_reader = project.ProjectTruthReader(env.shared_root, storage=storage.DurableStore())
    assert standalone_reader.read_gather_slot(_M1, ensure_durable=False).phase == "IDLE"

    gpu_only = build_queue_view(facade, lane="gpu", allow_volatile_for_test=True, now_mono=105.0)
    assert list(gpu_only.lanes.keys()) == ["gpu"]
    assert all(p.lane == "gpu" for p in gpu_only.shared_pools)

    # Without runtime_root, idle_summary is omitted gracefully.
    no_rt = build_queue_view(env.facade(with_runtime=False))
    assert no_rt.idle_summary is None
    assert no_rt.coverage.state is CoverageState.VERIFIED


def test_queue_view_dirty_scope_fence_and_active_gather(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    slot = project.GatherSlotSnapshot(
        machine_name=_M1,
        phase="ACTIVE",
        generation=1,
        op_id=kernel.OperationId("gthop-1"),
        gather_id=kernel.GatherId("gth-1"),
        active_target=project.GatherTargetRef(
            task_id=env.t_gpu.task_id,
            group_name=_G1,
            gather_id=kernel.GatherId("gth-1"),
            generation=kernel.Generation(1),
            owner_scope_key=kernel.ScopeKey(f"ready:group.{_G1.value}"),
        ),
        requested_gpus=2,
        updated_at=_UTC_STR,
    )
    env.put_gather_slot(slot)
    env.mark_dirty(kernel.ScopeKey(f"ready:group.{_G1.value}"), "dirty-tx-1")

    view = build_queue_view(env.facade(), allow_volatile_for_test=True, now_mono=105.0)
    assert view.coverage.state is CoverageState.INCOMPLETE
    assert view.hints
    gather_by_m = {g["machine_name"]: g for g in view.gather_statuses}
    assert gather_by_m[_M1.value]["phase"] == "ACTIVE"
    # P1 #3: unknown group GPU usage must fail closed as unresolved, never fake zero usage.
    assert gather_by_m[_M1.value]["policy_state"] == "unresolved"
    assert "group_usage_unknown" in view.warnings


def test_groups_and_machines_verified_missing_dirty_and_truncated(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    facade = env.facade()

    glist = list_groups(facade)
    assert glist.coverage.state is CoverageState.VERIFIED
    assert glist.total_count == 2
    assert [g["group_name"] for g in glist.groups] == [_G2.value, _G1.value]
    assert glist.to_dict()["total_count"] == 2

    gtrunc = list_groups(facade, limit=1)
    assert gtrunc.coverage.state is CoverageState.PARTIAL
    assert gtrunc.coverage.omitted_count == 1
    assert gtrunc.total_count == 2

    gshow = show_group(facade, _G1.value)
    assert gshow.coverage.state is CoverageState.VERIFIED
    assert gshow.dispatch_state == "active"
    assert gshow.worker_count == 2
    assert dict(gshow.phase_counts) == {"queued": 3, "succeeded": 1}

    gworkers = list_group_workers(facade, _G1.value)
    assert gworkers.coverage.state is CoverageState.VERIFIED
    assert gworkers.total_count == 2
    assert gworkers.workers[0]["scheduling_role"] == "primary"
    assert gworkers.workers[1]["state"] == "draining"
    assert gworkers.workers[1]["scheduling_role"] == "borrow"

    mlist = list_machines(facade)
    assert mlist.coverage.state is CoverageState.VERIFIED
    assert mlist.total_count == 2
    assert [m["machine_name"] for m in mlist.machines] == [_M1.value, _M2.value]

    mdet = machine_detail(facade, _M1.value)
    assert mdet.coverage.state is CoverageState.VERIFIED
    assert mdet.registration_status == "eligible"
    assert mdet.visible_gpus == (0, 1)
    assert mdet.usable_gpus == 2
    assert mdet.free_cpus == 8
    assert mdet.groups == (_G2.value, _G1.value)
    assert mdet.snapshot_age_seconds is not None and mdet.snapshot_age_seconds >= 0.0
    assert mdet.to_dict()["machine_name"] == _M1.value

    # Missing group and machine return honest UNVERIFIED with ReasonRef.
    missing_g = show_group(facade, "no-such-group")
    assert missing_g.coverage.state is CoverageState.UNVERIFIED
    assert missing_g.reason is not None and missing_g.reason.code == "group_not_found"

    missing_w = list_group_workers(facade, "no-such-group")
    assert missing_w.coverage.state is CoverageState.UNVERIFIED
    assert missing_w.reason is not None and missing_w.reason.code == "group_not_found"

    missing_m = machine_detail(facade, "no-such-machine")
    assert missing_m.coverage.state is CoverageState.UNVERIFIED
    assert missing_m.reason is not None and missing_m.reason.code == "machine_not_found"

    # Dirty observation shard degrades show_group honestly.
    obs_scope = project.observation_shard_scope_key(env.t_gpu.task_id)
    env.mark_dirty(obs_scope, "obs-dirty-tx")
    dirty_g = show_group(facade, _G1.value)
    assert dirty_g.coverage.state is CoverageState.INCOMPLETE
    assert dirty_g.worker_count == 2


def test_all_six_queries_zero_write_zero_lock_create_readonly(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    facade = env.facade()

    shared_before = _snapshot_tree(env.shared_root)
    runtime_before = _snapshot_tree(env.runtime_root)
    shared_locks_before = sorted(p.relative_to(env.shared_root).as_posix() for p in env.layout.locks_dir.rglob("*"))
    runtime_locks_before = (
        sorted(p.relative_to(env.runtime_root).as_posix() for p in env.paths.locks_dir.rglob("*"))
        if env.paths.locks_dir.exists()
        else []
    )

    _chmod_tree(env.shared_root, writable=False)
    _chmod_tree(env.runtime_root, writable=False)
    try:
        q = build_queue_view(facade, allow_volatile_for_test=True, now_mono=105.0)
        gl = list_groups(facade)
        gs = show_group(facade, _G1.value)
        gw = list_group_workers(facade, _G1.value)
        ml = list_machines(facade)
        md = machine_detail(facade, _M1.value)
    finally:
        _chmod_tree(env.shared_root, writable=True)
        _chmod_tree(env.runtime_root, writable=True)

    assert q.coverage.state is CoverageState.VERIFIED
    assert gl.coverage.state is CoverageState.VERIFIED
    assert gs.coverage.state is CoverageState.VERIFIED
    assert gw.coverage.state is CoverageState.VERIFIED
    assert ml.coverage.state is CoverageState.VERIFIED
    assert md.coverage.state is CoverageState.VERIFIED

    assert _snapshot_tree(env.shared_root) == shared_before
    assert _snapshot_tree(env.runtime_root) == runtime_before
    shared_locks_after = sorted(p.relative_to(env.shared_root).as_posix() for p in env.layout.locks_dir.rglob("*"))
    runtime_locks_after = (
        sorted(p.relative_to(env.runtime_root).as_posix() for p in env.paths.locks_dir.rglob("*"))
        if env.paths.locks_dir.exists()
        else []
    )
    assert shared_locks_after == shared_locks_before
    assert runtime_locks_after == runtime_locks_before


def test_queue_module_never_uses_external_vram_observer_cache() -> None:
    queue_py = (
        Path(__file__).resolve().parents[4] / "src" / "qqtools" / "plugins" / "qexp" / "app" / "queries" / "queue.py"
    )
    source = queue_py.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(queue_py))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "ExternalVramObserver"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "load_cached_readonly"


def test_r1_local_identity_isolation_partial_telemetry_and_no_double_omitted(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    facade = env.facade()

    # P1 #2: Filtering by remote machine m2 on runtime m1 must never attribute m1 capacity to m2.
    m2_view = build_queue_view(facade, machine_name=_M2.value, allow_volatile_for_test=True)
    m2_entry = next(m for m in m2_view.machines if m.machine_name == _M2.value)
    assert m2_entry.capacity_known is False
    assert m2_entry.visible_gpus == ()
    assert m2_entry.free_cpus == 0

    # A missing fault section must reject GPU data.
    path = env.paths.diagnostics_telemetry_file
    sample = storage.read_json_limited(path, max_bytes=193 * 1024, record_type="agent_telemetry")
    storage.atomic_replace_json(path, dict(sample, faults=None))
    partial_view = build_queue_view(facade, allow_volatile_for_test=True)
    m1_entry = next(m for m in partial_view.machines if m.machine_name == _M1.value)
    assert m1_entry.capacity_known is False
    assert m1_entry.visible_gpus == ()
    assert "telemetry_partial" in partial_view.warnings

    # P2 #5: Second paused task with limit=1 must report omitted_count==1 (not doubled to 2).
    t_paused_2 = env.put_task(_tid(5), group=_G1, lane=kernel.Lane.GPU, gpus=1, rank=50, paused=True)
    env.publish_obs([t_paused_2], "paused2")
    env.clean_all_obs_and_catalog("paused2")
    limited = build_queue_view(facade, limit=1, allow_volatile_for_test=True, now_mono=105.0)
    assert limited.coverage.state is CoverageState.PARTIAL
    assert len(limited.paused_queued_task_ids) == 1
    assert limited.coverage.omitted_count == 1


def test_r2_stale_mono_and_unverified_owner_reject_gpu_probe(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    facade = env.facade()

    # Stale monotonic snapshot (200.0 - 100.0 > 15.0) must reject gpu_probe -> capacity_known=False.
    stale_view = build_queue_view(facade, allow_volatile_for_test=True, now_mono=200.0)
    m1_stale = next(m for m in stale_view.machines if m.machine_name == _M1.value)
    assert m1_stale.capacity_known is False
    assert m1_stale.visible_gpus == ()
    assert "telemetry_progress_stale" in stale_view.warnings

    # Unverified owner (lifecycle without live owner) must reject gpu_probe -> capacity_known=False.
    storage.atomic_replace_json(
        env.paths.agent_lifecycle_file,
        {
            "schema_version": 2,
            "state": "STOPPED",
            "runtime_id": env.runtime_id.value,
            "startup_sequence": 2,
            "registry_revision": 1,
            "exiting_from_wake_turn": None,
            "owner": None,
            "owner_exited": True,
            "handover": None,
            "updated_at": _UTC_STR,
            "local_wake_turn": 0,
        },
    )
    unver_view = build_queue_view(facade, allow_volatile_for_test=True, now_mono=105.0)
    m1_unver = next(m for m in unver_view.machines if m.machine_name == _M1.value)
    assert m1_unver.capacity_known is False
    assert m1_unver.visible_gpus == ()
    assert "telemetry_process_unverified" in unver_view.warnings


def test_r3_complete_telemetry_missing_freshness_or_pid_mismatch_rejected(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    facade = env.facade()

    path = env.paths.diagnostics_telemetry_file
    sample = storage.read_json_limited(path, max_bytes=193 * 1024, record_type="agent_telemetry")
    completed = sample["health"]["reactor"].pop("last_completed_mono")
    storage.atomic_replace_json(path, sample)
    missing_mono = build_queue_view(facade, allow_volatile_for_test=True, now_mono=105.0)
    m1_no_mono = next(m for m in missing_mono.machines if m.machine_name == _M1.value)
    assert m1_no_mono.capacity_known is False
    assert m1_no_mono.visible_gpus == ()
    assert "telemetry_partial" in missing_mono.warnings

    sample["health"]["reactor"]["last_completed_mono"] = completed
    sample["health"]["process"]["pid"] += 99999
    storage.atomic_replace_json(path, sample)
    bad_pid = build_queue_view(facade, allow_volatile_for_test=True, now_mono=105.0)
    m1_bad_pid = next(m for m in bad_pid.machines if m.machine_name == _M1.value)
    assert m1_bad_pid.capacity_known is False
    assert m1_bad_pid.visible_gpus == ()
    assert "telemetry_partial" in bad_pid.warnings


def test_r1_groups_missing_dir_unresolved_entry_missing_lock_and_bounded_total(tmp_path: Path) -> None:
    env = _FixtureEnv(tmp_path)
    facade = env.facade()

    # P2 #6: Add 3rd group 'alpha-grp'; limit=2 must pick lexicographically smallest 2 and report total_count=3.
    env.put_group(kernel.GroupName("alpha-grp"), {_M1.value: project.GroupWorkerEntry("active", "primary", 2, 1)})
    bounded = list_groups(facade, limit=2)
    assert [g["group_name"] for g in bounded.groups] == ["alpha-grp", _G2.value]
    assert bounded.total_count == 3
    assert bounded.coverage.state is CoverageState.PARTIAL
    assert bounded.coverage.omitted_count == 1

    # P1 #1a: Unresolved empty directory under groups/ must degrade coverage instead of returning VERIFIED.
    ghost = env.layout.groups_dir / "ghost-grp"
    ghost.mkdir()
    with_ghost = list_groups(facade)
    assert with_ghost.coverage.state is CoverageState.INCOMPLETE
    assert with_ghost.coverage.omitted_count == 1
    assert "group_unresolved:ghost-grp" in with_ghost.warnings
    ghost.rmdir()

    # P1 #1b: Missing groups/ directory must return UNVERIFIED (never VERIFIED empty list).
    backup_groups = env.shared_root / "groups_backup"
    env.layout.groups_dir.rename(backup_groups)
    try:
        missing_dir = list_groups(facade)
        assert missing_dir.coverage.state is CoverageState.UNVERIFIED
        assert missing_dir.reason is not None and missing_dir.reason.code == "directory_missing"
    finally:
        backup_groups.rename(env.layout.groups_dir)

    # P1 #1c: Missing locks/schema.lock must return UNVERIFIED / fence_lock_missing without recreating lock.
    schema_lock = env.layout.schema_lock_file
    backup_lock = env.shared_root / "schema.lock.bak"
    schema_lock.rename(backup_lock)
    try:
        no_lock_g = list_groups(facade)
        no_lock_m = list_machines(facade)
        assert no_lock_g.coverage.state is CoverageState.UNVERIFIED
        assert no_lock_g.reason is not None and no_lock_g.reason.code == "fence_lock_missing"
        assert no_lock_m.coverage.state is CoverageState.UNVERIFIED
        assert no_lock_m.reason is not None and no_lock_m.reason.code == "fence_lock_missing"
        assert not schema_lock.exists()
    finally:
        backup_lock.rename(schema_lock)


def _setup_live_remote_summary_env(tmp_path: Path) -> tuple[_FixtureEnv, datetime]:
    env = _FixtureEnv(tmp_path)
    now_utc = datetime.now(timezone.utc)
    obs_str = kernel.format_utc_seconds(now_utc - timedelta(seconds=5))

    # Renew m1 and m2 registrations with active leases and publish full worker-shaped summary.json snapshots.
    out1 = env.proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_M1,
            runtime_id=_RT1,
            registration_generation=kernel.Incarnation("reg-gen-1"),
            lease_ttl_seconds=600.0,
            now_utc=now_utc,
        ),
        actor=_actor(machine=_M1, runtime_id=_RT1, reg_gen="reg-gen-1"),
    )
    out2 = env.proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=_M2,
            runtime_id=_RT2,
            registration_generation=kernel.Incarnation("reg-gen-2"),
            lease_ttl_seconds=600.0,
            now_utc=now_utc,
        ),
        actor=_actor(machine=_M2, runtime_id=_RT2, reg_gen="reg-gen-2"),
    )
    assert out1.record is not None and out2.record is not None
    rec1, rec2 = out1.record, out2.record
    for rec, payload in (
        (
            rec1,
            {
                "stop_snapshot": False,
                "observed_at": obs_str,
                "usable_gpu_count": 2,
                "free_gpu_count": 1,
                "free_cpu_count": 8,
                "drain_active": False,
                "visible_gpu_ids": [0, 1],
                "reserved_gpu_ids": [],
                "draining_gpu_ids": [],
                "external_busy_gpu_ids": [1],
                "external_vram_policy": "skip-busy",
                "gpu_discovery_status": "available",
            },
        ),
        (
            rec2,
            {
                "stop_snapshot": False,
                "observed_at": obs_str,
                "usable_gpu_count": 4,
                "free_gpu_count": 3,
                "free_cpu_count": 12,
                "drain_active": False,
                "visible_gpu_ids": [0, 1, 2, 3],
                "reserved_gpu_ids": [],
                "draining_gpu_ids": [],
                "external_busy_gpu_ids": [3],
                "external_vram_policy": "skip-busy",
                "gpu_discovery_status": "available",
            },
        ),
    ):
        m_actor = _actor(machine=rec.machine_name, runtime_id=rec.runtime_id, reg_gen=rec.registration_generation.value)
        env.proj.publish_machine_snapshot(
            MachineSnapshotRequest(
                machine_name=rec.machine_name,
                runtime_id=rec.runtime_id,
                registration_generation=rec.registration_generation,
                section="summary",
                payload=payload,
                updated_at=now_utc,
            ),
            actor=m_actor,
        )

    # Make m2 active in _G1 so m2 receives candidate classification too.
    env.put_group(
        _G1,
        {
            _M1.value: project.GroupWorkerEntry("active", "primary", 4, 2),
            _M2.value: project.GroupWorkerEntry("active", "borrow", None, 1),
        },
    )
    env.ready.rebuild_owner(kernel.ScopeKey(f"ready:group.{_G1.value}"), actor=_actor(), updated_at=_UTC)
    env.clean_scope(kernel.ScopeKey(f"ready:group.{_G1.value}"), "grp1-live-cln")
    return env, now_utc


def test_queue_remote_capacity_local_parity_and_readonly_remote_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, _now_utc = _setup_live_remote_summary_env(tmp_path)

    # Configure local m1 with skip-busy to match published m1 summary (external_busy=[1] -> usable=1).
    cfg_store = MachineConfigStore(env.paths)
    cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=kernel.Revision(2),
            machine_name=_M1,
            agent_mode="daemon",
            loop_interval_s=5.0,
            updated_at=_UTC_STR,
            external_vram_policy="skip-busy",
        )
    )

    facade = env.facade()
    shared_before = _snapshot_tree(env.shared_root)
    runtime_before = _snapshot_tree(env.runtime_root)
    _chmod_tree(env.shared_root, writable=False)
    _chmod_tree(env.runtime_root, writable=False)
    try:
        view = build_queue_view(facade, allow_volatile_for_test=True, now_mono=105.0)
        assert list_groups(facade).coverage.state is CoverageState.VERIFIED
        assert show_group(facade, _G1.value).coverage.state is CoverageState.VERIFIED
        assert list_group_workers(facade, _G1.value).coverage.state is CoverageState.VERIFIED
        assert list_machines(facade).coverage.state is CoverageState.VERIFIED
        assert machine_detail(facade, _M2.value).coverage.state is CoverageState.VERIFIED
    finally:
        _chmod_tree(env.shared_root, writable=True)
        _chmod_tree(env.runtime_root, writable=True)

    assert _snapshot_tree(env.shared_root) == shared_before
    assert _snapshot_tree(env.runtime_root) == runtime_before
    assert view.coverage.state is CoverageState.VERIFIED
    by_m = {m.machine_name: m for m in view.machines}
    # Local m1 (skip-busy, visible=[0,1], ext_busy=[1]) matches published m1 summary: usable=1, free_cpus=8.
    assert by_m[_M1.value].capacity_known is True
    assert by_m[_M1.value].visible_gpus == (0, 1)
    assert by_m[_M1.value].usable_gpus == 1
    assert by_m[_M1.value].free_cpus == 8
    # Remote m2 (skip-busy, visible=[0,1,2,3], ext_busy=[3]) resolves from live summary: usable=3, free_cpus=12.
    assert by_m[_M2.value].capacity_known is True
    assert by_m[_M2.value].gpu_capacity_known is True
    assert by_m[_M2.value].visible_gpus == (0, 1, 2, 3)
    assert by_m[_M2.value].usable_gpus == 3
    assert by_m[_M2.value].free_cpus == 12
    m2_gpu_cand = next(c for c in by_m[_M2.value].candidates if c["task_id"] == env.t_gpu.task_id.value)
    assert m2_gpu_cand["status"] == "runnable"

    # Local backpressure_active=True zeroes both usable_gpus and free_cpus even when reserved GPUs are held.
    orig_observe = CapacityLedger.observe_readonly

    def _bp_observe(self: CapacityLedger) -> Any:
        occ = orig_observe(self)
        return type(occ)(
            held_gpu_ids=frozenset({0}),
            held_cpu_slots=occ.held_cpu_slots,
            held_record_count=1,
            drain_shared_count=occ.drain_shared_count,
            cleanup_count=occ.cleanup_count,
            total_record_count=1,
            backpressure_active=True,
            capacity_uncertain=False,
            census_complete=True,
            per_project_held_gpu_ids=occ.per_project_held_gpu_ids,
            per_project_held_cpu_slots=occ.per_project_held_cpu_slots,
        )

    monkeypatch.setattr(CapacityLedger, "observe_readonly", _bp_observe)
    bp_view = build_queue_view(facade, allow_volatile_for_test=True, now_mono=105.0)
    bp_by_m = {m.machine_name: m for m in bp_view.machines}
    assert bp_by_m[_M1.value].capacity_known is True
    assert bp_by_m[_M1.value].usable_gpus == 0
    assert bp_by_m[_M1.value].free_cpus == 0
    assert bp_by_m[_M2.value].capacity_known is True
    assert bp_by_m[_M2.value].usable_gpus == 3


def test_queue_local_runtime_three_states_and_cli_porcelain_uninitialized(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.app.cli import dispatch

    env, _now_utc = _setup_live_remote_summary_env(tmp_path)

    # State 1 (local failure isolation): stale local telemetry keeps m1 capacity_known=False (never falls back to m1's
    # live shared summary), while remote m2 still resolves capacity_known=True.
    stale_view = build_queue_view(env.facade(), allow_volatile_for_test=True, now_mono=200.0)
    stale_by_m = {m.machine_name: m for m in stale_view.machines}
    assert stale_by_m[_M1.value].capacity_known is False
    assert stale_by_m[_M2.value].capacity_known is True
    assert stale_by_m[_M2.value].usable_gpus == 3

    # State 2a (facade without runtime_root): both live machines resolve from shared summaries.
    no_rt_view = build_queue_view(env.facade(with_runtime=False))
    no_rt_by_m = {m.machine_name: m for m in no_rt_view.machines}
    assert no_rt_by_m[_M1.value].capacity_known is True
    assert no_rt_by_m[_M1.value].usable_gpus == 1
    assert no_rt_by_m[_M2.value].capacity_known is True
    assert no_rt_by_m[_M2.value].usable_gpus == 3

    # State 2b (real CLI dispatch_cli -> _porcelain_queue on uninitialized default HOME & nonexistent runtime_root).
    fresh_home = tmp_path / "fresh-home"
    fresh_home.mkdir()
    for rt_arg, cli_env in (
        (None, {"HOME": os.fspath(fresh_home)}),
        (tmp_path / "never-initialized-rt", {}),
    ):
        stdout, stderr = io.StringIO(), io.StringIO()
        rc = dispatch.dispatch_cli(
            ["queue", "-p", os.fspath(env.shared_root.parent), "--json"],
            runtime_root=rt_arg,
            stdout=stdout,
            stderr=stderr,
            cwd=env.shared_root.parent,
            env=cli_env,
        )
        assert rc == 0, f"stderr={stderr.getvalue()}"
        parsed = json.loads(stdout.getvalue())
        cli_by_m = {m["machine_name"]: m for m in parsed["machines"]}
        assert cli_by_m[_M1.value]["capacity_known"] is True
        assert cli_by_m[_M2.value]["capacity_known"] is True
        assert cli_by_m[_M2.value]["usable_gpus"] == 3

    # Also verify empty existing runtime dir lacking both identity.json and config.json resolves remote capacity.
    empty_rt = tmp_path / "empty-uninit-rt"
    empty_rt.mkdir()
    empty_view = build_queue_view(
        QueryFacade(runtime_root=empty_rt, shared_root=env.shared_root, process_wide_guard=True),
        allow_volatile_for_test=True,
    )
    empty_by_m = {m.machine_name: m for m in empty_view.machines}
    assert empty_by_m[_M1.value].capacity_known is True
    assert empty_by_m[_M2.value].capacity_known is True
    assert empty_by_m[_M2.value].usable_gpus == 3

    # State 3a (runtime_unavailable: runtime_root is a regular file): fallback disabled for all machines.
    bad_file_rt = tmp_path / "not-a-dir-rt"
    bad_file_rt.write_text("oops", encoding="utf-8")
    unavail_view = build_queue_view(
        QueryFacade(runtime_root=bad_file_rt, shared_root=env.shared_root, process_wide_guard=True),
        allow_volatile_for_test=True,
    )
    assert "runtime_unavailable" in unavail_view.warnings
    assert all(m.capacity_known is False for m in unavail_view.machines)

    # State 3b (corrupt config.json -> agent_config_unreadable): fallback disabled for all machines.
    orig_cfg = env.paths.config_file.read_bytes()
    env.paths.config_file.write_text("{corrupt", encoding="utf-8")
    corrupt_cfg_view = build_queue_view(env.facade(), allow_volatile_for_test=True, now_mono=105.0)
    assert "agent_config_unreadable" in corrupt_cfg_view.warnings
    assert all(m.capacity_known is False for m in corrupt_cfg_view.machines)

    # State 3c (identity.json exists while config.json is missing): fallback disabled for all machines.
    env.paths.config_file.unlink()
    missing_cfg_view = build_queue_view(env.facade(), allow_volatile_for_test=True, now_mono=105.0)
    assert all(m.capacity_known is False for m in missing_cfg_view.machines)
    env.paths.config_file.write_bytes(orig_cfg)
