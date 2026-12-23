"""Integration tests for ``qqtools.plugins.qexp.entry.agent`` (Card G3-E03)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.entry import agent as entry_agent
from qqtools.plugins.qexp.execution import AttemptSupervisor
from qqtools.plugins.qexp.isolation import OperationKind, SubmitReceipt
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    Epoch,
    ExpectedRevision,
    Incarnation,
    InstanceId,
    MachineName,
    PrincipalCapabilities,
    ProjectId,
    RequestId,
    Revision,
    TaskId,
    TxId,
    ValidationError,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    ProjectBinding,
    ProjectRegistry,
    ProvisionalReserveRequest,
    ReservedProvisional,
    SendGateCommitted,
)
from qqtools.plugins.qexp.storage import IoBoundaryViolationError, forbid_root_io_guard, read_bytes_limited

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
ENTRY_AGENT_PATH = SRC_ROOT / "qqtools" / "plugins" / "qexp" / "entry" / "agent.py"
_NOW_UTC = "2026-12-22T08:00:00Z"
_MACH = MachineName("node-entry-agent-test")
_FORBIDDEN_MODULE_PREFIXES: tuple[str, ...] = (
    "qqtools.plugins.qexp.project",
    "qqtools.plugins.qexp.projections",
    "qqtools.plugins.qexp.app.cli",
    "qqtools.plugins.qexp.app.queries",
    "qqtools.plugins.qexp.app.commands",
    "qqtools.plugins.qexp.app.progress",
    "qqtools.plugins.qexp.app.formatting",
    "qqtools.plugins.qexp.app.notifications.delivery",
    "qqtools.plugins.qexp.app.notifications.feishu",
    "qqtools.plugins.qexp.app.notifications.models",
    "rich",
    "qqtools.plugins.qexp_v2",
)


@pytest.fixture
def persistent_dir() -> Iterator[Path]:
    """Provide a persistent local directory on ``/tmp`` for ``MachinePaths`` (``/dev/shm`` is volatile)."""
    with tempfile.TemporaryDirectory(prefix="qexp-v2-entry-agent-", dir="/tmp") as raw_dir:
        yield Path(raw_dir)


def _init_machine_runtime(runtime_dir: Path, *, loop_interval_s: float = 0.1) -> tuple[MachinePaths, Any]:
    paths = MachinePaths(runtime_dir)
    paths.ensure_layout()
    ident = MachineIdentity(paths)
    ident_rec = ident.load_or_initialize(seed="entry-agent-test-seed", now_iso=_NOW_UTC)
    lifecycle = AgentLifecycleStore(paths)
    lifecycle.initialize_fresh(runtime_id=ident_rec.runtime_id, registry_revision=Revision(0), now_iso=_NOW_UTC)
    cfg_store = MachineConfigStore(paths)
    cfg_store.save_config(
        AgentConfig(
            schema_version=2,
            revision=Revision(1),
            machine_name=_MACH,
            agent_mode="daemon",
            loop_interval_s=loop_interval_s,
            updated_at=_NOW_UTC,
        ),
        expected_revision=None,
    )
    return paths, ident_rec


def _register_binding(paths: MachinePaths, runtime_id: Any, shared_root: Path, project_id: str = "proj-a") -> None:
    shared_root.mkdir(parents=True, exist_ok=True)
    ProjectRegistry(paths).upsert_binding(
        ProjectBinding(
            project_id=ProjectId(project_id),
            shared_root=os.fspath(shared_root),
            machine_name=_MACH,
            enabled=True,
            binding_generation=Incarnation("inc-0001"),
            runtime_id=runtime_id,
            runtime_root=os.fspath(paths.root),
        )
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _wait_for_active_instance(
    proc: subprocess.Popen[str],
    instance_file: Path,
    *,
    require_ready: bool = False,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            pytest.fail(f"entry.agent exited prematurely ({proc.returncode}): stdout={out!r} stderr={err!r}")
        if instance_file.is_file():
            try:
                data = _read_json(instance_file)
            except ValueError:
                data = {}
            pid_match = data.get("process", {}).get("pid") == proc.pid
            ready_ok = (not require_ready) or (data.get("ready") is True)
            if data.get("phase") == "active" and pid_match and ready_ok:
                return data
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for diagnostics/instance.json active (require_ready={require_ready})")


def test_entry_agent_has_no_hardcoded_package_name() -> None:
    source = ENTRY_AGENT_PATH.read_text(encoding="utf-8")
    assert "qexp_v2" not in source


def test_p0_c8_p6_fresh_python_I_entry_agent_main_isolation_and_ready(persistent_dir: Path) -> None:
    paths, ident_rec = _init_machine_runtime(persistent_dir / "runtime", loop_interval_s=0.1)
    _register_binding(paths, ident_rec.runtime_id, persistent_dir / "shared_proj")
    script = """
import json
import sys

src_root, runtime_root, forbidden_raw = sys.argv[1], sys.argv[2], sys.argv[3]
forbidden = json.loads(forbidden_raw)
sys.path.insert(0, src_root)

import qqtools.plugins.qexp.entry.agent as entry_agent

rc = entry_agent.main([
    "--machine-runtime-root", runtime_root,
    "--loop-interval", "0.1",
    "--available-gpus", "0",
])
loaded = sorted(sys.modules)
violations = [
    mod for mod in loaded
    if any(mod == prefix or mod.startswith(prefix + ".") for prefix in forbidden)
]
print(json.dumps({
    "rc": rc,
    "violations": violations,
    "cleanup_loaded": "qqtools.plugins.qexp.app.notifications.cleanup" in sys.modules,
    "exports": list(entry_agent.__all__),
}))
"""
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", script, str(SRC_ROOT), str(paths.root), json.dumps(_FORBIDDEN_MODULE_PREFIXES)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        active = _wait_for_active_instance(proc, paths.diagnostics_instance_file, require_ready=True)
        assert active["ready"] is True
        assert active["waiting_for_first_registration"] is False
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=5.0)
        assert proc.returncode == 0, f"Unexpected exit {proc.returncode}: stdout={stdout!r} stderr={stderr!r}"
        payload = json.loads(stdout)
        assert payload["rc"] == 0
        assert payload["violations"] == [], f"Unexpected forbidden imports: {payload['violations']}"
        assert payload["cleanup_loaded"] is True
        assert set(payload["exports"]) >= {
            "GUARD_REASON",
            "build_agent_argv",
            "build_shared_root_guard_predicate",
            "main",
            "managed_agent_daemon",
            "parse_agent_args",
        }
        assert "assemble_agent_daemon" not in payload["exports"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_forbid_root_io_guard_zero_stat_lstat_symlink_and_corrupt_fail_closed(
    persistent_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, ident_rec = _init_machine_runtime(persistent_dir / "runtime")
    shared_root = persistent_dir / "shared_proj"
    _register_binding(paths, ident_rec.runtime_id, shared_root)
    secret_file = shared_root / "project" / "identity.json"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.write_text('{"id": "proj-a"}', encoding="utf-8")

    alias = persistent_dir / "alias_to_shared"
    alias.symlink_to(shared_root)
    local_ok = paths.root / "local-ok.txt"
    local_ok.write_bytes(b"ok")
    qexp_path = persistent_dir / "any" / ".qexp" / "foo"

    stat_calls: list[str] = []
    real_lstat, real_stat = os.lstat, os.stat

    def _record(kind: str, path: Any) -> None:
        if isinstance(path, (str, bytes, os.PathLike)):
            stat_calls.append(f"{kind}:{os.fsdecode(os.fspath(path))}")

    def _spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        _record("lstat", path)
        return real_lstat(path, *args, **kwargs)

    def _spy_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        _record("stat", path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _spy_lstat)
    monkeypatch.setattr(os, "stat", _spy_stat)

    shared_root_str = os.fspath(shared_root)
    predicate = entry_agent.build_shared_root_guard_predicate(ProjectRegistry(paths))
    assert not any(shared_root_str in call for call in stat_calls)

    install_count = len(stat_calls)
    with forbid_root_io_guard(predicate, reason=entry_agent.GUARD_REASON, process_wide=True):
        assert len(stat_calls) == install_count
        assert read_bytes_limited(local_ok, max_bytes=64) == b"ok"

        for blocked_target in (secret_file, qexp_path, alias / "project" / "identity.json"):
            with pytest.raises(IoBoundaryViolationError):
                read_bytes_limited(blocked_target, max_bytes=1024)

        thread_errors: dict[str, BaseException] = {}

        def _worker() -> None:
            for label, target in (("shared", secret_file), ("qexp", qexp_path)):
                try:
                    read_bytes_limited(target, max_bytes=1024)
                except BaseException as exc:  # noqa: BLE001
                    thread_errors[label] = exc

        worker = threading.Thread(target=_worker)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert isinstance(thread_errors.get("shared"), IoBoundaryViolationError)
        assert isinstance(thread_errors.get("qexp"), IoBoundaryViolationError)

        # Dynamically registered shared root is also blocked with zero shared-root stat/lstat.
        shared_root_2 = persistent_dir / "shared_proj_2"
        shared_root_2.mkdir(parents=True, exist_ok=True)
        shared_root_2_file = shared_root_2 / "project" / "identity.json"
        shared_root_2_file.parent.mkdir(parents=True, exist_ok=True)
        shared_root_2_file.write_text('{"id": "proj-b"}', encoding="utf-8")
        reg_data = _read_json(paths.projects_registry_file)
        reg_data["revision"] += 1
        reg_data["bindings"].append(
            {
                "project_id": "proj-b",
                "shared_root": os.fspath(shared_root_2),
                "machine_name": _MACH.value,
                "enabled": True,
                "binding_generation": "inc-0001",
                "runtime_id": ident_rec.runtime_id.value,
                "runtime_root": os.fspath(paths.root),
                "recovery_operation_id": None,
                "recovery_previous_generation": None,
                "recovery_confirmed_at": None,
            }
        )
        paths.projects_registry_file.write_text(json.dumps(reg_data), encoding="utf-8")
        with pytest.raises(IoBoundaryViolationError):
            read_bytes_limited(shared_root_2_file, max_bytes=1024)

        # Corrupt projects-registry.json during refresh fails closed.
        paths.projects_registry_file.write_text("{not-json", encoding="utf-8")
        with pytest.raises(IoBoundaryViolationError):
            read_bytes_limited(local_ok, max_bytes=64)

    shared_root_2_str = os.fspath(shared_root_2)
    assert not any(shared_root_str in call or shared_root_2_str in call for call in stat_calls)


def test_available_gpus_parsing_wiring_and_exit_stack_cleanup(
    persistent_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(entry_agent, "assemble_agent_daemon")
    assert "assemble_agent_daemon" not in entry_agent.__all__
    paths, ident_rec = _init_machine_runtime(persistent_dir / "runtime")
    shared_root = persistent_dir / "shared_proj"
    _register_binding(paths, ident_rec.runtime_id, shared_root)
    inst_id = InstanceId("a" * 32)

    assert entry_agent.parse_agent_args(
        ["--machine-runtime-root", str(paths.root), "--available-gpus", "2,0"]
    ).available_gpus == (0, 2)
    assert (
        entry_agent.parse_agent_args(["--runtime-root", str(paths.root), "--available-gpus", "none"]).available_gpus
        == ()
    )
    assert (
        entry_agent.parse_agent_args(["--runtime-root", str(paths.root), "--available-gpus", ""]).available_gpus == ()
    )
    assert entry_agent.parse_agent_args(["--runtime-root", str(paths.root)]).available_gpus is None

    for bad_spec in ("0,0", "-1", "abc", "0, 1", "0-2", "0,"):
        with pytest.raises(ValidationError):
            entry_agent.parse_agent_args(["--runtime-root", str(paths.root), "--available-gpus", bad_spec])

    argv = entry_agent.build_agent_argv(
        paths.root,
        instance_id=inst_id,
        available_gpus=(2, 0),
        loop_interval_s=0.25,
        capture_mode="foreground_managed_only",
    )
    assert argv[1:3] == ("-m", "qqtools.plugins.qexp.entry.agent")
    roundtrip = entry_agent.parse_agent_args(argv[3:])
    assert (roundtrip.runtime_root, roundtrip.instance_id, roundtrip.available_gpus) == (paths.root, inst_id, (0, 2))
    assert (roundtrip.loop_interval_s, roundtrip.capture_mode) == (0.25, "foreground_managed_only")

    with entry_agent.managed_agent_daemon(roundtrip) as daemon:
        assert daemon._config.available_gpus == (0, 2)
        assert len(daemon._config.periodic_hooks) == 1
        assert isinstance(daemon._supervisor, AttemptSupervisor)
        required_shared = (
            PrincipalCapabilities.OBSERVE
            | PrincipalCapabilities.PUBLISH_EXECUTION_STATE
            | PrincipalCapabilities.CLAIM_AND_RENEW
        )
        assert (daemon._supervisor._capabilities.value & required_shared.value) == required_shared.value
        assert daemon._execution_sync_sink is not None
        assert daemon._responsibility_sink is not None
        assert daemon._idle_controller_factory is not None
        daemon._config.periodic_hooks[0](time.monotonic())

        # Seed a real MAY_HAVE_SENT responsibility and verify reconciliation submits ReconcileTx through sync_sink -> port.
        ledger = daemon._capacity
        ledger.run_cold_start_census(blocking=True)
        ledger.initialize_preemptible_lease_slot(
            runtime_generation=1, capabilities=PrincipalCapabilities.MUTATE_CAPACITY, blocking=True
        )
        acq_id = AcquisitionId("acq-entry-agent-r2")
        res_prov = ledger.reserve_provisional(
            ProvisionalReserveRequest(
                project_id=ProjectId("proj-a"),
                shared_root=shared_root,
                machine_name=_MACH,
                binding_generation=Incarnation("inc-0001"),
                task_id=TaskId("000000000001"),
                group_name=None,
                lane="gpu",
                gpu_ids=(0,),
                cpu_slots=None,
                admission_role="primary",
                admitted_as_borrow=False,
                gpu_limit_gpus=None,
                group_worker_set_epoch=None,
                worker_state_epoch=None,
                expected_registry_revision=Revision(1),
                acquisition_id=acq_id,
            ),
            capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
            blocking=True,
        )
        assert isinstance(res_prov, ReservedProvisional)
        gate_res = ledger.commit_send_gate(
            acq_id,
            ExpectedRevision(Revision(res_prov.record.rev)),
            capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
            tx_id=TxId("1" * 32),
            epoch=Epoch(1),
            request_id=RequestId("2" * 32),
            blocking=True,
        )
        assert isinstance(gate_res, SendGateCommitted)

        submitted: list[Any] = []

        def _capture_submit(request: Any, *, gate_token: Any = None) -> SubmitReceipt:
            submitted.append(request)
            return SubmitReceipt(
                request_id=request.request_id,
                tx_id=request.tx_id,
                operation_kind=request.operation_kind,
                binding_key=request.binding_key,
                executor_epoch=Epoch(1),
                worker_slot=0,
                accepted_at_mono=time.monotonic(),
            )

        daemon._port.submit = _capture_submit  # type: ignore[method-assign]
        daemon._supervisor.cold_start_census(WorkBudget(WorkBudgetPolicy(64, 128, 50), clock_ns=time.monotonic_ns))
        daemon._supervisor.step_sync_and_reconcile(
            WorkBudget(WorkBudgetPolicy(16, 64, 50), clock_ns=time.monotonic_ns),
            emit_shared=True,
            allow_local_commits=False,
        )
        assert any(req.operation_kind is OperationKind.RECONCILE_TX for req in submitted)

    # Assembly failure after DetachedRunnerLauncher() closes launcher cleanly via ExitStack.
    closed_events: list[str] = []
    real_launcher_cls = entry_agent.DetachedRunnerLauncher

    class _SpyLauncher(real_launcher_cls):
        def close(self, *, timeout_seconds: float = 0.5) -> None:
            closed_events.append("launcher_closed")
            super().close(timeout_seconds=timeout_seconds)

    def _boom_port(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("boom_port")

    monkeypatch.setattr(entry_agent, "DetachedRunnerLauncher", _SpyLauncher)
    monkeypatch.setattr(entry_agent, "PooledWorkerPort", _boom_port)
    with pytest.raises(RuntimeError, match="boom_port"):
        with entry_agent.managed_agent_daemon(roundtrip):
            pass
    assert closed_events == ["launcher_closed"]


def test_real_entry_agent_subprocess_lifecycle_ready_and_sigterm(persistent_dir: Path) -> None:
    paths, ident_rec = _init_machine_runtime(persistent_dir / "runtime", loop_interval_s=0.1)
    _register_binding(paths, ident_rec.runtime_id, persistent_dir / "shared_proj")
    argv = entry_agent.build_agent_argv(paths.root, available_gpus=(0,), loop_interval_s=0.1)
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)

    proc = subprocess.Popen(list(argv), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        active = _wait_for_active_instance(proc, paths.diagnostics_instance_file, require_ready=True)
        assert active["ready"] is True

        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=5.0)
        assert proc.returncode == 0, f"Unexpected exit {proc.returncode}: stdout={stdout!r} stderr={stderr!r}"

        stopped_payload = _read_json(paths.diagnostics_instance_file)
        assert stopped_payload["phase"] == "stopped"
        assert stopped_payload["stop_reason"] == "signal_term"
        lifecycle_data = _read_json(paths.agent_lifecycle_file)
        assert lifecycle_data["state"] == "STOPPED"
        assert lifecycle_data["owner_exited"] is True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_live_daemon_idle_gpu_does_not_starve_cpu_only_task(
    persistent_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3 live-daemon regression: idle GPU + free CPU slots + only CPU queued work dispatches and completes."""
    import secrets
    import threading
    from datetime import datetime, timezone

    from qqtools.plugins.qexp import kernel, machine, project, storage
    from qqtools.plugins.qexp.app.commands import submission as sub_cmd
    from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts
    from qqtools.plugins.qexp.machine.external_vram import NvmlGpuSample
    from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS, MountQualificationRecord
    from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
    from qqtools.plugins.qexp.project.scope_fence import CommitScopeRebuildRequest
    from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest

    now_utc = kernel.format_utc_seconds(datetime.now(timezone.utc))
    machine_name = _MACH
    shared_root = persistent_dir / "project" / ".qexp"
    runtime_root = persistent_dir / "runtime"
    workdir = persistent_dir / "work"
    shared_root.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    paths, ident_rec = _init_machine_runtime(runtime_root, loop_interval_s=0.1)
    machine.CapacityLedger(paths, runtime_id=ident_rec.runtime_id, runtime_generation=1).set_cpu_lane_capacity(
        2, blocking=True
    )

    project_id = kernel.ProjectId("proj-gpu-cpu-live")
    reg_gen = kernel.Incarnation("inc-gpu-cpu-0001")
    store = project.ProjectStore(shared_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=True)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine_name)
    store.initialize_project(actor=cli_actor, project_id=project_id)
    cat_snap = store.reader.read_scope_fence(kernel.ScopeKey("ready:catalog"))
    assert cat_snap is not None
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(kernel.ScopeKey("ready:catalog"))),
    ):
        store.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=kernel.ScopeKey("ready:catalog"),
                expected_rev=kernel.ExpectedRevision(cat_snap.rev),
                tx_id=kernel.TxId(f"rebuild-cat-{secrets.token_hex(6)}"),
                covered_rev=cat_snap.rev.value + 1,
                domain_meta={"owner_keys_digest": storage.canonical_json_digest([])},
                updated_at=now_utc,
            ),
            actor=cli_actor,
        )
    store.write_mount_qualification(
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(shared_root),
            qualified_at=now_utc,
            endpoints=("node-a", "node-b"),
            report_digest=kernel.Digest("a" * 64),
            checks=tuple((c, True) for c in sorted(REQUIRED_CLASS_A_CHECKS)),
        ),
        actor=cli_actor,
    )
    host_id, _boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    store.register_machine(
        RegisterMachineRequest(
            machine_name=machine_name,
            runtime_id=ident_rec.runtime_id,
            shared_root=shared_root,
            host_id=host_id,
            registration_generation=reg_gen,
        ),
        actor=cli_actor,
    )
    machine.ProjectRegistry(paths).upsert_binding(
        machine.ProjectBinding(
            project_id=project_id,
            shared_root=os.fspath(shared_root),
            machine_name=machine_name,
            enabled=True,
            binding_generation=reg_gen,
            runtime_id=ident_rec.runtime_id,
            runtime_root=os.fspath(paths.root),
        )
    )

    # Submit a CPU-only task while GPU 0 is configured and completely idle (0 MiB external VRAM).
    import io

    marker = persistent_dir / "cpu-ran.marker"
    sub_res = sub_cmd.submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=(sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('ok')"),
                    working_directory=os.fspath(workdir),
                    lane=kernel.Lane.CPU,
                    requested_cpus=1,
                    name="cpu-only-with-idle-gpu",
                    env=kernel.TaskEnvSpec(inherit_mode="local", explicit_env={}),
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(machine_name,)),
                ),
            ),
            idempotency_key=f"idem-gpu-cpu-{secrets.token_hex(6)}",
        ),
        shared_root=shared_root,
        runtime_root=paths.root,
        actor=cli_actor,
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    assert sub_res.outcome == "committed" and len(sub_res.task_ids) == 1
    task_id = kernel.TaskId(sub_res.task_ids[0])

    class _IdleNvmlProvider:
        def sample_gpus(self, gpu_ids: Any) -> dict[int, NvmlGpuSample]:
            return {int(gid): NvmlGpuSample(gpu_id=int(gid), device_used_mib=0, processes=()) for gid in gpu_ids}

    monkeypatch.setattr(machine.external_vram, "DefaultNvmlProvider", _IdleNvmlProvider)

    cfg = entry_agent.AgentDaemonConfig(
        runtime_root=paths.root,
        loop_interval_s=0.1,
        available_gpus=(0,),
        install_signal_handlers=False,
    )
    with entry_agent.managed_agent_daemon(cfg, paths=paths) as daemon:
        result_box: list[Any] = []
        thread = threading.Thread(target=lambda: result_box.append(daemon.run()), daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                snap = store.reader.read_task(task_id)
                if snap is not None and snap.phase == "succeeded":
                    break
                time.sleep(0.05)
            snap = store.reader.read_task(task_id)
            assert snap is not None and snap.phase == "succeeded", f"CPU task starved/unfinished: {snap}"
            assert marker.read_text() == "ok"
        finally:
            daemon.request_stop(reason="test_done")
            thread.join(timeout=5.0)
    assert result_box and result_box[0].admitted is True
