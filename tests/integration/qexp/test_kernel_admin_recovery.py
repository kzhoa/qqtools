"""Integration tests for scoped admission factories and isolated Project-I/O AdminRecoveryContext."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.fence import CallableMutationFence
from qqtools.plugins.qexp.agent.project_io.protocol import ProjectIOResult
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_shared_layout, initialize_shared_root
from qqtools.plugins.qexp.runtime.admission_factories import (
    open_locked_mutation_context,
    open_read_context,
    open_write_handle,
)
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
from qqtools.plugins.qexp.runtime.paths import machine_path, machine_registration_path, shared_paths, task_path
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    UnsupportedFormatError,
    is_ranked_queue_activating,
    is_ranked_queue_project,
    schema_version_path,
    validate_project_format,
)
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue, activation_journal_path


def _agent_state_path(shared: Path, machine: str) -> Path:
    return shared_paths(shared)["machines"] / machine / "state" / "agent.json"


def _create_legacy_project(
    tmp_path: Path,
    *,
    machine: str = "g1",
    runtime_root: Path | None = None,
    bind_runtime: MachineRuntime | None = None,
) -> tuple[RootConfig, object | None]:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    resolved_runtime_root = (runtime_root or (tmp_path / "machine-runtime")).resolve()
    cfg = RootConfig(project_root=proj, shared_root=shared, runtime_root=resolved_runtime_root, machine_name=machine)
    initialize_shared_root(cfg)
    atomic_replace(
        machine_path(shared, machine),
        {
            "machine": {
                "machine_name": machine,
                "agent_runtime": "machine",
                "runtime_root": str(resolved_runtime_root),
                "gpus": 1,
                "cpus": 4,
            }
        },
    )
    atomic_replace(
        shared_paths(shared)["machines"] / machine / "state" / "member.json",
        new_worker_member(),
    )
    binding = None
    if bind_runtime is not None:
        initialize_machine(bind_runtime, machine)
        binding = bind_runtime.add_binding(cfg.shared_root, cfg.machine_name)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [TASK_EVENTS_CAPABILITY],
            }
        },
    )
    return cfg, binding


def _write_peer_agent(
    shared_root: Path,
    machine_name: str,
    generation: str,
    caps: list[str],
) -> None:
    atomic_replace(
        _agent_state_path(shared_root, machine_name),
        {
            "agent": {
                "machine_name": machine_name,
                "registration_generation": generation,
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 10.0,
                "writer_capabilities": caps,
            }
        },
    )


def _run_isolated_upgrade_worker(runtime: MachineRuntime, binding: object) -> ProjectIOResult:
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    registry_revision, _ = runtime.load_registry()
    try:
        req = executor.prepare_upgrade_service(binding, registry_revision)
        executor.start(req.request_id)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            executor.poll()
            res = executor.consume(req.request_id, req)
            if res is not None:
                return res
            time.sleep(0.05)
        raise TimeoutError(f"Isolated upgrade worker timed out for request {req.request_id}")
    finally:
        executor.shutdown()


def test_isolated_worker_activates_legacy_project_with_peer_capabilities(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    cfg, binding = _create_legacy_project(tmp_path, bind_runtime=runtime)
    assert binding is not None

    spec = TaskSpec(command=["echo", "hi"], working_directory=str(tmp_path), requested_gpus=1)
    raw_task = TaskRecord.new_ranked(task_id="legacy_t1", machine="g1", spec=spec, queue_rank=1).to_dict()
    task_body = raw_task["task"]
    task_body.pop("placement", None)
    task_body.pop("scheduling", None)
    task_body["placement_policy"] = {
        "home_machine": "g1",
        "sharing_mode": "private",
        "fallback_constraint": "group",
        "offer_after_seconds": None,
    }
    task_body["placement_runtime"] = {"queue_scope": "home", "shared_ready_at": None}
    atomic_replace(task_path(cfg.shared_root, "legacy_t1"), raw_task)

    _write_peer_agent(cfg.shared_root, "g1", binding.registration_generation, [RANKED_QUEUE_CAPABILITY])

    result = _run_isolated_upgrade_worker(runtime, binding)
    assert result.status == "completed", (
        f"unexpected status={result.status!r} reason={result.reason_code!r} evidence={result.evidence!r}"
    )
    assert result.evidence["admission_blocked"] is False
    assert is_ranked_queue_project(cfg) is True
    validate_project_format(cfg)

    journal = json.loads(activation_journal_path(cfg.shared_root).read_text(encoding="utf-8"))
    assert journal["ranked_queue_activation"]["state"] == "completed"


def test_isolated_worker_resumes_crashed_activating_project(tmp_path: Path) -> None:
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    cfg, binding = _create_legacy_project(tmp_path, bind_runtime=runtime)
    assert binding is not None
    _write_peer_agent(cfg.shared_root, "g1", binding.registration_generation, [RANKED_QUEUE_CAPABILITY])

    def _crash_after_fence() -> None:
        raise RuntimeError("simulated crash mid-activating")

    with pytest.raises(RuntimeError, match="simulated crash mid-activating"):
        activate_ranked_queue(cfg, after_fence_hook=_crash_after_fence)
    assert is_ranked_queue_activating(cfg) is True

    # A fresh isolated Project-I/O worker resumes the interrupted activation under AdminRecoveryContext.
    result = _run_isolated_upgrade_worker(runtime, binding)
    assert result.status == "completed", (
        f"unexpected status={result.status!r} reason={result.reason_code!r} evidence={result.evidence!r}"
    )
    assert result.evidence["admission_blocked"] is False
    assert is_ranked_queue_project(cfg) is True

    journal = json.loads(activation_journal_path(cfg.shared_root).read_text(encoding="utf-8"))
    assert journal["ranked_queue_activation"]["state"] == "completed"


def test_isolated_worker_rejects_missing_peer_wrong_project_id_and_stale_binding_with_zero_writes(
    tmp_path: Path,
) -> None:
    # 1. Missing peer capability -> waiting, zero schema/journal writes
    rt1_dir = tmp_path / "rt1"
    rt1 = MachineRuntime(rt1_dir)
    cfg1, b1 = _create_legacy_project(tmp_path / "p1", runtime_root=rt1_dir, bind_runtime=rt1)
    assert b1 is not None
    _write_peer_agent(cfg1.shared_root, "g1", b1.registration_generation, [])

    schema_before = schema_version_path(cfg1).read_bytes()
    res1 = _run_isolated_upgrade_worker(rt1, b1)
    assert res1.status == "completed", (
        f"unexpected status={res1.status!r} reason={res1.reason_code!r} evidence={res1.evidence!r}"
    )
    assert res1.evidence["state"] == "waiting"
    assert res1.evidence["admission_blocked"] is True
    assert res1.evidence["migration"]["blocker"] == "peers_missing_ranked_queue_v1"
    assert schema_version_path(cfg1).read_bytes() == schema_before
    assert not activation_journal_path(cfg1.shared_root).exists()

    # 2. Wrong Project ID -> rejected before any write
    rt2_dir = tmp_path / "rt2"
    rt2 = MachineRuntime(rt2_dir)
    cfg2, b2 = _create_legacy_project(tmp_path / "p2", runtime_root=rt2_dir, bind_runtime=rt2)
    assert b2 is not None
    _write_peer_agent(cfg2.shared_root, "g1", b2.registration_generation, [RANKED_QUEUE_CAPABILITY])

    # Corrupt on-disk identity.json to mismatch binding.project_id
    atomic_replace(
        shared_paths(cfg2.shared_root)["project"] / "identity.json",
        {"project": {"project_id": "0000000000000000", "shared_root": str(cfg2.shared_root)}},
    )
    schema2_before = schema_version_path(cfg2).read_bytes()
    res2 = _run_isolated_upgrade_worker(rt2, b2)
    assert res2.status in {"failed", "retryable_error", "binding_fenced"}
    assert schema_version_path(cfg2).read_bytes() == schema2_before
    assert not activation_journal_path(cfg2.shared_root).exists()

    # 3. Stale binding registration generation -> rejected before any write
    rt3_dir = tmp_path / "rt3"
    rt3 = MachineRuntime(rt3_dir)
    cfg3, b3 = _create_legacy_project(tmp_path / "p3", runtime_root=rt3_dir, bind_runtime=rt3)
    assert b3 is not None
    _write_peer_agent(cfg3.shared_root, "g1", b3.registration_generation, [RANKED_QUEUE_CAPABILITY])

    reg_path = machine_registration_path(cfg3.shared_root, "g1")
    reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    reg_doc["registration"]["generation"] = "newer-generation-elsewhere"
    atomic_replace(reg_path, reg_doc)

    schema3_before = schema_version_path(cfg3).read_bytes()
    res3 = _run_isolated_upgrade_worker(rt3, b3)
    assert res3.status in {"failed", "retryable_error", "binding_fenced"}
    assert schema_version_path(cfg3).read_bytes() == schema3_before
    assert not activation_journal_path(cfg3.shared_root).exists()


def test_ordinary_read_and_write_factories_fail_closed_on_unactivated_project(tmp_path: Path) -> None:
    cfg, _ = _create_legacy_project(tmp_path)
    noop_fence = CallableMutationFence(check=lambda: None)

    with pytest.raises(UnsupportedFormatError):
        open_read_context(cfg)
    with pytest.raises(UnsupportedFormatError):
        open_write_handle(cfg, fence=noop_fence)
    with pytest.raises(UnsupportedFormatError):
        open_locked_mutation_context(cfg, lock_scope=("tasks",), fence=noop_fence)

    # Even with validate_format=False, ordinary handles can NEVER invoke admin recovery.
    read_ctx = open_read_context(cfg, validate_format=False)
    write_handle = open_write_handle(cfg, fence=noop_fence, validate_format=False)
    locked_ctx = open_locked_mutation_context(cfg, lock_scope=("tasks",), fence=noop_fence, validate_format=False)
    for ordinary_ctx in (read_ctx, write_handle, locked_ctx):
        with pytest.raises(TypeError, match="AdminRecoveryContext"):
            activate_ranked_queue(ordinary_ctx)
