from __future__ import annotations

import shutil
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.layout import project_id
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.locks import exclusive, schema_lock
from qqtools.plugins.qexp.runtime.paths import ready_state_path, shared_paths
from qqtools.plugins.qexp.runtime.ready import (
    READY_PARTITION_SLOTS,
    READY_WRITER_CAPABILITY,
    advance_ready_index_build,
    assert_ready_writer_compatible,
    begin_primary_ready_index_rebuild,
    begin_ready_index_build,
    classify_ready_marker,
    next_ready_marker,
    peek_ready_marker,
    read_ready_index_state,
)
from qqtools.plugins.qexp.runtime.ready import state as ready_state
from qqtools.plugins.qexp.runtime.ready.diagnostics import parse_ready_reason
from qqtools.plugins.qexp.runtime.records import TaskRecord
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


class _NoopExecutor:
    def initiate_authorized_attempt(self, cfg, *, claim_identity, launch_id, launch_handoff_timeout_seconds=None):
        from types import SimpleNamespace

        from qqtools.plugins.qexp.executor import LaunchHandle, LaunchHandoff

        attempt_id = claim_identity["attempt_id"]
        intent = cfg.runtime_root / "launch-intents" / f"{attempt_id}.json"
        intent.parent.mkdir(parents=True, exist_ok=True)
        intent.touch()
        process = SimpleNamespace(pid=4321, poll=lambda: 0)
        handle = LaunchHandle("detached", process, runner_process=process)
        return handle, LaunchHandoff(attempt_id, intent, 0.0, handle)


def test_ready_state_facade_exports_the_actual_owner_symbols() -> None:
    from qqtools.plugins.qexp.runtime import ready

    assert ready.READY_PROTOCOL_VERSION is ready_state.READY_PROTOCOL_VERSION
    assert ready.READY_WRITER_CAPABILITY is ready_state.READY_WRITER_CAPABILITY
    assert ready.assert_ready_writer_compatible is ready_state.assert_ready_writer_compatible
    assert ready.read_ready_index_state is ready_state.read_ready_index_state
    assert ready.read_ready_index_status is ready_state.read_ready_index_status


def test_primary_rebuild_initializes_the_complete_ready_layout(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    paths = shared_paths(cfg.shared_root)
    shutil.rmtree(paths["ready"])

    begin_primary_ready_index_rebuild(cfg, "missing-ready-layout")

    assert ready_state_path(cfg.shared_root).exists()
    assert paths["ready_catalogs"].is_dir()
    assert paths["ready_reservations"].is_dir()
    assert paths["ready_primary"].is_dir()
    primary = read_json(paths["ready_primary"] / "state.json")["primary_ready_index"]
    assert primary["state"] == "rebuilding"


def test_new_root_starts_with_an_active_empty_ready_projection(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    paths = shared_paths(cfg.shared_root)

    assert read_ready_index_state(cfg) == "active"
    assert read_json(paths["ready_primary"] / "state.json")["primary_ready_index"]["state"] == "active"
    assert read_json(paths["ready"] / "state.json")["ready_index"]["build"]["watermark"]["task_count"] == 0


def test_first_dispatch_from_new_root_does_not_rebuild_ready_projection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from tests.helpers.qexp.scheduling import attached_project_io_executor, run_isolated_dispatch_until

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    task = submit(cfg, ["echo", "ok"], working_dir=tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    build_calls: list[dict] = []

    with attached_project_io_executor(runtime) as io_executor:
        original_prepare = io_executor.prepare_scheduler_ready_index_build

        def record_ready_build(*args, **kwargs):
            build_calls.append(kwargs)
            return original_prepare(*args, **kwargs)

        monkeypatch.setattr(io_executor, "prepare_scheduler_ready_index_build", record_ready_build)
        run_isolated_dispatch_until(
            runtime,
            lambda results: any(item.get("launched") == [task.task_id] for item in results),
            available_gpus=[0],
            executor=_NoopExecutor(),
        )

    assert all(call.get("observed_only") is True for call in build_calls)
    assert read_ready_index_state(cfg) == "active"


def _ready_reference(cfg, task: TaskRecord):
    from qqtools.plugins.qexp.runtime.ready import ReadyMarkerRef

    path = shared_paths(cfg.shared_root)["ready_reservations"] / f"{task.task_id}.{task.ready_generation}.json"
    record = read_json(path)["ready_reservation"]
    return ReadyMarkerRef(
        task.task_id,
        task.ready_generation,
        record["queue_scope"],
        record["home_machine"],
        record["partition"],
        record["catalog_page"],
        record["marker_name"],
    )


def _make_legacy_task(cfg, task_id: str) -> TaskRecord:
    task = submit(cfg, ["echo", task_id], task_id=task_id)
    reservation = shared_paths(cfg.shared_root)["ready_reservations"] / f"{task.task_id}.{task.ready_generation}.json"
    record = read_json(reservation)["ready_reservation"]
    marker = (
        shared_paths(cfg.shared_root)["ready_home" if record["queue_scope"] == "home" else "ready_shared"]
        / (record["home_machine"] if record["queue_scope"] == "home" else "")
        / record["partition"]
        / record["marker_name"]
    )
    marker.unlink()
    reservation.unlink()
    task_path = shared_paths(cfg.shared_root)["tasks"] / f"{task.task_id}.json"
    value = read_json(task_path)
    value["task"]["ready_generation"] = 0
    atomic_replace(task_path, value)
    return TaskRecord.from_dict(value)


def _reset_ready_index_for_legacy_build(cfg) -> None:
    path = ready_state_path(cfg.shared_root)
    value = read_json(path)
    value["ready_index"].update(
        {
            "state": "absent",
            "writer_capability": None,
            "build": None,
            "degraded_reasons": [],
        }
    )
    atomic_replace(path, value)
    primary_state = shared_paths(cfg.shared_root)["ready_primary"] / "state.json"
    primary_state.unlink(missing_ok=True)


def _finish_build(cfg, *, max_tasks: int = 64) -> dict:
    record = advance_ready_index_build(cfg, max_tasks=max_tasks)
    while record["state"] == "building":
        record = advance_ready_index_build(cfg, max_tasks=max_tasks)
    return record


@pytest.mark.parametrize("damage", ["missing", "degraded", "old_writer", "unknown", "corrupt", "malformed"])
def test_schema_7_ready_writer_repair(tmp_path, damage):
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    path = ready_state_path(cfg.shared_root)
    if damage == "missing":
        path.unlink()
    elif damage == "malformed":
        atomic_replace(path, {"ready_index": []})
    elif damage == "corrupt":
        path.write_text("{")
    else:
        value = read_json(path)
        value["ready_index"].update(
            state="degraded", writer_capability={"unknown": "future", "old_writer": "ready-v1"}.get(damage, "ready-v2")
        )
        atomic_replace(path, value)
    before = path.read_bytes() if path.exists() else None
    if damage != "degraded":
        with pytest.raises(RuntimeError):
            submit(cfg, ["true"])
    if damage in {"old_writer", "unknown", "corrupt", "malformed"}:
        with pytest.raises((RuntimeError, ValueError)):
            advance_ready_index_build(cfg, is_repair=True)
        assert path.read_bytes() == before
    else:
        result = advance_ready_index_build(cfg, is_repair=True)
        while result["state"] == "building":
            result = advance_ready_index_build(cfg, is_repair=True)
        assert result["writer_capability"] == "ready-v2"
        assert result["state"] == "active"
        assert submit(cfg, ["true"]).task_id


def test_build_gate_waits_for_inflight_schema_writer(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    _reset_ready_index_for_legacy_build(cfg)
    started = threading.Event()
    finished = threading.Event()

    def start_build() -> None:
        started.set()
        advance_ready_index_build(cfg)
        finished.set()

    with schema_lock(cfg.shared_root):
        thread = threading.Thread(target=start_build)
        thread.start()
        assert started.wait(timeout=1)
        assert not finished.wait(timeout=0.05)
        assert read_ready_index_state(cfg) == "absent"
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert read_ready_index_state(cfg) == "building"


def test_build_advance_never_waits_for_schema_while_holding_ready_state_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for the former state -> schema lock-order inversion."""
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    _make_legacy_task(cfg, "000000000002")
    _reset_ready_index_for_legacy_build(cfg)
    begin_ready_index_build(cfg)
    from qqtools.plugins.qexp.runtime.ready import rebuild as ready_runtime

    real_schema_writer_lock = ready_runtime.schema_writer_lock
    schema_acquire_attempted = threading.Event()

    @contextmanager
    def signal_before_schema_acquire(*args, **kwargs):
        schema_acquire_attempted.set()
        with real_schema_writer_lock(*args, **kwargs) as acquired:
            yield acquired

    monkeypatch.setattr(ready_runtime, "schema_writer_lock", signal_before_schema_acquire)

    with schema_lock(cfg.shared_root):
        advance = threading.Thread(target=lambda: advance_ready_index_build(cfg, max_tasks=1))
        advance.start()
        assert schema_acquire_attempted.wait(timeout=2)
        with exclusive(shared_paths(cfg.shared_root)["ready_locks"] / "state.lock", blocking=False) as acquired:
            assert acquired

    advance.join(timeout=5)

    assert not advance.is_alive()


def test_build_cursor_is_persistent_and_batch_bounded(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    for index in range(3):
        _make_legacy_task(cfg, f"{index:012d}")
    _reset_ready_index_for_legacy_build(cfg)

    first = advance_ready_index_build(cfg, max_tasks=2)
    persisted = read_json(ready_state_path(cfg.shared_root))["ready_index"]

    assert first["state"] == "building"
    assert first["build"]["processed"] == 2
    assert persisted["build"]["cursor"] == first["build"]["cursor"]
    assert _finish_build(cfg, max_tasks=2)["state"] == "active"
    assert all(load_task(cfg, f"{index:012d}").ready_generation == 1 for index in range(3))


def test_task_created_during_build_is_covered_by_writer_protocol(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    _make_legacy_task(cfg, "000000000001")
    _reset_ready_index_for_legacy_build(cfg)
    first = advance_ready_index_build(cfg, max_tasks=1)
    assert first["state"] == "building"

    concurrent = submit(cfg, ["echo", "concurrent"], task_id="cncrrentba5e")
    record = _finish_build(cfg, max_tasks=1)

    assert record["state"] == "active"
    assert record["build"]["watermark"]["task_count"] == 1
    assert (
        classify_ready_marker(cfg, _ready_reference(cfg, load_task(cfg, concurrent.task_id))).classification
        == "claimable"
    )


def test_mixed_writer_is_rejected_before_task_mutation(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "safe"], task_id="safetask09eb")
    _finish_build(cfg)
    path = shared_paths(cfg.shared_root)["tasks"] / f"{task.task_id}.json"
    before = path.read_bytes()

    with pytest.raises(RuntimeError, match="requires writer capability"):
        assert_ready_writer_compatible(cfg, writer_capability=None)

    assert path.read_bytes() == before


def test_reinitialization_preserves_active_writer_gate(tmp_path: Path) -> None:
    root = tmp_path / ".qexp"
    runtime_root = tmp_path / "rt"
    cfg = init_shared_root(root, "gpu-1", runtime_root=runtime_root)
    submit(cfg, ["echo", "first"], task_id="frsttask19c9")
    _finish_build(cfg)
    schema_path = shared_paths(root)["schema"] / "version.json"
    original_schema = read_json(schema_path)

    cfg = init_shared_root(root, "gpu-1", runtime_root=runtime_root)
    second = submit(cfg, ["echo", "second"], task_id="secndtasc694")

    assert read_json(schema_path) == original_schema
    assert load_task(cfg, second.task_id).task_id == "secndtasc694"


def test_final_audit_rejects_non_list_catalog_partitions(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "corrupt"], task_id="crrpttas6ea4")
    _reset_ready_index_for_legacy_build(cfg)
    first = advance_ready_index_build(cfg, max_tasks=1)
    assert first["build"]["phase"] == "audit"
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    catalog_path = (
        shared_paths(cfg.shared_root)["ready_catalogs"]
        / f"home.{cfg.machine_name}"
        / f"{reference.catalog_page:016d}.json"
    )
    catalog = read_json(catalog_path)
    catalog["ready_catalog"]["partitions"] = reference.partition
    atomic_replace(catalog_path, catalog)

    record = advance_ready_index_build(cfg, max_tasks=1)

    assert record["state"] == "degraded"
    assert any(
        "reason=marker_missing" in reason and f"task_id={task.task_id}" in reason and "stage=build_audit" in reason
        for reason in record["degraded_reasons"]
    )


@pytest.mark.parametrize(
    ("field", "value", "expected_mismatch"),
    [
        ("schema_version", 99, "schema_version"),
        ("route", "home.other-machine", "route"),
        ("page", 99, "page"),
        ("partitions", [f"partition-{index}" for index in range(65)], "partitions"),
    ],
)
def test_next_marker_fail_closes_on_catalog_identity_and_capacity_corruption(
    tmp_path: Path,
    field: str,
    value: object,
    expected_mismatch: str,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "catalog-corrupt"], task_id="catagcrrbd9a")
    _finish_build(cfg)
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    catalog_path = (
        shared_paths(cfg.shared_root)["ready_catalogs"]
        / f"home.{cfg.machine_name}"
        / (f"{reference.catalog_page:016d}.json")
    )
    catalog = read_json(catalog_path)
    catalog["ready_catalog"][field] = value
    atomic_replace(catalog_path, catalog)

    marker, _progressed = next_ready_marker(cfg, project_id(cfg.shared_root), "home")

    assert marker is None
    assert read_ready_index_state(cfg) == "degraded"
    diagnostic = parse_ready_reason(
        read_json(ready_state_path(cfg.shared_root))["ready_index"]["degraded_reasons"][0]
    ).diagnostic.as_dict()
    assert expected_mismatch in diagnostic["mismatch_fields"]


def test_next_marker_catalog_diagnostic_reports_missing_and_unexpected_fields(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "catalog-fields"], task_id="catagfed0108")
    _finish_build(cfg)
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    catalog_path = (
        shared_paths(cfg.shared_root)["ready_catalogs"]
        / f"home.{cfg.machine_name}"
        / (f"{reference.catalog_page:016d}.json")
    )
    catalog = read_json(catalog_path)
    del catalog["ready_catalog"]["route"]
    catalog["ready_catalog"]["unexpected"] = True
    atomic_replace(catalog_path, catalog)

    marker, _progressed = next_ready_marker(cfg, project_id(cfg.shared_root), "home")

    assert marker is None
    diagnostic = parse_ready_reason(
        read_json(ready_state_path(cfg.shared_root))["ready_index"]["degraded_reasons"][0]
    ).diagnostic.as_dict()
    assert diagnostic["missing_fields"] == ["route"]
    assert diagnostic["unexpected_fields"] == ["unexpected"]
    assert diagnostic["mismatch_fields"] == []


@pytest.mark.parametrize("partition", ["bad/name", "bad name"])
def test_catalog_invalid_partition_is_safe_during_next_marker_degradation(
    tmp_path: Path,
    partition: str,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "partition-corrupt"], task_id="parttncr66f3")
    _finish_build(cfg)
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    catalog_path = (
        shared_paths(cfg.shared_root)["ready_catalogs"]
        / f"home.{cfg.machine_name}"
        / (f"{reference.catalog_page:016d}.json")
    )
    catalog = read_json(catalog_path)
    catalog["ready_catalog"]["partitions"] = [partition]
    atomic_replace(catalog_path, catalog)

    marker, _progressed = next_ready_marker(cfg, project_id(cfg.shared_root), "home")

    assert marker is None
    assert read_ready_index_state(cfg) == "degraded"
    reason = read_json(ready_state_path(cfg.shared_root))["ready_index"]["degraded_reasons"][0]
    diagnostic = parse_ready_reason(reason).diagnostic.as_dict()
    assert parse_ready_reason(reason).prefix == "partition_invalid"
    assert diagnostic["partition"] == "invalid_field"
    assert diagnostic["mismatch_fields"] == ["partition"]
    assert partition not in reason


@pytest.mark.parametrize(
    ("field", "value", "expected_mismatch"),
    [
        ("schema_version", 99, "schema_version"),
        ("route", "home.other-machine", "route"),
        ("partition", "0000000000000099", "partition"),
        ("catalog_page", 99, "catalog_page"),
        ("slots", [f"task-{index}.1.json" for index in range(READY_PARTITION_SLOTS + 1)], "slots"),
    ],
)
def test_next_marker_fail_closes_on_partition_identity_and_capacity_corruption(
    tmp_path: Path,
    field: str,
    value: object,
    expected_mismatch: str,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "partition-record-corrupt"], task_id="parttnre7f2e")
    _finish_build(cfg)
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    partition_path = (
        shared_paths(cfg.shared_root)["ready_home"] / cfg.machine_name / reference.partition / "partition.json"
    )
    partition = read_json(partition_path)
    partition["ready_partition"][field] = value
    atomic_replace(partition_path, partition)

    marker, _progressed = next_ready_marker(cfg, project_id(cfg.shared_root), "home")

    assert marker is None
    assert read_ready_index_state(cfg) == "degraded"
    reason = read_json(ready_state_path(cfg.shared_root))["ready_index"]["degraded_reasons"][0]
    parsed = parse_ready_reason(reason)
    assert parsed.prefix == "partition_invalid"
    assert parsed.diagnostic.as_dict()["mismatch_fields"] == [expected_mismatch]


def test_marker_identity_diagnostic_reports_only_observed_mismatches(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "identity-corrupt"], task_id="denttycr2faa")
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    marker_path = (
        shared_paths(cfg.shared_root)["ready_home"] / cfg.machine_name / reference.partition / reference.marker_name
    )
    marker = read_json(marker_path)
    marker["ready_marker"]["task_id"] = "different-task"
    atomic_replace(marker_path, marker)

    result = classify_ready_marker(cfg, reference)

    assert result.classification == "corrupt"
    assert result.diagnostic is not None
    fields = result.diagnostic.as_dict()
    assert fields["mismatch_fields"] == ["task_id"]
    assert fields["expected_task_id"] == task.task_id
    assert fields["observed_task_id"] == "different-task"
    assert "expected_generation" not in fields
    assert "observed_generation" not in fields


def test_marker_identity_diagnostic_omits_unsafe_observed_value(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "identity-unsafe"], task_id="denttyns5ab9")
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    marker_path = (
        shared_paths(cfg.shared_root)["ready_home"] / cfg.machine_name / reference.partition / reference.marker_name
    )
    marker = read_json(marker_path)
    marker["ready_marker"]["home_machine"] = "/private/runtime/path"
    atomic_replace(marker_path, marker)

    result = classify_ready_marker(cfg, reference)

    assert result.diagnostic is not None
    fields = result.diagnostic.as_dict()
    assert fields["mismatch_fields"] == ["home_machine"]
    assert "observed_home_machine" not in fields


def test_final_audit_rechecks_schema_writer_gate(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    submit(cfg, ["echo", "gate"], task_id="gatetask37ed")
    _reset_ready_index_for_legacy_build(cfg)
    first = advance_ready_index_build(cfg, max_tasks=1)
    assert first["build"]["phase"] == "audit"
    schema_path = shared_paths(cfg.shared_root)["schema"] / "version.json"
    schema = read_json(schema_path)
    schema["schema"]["required_capabilities"] = ["unknown-extension"]
    atomic_replace(schema_path, schema)

    before = ready_state_path(cfg.shared_root).read_bytes()
    with pytest.raises(RuntimeError, match="expected schema 7"):
        advance_ready_index_build(cfg, max_tasks=1)
    assert ready_state_path(cfg.shared_root).read_bytes() == before


def test_missing_referenced_partition_degrades_active_index(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "missing"], task_id="mssngtasf3ea")
    _finish_build(cfg)
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    partition_path = (
        shared_paths(cfg.shared_root)["ready_home"] / cfg.machine_name / reference.partition / "partition.json"
    )
    partition_path.unlink()

    candidate, _has_wrapped = next_ready_marker(cfg, project_id(cfg.shared_root), "home")

    assert candidate is None
    assert read_ready_index_state(cfg) == "degraded"


def test_partition_removal_recheck_avoids_false_degradation(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "removed"], task_id="remvedta28bb")
    _finish_build(cfg)
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    from tests.helpers.qexp.scheduling import claim_task

    assert claim_task(cfg, task.task_id, [0]) is not None
    route_key = f"home.{cfg.machine_name}"
    route_lock = shared_paths(cfg.shared_root)["ready_locks"] / f"{route_key}.lock"
    partition_path = (
        shared_paths(cfg.shared_root)["ready_home"] / cfg.machine_name / reference.partition / "partition.json"
    )
    catalog_path = shared_paths(cfg.shared_root)["ready_catalogs"] / route_key / f"{reference.catalog_page:016d}.json"
    started = threading.Event()
    finished = threading.Event()

    def read_candidate() -> None:
        started.set()
        next_ready_marker(cfg, project_id(cfg.shared_root), "home")
        finished.set()

    with exclusive(route_lock):
        partition_path.unlink()
        thread = threading.Thread(target=read_candidate)
        thread.start()
        assert started.wait(timeout=1)
        assert not finished.wait(timeout=0.05)
        catalog = read_json(catalog_path)
        catalog["ready_catalog"]["partitions"].remove(reference.partition)
        atomic_replace(catalog_path, catalog)
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert read_ready_index_state(cfg) == "active"


def test_peek_partition_removal_recheck_avoids_false_degradation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "removed"], task_id="remvedta28bb")
    _finish_build(cfg)
    reference = _ready_reference(cfg, load_task(cfg, task.task_id))
    route_key = f"home.{cfg.machine_name}"
    route_lock = shared_paths(cfg.shared_root)["ready_locks"] / f"{route_key}.lock"
    partition_path = (
        shared_paths(cfg.shared_root)["ready_home"] / cfg.machine_name / reference.partition / "partition.json"
    )
    catalog_path = shared_paths(cfg.shared_root)["ready_catalogs"] / route_key / f"{reference.catalog_page:016d}.json"
    catalog_read = threading.Event()
    continue_read = threading.Event()
    result = []
    from qqtools.plugins.qexp.runtime.ready import traversal as ready

    original_read_json = ready.read_json
    did_pause = False

    def pause_after_catalog_read(path):
        nonlocal did_pause
        value = original_read_json(path)
        if path == catalog_path and threading.current_thread().name == "peek-reader" and not did_pause:
            did_pause = True
            catalog_read.set()
            assert continue_read.wait(timeout=5)
        return value

    monkeypatch.setattr(ready, "read_json", pause_after_catalog_read)

    def read_candidate() -> None:
        result.append(
            peek_ready_marker(
                cfg,
                project_id(cfg.shared_root),
                "home",
                None,
                SliceBudget(WorkBudgetPolicy(soft_deadline_ms=60_000)),
            )
        )

    thread = threading.Thread(target=read_candidate, name="peek-reader")
    thread.start()
    assert catalog_read.wait(timeout=1)
    with exclusive(route_lock):
        partition_path.unlink()
        catalog = read_json(catalog_path)
        catalog["ready_catalog"]["partitions"].remove(reference.partition)
        atomic_replace(catalog_path, catalog)
    continue_read.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert result and not result[0].unresolved
    assert read_ready_index_state(cfg) == "active"


def test_recent_incompatible_agent_blocks_cutover(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    submit(cfg, ["echo", "queued"], task_id="qeedtask2b3d")
    publish_machine_snapshots(
        cfg,
        instance_id="legacy-agent",
        pid=123,
        agent_mode="machine",
        observed_state="idle",
        active_attempt_ids=[],
        visible_gpu_ids=[0],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=5,
        started_at="2026-08-28T00:00:00Z",
        idle_since_at=None,
    )
    agent_path = cfg.shared_root / "machines" / "gpu-1" / "state" / "agent.json"
    agent = read_json(agent_path)
    del agent["agent"]["writer_capability"]
    atomic_replace(agent_path, agent)
    _reset_ready_index_for_legacy_build(cfg)

    record = _finish_build(cfg)

    assert record["state"] == "degraded"
    assert any(
        "reason=incompatible_active_writers" in reason and "incompatible_writers=gpu-1" in reason
        for reason in record["degraded_reasons"]
    )


def test_nonqueued_task_needs_no_marker_at_cutover(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "running"], task_id="rnnngtas4c62")
    from tests.helpers.qexp.scheduling import claim_task

    claim_task(cfg, task.task_id, [0])

    assert _finish_build(cfg)["state"] == "active"
    assert read_ready_index_state(cfg) == "active"
