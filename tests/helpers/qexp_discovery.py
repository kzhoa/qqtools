"""Real filesystem builders for Group discovery integration checks."""

import json

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.commands.group import create_group, reconcile_group_cancel_operations
from qqtools.plugins.qexp.runtime.group_discovery.slice_io import SliceIO
from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
from qqtools.plugins.qexp.runtime.paths import group_path, submission_path
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json


def source_file(path, *, operation="op-1", group="experiment", tasks=None, sequences=None, state="committed"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "meta": {"schema_version": 6},
                "submission": {
                    "operation_id": operation,
                    "target_group": group,
                    "state": state,
                    "resolved_context": {"task_ids": ["task-a"] if tasks is None else tasks},
                    "commit_plan": {"group_membership_sequences": [1] if sequences is None else sequences},
                },
            }
        )
    )
    return path


def finish_source(session, *, io_bytes=262144, operations=32):
    for _ in range(20000):
        io = SliceIO(max_io_bytes=io_bytes, max_operations=operations)
        session.advance(io)
        assert io.io_bytes_used <= io_bytes
        assert io.operations_used <= operations
        if session.is_complete:
            return session.result
    raise AssertionError("source confirmation did not converge")


def close_source(session):
    session.request_close()
    for _ in range(10000):
        if session.is_closed:
            return
        session.advance(SliceIO())
    raise AssertionError("source confirmation retained resources")


def isolated_group(tmp_path, *, tail=1):
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "g1", runtime_root=tmp_path / "runtime")
    create_group(cfg, "experiment")
    set_tail(cfg, tail)
    return cfg


def set_tail(cfg, tail, *, pending=None):
    path = group_path(cfg.shared_root, "experiment")
    record = read_json(path)
    record["group"]["next_membership_sequence"] = tail + 1
    record["group"]["pending_submission_commit"] = pending
    atomic_replace(path, record)


def confirmed_source(cfg, coverage, operation, tasks, sequences):
    from qqtools.plugins.qexp.runtime.group_discovery.recovery import RecoverableSource

    path = source_file(
        submission_path(cfg.shared_root, operation), operation=operation, tasks=tasks, sequences=sequences
    )
    session = RecoverableSource(path, coverage.source_scratch(operation), operation, "experiment")
    try:
        return finish_source(session)
    finally:
        close_source(session)


def discover_group(cfg, group="experiment"):
    """Run the real background membership service to a certified checkpoint."""
    from qqtools.plugins.qexp.runtime.group_discovery.discovery import GroupDiscoveryService

    service = GroupDiscoveryService(cfg.shared_root, group, locator_generation=1)
    try:
        for _ in range(20000):
            if service.advance()["state"] == "complete":
                return
        raise AssertionError("membership discovery did not converge")
    finally:
        service.request_close()
        for _ in range(10000):
            if service.is_closed:
                break
            service.advance()
        assert service.is_closed


def finish_group_cancel(cfg, group, operation_id):
    """Advance bounded cancellation until the exact operation completes."""
    for _ in range(100):
        control = read_json(locate_operation_path(cfg, "group_control", operation_id))["group_control"]
        if control["state"] == "completed":
            return control
        reconcile_group_cancel_operations(cfg, group)
    raise AssertionError(f"Group cancellation did not complete: {control}")


def restore_pre_isolation_layout(project):
    """Recreate the retained Group layout before namespace activation."""
    from shutil import rmtree

    from qqtools.plugins.qexp.runtime import group_namespace
    from qqtools.plugins.qexp.runtime.group_discovery import activation, locator
    from qqtools.plugins.qexp.runtime.ready import state

    root = project.shared_root
    group_namespace.journal_path(root).unlink()
    activation.activation_path(root).unlink()
    rmtree(locator.group_service_root(root))
    (root / "groups-v2/.authority-identity").unlink()
    if (root / "groups").exists():
        (root / "groups").rmdir()
    (root / "groups-v2").rename(root / "groups")
    path = root / "schema/version.json"
    value = read_json(path)
    caps = value["schema"]["required_capabilities"]
    caps.remove("group-service-v1")
    caps.remove("group-authority-v2")
    value["schema"]["writer_capabilities"].remove("ready-v2")
    atomic_replace(path, value)
    projected, ready = state.read_state_record(project)
    ready["writer_capability"] = "ready-v1"
    state.commit_state_under_lock(root / "indexes/ready/state.json", projected, ready)
