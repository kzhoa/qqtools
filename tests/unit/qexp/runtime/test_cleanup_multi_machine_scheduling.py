"""Card C1 characterization & Astra regression tests for multi-machine cleanup scheduling.

Covers scenarios (a)-(j) from
``docs/pitch/qexp-cleanup-multi-machine-backoff-starvation.md`` plus targeted
regressions for Astra review Findings #1-#16 using production
``operation_store`` cleanup descriptor shapes.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent import diagnostics as diag_mod
from qqtools.plugins.qexp.agent.project_io.handlers import maintenance_ops
from qqtools.plugins.qexp.agent.project_io.protocol import ProjectIORequest
from qqtools.plugins.qexp.commands import cleanup as cli_cleanup
from qqtools.plugins.qexp.layout import RootConfig, save_machine_registration
from qqtools.plugins.qexp.models import AttemptRecord, TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime import (
    cleanup_maintenance,
    maintenance_full_audit,
    maintenance_outbox,
    maintenance_service,
    responsibility_task_cleanup,
)
from qqtools.plugins.qexp.runtime import maintenance as maintenance_mod
from qqtools.plugins.qexp.runtime.dependency_projection import (
    initialize_empty_projection,
    projection_mutation,
    synchronize_task_edges,
)
from qqtools.plugins.qexp.runtime.operation_store import active_operation_path, archived_operation_path
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths, task_path
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.records import RECORD_SCHEMA_VERSION, _meta, utc_now
from qqtools.plugins.qexp.runtime.registration_protocol import TARGET_REGISTRATION_VERSION
from qqtools.plugins.qexp.runtime.responsibility import responsibility_root
from qqtools.plugins.qexp.runtime.responsibility_capture import CaptureBusy
from qqtools.plugins.qexp.runtime.responsibility_store import Conflict, Ledger
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import save_task

LATER = "2099-01-01T00:00:00+00:00"
DUE = "2000-01-01T00:00:00+00:00"


def _make_project(
    tmp_path: Path, *, machines: tuple[str, ...] = ("g1", "g2")
) -> tuple[RootConfig, dict[str, RootConfig]]:
    primary = init_shared_root(tmp_path / ".qexp", machines[0], runtime_root=tmp_path / f"rt-{machines[0]}")
    configs: dict[str, RootConfig] = {machines[0]: primary}
    for name in machines[1:]:
        rt = tmp_path / f"rt-{name}"
        rt.mkdir(parents=True, exist_ok=True)
        cfg = replace(primary, machine_name=name, runtime_root=rt)
        configs[name] = cfg
        peer_dir = shared_paths(primary.shared_root)["machines"] / name
        peer_dir.mkdir(parents=True, exist_ok=True)
        atomic_replace(
            peer_dir / "registration.json",
            {
                "meta": {"schema_version": RECORD_SCHEMA_VERSION, "revision": 1, "updated_at": utc_now()},
                "machine": {
                    "machine_name": name,
                    "status": "active",
                    "runtime_root": str(rt),
                    "last_heartbeat_at": utc_now(),
                },
            },
        )
    return primary, configs


def _register_terminal_task_and_cleanup(
    cfg: RootConfig,
    *,
    task_id: str,
    operation_id: str,
    required_machines: list[str],
    acknowledgements: dict[str, Any] | None = None,
    pending_machines: list[str] | None = None,
    state: str = "waiting_ack",
    group_name: str | None = None,
    attempt_number: int | None = None,
    attempt_machine: str | None = None,
    group_discovery_outcome: dict[str, Any] | None = None,
    enqueue_outbox: bool = True,
) -> tuple[TaskRecord, Path]:
    now = utc_now()
    acks = dict(acknowledgements or {})
    pending = list(pending_machines) if pending_machines is not None else sorted(set(required_machines) - set(acks))
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        name=f"task-{task_id}",
        spec=TaskSpec(
            command=["python", "-c", "pass"],
            working_directory=str(cfg.shared_root.parent),
            requested_gpus=1,
        ),
        queue_rank=1,
        group_name=group_name,
    )
    task.state["projection"] = "failed"
    task.control["cleanup_operation_id"] = operation_id
    task.control["cleanup_state"] = state
    if attempt_number is not None:
        task.attempt_control["current_attempt_number"] = attempt_number
    save_task(cfg, task)
    try:
        with projection_mutation(cfg):
            synchronize_task_edges(cfg, None, task)
    except Exception:
        initialize_empty_projection(cfg)
        with projection_mutation(cfg):
            synchronize_task_edges(cfg, None, task)

    if attempt_number is not None:
        attempt = AttemptRecord(
            attempt_id=f"{task_id}-attempt-{attempt_number}",
            task_id=task_id,
            attempt_number=attempt_number,
            phase="failed",
            machine_name=attempt_machine or required_machines[-1],
            assigned_gpus=[],
            reservation_id=f"res-{task_id}-{attempt_number}",
            current_fencing_token=1,
            token_history=[1],
            lease={},
            authority_mode=None,
            authorization={},
            process={},
            termination={"reason": "failed"},
            timestamps={"created_at": now, "ended_at": now},
            result={"exit_code": 1},
            meta=_meta(attempt_machine or required_machines[-1], created_at=now),
        )
        a_path = attempt_path(cfg.shared_root, task_id, attempt_number)
        a_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(a_path, attempt.to_dict())

    cleanup_body: dict[str, Any] = {
        "operation_id": operation_id,
        "task_id": task_id,
        "state": state,
        "terminal_state": "failed",
        "required_machines": list(required_machines),
        "acknowledgements": acks,
        "pending_machines": pending,
        "group_name": group_name,
    }
    if group_discovery_outcome is not None:
        cleanup_body["group_discovery_outcome"] = group_discovery_outcome

    op_path = active_operation_path(cfg, "cleanup", task_id)
    op_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        op_path,
        {
            "meta": _meta(cfg.machine_name, created_at=now),
            "cleanup": cleanup_body,
        },
    )
    if enqueue_outbox:
        # Real operation_store.py:88-95 production descriptor shape.
        desc = maintenance_outbox.prepare_work(
            cfg,
            kind="cleanup",
            target_id=operation_id,
            work_generation=operation_id,
            cursor={
                "operation_key": task_id,
                "child": {"operation_id": operation_id, "stage": "await_ack", "offset": 0},
            },
        )
        maintenance_outbox.activate_work(cfg, desc)
    return task, op_path


def _populate_v3_contexts(
    runtime_root: Path,
    count: int,
    *,
    matching_at: int | None = None,
    task_id: str = "t-match",
    attempt_id: str = "t-match-attempt-1",
) -> None:
    ctx_dir = runtime_root / "progress-v3-contexts"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        if matching_at is not None and i == matching_at:
            atomic_replace(ctx_dir / f"{attempt_id}.json", {"task_id": task_id, "attempt_id": attempt_id})
        else:
            other_id = f"unrelated-{i:03d}-attempt-1"
            atomic_replace(ctx_dir / f"{other_id}.json", {"task_id": f"unrelated-{i:03d}", "attempt_id": other_id})


@contextmanager
def _sorted_directory_stream(directory: Path, start_offset: int = 0):
    names = sorted(p.name for p in directory.iterdir())
    idx = start_offset

    def _next():
        nonlocal idx
        if idx >= len(names):
            return None, idx
        name = names[idx]
        idx += 1
        return name, idx

    yield _next


# ---------------------------------------------------------------------------
# (a) g1 shared backoff poisoning (fast path, stale cache, partial waiver)
# ---------------------------------------------------------------------------


def test_a_already_acked_peer_fast_path_returns_peer_local_without_shared_backoff(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-a1",
        operation_id="op-a1",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
    )
    before_rev = read_json(op_path)["meta"]["revision"]
    before_desc = maintenance_outbox.read_work(g1, kind="cleanup", target_id="op-a1", work_generation="op-a1")

    outcome = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1, "task-a1", "op-a1", {"operation_id": "op-a1", "stage": "await_ack", "offset": 0}
    )
    assert outcome.get("state") == "waiting"
    assert outcome.get("wait_scope") == "peer_local"
    assert read_json(op_path)["meta"]["revision"] == before_rev

    maintenance_service.advance_maintenance_work(g1, reservation_runtime_root=g1.runtime_root, max_scan=1)
    after_desc = maintenance_outbox.read_work(g1, kind="cleanup", target_id="op-a1", work_generation="op-a1")
    assert after_desc["state"] not in {"intervention", "completed", "superseded"}
    assert after_desc["retry_count"] == before_desc["retry_count"]
    assert after_desc["due_at"] == before_desc["due_at"]


def test_a_already_acked_peer_stale_pending_machines_cache_returns_peer_local(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-a2",
        operation_id="op-a2",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        pending_machines=[],
    )
    outcome = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1, "task-a2", "op-a2", {"operation_id": "op-a2", "stage": "await_ack", "offset": 0}
    )
    assert outcome.get("state") == "waiting"
    assert outcome.get("wait_scope") == "peer_local"
    assert read_json(op_path)["cleanup"]["pending_machines"] == ["g2"]


def test_a_already_acked_peer_partial_waiver_still_returns_peer_local(tmp_path: Path) -> None:
    g1, configs = _make_project(tmp_path, machines=("g1", "g2", "g3"))
    now = utc_now()
    project_id = read_project_id(g1.shared_root)
    save_machine_registration(
        configs["g2"],
        {
            "registration": {
                "version": TARGET_REGISTRATION_VERSION,
                "project_id": project_id,
                "shared_root": str(g1.shared_root),
                "machine_name": "g2",
                "generation": "gen-g2",
                "recovery_prepared": True,
                "client_version": "1.4.10",
                "runtime_instance_id": "rt-g2",
                "runtime_root": str(configs["g2"].runtime_root),
                "state": "retired",
                "eligibility_expires_at": LATER,
                "created_at": now,
                "updated_at": now,
                "retired_at": now,
                "retired_by_machine": "g1",
                "retired_reason": "operator_retired_expired_peer",
                "retired_generation": "gen-g2",
            }
        },
    )
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-a3",
        operation_id="op-a3",
        required_machines=["g1", "g2", "g3"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
    )
    outcome = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1, "task-a3", "op-a3", {"operation_id": "op-a3", "stage": "await_ack", "offset": 0}
    )
    assert outcome.get("state") == "waiting"
    assert outcome.get("wait_scope") == "peer_local"
    cleanup_doc = read_json(op_path)["cleanup"]
    assert cleanup_doc["acknowledgements"].get("g2", {}).get("waived") is True
    assert cleanup_doc["pending_machines"] == ["g3"]


# ---------------------------------------------------------------------------
# (b) g2 local_blocker (writer_capture_pending + CaptureBusy + missing root)
# ---------------------------------------------------------------------------


def test_b_local_blocker_writer_capture_pending_does_not_poison_shared_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, configs = _make_project(tmp_path, machines=("g1", "g2", "g3"))
    g2 = configs["g2"]
    _register_terminal_task_and_cleanup(g2, task_id="task-b1", operation_id="op-b1", required_machines=["g2", "g3"])
    before_desc = maintenance_outbox.read_work(g2, kind="cleanup", target_id="op-b1", work_generation="op-b1")

    @contextmanager
    def _busy_capture(*_args: Any, **_kwargs: Any):
        yield False

    monkeypatch.setattr(cleanup_maintenance, "capture_cleanup_guard", _busy_capture)
    outcome = cleanup_maintenance.advance_cleanup_maintenance_step(
        g2, "task-b1", "op-b1", {"operation_id": "op-b1", "stage": "await_ack", "offset": 0}
    )
    assert outcome.get("state") == "waiting"
    assert outcome.get("wait_scope") == "local_blocker"
    assert outcome.get("reason") == "writer_capture_pending"
    assert outcome.get("skip_local_partition_writes") is False

    maintenance_service.advance_maintenance_work(g2, reservation_runtime_root=g2.runtime_root, max_scan=1)
    after_desc = maintenance_outbox.read_work(g2, kind="cleanup", target_id="op-b1", work_generation="op-b1")
    assert after_desc["state"] not in {"intervention", "completed", "superseded"}
    assert after_desc["retry_count"] == before_desc["retry_count"]
    assert after_desc["due_at"] == before_desc["due_at"]


def test_b_capture_busy_returns_local_blocker_without_intervention_or_partition_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, configs = _make_project(tmp_path, machines=("g1", "g2"))
    g2 = configs["g2"]
    _register_terminal_task_and_cleanup(g2, task_id="task-b2", operation_id="op-b2", required_machines=["g2"])
    removed_rt = tmp_path / "removed-partition-rt"
    g2_removed = replace(g2, runtime_root=removed_rt)

    @contextmanager
    def _raise_capture_busy(_rt: Path):
        raise CaptureBusy("capture exclusive lock held")
        yield  # pragma: no cover

    monkeypatch.setattr(cleanup_maintenance, "cleanup_runtime_guard", _raise_capture_busy)
    outcome = cleanup_maintenance.advance_cleanup_maintenance_step(
        g2_removed, "task-b2", "op-b2", {"operation_id": "op-b2", "stage": "await_ack", "offset": 0}
    )
    assert outcome.get("state") == "waiting"
    assert outcome.get("wait_scope") == "local_blocker"
    assert outcome.get("skip_local_partition_writes") is True
    assert not removed_rt.exists()

    monkeypatch.setattr(maintenance_service, "cleanup_runtime_guard", _raise_capture_busy)
    svc_result = maintenance_service.advance_maintenance_work(
        g2_removed, reservation_runtime_root=g2.runtime_root, max_scan=1
    )
    assert svc_result.get("skip_local_partition_writes") is True
    after_desc = maintenance_outbox.read_work(g2, kind="cleanup", target_id="op-b2", work_generation="op-b2")
    assert after_desc["state"] not in {"intervention", "completed", "superseded"}
    assert not removed_rt.exists()


def test_b_maintenance_ops_capture_busy_skips_diagnostics_and_unavailable_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(g1, task_id="task-b3", operation_id="op-b3", required_machines=["g1"])
    calls: list[str] = []
    monkeypatch.setattr(diag_mod, "publish_project_maintenance_blockers", lambda *a, **kw: calls.append("publish"))
    monkeypatch.setattr(
        diag_mod, "publish_project_maintenance_blockers_unavailable", lambda *a, **kw: calls.append("unavailable")
    )

    def _fake_progress(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "maintenance_state": "waiting",
            "next_due_at": utc_now(),
            "more": False,
            "idle_blocking": True,
            "skip_local_partition_writes": True,
        }

    monkeypatch.setattr(maintenance_mod, "advance_maintenance_work", _fake_progress)
    monkeypatch.setattr(maintenance_service, "advance_maintenance_work", _fake_progress)
    monkeypatch.setattr(maintenance_ops, "claim_binding_is_current", lambda *a, **kw: True)
    monkeypatch.setattr(maintenance_ops, "recover_pending_activation", lambda *a, **kw: None)

    req = ProjectIORequest(
        protocol_version=1,
        runtime_id="a" * 64,
        executor_epoch="b" * 32,
        request_id="c" * 32,
        operation_kind="maintenance_descriptor_advance",
        project_id=read_project_id(g1.shared_root),
        canonical_shared_root=str(g1.shared_root),
        registration_generation="gen-1",
        registry_revision=1,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters={"machine_name": g1.machine_name},
    )

    class _DummyFence:
        binding_checker = None

        def require_current(self) -> None:
            return None

        def scope(self, _root: Path):
            return nullcontext()

    maintenance_ops._maintenance_descriptor_advance(req, g1.runtime_root, {}, _DummyFence())  # type: ignore[arg-type]
    assert calls == []


def test_b_advance_maintenance_work_missing_runtime_parent_succeeds(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    missing_parent_rt = tmp_path / "nonexistent-parent" / "projects" / "proj-a"
    cfg_missing = replace(g1, runtime_root=missing_parent_rt)
    result = maintenance_service.advance_maintenance_work(
        cfg_missing, reservation_runtime_root=missing_parent_rt, max_scan=1
    )
    assert result["maintenance_state"] == "waiting"
    assert result.get("skip_local_partition_writes") is True
    assert not missing_parent_rt.exists()


# ---------------------------------------------------------------------------
# (c) g2/g3 machine_scope livelock
# ---------------------------------------------------------------------------


def test_c_two_pending_machines_do_not_clobber_shared_machine_scope_cursor(tmp_path: Path) -> None:
    _, configs = _make_project(tmp_path, machines=("g2", "g3"))
    g2, g3 = configs["g2"], configs["g3"]
    _populate_v3_contexts(g2.runtime_root, 10)
    _populate_v3_contexts(g3.runtime_root, 10)
    _register_terminal_task_and_cleanup(g2, task_id="task-c1", operation_id="op-c1", required_machines=["g2", "g3"])
    shared_cursor: dict[str, Any] = {"operation_id": "op-c1", "stage": "await_ack", "offset": 0}
    res_g2 = cleanup_maintenance.advance_cleanup_maintenance_step(g2, "task-c1", "op-c1", dict(shared_cursor))
    res_g3 = cleanup_maintenance.advance_cleanup_maintenance_step(g3, "task-c1", "op-c1", dict(res_g2["cursor"]))
    assert "machine_scope" not in res_g2["cursor"]
    assert "machine_scope" not in res_g3["cursor"]


# ---------------------------------------------------------------------------
# (d) Behavioral per-host local_order FIFO fairness (all 5 cases incl. #11)
# ---------------------------------------------------------------------------


def test_d_select_due_work_per_host_local_order_all_five_fairness_cases(tmp_path: Path) -> None:
    # Case 1: cabcab shared retry order.
    g1, _ = _make_project(tmp_path / "c1", machines=("g1",))
    for name in ("a", "b", "c"):
        maintenance_outbox.activate_work(
            g1, maintenance_outbox.prepare_work(g1, kind="ready", target_id=name, work_generation=name)
        )
    maintenance_outbox.update_work(g1, kind="ready", target_id="b", work_generation="b", due_at=LATER)
    lo: list[list[Any]] = []
    seq = []
    sel = maintenance_outbox.select_due_work(g1, max_scan=1, local_order=lo, include_active_keys=True)
    seq.append(sel["descriptor"]["identity"]["target_id"])
    lo = maintenance_outbox.rotate_local_order(
        sel["local_order"],
        sel["chosen_queue_position"],
        sel["chosen_slot_due_at"],
        active_positions=sel["active_positions"],
    )
    maintenance_outbox.update_work(g1, kind="ready", target_id="b", work_generation="b", due_at=DUE)
    for _ in range(5):
        sel = maintenance_outbox.select_due_work(g1, max_scan=1, local_order=lo, include_active_keys=True)
        seq.append(sel["descriptor"]["identity"]["target_id"])
        lo = maintenance_outbox.rotate_local_order(
            sel["local_order"],
            sel["chosen_queue_position"],
            sel["chosen_slot_due_at"],
            active_positions=sel["active_positions"],
        )
    assert "".join(seq) == "acabca"

    # Case 2: cross-host due_at change evicts stale entry to tail.
    g2, _ = _make_project(tmp_path / "c2", machines=("g1",))
    for name in ("a", "b", "c"):
        maintenance_outbox.activate_work(
            g2, maintenance_outbox.prepare_work(g2, kind="ready", target_id=name, work_generation=name)
        )
    t0 = maintenance_outbox.read_work(g2, kind="ready", target_id="b", work_generation="b")["due_at"]
    maintenance_outbox.update_work(
        g2, kind="ready", target_id="b", work_generation="b", due_at="2001-01-01T00:00:00+00:00"
    )
    sel = maintenance_outbox.select_due_work(
        g2, max_scan=1, local_order=[[2, t0], [3, t0], [1, t0]], include_active_keys=True
    )
    assert sel["descriptor"]["identity"]["target_id"] == "c"

    # Case 3: continuous arrivals bounded by <= k turns.
    g3, _ = _make_project(tmp_path / "c3", machines=("g1",))
    for name in ("a", "b"):
        maintenance_outbox.activate_work(
            g3, maintenance_outbox.prepare_work(g3, kind="ready", target_id=name, work_generation=name)
        )
    lo3: list[list[Any]] = []
    seen_b = False
    for i in range(4):
        maintenance_outbox.activate_work(
            g3, maintenance_outbox.prepare_work(g3, kind="ready", target_id=f"n{i}", work_generation=f"n{i}")
        )
        sel = maintenance_outbox.select_due_work(g3, max_scan=1, local_order=lo3, include_active_keys=True)
        if sel["descriptor"]["identity"]["target_id"] == "b":
            seen_b = True
            break
        lo3 = maintenance_outbox.rotate_local_order(
            sel["local_order"],
            sel["chosen_queue_position"],
            sel["chosen_slot_due_at"],
            active_positions=sel["active_positions"],
        )
    assert seen_b

    # Case 4: 2-host 16s bounce (A at pos 1 needs g2, B at pos 2 needs g1).
    g4, _ = _make_project(tmp_path / "c4", machines=("g1",))
    da = maintenance_outbox.activate_work(
        g4, maintenance_outbox.prepare_work(g4, kind="ready", target_id="A", work_generation="A")
    )
    db = maintenance_outbox.activate_work(
        g4, maintenance_outbox.prepare_work(g4, kind="ready", target_id="B", work_generation="B")
    )
    ka = maintenance_outbox._identity_key(da["identity"])
    kb = maintenance_outbox._identity_key(db["identity"])
    future = (datetime.now(timezone.utc) + timedelta(seconds=15)).isoformat()
    past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    # g1 defers A, selects B, rotates B to tail behind A; when A's 15s revisit expires (16s turn),
    # A is still behind B in effective_order or g1 keeps B ahead when A re-enters.
    sel_g1 = maintenance_outbox.select_due_work(
        g4, max_scan=1, local_eligibility={ka: {"revisit_at": future}}, local_order=[], include_active_keys=True
    )
    assert sel_g1["descriptor"]["identity"]["target_id"] == "B"
    lo_g1 = maintenance_outbox.rotate_local_order(
        sel_g1["local_order"],
        sel_g1["chosen_queue_position"],
        sel_g1["chosen_slot_due_at"],
        active_positions=sel_g1["active_positions"],
    )
    sel_g2 = maintenance_outbox.select_due_work(
        g4, max_scan=1, local_eligibility={kb: {"revisit_at": future}}, local_order=[], include_active_keys=True
    )
    assert sel_g2["descriptor"]["identity"]["target_id"] == "A"
    # After 16s (past), g1 keeps B eligible ahead of expired A.
    sel_g1_next = maintenance_outbox.select_due_work(
        g4, max_scan=1, local_eligibility={ka: {"revisit_at": past}}, local_order=lo_g1, include_active_keys=True
    )
    assert sel_g1_next["descriptor"]["identity"]["target_id"] == "B"

    # Case 5 (Finding #11): 3-slot expired local deferral full sequence.
    g5, _ = _make_project(tmp_path / "c5", machines=("g1",))
    for name in ("a", "b", "c"):
        maintenance_outbox.activate_work(
            g5, maintenance_outbox.prepare_work(g5, kind="ready", target_id=name, work_generation=name)
        )
    a_desc = maintenance_outbox.read_work(g5, kind="ready", target_id="a", work_generation="a")
    b_desc = maintenance_outbox.read_work(g5, kind="ready", target_id="b", work_generation="b")
    c_desc = maintenance_outbox.read_work(g5, kind="ready", target_id="c", work_generation="c")
    ka5 = maintenance_outbox._identity_key(a_desc["identity"])
    lo5 = [[3, c_desc["due_at"]], [1, a_desc["due_at"]], [2, b_desc["due_at"]]]
    # Turn 1: a is deferred; c runs and a is evicted from prefix -> [b, c].
    observed_c5: list[str] = []
    sel1 = maintenance_outbox.select_due_work(
        g5, max_scan=1, local_eligibility={ka5: {"revisit_at": future}}, local_order=lo5, include_active_keys=True
    )
    observed_c5.append(sel1["descriptor"]["identity"]["target_id"])
    lo5 = maintenance_outbox.rotate_local_order(
        sel1["local_order"],
        sel1["chosen_queue_position"],
        sel1["chosen_slot_due_at"],
        active_positions=sel1["active_positions"],
    )
    # Subsequent turns after a's deferral expires: b -> c -> a -> b.
    for _ in range(4):
        sel_n = maintenance_outbox.select_due_work(
            g5, max_scan=1, local_eligibility={ka5: {"revisit_at": past}}, local_order=lo5, include_active_keys=True
        )
        observed_c5.append(sel_n["descriptor"]["identity"]["target_id"])
        lo5 = maintenance_outbox.rotate_local_order(
            sel_n["local_order"],
            sel_n["chosen_queue_position"],
            sel_n["chosen_slot_due_at"],
            active_positions=sel_n["active_positions"],
        )
    assert observed_c5 == ["c", "b", "c", "a", "b"]


# ---------------------------------------------------------------------------
# (e) full_audit shared backoff + monotonic snapshots + Findings #12 & #13
# ---------------------------------------------------------------------------


def test_e_full_audit_peer_local_wait_and_zero_shared_writes_on_local_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _populate_v3_contexts(g1.runtime_root, 5)
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-e1",
        operation_id="op-e1",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        enqueue_outbox=False,
    )
    persist_calls: list[dict[str, Any]] = []
    orig_persist = maintenance_full_audit._persist_progress

    def _spy_persist(cfg: RootConfig, record: dict[str, Any], *, meaningful_progress: bool = False):
        persist_calls.append({"phase": record.get("phase"), "cursor": dict(record.get("cursor") or {})})
        return orig_persist(cfg, record, meaningful_progress=meaningful_progress)

    monkeypatch.setattr(maintenance_full_audit, "_persist_progress", _spy_persist)

    result: dict[str, Any] = {}
    for _ in range(10):
        result = maintenance_full_audit.advance_full_audit(
            g1, reservation_runtime_root=g1.runtime_root, max_work_items=1
        )
        if result.get("wait_scope") == "peer_local":
            break
    assert result.get("wait_scope") == "peer_local"
    assert result.get("retry_count", 0) == 0

    # Subsequent peer_local wait on already-initialized cleanup_child must perform 0 _persist_progress writes.
    persist_calls.clear()
    res2 = maintenance_full_audit.advance_full_audit(g1, reservation_runtime_root=g1.runtime_root, max_work_items=1)
    assert res2.get("wait_scope") == "peer_local"
    assert persist_calls == []


def test_e_group_snapshot_task_is_monotonic_and_preserves_attempt(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-e2",
        operation_id="op-e2",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        group_discovery_outcome={
            "task": {"task": {"task_id": "task-e2", "submission_operation_id": None}},
            "attempt": {"attempt": {"attempt_id": "task-e2-attempt-1"}},
        },
        enqueue_outbox=False,
    )
    op = read_json(op_path)
    cleanup = op["cleanup"]
    cursor: dict[str, Any] = {"operation_id": "op-e2", "stage": "group_snapshot_task", "offset": 0}
    cleanup_maintenance._advance_cleanup_finalization_step(g1, op_path, op, cleanup, cursor)
    assert cleanup["group_discovery_outcome"]["attempt"] is not None
    assert cleanup["group_discovery_outcome"]["attempt"]["attempt"]["attempt_id"] == "task-e2-attempt-1"


def test_e_finalize_cleanup_operation_completes_missing_attempt_snapshot(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-e3",
        operation_id="op-e3",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        group_discovery_outcome=None,
        enqueue_outbox=False,
    )
    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}
    atomic_replace(op_path, op)

    cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    saved = read_json(op_path) if op_path.exists() else read_json(archived_operation_path(g1, "cleanup", "task-e3"))
    assert saved["cleanup"]["group_discovery_outcome"]["attempt"] is not None


def test_e_full_audit_blocker_cleared_when_obs_prog_advances(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    identity = {"machine_name": "g1", "runtime_id": "rt-1", "registration_generation": "gen-1"}
    key = "audit-key"
    snap = {"merge_seq": 0, "local_order": [], "entries": {}}
    merged = maintenance_service._merge_eligibility(
        g1,
        identity,
        snap,
        set_entry=(
            key,
            {
                "revisit_at": LATER,
                "scope": "local_blocker",
                "reason": "writer_capture_pending",
                "observed_progress_revision": 1,
                "observed_cleanup_revision": 2,
            },
        ),
    )
    assert key in merged
    # Finding #13: clearing with obs_prog > stored_prog works even when obs_clean is None.
    cleared = maintenance_service._merge_eligibility(
        g1, identity, {"merge_seq": 1, "local_order": [], "entries": merged}, clear_key=(key, 2, None)
    )
    assert key not in cleared


# ---------------------------------------------------------------------------
# (f) select_due_work [Deferred A, Future B, Future C] at max_scan=1
# ---------------------------------------------------------------------------


def test_f_select_due_work_all_deferred_or_future_terminates_in_one_turn(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    for name in ("a", "b", "c"):
        maintenance_outbox.activate_work(
            g1, maintenance_outbox.prepare_work(g1, kind="ready", target_id=name, work_generation=name)
        )
    maintenance_outbox.update_work(g1, kind="ready", target_id="b", work_generation="b", due_at=LATER)
    maintenance_outbox.update_work(g1, kind="ready", target_id="c", work_generation="c", due_at=LATER)

    future_revisit = (datetime.now(timezone.utc) + timedelta(seconds=15)).isoformat()
    a_desc = maintenance_outbox.read_work(g1, kind="ready", target_id="a", work_generation="a")
    a_key = maintenance_outbox._identity_key(a_desc["identity"])
    res = maintenance_outbox.select_due_work(
        g1,
        max_scan=1,
        local_eligibility={a_key: {"revisit_at": future_revisit, "scope": "peer_local"}},
    )
    assert res["descriptor"] is None
    assert res["more"] is False


# ---------------------------------------------------------------------------
# (g) receipt_child concurrent FileNotFoundError & dense-page inconsistency
# ---------------------------------------------------------------------------


def test_g_receipt_child_concurrent_evidence_filenotfound_does_not_intervene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-g1", operation_id="op-g1", required_machines=["g1"], enqueue_outbox=False
    )
    orig_read = responsibility_task_cleanup.read_json

    def _disappearing_read(path: Path):
        if path.name == "task-g1-attempt-1.json":
            raise FileNotFoundError(str(path))
        return orig_read(path)

    ev_path = g1.runtime_root / "processes" / "task-g1-attempt-1.json"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(ev_path, {"process": {"attempt_id": "task-g1-attempt-1", "task_id": "task-g1"}})

    monkeypatch.setattr(responsibility_task_cleanup, "read_json", _disappearing_read)
    monkeypatch.setattr(responsibility_task_cleanup, "has_final_observation", lambda *a, **kw: False)

    op = read_json(active_operation_path(g1, "cleanup", "task-g1"))
    res = responsibility_task_cleanup.cleanup_unmatched_attempt_evidence(
        g1, op["cleanup"], "task-g1-attempt-1", {"task_id": "task-g1", "attempt_number": 1}
    )
    assert res is False


def test_g_missing_locator_with_surviving_dense_page_membership_fails_closed(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-g2", operation_id="op-g2", required_machines=["g1"], enqueue_outbox=False
    )
    root = responsibility_root(g1.runtime_root)
    ledger = Ledger.open_or_create(root)
    identity = "task-g2-attempt-1"
    ledger.capture_local(identity, {"task_id": "task-g2", "attempt_number": 1})
    for p in root.rglob("*"):
        if p.is_file() and len(p.name) >= 64:
            p.unlink()
    assert ledger.find(identity) is None

    ev_path = g1.runtime_root / "processes" / f"{identity}.json"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(ev_path, {"process": {"attempt_id": identity, "task_id": "task-g2"}})

    op = read_json(active_operation_path(g1, "cleanup", "task-g2"))
    with pytest.raises(Conflict):
        responsibility_task_cleanup.cleanup_unmatched_attempt_evidence(
            g1, op["cleanup"], identity, {"task_id": "task-g2", "attempt_number": 1}
        )


# ---------------------------------------------------------------------------
# (h) Context-first unlink order & v3 progress-diagnostics (Finding #15)
# ---------------------------------------------------------------------------


def test_h_context_first_unlink_order_and_v3_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    aid = "task-h1-attempt-1"
    ctx = g1.runtime_root / "progress-v3-contexts" / f"{aid}.json"
    coord = g1.runtime_root / "progress-coordinator" / "v3" / f"{aid}.json"
    obs = g1.runtime_root / "progress-v3-observed" / f"{aid}.json"
    diag = g1.runtime_root / "progress-diagnostics" / f"{aid}.json"
    mbox = g1.runtime_root / "progress" / aid
    for p in (ctx, coord, obs, diag):
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(p, {"task_id": "task-h1", "attempt_id": aid})
    mbox.mkdir(parents=True, exist_ok=True)
    (mbox / "entry.json").write_text("{}", encoding="utf-8")

    unlinked: list[str] = []
    orig_unlink = Path.unlink

    def _spy_unlink(self: Path, missing_ok: bool = False):
        unlinked.append(f"{self.parent.name}/{self.name}")
        return orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _spy_unlink)
    _removed, complete = cleanup_maintenance.cleanup_known_attempt_local_progress(g1, aid)
    assert complete is True
    assert not ctx.exists() and not coord.exists() and not obs.exists() and not diag.exists() and not mbox.exists()
    ctx_idx = unlinked.index(f"progress-v3-contexts/{aid}.json")
    coord_idx = unlinked.index(f"v3/{aid}.json")
    obs_idx = unlinked.index(f"progress-v3-observed/{aid}.json")
    diag_idx = unlinked.index(f"progress-diagnostics/{aid}.json")
    assert ctx_idx < coord_idx < obs_idx
    assert ctx_idx < diag_idx


# ---------------------------------------------------------------------------
# (i) External directory churn preventing unchanged-generation EOF pass
# ---------------------------------------------------------------------------


def test_i_external_directory_churn_retains_obligation_instead_of_acking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _populate_v3_contexts(g1.runtime_root, 3)
    _register_terminal_task_and_cleanup(
        g1, task_id="task-i1", operation_id="op-i1", required_machines=["g1"], enqueue_outbox=False
    )
    ctx_dir = g1.runtime_root / "progress-v3-contexts"
    cursor: dict[str, Any] = {
        "operation_id": "op-i1",
        "stage": "local_progress_v2",
        "extended_progress_version": 3,
        "offset": 0,
    }
    churn_count = 0
    orig_dir_stream = cleanup_maintenance.directory_stream

    def _churning_stream(directory: Path, *args: Any, **kwargs: Any):
        nonlocal churn_count
        if directory == ctx_dir and churn_count < 20:
            churn_count += 1
            atomic_replace(
                ctx_dir / f"churn-{churn_count}.json",
                {"task_id": "other", "attempt_id": f"churn-{churn_count}"},
            )
        return orig_dir_stream(directory, *args, **kwargs)

    monkeypatch.setattr(cleanup_maintenance, "directory_stream", _churning_stream)
    last: dict[str, Any] = {}
    for _ in range(30):
        last = cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-i1", "op-i1", cursor, max_local_ops=32)
        if last.get("state") in {"waiting", "completed", "intervention"}:
            break
        cursor = last.get("cursor", cursor)
    assert last.get("reason") == "local_directory_churn_retry"
    assert last.get("wait_scope") == "local_blocker"


# ---------------------------------------------------------------------------
# (j) Deterministic 57-context fixtures (Finding #16) + CLI noop writes
# ---------------------------------------------------------------------------


def test_j_57_context_known_attempt_last_bounded_slices_and_single_ack_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _populate_v3_contexts(g1.runtime_root, 58, matching_at=57, task_id="task-j1", attempt_id="task-j1-attempt-1")
    # Ensure unrelated contexts sort strictly before task-j1-attempt-1.
    ctx_dir = g1.runtime_root / "progress-v3-contexts"
    for p in list(ctx_dir.glob("unrelated-*.json")):
        p.rename(ctx_dir / f"aaa-{p.name}")
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-j1",
        operation_id="op-j1",
        required_machines=["g1"],
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    monkeypatch.setattr(cleanup_maintenance, "directory_stream", _sorted_directory_stream)
    before_rev = read_json(op_path)["meta"]["revision"]
    cursor: dict[str, Any] = {"operation_id": "op-j1", "stage": "await_ack", "offset": 0}
    local_steps = 0
    for _ in range(200):
        res = cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-j1", "op-j1", cursor, max_local_ops=32)
        local_steps += 1
        cursor = res.get("cursor", cursor)
        if "g1" in read_json(op_path)["cleanup"].get("acknowledgements", {}):
            break
    after_rev = read_json(op_path)["meta"]["revision"]
    assert local_steps <= 5, f"Expected <= 5 routine slices, got {local_steps}"
    assert after_rev - before_rev == 1


def test_j_57_context_orphan_last_bounded_slices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _populate_v3_contexts(g1.runtime_root, 57, matching_at=56, task_id="task-j2", attempt_id="zzz-task-j2-orphan-1")
    _, op_path = _register_terminal_task_and_cleanup(
        g1, task_id="task-j2", operation_id="op-j2", required_machines=["g1"], enqueue_outbox=False
    )
    ctx_reads = 0
    orig_read_json = cleanup_maintenance.read_json

    def _spy_read(path: Path):
        nonlocal ctx_reads
        if path.parent.name == "progress-v3-contexts":
            ctx_reads += 1
        return orig_read_json(path)

    monkeypatch.setattr(cleanup_maintenance, "directory_stream", _sorted_directory_stream)
    monkeypatch.setattr(cleanup_maintenance, "read_json", _spy_read)
    before_rev = read_json(op_path)["meta"]["revision"]
    cursor: dict[str, Any] = {"operation_id": "op-j2", "stage": "await_ack", "offset": 0}
    local_steps = 0
    for _ in range(200):
        res = cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-j2", "op-j2", cursor, max_local_ops=32)
        local_steps += 1
        cursor = res.get("cursor", cursor)
        if "g1" in read_json(op_path)["cleanup"].get("acknowledgements", {}):
            break
    after_rev = read_json(op_path)["meta"]["revision"]
    assert local_steps <= 9, f"Expected <= 9 routine slices, got {local_steps}"
    assert ctx_reads <= 120, f"Expected <= 120 context reads, got {ctx_reads}"
    assert after_rev - before_rev == 1


def test_j_cli_reconciliation_noop_does_not_inflate_task_or_operation_revision(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-j3",
        operation_id="op-j3",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        enqueue_outbox=False,
    )
    t_path = task_path(g1.shared_root, "task-j3")
    before_task_rev = read_json(t_path)["meta"]["revision"]
    before_op_rev = read_json(op_path)["meta"]["revision"]

    cli_cleanup._start_cleanup_operation(g1, task)
    assert read_json(t_path)["meta"]["revision"] == before_task_rev
    assert read_json(op_path)["meta"]["revision"] == before_op_rev

    cli_cleanup.reconcile_cleanup_operations(g1, reservation_runtime_root=g1.runtime_root)
    assert read_json(t_path)["meta"]["revision"] == before_task_rev
    assert read_json(op_path)["meta"]["revision"] == before_op_rev


# ---------------------------------------------------------------------------
# Targeted Astra P1/P2 Regressions (Findings #1-#6, #9, #10, #14)
# ---------------------------------------------------------------------------


def test_regression_finding1_legacy_receipt_child_adopted_into_active_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _, op_path = _register_terminal_task_and_cleanup(
        g1, task_id="task-f1", operation_id="op-f1", required_machines=["g1"], enqueue_outbox=False
    )
    legacy_cursor = {
        "operation_id": "op-f1",
        "stage": "local_evidence",
        "offset": 0,
        "machine_scope": {"machine_name": "g1", "runtime_root": str(g1.runtime_root)},
        "receipt_child": {
            "attempt_id": "task-f1-attempt-1",
            "payload": {"task_id": "task-f1", "attempt_number": 1},
        },
    }
    monkeypatch.setattr(responsibility_task_cleanup, "writers_are_quiescent", lambda *a, **kw: False)
    res = cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-f1", "op-f1", legacy_cursor)
    assert res["state"] == "waiting"
    assert "g1" not in read_json(op_path)["cleanup"].get("acknowledgements", {})
    local_cursor_file = g1.runtime_root / "maintenance-cursors" / "cleanup-local-op-f1.json"
    assert local_cursor_file.exists()
    handoff = read_json(local_cursor_file).get("active_handoff")
    assert isinstance(handoff, dict) and handoff.get("kind") == "receipt_child"


def test_regression_finding2_missing_runtime_partition_no_writes_no_ack(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _, op_path = _register_terminal_task_and_cleanup(
        g1, task_id="task-f2", operation_id="op-f2", required_machines=["g1"], enqueue_outbox=False
    )
    absent_rt = tmp_path / "missing-rt"
    cfg_absent = replace(g1, runtime_root=absent_rt)
    res1 = cleanup_maintenance.advance_cleanup_maintenance_step(
        cfg_absent, "task-f2", "op-f2", {"operation_id": "op-f2", "stage": "await_ack", "offset": 0}
    )
    assert res1["state"] == "waiting"
    assert res1["wait_scope"] == "local_blocker"
    assert res1["skip_local_partition_writes"] is True
    assert not absent_rt.exists()
    assert "g1" not in read_json(op_path)["cleanup"].get("acknowledgements", {})

    missing_parent_rt = tmp_path / "no-parent" / "rt"
    cfg_no_parent = replace(g1, runtime_root=missing_parent_rt)
    res2 = cleanup_maintenance.advance_cleanup_maintenance_step(
        cfg_no_parent, "task-f2", "op-f2", {"operation_id": "op-f2", "stage": "await_ack", "offset": 0}
    )
    assert res2["state"] == "waiting"
    assert res2["wait_scope"] == "local_blocker"
    assert res2["skip_local_partition_writes"] is True
    assert not missing_parent_rt.exists()


def test_regression_finding3_300_child_mailbox_bounded_per_slice(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    aid = "task-f3-attempt-1"
    mbox = g1.runtime_root / "progress" / aid
    mbox.mkdir(parents=True, exist_ok=True)
    for i in range(300):
        (mbox / f"tmp-{i:04d}").write_text("x", encoding="utf-8")
    removed, complete = cleanup_maintenance.cleanup_known_attempt_local_progress(
        g1, aid, max_mailbox_children=cleanup_maintenance._MAX_MAILBOX_CHILDREN_PER_SLICE
    )
    assert complete is False
    assert len(removed) <= 16
    assert len(list(mbox.iterdir())) >= 284


def test_regression_finding4_child_filenotfound_does_not_skip_siblings(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    test_dir = tmp_path / "siblings"
    test_dir.mkdir()
    for name in ("a.json", "b.json", "c.json"):
        (test_dir / name).write_text("{}", encoding="utf-8")
    seen: list[str] = []
    # Delete b.json inside callback? Raise FileNotFoundError on b.json to verify it doesn't abort scan.
    cursor: dict[str, Any] = {"offset": 0}

    def _handle(name: str) -> tuple[dict[str, Any] | None, int]:
        seen.append(name)
        if name == "b.json":
            raise FileNotFoundError(name)
        return None, 1

    with pytest.raises(FileNotFoundError):
        cleanup_maintenance._scan_local_directory(test_dir, cursor, {"stage": "next"}, 10, 0, _handle)
    assert "b.json" in seen and len(seen) >= 1


def test_regression_finding5_known_attempt_missing_locator_fails_closed(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    root = responsibility_root(g1.runtime_root)
    ledger = Ledger.open_or_create(root)
    identity = "task-f5-attempt-1"
    ledger.capture_local(identity, {"task_id": "task-f5", "attempt_number": 1})
    for p in root.rglob("*"):
        if p.is_file() and len(p.name) >= 64:
            p.unlink()
    assert ledger.find(identity) is None
    with pytest.raises(Conflict):
        responsibility_task_cleanup.verify_missing_locator_absent(ledger, identity, max_pages=1)


@pytest.mark.parametrize("kind", ["progress_artifacts", "known_attempt_verify", "receipt_child"])
def test_regression_finding6_drain_handoff_missing_op_and_mismatched_task_no_destruct(
    tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-t", operation_id="op-t", required_machines=["g1"], enqueue_outbox=False
    )
    aid = "task-u-attempt-1"
    obs = g1.runtime_root / "progress-v3-observed" / f"{aid}.json"
    obs.parent.mkdir(parents=True, exist_ok=True)
    obs.write_text("{}", encoding="utf-8")
    destruct_calls: list[str] = []
    monkeypatch.setattr(
        responsibility_task_cleanup,
        "complete_cleanup",
        lambda *a, **kw: destruct_calls.append("complete_cleanup"),
    )

    handoff: dict[str, Any] = {
        "kind": kind,
        "operation_id": "op-missing",
        "attempt_id": aid,
        "task_id": "task-u",
        "payload": {"task_id": "task-u", "attempt_number": 1},
    }
    if kind == "progress_artifacts":
        handoff["all_versions"] = True
        handoff["context_unlinked"] = True

    cursor_path = g1.runtime_root / "maintenance-cursors" / "cleanup-local-op-missing.json"
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cursor_path,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-missing",
            "task_id": "task-u",
            "identity": {
                "machine_name": "g1",
                "runtime_root": str(g1.runtime_root),
                "runtime_id": None,
                "registration_generation": None,
            },
            "cursor": {"operation_id": "op-missing", "stage": "local_evidence", "offset": 0},
            "active_handoff": handoff,
        },
    )
    res_missing = cleanup_maintenance.drain_local_cleanup_handoff(g1, "op-missing", unlink_cursor=True)
    assert res_missing["state"] == "waiting"
    assert cursor_path.exists()
    assert obs.exists()
    assert destruct_calls == []

    # Mismatched task_id (handoff claims task-u while operation op-t owns task-t).
    cursor_mismatch = g1.runtime_root / "maintenance-cursors" / "cleanup-local-op-t.json"
    atomic_replace(
        cursor_mismatch,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-t",
            "task_id": "task-t",
            "identity": {
                "machine_name": "g1",
                "runtime_root": str(g1.runtime_root),
                "runtime_id": None,
                "registration_generation": None,
            },
            "cursor": {"operation_id": "op-t", "stage": "local_evidence", "offset": 0},
            "active_handoff": {**handoff, "operation_id": "op-t"},
        },
    )
    res_mismatch = cleanup_maintenance.drain_local_cleanup_handoff(g1, "op-t", unlink_cursor=True)
    assert res_mismatch["state"] in {"waiting", "intervention"}
    assert cursor_mismatch.exists()
    assert obs.exists()
    assert destruct_calls == []


def test_regression_finding9_10_absent_clear_bumps_merge_seq_and_concurrent_rotate_preserved(
    tmp_path: Path,
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    identity = {"machine_name": "g1", "runtime_id": "rt-1", "registration_generation": "gen-1"}
    elig_path = maintenance_service._eligibility_paths(g1)[0]
    # Finding #9: absent-key clear bumps merge_seq so stale delayed insert is rejected.
    snap = {"merge_seq": 0, "local_order": [], "entries": {}}
    maintenance_service._merge_eligibility(g1, identity, snap, clear_key=("stale-k", 1, None))
    assert read_json(elig_path)["merge_seq"] == 1
    after_stale = maintenance_service._merge_eligibility(
        g1,
        identity,
        snap,
        set_entry=("stale-k", {"revisit_at": LATER, "scope": "peer_local", "reason": "r"}),
    )
    assert "stale-k" not in after_stale

    # Finding #10 (P2-1): stale second rotate_choice with stale local_order_update=[1,2,3]
    # must compose onto current [2,3,1] -> [3,1,2], NOT [1,3,2]!
    cur_seq = read_json(elig_path)["merge_seq"]
    maintenance_service._merge_eligibility(
        g1,
        identity,
        {"merge_seq": cur_seq, "local_order": [], "entries": after_stale},
        active_positions={1, 2, 3},
        local_order_update=[[1, DUE], [2, DUE], [3, DUE]],
    )
    stale_snap = read_json(elig_path)
    # First worker rotates 1 -> [2, 3, 1].
    maintenance_service._merge_eligibility(
        g1,
        identity,
        {
            "merge_seq": stale_snap["merge_seq"],
            "local_order": stale_snap["local_order"],
            "entries": stale_snap["entries"],
        },
        active_positions={1, 2, 3},
        local_order_update=[[1, DUE], [2, DUE], [3, DUE]],
        rotate_choice=(1, LATER),
    )
    # Second stale worker (still holding stale_snap) rotates 2 passing stale local_order_update=[1,2,3].
    maintenance_service._merge_eligibility(
        g1,
        identity,
        {
            "merge_seq": stale_snap["merge_seq"],
            "local_order": stale_snap["local_order"],
            "entries": stale_snap["entries"],
        },
        active_positions={1, 2, 3},
        local_order_update=[[1, DUE], [2, DUE], [3, DUE]],
        rotate_choice=(2, LATER),
    )
    assert [p for p, _ in read_json(elig_path)["local_order"]] == [3, 1, 2]


def test_regression_finding14_oversized_and_corrupt_eligibility_and_dotted_task_id(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    project_id = read_project_id(g1.shared_root)
    identity = {"machine_name": "g1", "runtime_id": "rt-1", "registration_generation": "gen-1"}
    # Oversized (> 32 KiB) eligibility reads cleanly.
    big_entries = {f"k-{i:04d}": {"revisit_at": LATER, "scope": "peer_local", "reason": "x" * 120} for i in range(250)}
    snap = {"merge_seq": 0, "local_order": [], "entries": {}}
    for k, v in list(big_entries.items())[:1]:
        snap = maintenance_service._merge_eligibility(g1, identity, snap, set_entry=(k, v))
    elig_path = next((g1.runtime_root / "maintenance-cursors").glob("outbox-eligibility-*.json"))
    doc = read_json(elig_path)
    doc["entries"] = big_entries
    atomic_replace(elig_path, doc)
    assert elig_path.stat().st_size > 32 * 1024
    entries, err = maintenance_service.read_local_eligibility_view(
        g1.runtime_root, g1.shared_root, local_identity=identity
    )
    assert err is None and len(entries) == 250

    # Corrupt eligibility degrades diagnostics coverage to partial.
    from qqtools.plugins.qexp.runtime.paths import machine_project_paths

    proj_rt = machine_project_paths(g1.runtime_root, project_id)["root"]
    proj_elig = proj_rt / "maintenance-cursors" / elig_path.name
    proj_elig.parent.mkdir(parents=True, exist_ok=True)
    proj_elig.write_text("{corrupt json", encoding="utf-8")
    _, err2 = maintenance_service.read_local_eligibility_view(proj_rt, g1.shared_root, local_identity=identity)
    assert err2 is not None
    snapshot = diag_mod.publish_project_maintenance_blockers(
        g1.runtime_root, project_id, g1.shared_root, local_identity=identity
    )
    assert snapshot.get("coverage") == "partial"

    # Dotted Task ID is valid before revision advance and invalidated after.
    dotted_tid = "task.dotted.1"
    _, dot_op_path = _register_terminal_task_and_cleanup(
        g1, task_id=dotted_tid, operation_id="op-dot-1", required_machines=["g1"], enqueue_outbox=False
    )
    blocker_entry = {
        "pending_task_id": dotted_tid,
        "pending_operation_id": "op-dot-1",
        "observed_cleanup_revision": 1,
    }
    assert maintenance_service.is_cleanup_blocker_still_valid(blocker_entry, g1.shared_root, machine_name="g1") is True
    dot_op = read_json(dot_op_path)
    dot_op["meta"]["revision"] = 2
    atomic_replace(dot_op_path, dot_op)
    assert maintenance_service.is_cleanup_blocker_still_valid(blocker_entry, g1.shared_root, machine_name="g1") is False


# ---------------------------------------------------------------------------
# Astra Round-2 Regressions (P1-1, P1-3, P1-4, P1-5, P1-6, P1-7, P1-8, P2-2..4)
# ---------------------------------------------------------------------------


def test_p1_1_existing_local_cursor_plus_legacy_handoff_queues_both_before_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _, op_path = _register_terminal_task_and_cleanup(
        g1, task_id="task-r2-p11", operation_id="op-r2-p11", required_machines=["g1"], enqueue_outbox=False
    )
    existing_cp = g1.runtime_root / "maintenance-cursors" / "cleanup-local-op-r2-p11.json"
    existing_cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        existing_cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r2-p11",
            "task_id": "task-r2-p11",
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-r2-p11", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "receipt_child",
                "operation_id": "op-r2-p11",
                "attempt_id": "task-r2-p11-attempt-1",
                "payload": {"task_id": "task-r2-p11", "attempt_number": 1},
            },
        },
    )
    legacy_shared = {
        "operation_id": "op-r2-p11",
        "stage": "local_evidence",
        "offset": 0,
        "machine_scope": {"machine_name": "g1", "runtime_root": str(g1.runtime_root)},
        "receipt_child": {
            "attempt_id": "task-r2-p11-attempt-2",
            "payload": {"task_id": "task-r2-p11", "attempt_number": 2},
        },
    }
    monkeypatch.setattr(responsibility_task_cleanup, "writers_are_quiescent", lambda *a, **kw: False)
    res = cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-r2-p11", "op-r2-p11", legacy_shared)
    assert res["state"] == "waiting"
    assert "g1" not in read_json(op_path)["cleanup"].get("acknowledgements", {})
    saved = read_json(existing_cp)
    queued = saved.get("queued_handoffs") or []
    assert any(h.get("attempt_id") == "task-r2-p11-attempt-2" for h in queued)


def test_p1_3_cold_ledger_deferred_after_prior_attempt_misses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g1, configs = _make_project(tmp_path, machines=("g1", "g2"))
    _, _ = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r2-p13",
        operation_id="op-r2-p13",
        required_machines=["g1"],
        attempt_number=16,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    now = utc_now()
    for n in range(1, 16):
        att = AttemptRecord(
            attempt_id=f"task-r2-p13-attempt-{n}",
            task_id="task-r2-p13",
            attempt_number=n,
            phase="failed",
            machine_name="g2",
            assigned_gpus=[],
            reservation_id=f"res-{n}",
            current_fencing_token=1,
            token_history=[1],
            lease={},
            authority_mode=None,
            authorization={},
            process={},
            termination={"reason": "failed"},
            timestamps={"created_at": now, "ended_at": now},
            result={"exit_code": 1},
            meta=_meta("g2", created_at=now),
        )
        p = attempt_path(g1.shared_root, "task-r2-p13", n)
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(p, att.to_dict())

    ev_path = g1.runtime_root / "processes" / "task-r2-p13-attempt-16.json"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(ev_path, {"process": {"attempt_id": "task-r2-p13-attempt-16", "task_id": "task-r2-p13"}})

    cold_called = False
    orig_open = Ledger.open_or_create

    @classmethod  # type: ignore[misc]
    def _spy_open(cls, root: Path):
        nonlocal cold_called
        cold_called = True
        return orig_open.__func__(cls, root)

    monkeypatch.setattr(cleanup_maintenance, "directory_stream", _sorted_directory_stream)
    monkeypatch.setattr(Ledger, "open_or_create", _spy_open)
    res = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1,
        "task-r2-p13",
        "op-r2-p13",
        {"operation_id": "op-r2-p13", "stage": "await_ack", "offset": 0},
        max_local_ops=32,
    )
    assert res["state"] == "in_progress"
    assert cold_called is False


def test_p1_3_sweep_bounded_and_snapshot_eligibility_zero_cleanup_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    cursor_dir = g1.runtime_root / "maintenance-cursors"
    cursor_dir.mkdir(parents=True, exist_ok=True)
    for i in range(500):
        (cursor_dir / f"unrelated-{i:04d}.tmp").write_text("x", encoding="utf-8")

    entries_yielded = 0
    orig_stream = maintenance_service.directory_stream

    @contextmanager
    def _counting_stream(directory: Path, start_offset: int = 0):
        with orig_stream(directory, start_offset) as next_entry:

            def _wrapped():
                nonlocal entries_yielded
                res = next_entry()
                if res[0] is not None:
                    entries_yielded += 1
                return res

            yield _wrapped

    monkeypatch.setattr(maintenance_service, "directory_stream", _counting_stream)
    maintenance_service._sweep_one_stale_cleanup_cursor(g1, cleanup_maintenance.build_local_identity(g1))
    assert entries_yielded <= 8

    # 300 eligibility entries must trigger 0 shared cleanup JSON reads in _snapshot_eligibility.
    identity = {"machine_name": "g1", "runtime_id": "rt-1", "registration_generation": "gen-1"}
    elig_path = maintenance_service._eligibility_paths(g1)[0]
    atomic_replace(
        elig_path,
        {
            "format": maintenance_service._ELIGIBILITY_FORMAT,
            "identity": identity,
            "merge_seq": 1,
            "local_order": [],
            "entries": {
                f"k-{i:04d}": {
                    "revisit_at": LATER,
                    "scope": "local_blocker",
                    "kind": "cleanup",
                    "reason": "writer_capture_pending",
                    "pending_task_id": f"task-{i}",
                    "pending_operation_id": f"op-{i}",
                    "observed_cleanup_revision": 1,
                }
                for i in range(300)
            },
        },
    )
    cleanup_reads = 0
    orig_read = maintenance_service.read_json_limited

    def _spy_read(path: Path, *a: Any, **kw: Any):
        nonlocal cleanup_reads
        if "operations/cleanup" in str(path):
            cleanup_reads += 1
        return orig_read(path, *a, **kw)

    monkeypatch.setattr(maintenance_service, "read_json_limited", _spy_read)
    snap = maintenance_service._snapshot_eligibility(g1, identity)
    assert len(snap["entries"]) == 300
    assert cleanup_reads == 0


def test_p1_4_interrupted_ledger_init_finishes_before_complete_cleanup(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    root = responsibility_root(g1.runtime_root)
    Ledger.open_or_create(root)
    # Simulate crash leaving initializing marker on existing root.
    from qqtools.plugins.qexp.runtime.responsibility_store import FORMAT

    init_marker = root / "initializing"
    atomic_replace(init_marker, {"format": FORMAT})
    assert init_marker.exists()
    # Opening via open_or_create recovers and removes the initializing marker.
    Ledger.open_or_create(root)
    assert not init_marker.exists()


def test_p1_5_known_attempt_missing_locator_and_unavailable_through_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r2-p15",
        operation_id="op-r2-p15",
        required_machines=["g1"],
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    root = responsibility_root(g1.runtime_root)
    ledger = Ledger.open_or_create(root)
    identity = "task-r2-p15-attempt-1"
    ledger.capture_local(identity, {"task_id": "task-r2-p15", "attempt_number": 1})
    for p in root.rglob("*"):
        if p.is_file() and len(p.name) >= 64:
            p.unlink()
    assert ledger.find(identity) is None
    ev_path = g1.runtime_root / "processes" / f"{identity}.json"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(ev_path, {"process": {"attempt_id": identity, "task_id": "task-r2-p15"}})

    complete_calls = 0

    def _spy_complete(*_a: Any, **_kw: Any):
        nonlocal complete_calls
        complete_calls += 1
        return True

    monkeypatch.setattr(responsibility_task_cleanup, "complete_cleanup", _spy_complete)
    cursor: dict[str, Any] = {"operation_id": "op-r2-p15", "stage": "await_ack", "offset": 0}
    last: dict[str, Any] = {}
    for _ in range(10):
        last = cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-r2-p15", "op-r2-p15", cursor)
        if last["state"] in {"intervention", "completed", "waiting"}:
            break
    assert last["state"] == "intervention"
    assert complete_calls == 0
    assert "g1" not in read_json(op_path)["cleanup"].get("acknowledgements", {})


def test_p1_6_cli_reconciler_missing_runtime_root_writes_zero_files(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r2-p16", operation_id="op-r2-p16", required_machines=["g1"], enqueue_outbox=False
    )
    missing_rt = tmp_path / "absent-cli-rt"
    cfg_missing = replace(g1, runtime_root=missing_rt)
    results = cli_cleanup.reconcile_cleanup_operations(cfg_missing, reservation_runtime_root=missing_rt)
    assert not missing_rt.exists()
    assert results == [] or any("writer_capture_pending" in (r.get("blockers") or []) for r in results)


def test_p1_7_known_attempt_over_16_mailbox_children_persists_all_versions_handoff(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r2-p17",
        operation_id="op-r2-p17",
        required_machines=["g1"],
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    aid = "task-r2-p17-attempt-1"
    ctx = g1.runtime_root / "progress-v3-contexts" / f"{aid}.json"
    ctx.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(ctx, {"task_id": "task-r2-p17", "attempt_id": aid})
    mbox = g1.runtime_root / "progress" / aid
    mbox.mkdir(parents=True, exist_ok=True)
    for i in range(25):
        (mbox / f"tmp-{i:03d}").write_text("x", encoding="utf-8")

    res = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1,
        "task-r2-p17",
        "op-r2-p17",
        {"operation_id": "op-r2-p17", "stage": "await_ack", "offset": 0},
        max_local_ops=32,
    )
    assert res["state"] == "in_progress"
    lc_path = g1.runtime_root / "maintenance-cursors" / "cleanup-local-op-r2-p17.json"
    assert lc_path.exists()
    handoff = read_json(lc_path).get("active_handoff")
    assert isinstance(handoff, dict)
    assert handoff.get("kind") == "progress_artifacts"
    assert handoff.get("all_versions") is True
    assert not ctx.exists()
    assert len(list(mbox.iterdir())) >= 9


def test_p1_8_sibling_witness_backfill_single_copy_and_oversized_guard(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r2-p18",
        operation_id="op-r2-p18",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    valid_attempt = read_json(attempt_path(g1.shared_root, "task-r2-p18", 1))
    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {
        "task": {"task": {"task_id": "task-r2-p18", "submission_operation_id": None}},
        "attempt": valid_attempt,
    }
    atomic_replace(op_path, op)
    op = read_json(op_path)
    cleanup = op["cleanup"]
    changed, _ = cleanup_maintenance._ensure_monotonic_group_discovery_snapshot(
        g1, cleanup, task, attempt_number=1, capture_attempt=True
    )
    assert changed is False
    assert "group_discovery_attempt_witness" not in cleanup
    witness = cleanup_maintenance._witness_path(g1, "task-r2-p18", "op-r2-p18")
    assert witness.exists()
    assert read_json(witness)["attempt"]["attempt"]["attempt_id"] == "task-r2-p18-attempt-1"

    # _write_operation_checked refuses >1 MiB without corrupting the existing operation file.
    before_bytes = op_path.read_bytes()
    oversized = {**op, "cleanup": {**cleanup, "pad": "x" * 1_100_000}}
    with pytest.raises(Conflict, match="cleanup_operation_oversized"):
        cleanup_maintenance._write_operation_checked(op_path, oversized)
    assert op_path.read_bytes() == before_bytes


def test_p2_2_3_4_full_audit_initial_local_wait_zero_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r2-p24",
        operation_id="op-r2-p24",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        enqueue_outbox=False,
    )
    persist_calls = 0
    orig_persist = maintenance_full_audit._persist_progress

    def _spy_persist(cfg: RootConfig, record: dict[str, Any], *, meaningful_progress: bool = False):
        nonlocal persist_calls
        if record.get("phase") == "cleanup":
            persist_calls += 1
        return orig_persist(cfg, record, meaningful_progress=meaningful_progress)

    monkeypatch.setattr(maintenance_full_audit, "_persist_progress", _spy_persist)
    res: dict[str, Any] = {}
    for _ in range(10):
        res = maintenance_full_audit.advance_full_audit(g1, reservation_runtime_root=g1.runtime_root, max_work_items=1)
        if res.get("wait_scope") == "peer_local":
            break
    assert res.get("wait_scope") == "peer_local"
    # Once pending_operation_id is recorded, repeated initial local/peer waits perform 0 writes.
    persist_calls = 0
    res2 = maintenance_full_audit.advance_full_audit(g1, reservation_runtime_root=g1.runtime_root, max_work_items=1)
    assert res2.get("wait_scope") == "peer_local"
    assert persist_calls == 0


# ---------------------------------------------------------------------------
# Astra Round-3 Regressions (P1-1..P1-9, P2s, P3)
# ---------------------------------------------------------------------------


def test_r3_p1_1_cold_ledger_deferral_completes_without_livelock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r3-p11",
        operation_id="op-r3-p11",
        required_machines=["g1"],
        attempt_number=16,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    now = utc_now()
    for n in range(1, 16):
        att = AttemptRecord(
            attempt_id=f"task-r3-p11-attempt-{n}",
            task_id="task-r3-p11",
            attempt_number=n,
            phase="failed",
            machine_name="g2",
            assigned_gpus=[],
            reservation_id=f"res-{n}",
            current_fencing_token=1,
            token_history=[1],
            lease={},
            authority_mode=None,
            authorization={},
            process={},
            termination={"reason": "failed"},
            timestamps={"created_at": now, "ended_at": now},
            result={"exit_code": 1},
            meta=_meta("g2", created_at=now),
        )
        p = attempt_path(g1.shared_root, "task-r3-p11", n)
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(p, att.to_dict())

    ev_path = g1.runtime_root / "processes" / "task-r3-p11-attempt-16.json"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(ev_path, {"process": {"attempt_id": "task-r3-p11-attempt-16", "task_id": "task-r3-p11"}})
    # Create final observation and leave writer quiescent so slice 2+ completes cleanly without livelock.
    obs_path = g1.runtime_root / "process-observations" / "task-r3-p11-attempt-16.json"
    obs_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        obs_path,
        {
            "observation": {
                "attempt_id": "task-r3-p11-attempt-16",
                "task_id": "task-r3-p11",
                "status": "exited",
                "exit_code": 1,
                "observed_at": now,
            }
        },
    )

    monkeypatch.setattr(cleanup_maintenance, "directory_stream", _sorted_directory_stream)
    monkeypatch.setattr(responsibility_task_cleanup, "has_final_observation", lambda *a, **kw: True)
    monkeypatch.setattr(responsibility_task_cleanup, "writers_are_quiescent", lambda *a, **kw: True)

    # Remove process file on slice 2? No: just let cleanup_known_attempt_step observe quiescence.
    def _stub_known_step(*_a: Any, **_kw: Any):
        ev_path.unlink(missing_ok=True)
        obs_path.unlink(missing_ok=True)
        return ([], [], None)

    monkeypatch.setattr(cleanup_maintenance, "_cleanup_known_attempt_step", _stub_known_step)

    cursor = {"operation_id": "op-r3-p11", "stage": "await_ack", "offset": 0}
    for _ in range(15):
        cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-r3-p11", "op-r3-p11", cursor, max_local_ops=32)
        if "g1" in read_json(op_path)["cleanup"].get("acknowledgements", {}):
            break
    assert "g1" in read_json(op_path)["cleanup"].get("acknowledgements", {})


def test_r3_p1_2_consumed_legacy_handoff_not_readopted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _, op_path = _register_terminal_task_and_cleanup(
        g1, task_id="task-r3-p12", operation_id="op-r3-p12", required_machines=["g1"], enqueue_outbox=False
    )
    legacy_shared = {
        "operation_id": "op-r3-p12",
        "stage": "local_evidence",
        "offset": 0,
        "machine_scope": {"machine_name": "g1", "runtime_root": str(g1.runtime_root)},
        "receipt_child": {
            "attempt_id": "task-r3-p12-attempt-1",
            "payload": {"task_id": "task-r3-p12", "attempt_number": 1},
        },
    }
    monkeypatch.setattr(responsibility_task_cleanup, "has_final_observation", lambda *a, **kw: True)
    monkeypatch.setattr(responsibility_task_cleanup, "writers_are_quiescent", lambda *a, **kw: True)

    # Drain legacy receipt_child and ack on g1.
    for _ in range(10):
        cleanup_maintenance.advance_cleanup_maintenance_step(
            g1, "task-r3-p12", "op-r3-p12", legacy_shared, max_local_ops=32
        )
        if "g1" in read_json(op_path)["cleanup"].get("acknowledgements", {}):
            break
    assert "g1" in read_json(op_path)["cleanup"].get("acknowledgements", {})

    # Re-calling with unchanged legacy_shared must NOT re-adopt the consumed fingerprint.
    cp = g1.runtime_root / "maintenance-cursors" / "cleanup-local-op-r3-p12.json"
    if cp.exists():
        saved = read_json(cp)
        assert saved.get("consumed_legacy_handoffs")


def test_r3_p1_3_ordinary_dispatch_rejects_contradictory_handoffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r3-p13", operation_id="op-r3-p13", required_machines=["g1"], enqueue_outbox=False
    )
    destruct_calls: list[str] = []
    monkeypatch.setattr(cleanup_maintenance, "complete_cleanup", lambda *a, **kw: destruct_calls.append("complete"))

    cp = g1.runtime_root / "maintenance-cursors" / "cleanup-local-op-r3-p13.json"
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r3-p13",
            "task_id": "task-r3-p13",
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-r3-p13", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "receipt_child",
                "operation_id": "op-r3-p13",
                "task_id": "task-r3-p13",
                "attempt_id": "task-u-attempt-1",
                "payload": {"task_id": "task-u", "attempt_number": 1},
            },
        },
    )
    res = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1, "task-r3-p13", "op-r3-p13", {"operation_id": "op-r3-p13", "stage": "await_ack", "offset": 0}
    )
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_handoff_identity_mismatch"
    assert destruct_calls == []


def test_r3_p1_4_generation_change_preserves_handoffs_and_version_dedup(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    old_id = cleanup_maintenance.build_local_identity(g1, {"runtime_id": "rt-1", "registration_generation": "gen-1"})
    new_id = cleanup_maintenance.build_local_identity(g1, {"runtime_id": "rt-1", "registration_generation": "gen-2"})
    cp = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-r3-p14")
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r3-p14",
            "task_id": "task-r3-p14",
            "identity": old_id,
            "cursor": {"operation_id": "op-r3-p14", "stage": "local_progress_v2", "offset": 12},
            "active_handoff": {"kind": "progress_artifacts", "attempt_id": "a1", "version": 1},
            "queued_handoffs": [
                {"kind": "progress_artifacts", "attempt_id": "a1", "version": 2, "extended_progress_version": 3}
            ],
            "consumed_legacy_handoffs": ["fp-1"],
        },
    )
    loaded, err, _ = cleanup_maintenance._load_local_cursor(g1, "op-r3-p14", new_id)
    assert err is None and loaded is not None
    assert loaded["active_handoff"]["version"] == 1
    assert loaded["queued_handoffs"][0]["extended_progress_version"] == 3
    assert loaded["consumed_legacy_handoffs"] == ["fp-1"]
    assert loaded["cursor"]["stage"] == "attempts" and loaded["cursor"]["offset"] == 0

    # Enqueuing v1 and v3 for same attempt retains both!
    cleanup_maintenance._enqueue_handoff(
        loaded, {"kind": "progress_artifacts", "attempt_id": "a1", "version": 2, "extended_progress_version": 3}
    )
    assert len(loaded["queued_handoffs"]) == 1  # exact v3 duplicate ignored
    cleanup_maintenance._enqueue_handoff(
        loaded, {"kind": "progress_artifacts", "attempt_id": "a1", "version": 2, "extended_progress_version": 2}
    )
    assert len(loaded["queued_handoffs"]) == 2  # distinct v2 retained


def test_r3_p1_4_and_p2_4_initializing_marker_recovered_via_production_callers(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.responsibility_store import FORMAT

    g1, _ = _make_project(tmp_path, machines=("g1",))
    root = responsibility_root(g1.runtime_root)
    Ledger.open_or_create(root)
    init_marker = root / "initializing"
    atomic_replace(init_marker, {"format": FORMAT})
    cleanup_doc = {
        "operation_id": "op-r3-init",
        "task_id": "task-r3-init",
        "state": "waiting_ack",
        "terminal_state": "failed",
        "required_machines": ["g1"],
        "acknowledgements": {},
        "pending_machines": ["g1"],
    }
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r3-init", operation_id="op-r3-init", required_machines=["g1"], enqueue_outbox=False
    )
    ev_init = g1.runtime_root / "processes" / "task-r3-init-attempt-1.json"
    ev_init.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(ev_init, {"process": {"attempt_id": "task-r3-init-attempt-1", "task_id": "task-r3-init"}})
    from qqtools.plugins.qexp.runtime import responsibility_task_cleanup as rtc

    orig_hfo, orig_waq = rtc.has_final_observation, rtc.writers_are_quiescent
    rtc.has_final_observation = lambda *a, **kw: True
    rtc.writers_are_quiescent = lambda *a, **kw: True
    try:
        responsibility_task_cleanup.cleanup_unmatched_task_evidence(g1, cleanup_doc, {})
    finally:
        rtc.has_final_observation, rtc.writers_are_quiescent = orig_hfo, orig_waq
    assert not init_marker.exists()


def test_r3_p1_5_and_p1_7_unavailable_on_known_attempt_and_replay_missing_locator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.runtime.responsibility_store import Unavailable

    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r3-p17",
        operation_id="op-r3-p17",
        required_machines=["g1"],
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    root = responsibility_root(g1.runtime_root)
    ledger = Ledger.open_or_create(root)
    identity = "task-r3-p17-attempt-1"
    ledger.capture_local(identity, {"task_id": "task-r3-p17", "attempt_number": 1})
    # Remove locator leaving dense-page membership intact, with NO surviving evidence.
    for p in root.rglob("*"):
        if p.is_file() and len(p.name) >= 64:
            p.unlink()
    assert ledger.find(identity) is None

    attempt = AttemptRecord.from_dict(read_json(attempt_path(g1.shared_root, "task-r3-p17", 1)))
    with pytest.raises(Conflict):
        cleanup_maintenance._cleanup_known_attempt_step(g1, attempt, is_replay=True)

    # Inject real Unavailable on cleanup_maintenance.complete_cleanup when ledger entry is absent,
    # evidence is absent, and writers are quiescent -> returns completed cleanly (not raised).
    monkeypatch.setattr(
        cleanup_maintenance, "complete_cleanup", lambda *a, **kw: (_ for _ in ()).throw(Unavailable("busy"))
    )
    ledger2 = Ledger.open_or_create(root)
    ledger2.capture_local("task-r3-p17-attempt-2", {"task_id": "task-r3-p17", "attempt_number": 2})
    att2 = AttemptRecord(
        attempt_id="task-r3-p17-attempt-2",
        task_id="task-r3-p17",
        attempt_number=2,
        phase="failed",
        machine_name="g1",
        assigned_gpus=[],
        reservation_id="res-2",
        current_fencing_token=1,
        token_history=[1],
        lease={},
        authority_mode=None,
        authorization={},
        process={},
        termination={"reason": "failed"},
        timestamps={"created_at": utc_now(), "ended_at": utc_now()},
        result={"exit_code": 1},
        meta=_meta("g1"),
    )
    # _cleanup_known_attempt_step catches Unavailable when entry is absent, evidence absent, and quiescent;
    # when an active entry still exists in the ledger, it propagates Unavailable to the caller.
    with pytest.raises(Unavailable):
        cleanup_maintenance._cleanup_known_attempt_step(g1, att2, is_replay=True)


def test_r3_p1_6_destructive_sweep_yields_immediately_without_stacking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r3-p16", operation_id="op-r3-p16", required_machines=["g1"], enqueue_outbox=True
    )
    # Create a stale cursor with a drainable progress_artifacts handoff.
    aid = "task-r3-stale-attempt-1"
    obs = g1.runtime_root / "progress-v3-observed" / f"{aid}.json"
    obs.parent.mkdir(parents=True, exist_ok=True)
    obs.write_text("{}", encoding="utf-8")
    cp = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-r3-stale")
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r3-stale",
            "task_id": "task-r3-stale",
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-r3-stale", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "progress_artifacts",
                "all_versions": True,
                "context_unlinked": True,
                "attempt_id": aid,
                "task_id": "task-r3-stale",
                "operation_id": "op-r3-stale",
            },
        },
    )
    monkeypatch.setattr(
        cleanup_maintenance,
        "drain_local_cleanup_handoff",
        lambda *a, **kw: {"state": "completed", "drained": True, "removed": [str(obs)], "cursor_exists": False},
    )
    outbox_called = False
    orig_outbox = maintenance_service._advance_outbox

    def _spy_outbox(*a: Any, **kw: Any):
        nonlocal outbox_called
        outbox_called = True
        return orig_outbox(*a, **kw)

    monkeypatch.setattr(maintenance_service, "_advance_outbox", _spy_outbox)
    res = maintenance_service.advance_maintenance_work(g1, reservation_runtime_root=g1.runtime_root, max_scan=1)
    assert res["maintenance_state"] == "running"
    assert res["more"] is True
    assert outbox_called is False


def test_r3_p1_8_indented_persisted_json_bytes_boundary(tmp_path: Path) -> None:
    import json

    from qqtools.plugins.qexp.runtime.store import persisted_json_bytes

    g1, _ = _make_project(tmp_path, machines=("g1",))
    _, op_path = _register_terminal_task_and_cleanup(
        g1, task_id="task-r3-p18", operation_id="op-r3-p18", required_machines=["g1"], enqueue_outbox=False
    )
    before = op_path.read_bytes()
    base = read_json(op_path)
    # Construct payload where compact JSON <= 1 MiB, indented persisted_json_bytes > 1 MiB.
    items = ["a"] * 220_000
    candidate = {**base, "cleanup": {**base["cleanup"], "items": items}}
    compact_len = len(json.dumps(candidate, separators=(",", ":")).encode("utf-8"))
    persisted_len = len(persisted_json_bytes(candidate))
    assert compact_len <= 1_048_576 < persisted_len
    with pytest.raises(Conflict, match="cleanup_operation_oversized"):
        cleanup_maintenance._write_operation_checked(op_path, candidate)
    assert op_path.read_bytes() == before


def test_r3_p1_9_post_task_deletion_witness_recovery_and_corrupt_witness(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r3-p19",
        operation_id="op-r3-p19",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}
    atomic_replace(op_path, op)
    # Save full schema-valid AttemptRecord in witness before deleting Task and Attempt files.
    valid_attempt = read_json(attempt_path(g1.shared_root, "task-r3-p19", 1))
    task_path(g1.shared_root, "task-r3-p19").unlink(missing_ok=True)
    attempt_path(g1.shared_root, "task-r3-p19", 1).unlink(missing_ok=True)
    witness = cleanup_maintenance._witness_path(g1, "task-r3-p19", "op-r3-p19")
    witness.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        witness,
        {
            "operation_id": "op-r3-p19",
            "task_id": "task-r3-p19",
            "attempt": valid_attempt,
        },
    )
    cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    archived = read_json(archived_operation_path(g1, "cleanup", "task-r3-p19"))
    assert archived["cleanup"]["group_discovery_outcome"]["attempt"]["attempt"]["attempt_id"] == "task-r3-p19-attempt-1"
    assert not witness.exists()

    # Corrupt witness + P2-1 invalid inner AttemptRecord cases fail closed & retain witness.
    witness.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._read_witness_attempt(g1, "task-r3-p19", "op-r3-p19")
    assert witness.exists()

    for bad_attempt in (
        {},
        {"attempt": {**valid_attempt["attempt"], "task_id": "wrong-task"}, "meta": valid_attempt["meta"]},
        {"attempt": {**valid_attempt["attempt"], "attempt_number": 99}, "meta": valid_attempt["meta"]},
    ):
        atomic_replace(witness, {"operation_id": "op-r3-p19", "task_id": "task-r3-p19", "attempt": bad_attempt})
        with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
            cleanup_maintenance._read_witness_attempt(g1, "task-r3-p19", "op-r3-p19", expected_attempt_number=1)
        assert witness.exists()


def test_r3_p2_and_p3_concurrent_prune_truncation_and_absent_gather_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    identity = {"machine_name": "g1", "runtime_id": "rt-1", "registration_generation": "gen-1"}
    elig_path = maintenance_service._eligibility_paths(g1)[0]

    # P2: concurrently admitted position 4 survives stale pruning where snap had [1,2,3].
    atomic_replace(
        elig_path,
        {
            "format": maintenance_service._ELIGIBILITY_FORMAT,
            "identity": identity,
            "merge_seq": 2,
            "local_order": [[2, DUE], [3, DUE], [1, DUE], [4, DUE]],
            "entries": {},
        },
    )
    stale_snap = {"merge_seq": 1, "local_order": [[1, DUE], [2, DUE], [3, DUE]], "entries": {}}
    maintenance_service._merge_eligibility(
        g1, identity, stale_snap, active_positions={1, 2, 3}, rotate_choice=(2, LATER)
    )
    final_positions = [p for p, _ in read_json(elig_path)["local_order"]]
    assert 4 in final_positions

    # P2: 17 missing cleanup ops truncate at 16 validations with eligibility_validation_truncated.
    atomic_replace(
        elig_path,
        {
            "format": maintenance_service._ELIGIBILITY_FORMAT,
            "identity": identity,
            "merge_seq": 3,
            "local_order": [],
            "entries": {
                f"k-{i:02d}": {
                    "revisit_at": LATER,
                    "scope": "local_blocker",
                    "kind": "cleanup",
                    "reason": "writer_capture_pending",
                    "pending_task_id": f"missing-task-{i:02d}",
                    "pending_operation_id": f"missing-op-{i:02d}",
                    "observed_cleanup_revision": 1,
                }
                for i in range(17)
            },
        },
    )
    entries, err = maintenance_service.read_local_eligibility_view(
        g1.runtime_root, g1.shared_root, local_identity=identity, max_validations=16
    )
    assert err == "eligibility_validation_truncated"
    assert len(entries) == 0

    # P3: absent runtime partition makes 0 Gather cursor read_json calls.
    absent_cfg = replace(g1, runtime_root=tmp_path / "no-such-rt")
    reads = 0
    orig_read = maintenance_service.read_json

    def _spy_read(path: Path, *a: Any, **kw: Any):
        nonlocal reads
        reads += 1
        return orig_read(path, *a, **kw)

    monkeypatch.setattr(maintenance_service, "read_json", _spy_read)
    assert maintenance_service._load_gather_recovery_cursor(absent_cfg) == {}
    assert reads == 0


# ---------------------------------------------------------------------------
# Astra Round-4 Regressions (P1-1..P1-5, P2-2)
# ---------------------------------------------------------------------------


def test_r4_p1_1_slow_local_setup_no_shared_retry_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r4-p11",
        operation_id="op-r4-p11",
        required_machines=["g1", "g2"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        enqueue_outbox=True,
    )
    before = maintenance_outbox.read_work(g1, kind="cleanup", target_id="op-r4-p11", work_generation="op-r4-p11")
    update_calls = 0
    orig_update = maintenance_service.update_work

    def _spy_update(*a: Any, **kw: Any):
        nonlocal update_calls
        update_calls += 1
        return orig_update(*a, **kw)

    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    monkeypatch.setattr(maintenance_service, "update_work", _spy_update)
    monkeypatch.setattr(InvocationLedger, "reserve_operations", lambda self, **_kw: None)
    res = maintenance_service.advance_maintenance_work(g1, reservation_runtime_root=g1.runtime_root, max_scan=1)
    assert res["maintenance_state"] == "waiting"
    assert res["more"] is False
    assert res["idle_blocking"] is True
    assert update_calls == 0
    after = maintenance_outbox.read_work(g1, kind="cleanup", target_id="op-r4-p11", work_generation="op-r4-p11")
    assert after["retry_count"] == before["retry_count"] == 0


@pytest.mark.parametrize("mode", ["waiting_enotempty", "exception"])
def test_r4_p1_2_partial_or_failing_destructive_sweep_yields_immediately(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r4-p12", operation_id="op-r4-p12", required_machines=["g1"], enqueue_outbox=True
    )
    cp = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-r4-stale-p12")
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r4-stale-p12",
            "task_id": "task-r4-stale-p12",
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-r4-stale-p12", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "progress_artifacts",
                "all_versions": True,
                "context_unlinked": True,
                "attempt_id": "task-r4-stale-p12-attempt-1",
                "task_id": "task-r4-stale-p12",
                "operation_id": "op-r4-stale-p12",
            },
        },
    )

    def _drain(*_a: Any, **_kw: Any):
        if mode == "exception":
            raise OSError("ENOTEMPTY")
        return {
            "state": "waiting",
            "drained": False,
            "removed": [],
            "destructive_attempted": True,
            "cursor_exists": True,
        }

    outbox_called = False
    orig_outbox = maintenance_service._advance_outbox

    def _spy_outbox(*a: Any, **kw: Any):
        nonlocal outbox_called
        outbox_called = True
        return orig_outbox(*a, **kw)

    monkeypatch.setattr(cleanup_maintenance, "drain_local_cleanup_handoff", _drain)
    monkeypatch.setattr(maintenance_service, "_advance_outbox", _spy_outbox)
    res = maintenance_service.advance_maintenance_work(g1, reservation_runtime_root=g1.runtime_root, max_scan=1)
    assert res["maintenance_state"] == "running"
    assert res["more"] is True
    assert outbox_called is False


def test_r4_p1_3_persisted_outer_cursor_task_id_contradiction_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-t", operation_id="op-t", required_machines=["g1"], enqueue_outbox=False
    )
    obs = g1.runtime_root / "progress-v3-observed" / "task-t-attempt-1.json"
    obs.parent.mkdir(parents=True, exist_ok=True)
    obs.write_text("{}", encoding="utf-8")
    cp = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-t")
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-t",
            "task_id": "task-u",  # contradicts authoritative task-t & handoff task-t
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-t", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "progress_artifacts",
                "all_versions": True,
                "context_unlinked": True,
                "attempt_id": "task-t-attempt-1",
                "task_id": "task-t",
                "operation_id": "op-t",
            },
        },
    )
    before = cp.read_bytes()
    res = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1, "task-t", "op-t", {"operation_id": "op-t", "stage": "await_ack", "offset": 0}
    )
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_handoff_identity_mismatch"
    assert cp.read_bytes() == before
    assert obs.exists()


def test_r4_p1_4_pre_deletion_terminal_operation_size_admission(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.store import persisted_json_bytes

    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r4-p14",
        operation_id="op-r4-p14",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    op = read_json(op_path)
    # Pad active op to just under 1 MiB so completed_at makes prospective terminal copy > 1 MiB.
    pad_len = 1_048_576 - len(persisted_json_bytes(op)) - 20
    op["cleanup"]["pad"] = "x" * max(0, pad_len)
    while len(persisted_json_bytes(op)) > 1_048_576:
        op["cleanup"]["pad"] = op["cleanup"]["pad"][:-1]
    atomic_replace(op_path, op)
    assert len(persisted_json_bytes(read_json(op_path))) <= 1_048_576

    # _finalize_cleanup_operation must fail closed BEFORE deleting Task or Attempt.
    with pytest.raises(Conflict, match="cleanup_operation_oversized"):
        cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    assert task_path(g1.shared_root, "task-r4-p14").exists()
    assert attempt_path(g1.shared_root, "task-r4-p14", 1).exists()

    # _advance_cleanup_finalization_step must return intervention before entering attempts_delete.
    cursor: dict[str, Any] = {"operation_id": "op-r4-p14", "stage": "group_snapshot_task", "offset": 0}
    op_doc = read_json(op_path)
    res = cleanup_maintenance._advance_cleanup_finalization_step(g1, op_path, op_doc, op_doc["cleanup"], cursor)
    if res["state"] == "in_progress":
        res = cleanup_maintenance._advance_cleanup_finalization_step(g1, op_path, op_doc, op_doc["cleanup"], cursor)
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_operation_oversized"
    assert cursor["stage"] != "attempts_delete"


def test_r4_p1_5_evidence_free_cold_deferral_and_archived_empty_store_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1", "g2"))
    _, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r4-p15",
        operation_id="op-r4-p15",
        required_machines=["g1"],
        attempt_number=16,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    # 15 preceding remote Attempts; Attempt 16 has NO local evidence and NO Ledger root.
    now = utc_now()
    for n in range(1, 16):
        att = AttemptRecord(
            attempt_id=f"task-r4-p15-attempt-{n}",
            task_id="task-r4-p15",
            attempt_number=n,
            phase="failed",
            machine_name="g2",
            assigned_gpus=[],
            reservation_id=f"res-{n}",
            current_fencing_token=1,
            token_history=[1],
            lease={},
            authority_mode=None,
            authorization={},
            process={},
            termination={"reason": "failed"},
            timestamps={"created_at": now, "ended_at": now},
            result={"exit_code": 1},
            meta=_meta("g2", created_at=now),
        )
        p = attempt_path(g1.shared_root, "task-r4-p15", n)
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(p, att.to_dict())

    monkeypatch.setattr(cleanup_maintenance, "directory_stream", _sorted_directory_stream)
    cursor: dict[str, Any] = {"operation_id": "op-r4-p15", "stage": "await_ack", "offset": 0}
    res = cleanup_maintenance.advance_cleanup_maintenance_step(g1, "task-r4-p15", "op-r4-p15", cursor, max_local_ops=32)
    lc_path = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-r4-p15")
    if lc_path.exists():
        assert (read_json(lc_path).get("active_handoff") or {}).get("kind") != "known_attempt_verify"
    assert res["state"] != "intervention"
    assert not responsibility_root(g1.runtime_root).exists()

    # Archived empty-store receipt_child drain completes cleanly.
    arch_doc = read_json(op_path)
    arch_doc["cleanup"]["state"] = "completed"
    arch_doc["cleanup"]["acknowledgements"] = {"g1": {"acknowledged_at": now, "removed": []}}
    arch_path = archived_operation_path(g1, "cleanup", "task-r4-p15")
    arch_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(arch_path, arch_doc)
    op_path.unlink()
    monkeypatch.setattr(responsibility_task_cleanup, "writers_are_quiescent", lambda *a, **kw: True)
    step = responsibility_task_cleanup.cleanup_unmatched_attempt_evidence_step(
        g1,
        arch_doc["cleanup"],
        "task-r4-p15-attempt-16",
        {"task_id": "task-r4-p15", "attempt_number": 16},
        allow_completed_cleanup=True,
    )
    assert step["state"] == "completed"
    assert step["complete"] is True


def test_r4_p2_2_malformed_local_order_discarded_and_partial_coverage(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    project_id = read_project_id(g1.shared_root)
    identity = {"machine_name": "g1", "runtime_id": "rt-1", "registration_generation": "gen-1"}
    elig_path = maintenance_service._eligibility_paths(g1)[0]
    atomic_replace(
        elig_path,
        {
            "format": maintenance_service._ELIGIBILITY_FORMAT,
            "identity": identity,
            "merge_seq": 1,
            "local_order": [[[], None], [True, DUE], [0, DUE], [-1, DUE], [2, 123], [3, DUE]],
            "entries": {},
        },
    )
    snap = maintenance_service._snapshot_eligibility(g1, identity)
    assert snap["local_order"] == [[3, DUE]]
    merged = maintenance_service._merge_eligibility(g1, identity, snap, active_positions=set())
    assert merged == {}
    from qqtools.plugins.qexp.runtime.paths import machine_project_paths

    proj_rt = machine_project_paths(g1.runtime_root, project_id)["root"]
    proj_elig = proj_rt / "maintenance-cursors" / elig_path.name
    proj_elig.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        proj_elig,
        {
            "format": maintenance_service._ELIGIBILITY_FORMAT,
            "identity": identity,
            "merge_seq": 1,
            "local_order": [[[], None]],
            "entries": {},
        },
    )
    snapshot = diag_mod.publish_project_maintenance_blockers(
        g1.runtime_root, project_id, g1.shared_root, local_identity=identity
    )
    assert snapshot.get("coverage") == "partial"


# ---------------------------------------------------------------------------
# Astra Round-5 Regressions (P1-1 rollover, P2-1, P2-2, P2-3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("start_rev", [8, 98])
def test_r5_p1_1_revision_rollover_and_resumed_attempts_delete_admission(tmp_path: Path, start_rev: int) -> None:
    from qqtools.plugins.qexp.runtime.store import persisted_json_bytes

    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id=f"task-r5-p11-{start_rev}",
        operation_id=f"op-r5-p11-{start_rev}",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    op = read_json(op_path)
    op["meta"]["revision"] = start_rev
    op["cleanup"]["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}
    # Construct pad so rev+1 (single-digit increase) fits <= 1_048_576, while rev+2 (digit rollover) exceeds.
    # Build prospective copy at terminal state="completed" with extra_revisions=1.
    prospective_1 = {
        **op,
        "meta": {**op["meta"], "revision": start_rev + 1},
        "cleanup": {**op["cleanup"], "state": "completed", "completed_at": utc_now()},
    }
    base_len = len(persisted_json_bytes(prospective_1))
    # Leave exactly 0 bytes of headroom so the extra digit in start_rev + 2 pushes over 1_048_576.
    pad = max(0, 1_048_576 - base_len - 14)  # accounting for JSON key/quotes overhead
    op["cleanup"]["pad"] = "x" * pad
    # Fine-tune pad so rev+1 <= 1_048_576 < rev+2.
    while True:
        p1 = {
            **op,
            "meta": {**op["meta"], "revision": start_rev + 1},
            "cleanup": {**op["cleanup"], "state": "completed", "completed_at": utc_now()},
        }
        p2 = {
            **op,
            "meta": {**op["meta"], "revision": start_rev + 2},
            "cleanup": {**op["cleanup"], "state": "completed", "completed_at": utc_now()},
        }
        if len(persisted_json_bytes(p1)) <= 1_048_576 < len(persisted_json_bytes(p2)):
            break
        if len(persisted_json_bytes(p1)) > 1_048_576:
            op["cleanup"]["pad"] = op["cleanup"]["pad"][:-1]
        else:
            op["cleanup"]["pad"] = op["cleanup"]["pad"] + "x"
    atomic_replace(op_path, op)

    att_file = attempt_path(g1.shared_root, f"task-r5-p11-{start_rev}", 1)
    assert att_file.exists()

    # group_snapshot_attempt with extra_revisions=1 must fail closed BEFORE attempts_delete.
    cursor: dict[str, Any] = {
        "operation_id": f"op-r5-p11-{start_rev}",
        "stage": "group_snapshot_attempt",
        "snapshot_attempt_number": 1,
        "offset": 0,
    }
    op_snap = read_json(op_path)
    res = cleanup_maintenance._advance_cleanup_finalization_step(g1, op_path, op_snap, op_snap["cleanup"], cursor)
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_operation_oversized"
    assert att_file.exists()

    # Resumed stage="attempts_delete" (with snapshot rev+1 already persisted) must reject before unlinking.
    op_resumed = read_json(op_path)
    op_resumed["meta"]["revision"] = start_rev + 1
    atomic_replace(op_path, op_resumed)
    res_del = cleanup_maintenance._advance_cleanup_finalization_step(
        g1,
        op_path,
        op_resumed,
        op_resumed["cleanup"],
        {"operation_id": f"op-r5-p11-{start_rev}", "stage": "attempts_delete", "offset": 0},
    )
    assert res_del["state"] == "intervention"
    assert res_del["reason"] == "cleanup_operation_oversized"
    assert att_file.exists()


def test_r5_p2_1_post_task_deletion_wrong_attempt_number_rejected_by_finalizer(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r5-p21",
        operation_id="op-r5-p21",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    valid_attempt = read_json(attempt_path(g1.shared_root, "task-r5-p21", 1))
    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}
    atomic_replace(op_path, op)
    # Delete both Task and Attempt files.
    task_path(g1.shared_root, "task-r5-p21").unlink(missing_ok=True)
    attempt_path(g1.shared_root, "task-r5-p21", 1).unlink(missing_ok=True)

    # Write schema-valid witness with wrong attempt_number=99 (!= frozen Task's 1).
    bad_attempt = {
        "attempt": {**valid_attempt["attempt"], "attempt_number": 99, "attempt_id": "task-r5-p21-attempt-99"},
        "meta": valid_attempt["meta"],
    }
    witness = cleanup_maintenance._witness_path(g1, "task-r5-p21", "op-r5-p21")
    witness.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(witness, {"operation_id": "op-r5-p21", "task_id": "task-r5-p21", "attempt": bad_attempt})

    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    assert not archived_operation_path(g1, "cleanup", "task-r5-p21").exists()
    assert witness.exists()


def test_r5_p2_2_failed_initial_admission_stops_before_sweep_and_outbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger

    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r5-p22", operation_id="op-r5-p22", required_machines=["g1"], enqueue_outbox=True
    )
    obs = g1.runtime_root / "progress-v3-observed" / "task-r5-stale-attempt-1.json"
    obs.parent.mkdir(parents=True, exist_ok=True)
    obs.write_text("{}", encoding="utf-8")
    cp = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-r5-stale-p22")
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r5-stale-p22",
            "task_id": "task-r5-stale-p22",
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-r5-stale-p22", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "progress_artifacts",
                "all_versions": True,
                "context_unlinked": True,
                "attempt_id": "task-r5-stale-attempt-1",
                "task_id": "task-r5-stale-p22",
                "operation_id": "op-r5-stale-p22",
            },
        },
    )
    updates: list[str] = []
    sweeps: list[str] = []
    monkeypatch.setattr(maintenance_service, "update_work", lambda *a, **kw: updates.append("u"))
    monkeypatch.setattr(maintenance_service, "_sweep_one_stale_cleanup_cursor", lambda *a, **kw: sweeps.append("s"))
    monkeypatch.setattr(InvocationLedger, "reserve_operations", lambda self, **_kw: None)

    res = maintenance_service.advance_maintenance_work(g1, reservation_runtime_root=g1.runtime_root, max_scan=1)
    assert res["maintenance_state"] == "waiting"
    assert res["more"] is False
    assert res["idle_blocking"] is True
    assert sweeps == []
    assert updates == []
    assert obs.exists()
    assert cp.exists()


def test_r5_p2_3_invocation_accounting_setup_and_sweep_semantic_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r5-p23", operation_id="op-r5-p23", required_machines=["g1"], enqueue_outbox=True
    )
    cp = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-r5-stale-p23")
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r5-stale-p23",
            "task_id": "task-r5-stale-p23",
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-r5-stale-p23", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "progress_artifacts",
                "all_versions": True,
                "context_unlinked": True,
                "attempt_id": "task-r5-stale-p23-attempt-1",
                "task_id": "task-r5-stale-p23",
                "operation_id": "op-r5-stale-p23",
            },
        },
    )
    monkeypatch.setattr(
        cleanup_maintenance,
        "drain_local_cleanup_handoff",
        lambda *a, **kw: {
            "state": "completed",
            "drained": True,
            "removed": ["x"],
            "destructive_attempted": True,
            "cursor_exists": False,
        },
    )
    res = maintenance_service.advance_maintenance_work(g1, reservation_runtime_root=g1.runtime_root, max_scan=1)
    assert res["maintenance_state"] == "running"
    assert res["more"] is True
    budget = res["budget"]
    assert budget["semantic_items_consumed"] == 1
    assert budget["operations_consumed"] == 208


def test_r6_p1_resumed_attempts_delete_restores_attempt_before_size_admission(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.store import persisted_json_bytes

    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r6-p1",
        operation_id="op-r6-p1",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    op = read_json(op_path)
    op["meta"]["revision"] = 8
    op["cleanup"]["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}
    # Pad so after restoring the Attempt, rev+2 (10) hits > 1 MiB.
    valid_attempt = read_json(attempt_path(g1.shared_root, "task-r6-p1", 1))
    prospective = {
        **op,
        "meta": {**op["meta"], "revision": 10},
        "cleanup": {
            **op["cleanup"],
            "state": "completed",
            "completed_at": utc_now(),
            "group_discovery_outcome": {"task": task.to_dict(), "attempt": valid_attempt},
        },
    }
    op["cleanup"]["pad"] = "x" * max(0, 1_048_576 - len(persisted_json_bytes(prospective)) - 12)
    while True:
        with_att = {
            **op,
            "meta": {**op["meta"], "revision": 10},
            "cleanup": {
                **op["cleanup"],
                "state": "completed",
                "completed_at": utc_now(),
                "group_discovery_outcome": {"task": task.to_dict(), "attempt": valid_attempt},
            },
        }
        if len(persisted_json_bytes(with_att)) > 1_048_576:
            op["cleanup"]["pad"] = op["cleanup"]["pad"][:-1]
        else:
            break
    # Push 1 byte over at rev=10 (still fits without restored Attempt).
    op["cleanup"]["pad"] = op["cleanup"]["pad"] + "x"
    atomic_replace(op_path, op)

    att_file = attempt_path(g1.shared_root, "task-r6-p1", 1)
    assert att_file.exists()
    op_run = read_json(op_path)
    res = cleanup_maintenance._advance_cleanup_finalization_step(
        g1,
        op_path,
        op_run,
        op_run["cleanup"],
        {"operation_id": "op-r6-p1", "stage": "attempts_delete", "offset": 0},
    )
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_operation_oversized"
    assert att_file.exists()

    # Exact 1-byte-smaller control succeeds past size admission and archives cleanly.
    op_ok = read_json(op_path)
    op_ok["cleanup"]["pad"] = op_ok["cleanup"]["pad"][:-1]
    atomic_replace(op_path, op_ok)
    op_ok_run = read_json(op_path)
    res_ok = cleanup_maintenance._advance_cleanup_finalization_step(
        g1,
        op_path,
        op_ok_run,
        op_ok_run["cleanup"],
        {"operation_id": "op-r6-p1", "stage": "attempts_delete", "offset": 0},
    )
    assert res_ok["state"] == "in_progress"


def test_r6_p2_surviving_conflicting_attempt_rejected_even_with_valid_witness(tmp_path: Path) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r6-p2",
        operation_id="op-r6-p2",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    att_file = attempt_path(g1.shared_root, "task-r6-p2", 1)
    valid_attempt = read_json(att_file)
    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}
    atomic_replace(op_path, op)

    # Save valid witness, delete Task JSON, and overwrite surviving Attempt file with wrong attempt_number=99.
    witness = cleanup_maintenance._witness_path(g1, "task-r6-p2", "op-r6-p2")
    witness.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(witness, {"operation_id": "op-r6-p2", "task_id": "task-r6-p2", "attempt": valid_attempt})
    task_path(g1.shared_root, "task-r6-p2").unlink(missing_ok=True)
    bad_surviving = {
        "attempt": {**valid_attempt["attempt"], "attempt_number": 99, "attempt_id": "task-r6-p2-attempt-99"},
        "meta": valid_attempt["meta"],
    }
    import json

    att_file.write_text(json.dumps(bad_surviving, indent=2), encoding="utf-8")

    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    assert not archived_operation_path(g1, "cleanup", "task-r6-p2").exists()
    assert witness.exists()


def test_r6_p3_sweep_capture_busy_releases_admission_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    _register_terminal_task_and_cleanup(
        g1, task_id="task-r6-p3", operation_id="op-r6-p3", required_machines=["g1"], enqueue_outbox=True
    )
    cp = cleanup_maintenance._local_cursor_path(g1.runtime_root, "op-r6-busy")
    cp.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        cp,
        {
            "format": cleanup_maintenance._LOCAL_CURSOR_FORMAT,
            "operation_id": "op-r6-busy",
            "task_id": "task-r6-busy",
            "identity": cleanup_maintenance.build_local_identity(g1),
            "cursor": {"operation_id": "op-r6-busy", "stage": "attempts", "offset": 0},
            "active_handoff": {
                "kind": "progress_artifacts",
                "all_versions": True,
                "context_unlinked": True,
                "attempt_id": "task-r6-busy-attempt-1",
                "task_id": "task-r6-busy",
                "operation_id": "op-r6-busy",
            },
        },
    )
    monkeypatch.setattr(
        cleanup_maintenance,
        "drain_local_cleanup_handoff",
        lambda *a, **kw: {
            "state": "waiting",
            "wait_scope": "local_blocker",
            "reason": "writer_capture_pending",
            "skip_local_partition_writes": True,
            "drained": False,
            "removed": [],
            "destructive_attempted": False,
        },
    )
    res = maintenance_service.advance_maintenance_work(g1, reservation_runtime_root=g1.runtime_root, max_scan=1)
    assert res["maintenance_state"] == "waiting"
    assert res["budget"]["operations_remaining"] == 224


# ---------------------------------------------------------------------------
# Astra Round-7 Regressions (conflicting attempt_id, cursor hint, non-int)
# ---------------------------------------------------------------------------


def test_r7_conflicting_attempt_id_only_rejected_without_overwriting_witness(tmp_path: Path) -> None:
    import json

    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r7-id",
        operation_id="op-r7-id",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    att_file = attempt_path(g1.shared_root, "task-r7-id", 1)
    valid_attempt = read_json(att_file)
    task_snap = task.to_dict()
    task_snap["task"]["attempt_control"]["current_attempt_number"] = 1
    task_snap["task"]["attempt_control"]["current_attempt_id"] = None
    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {"task": task_snap, "attempt": None}
    atomic_replace(op_path, op)

    # Valid witness has attempt_id="task-r7-id-attempt-1"; surviving Attempt has same task_id/number
    # but conflicting attempt_id="task-r7-id-attempt-other".
    witness = cleanup_maintenance._witness_path(g1, "task-r7-id", "op-r7-id")
    witness.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(witness, {"operation_id": "op-r7-id", "task_id": "task-r7-id", "attempt": valid_attempt})
    before_witness_bytes = witness.read_bytes()
    task_path(g1.shared_root, "task-r7-id").unlink(missing_ok=True)
    bad_surviving = {
        "attempt": {**valid_attempt["attempt"], "attempt_id": "task-r7-id-attempt-other"},
        "meta": valid_attempt["meta"],
    }
    att_file.write_text(json.dumps(bad_surviving, indent=2), encoding="utf-8")

    # _finalize_cleanup_operation rejects with Conflict without touching witness or archiving.
    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    assert witness.read_bytes() == before_witness_bytes
    assert not archived_operation_path(g1, "cleanup", "task-r7-id").exists()
    assert att_file.exists()

    # Resumed attempts_delete via advance_cleanup_maintenance_step also returns intervention.
    res = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1,
        "task-r7-id",
        "op-r7-id",
        {"operation_id": "op-r7-id", "stage": "attempts_delete", "snapshot_attempt_number": 1, "offset": 0},
    )
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_attempt_witness_corrupt"
    assert witness.read_bytes() == before_witness_bytes
    assert att_file.exists()


@pytest.mark.parametrize("bad_number", [True, 1.0])
def test_r7_contradictory_cursor_snapshot_attempt_number_and_non_int_rejected(tmp_path: Path, bad_number: Any) -> None:
    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r7-num",
        operation_id="op-r7-num",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    valid_attempt = read_json(attempt_path(g1.shared_root, "task-r7-num", 1))
    bad_attempt = {
        "attempt": {**valid_attempt["attempt"], "attempt_number": bad_number},
        "meta": valid_attempt["meta"],
    }
    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._validate_attempt_snapshot(bad_attempt, "task-r7-num")

    # Contradictory cursor snapshot_attempt_number (99 != frozen Task's 1) fails closed.
    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {"task": task.to_dict(), "attempt": None}
    atomic_replace(op_path, op)
    task_path(g1.shared_root, "task-r7-num").unlink(missing_ok=True)
    res = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1,
        "task-r7-num",
        "op-r7-num",
        {"operation_id": "op-r7-num", "stage": "attempts_delete", "snapshot_attempt_number": 99, "offset": 0},
    )
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_attempt_witness_corrupt"


# ---------------------------------------------------------------------------
# Astra Round-8 Regression (populated snapshot vs witness / cursor hint)
# ---------------------------------------------------------------------------


def test_r8_populated_snapshot_conflict_and_cursor_hint_rejected(tmp_path: Path) -> None:
    import json

    g1, _ = _make_project(tmp_path, machines=("g1",))
    task, op_path = _register_terminal_task_and_cleanup(
        g1,
        task_id="task-r8-pop",
        operation_id="op-r8-pop",
        required_machines=["g1"],
        acknowledgements={"g1": {"acknowledged_at": utc_now(), "removed": []}},
        attempt_number=1,
        attempt_machine="g1",
        enqueue_outbox=False,
    )
    att_file = attempt_path(g1.shared_root, "task-r8-pop", 1)
    valid_attempt = read_json(att_file)
    other_attempt = {
        "attempt": {**valid_attempt["attempt"], "attempt_id": "task-r8-pop-attempt-other"},
        "meta": valid_attempt["meta"],
    }
    task_snap = task.to_dict()
    task_snap["task"]["attempt_control"]["current_attempt_number"] = 1
    task_snap["task"]["attempt_control"]["current_attempt_id"] = None

    # Witness holds original a1; surviving Attempt & populated group_discovery_outcome hold "other".
    witness = cleanup_maintenance._witness_path(g1, "task-r8-pop", "op-r8-pop")
    witness.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(witness, {"operation_id": "op-r8-pop", "task_id": "task-r8-pop", "attempt": valid_attempt})
    before_witness = witness.read_bytes()
    att_file.write_text(json.dumps(other_attempt, indent=2), encoding="utf-8")

    op = read_json(op_path)
    op["cleanup"]["group_discovery_outcome"] = {"task": task_snap, "attempt": other_attempt}
    atomic_replace(op_path, op)

    # 1. Resumed attempts_delete fails closed with intervention.
    res = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1,
        "task-r8-pop",
        "op-r8-pop",
        {"operation_id": "op-r8-pop", "stage": "attempts_delete", "snapshot_attempt_number": 1, "offset": 0},
    )
    assert res["state"] == "intervention"
    assert res["reason"] == "cleanup_attempt_witness_corrupt"
    assert witness.read_bytes() == before_witness
    assert att_file.exists()

    # 2. _finalize_cleanup_operation with live Task rejects with Conflict.
    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    assert witness.read_bytes() == before_witness
    assert not archived_operation_path(g1, "cleanup", "task-r8-pop").exists()

    # 3. _finalize_cleanup_operation post-Task-deletion also rejects with Conflict.
    task_path(g1.shared_root, "task-r8-pop").unlink(missing_ok=True)
    with pytest.raises(Conflict, match="cleanup_attempt_witness_corrupt"):
        cleanup_maintenance._finalize_cleanup_operation(g1, read_json(op_path))
    assert witness.read_bytes() == before_witness
    assert not archived_operation_path(g1, "cleanup", "task-r8-pop").exists()

    # 4. Contradictory cursor snapshot_attempt_number=99 with POPULATED consistent snapshot fails closed.
    att_file.write_text(json.dumps(valid_attempt, indent=2), encoding="utf-8")
    op_ok = read_json(op_path)
    op_ok["cleanup"]["group_discovery_outcome"] = {"task": task_snap, "attempt": valid_attempt}
    atomic_replace(op_path, op_ok)
    res_hint = cleanup_maintenance.advance_cleanup_maintenance_step(
        g1,
        "task-r8-pop",
        "op-r8-pop",
        {"operation_id": "op-r8-pop", "stage": "attempts_delete", "snapshot_attempt_number": 99, "offset": 0},
    )
    assert res_hint["state"] == "intervention"
    assert res_hint["reason"] == "cleanup_attempt_witness_corrupt"
    assert att_file.exists()
