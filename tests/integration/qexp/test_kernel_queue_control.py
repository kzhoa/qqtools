"""End-to-end integration tests for Wave 2 Card B3 (queue controls, retry, group cancel, and Claim races)."""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main as cli_main
from qqtools.plugins.qexp.commands.group import reconcile_group_cancel_operations
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.group_discovery.discovery import GroupDiscoveryService
from qqtools.plugins.qexp.runtime.operation_store import locate_operation_path
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex
from qqtools.plugins.qexp.runtime.ready_v3.layout import bucket_address_for_task
from qqtools.plugins.qexp.runtime.ready_v3.store import list_dirty_markers, read_bucket_page, read_owner_manifest
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.store import read_json
from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks, pause_tasks
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task, fail_attempt
from tests.helpers.qexp.scheduling import claim_task
from tests.integration.qexp.kernel_test_support import FileEventBarrier

pytestmark = pytest.mark.integration


def _setup_two_machine_ranked_project(
    tmp_path: Path,
) -> tuple[RootConfig, MachineRuntime, RootConfig, MachineRuntime]:
    """Initialize a real ranked-queue-v1 Project with two enrolled machines (g1, g2)."""
    rt1 = MachineRuntime(tmp_path / "rt-g1")
    rt2 = MachineRuntime(tmp_path / "rt-g2")
    initialize_machine(rt1, "g1", agent_mode="daemon")
    initialize_machine(rt2, "g2", agent_mode="daemon")

    cfg_shared = init_shared_root(tmp_path / "proj" / ".qexp", "g1")
    b1 = register_project(rt1, cfg_shared.shared_root, "g1").binding
    b2 = register_project(rt2, cfg_shared.shared_root, "g2").binding

    cfg1 = replace(cfg_shared, machine_name="g1", runtime_root=rt1.project_paths(b1.project_id)["root"])
    cfg2 = replace(cfg_shared, machine_name="g2", runtime_root=rt2.project_paths(b2.project_id)["root"])

    for cfg_m, binding in ((cfg1, b1), (cfg2, b2)):
        publish_machine_snapshots(
            cfg_m,
            instance_id=binding.runtime_instance_id,
            pid=12345,
            agent_mode="daemon",
            observed_state="active",
            active_attempt_ids=[],
            visible_gpu_ids=[0, 1],
            reserved_gpu_ids=[],
            heartbeat_interval_seconds=10.0,
            started_at=utc_now(),
            idle_since_at=None,
        )
    return cfg1, rt1, cfg2, rt2


def _invoke_cli(
    argv: list[str],
    *,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    capsys.readouterr()
    try:
        code = cli_main(argv)
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _discover_group(cfg: RootConfig, group_name: str) -> None:
    service = GroupDiscoveryService(cfg.shared_root, group_name, locator_generation=1)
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


def _bucket_contains_task(cfg: RootConfig, task_id: str) -> bool:
    task = load_task(cfg, task_id)
    addr = bucket_address_for_task(task)
    try:
        manifest = read_owner_manifest(cfg.shared_root, addr.owner_key, require_present=True)
    except Exception:
        return False
    bmeta = manifest.get("buckets", {}).get(addr.bucket_name)
    if not isinstance(bmeta, dict):
        return False
    page_count = int(bmeta["page_count"])
    bucket_rev = int(bmeta["revision"])
    for p_idx in range(page_count):
        entries = read_bucket_page(
            cfg.shared_root,
            addr.owner_key,
            addr.bucket_name,
            p_idx,
            expected_revision=bucket_rev,
        )
        if any(e.task_id == task_id for e in entries):
            return True
    return False


def _worker_claim_race_proc(
    shared_root_str: str,
    runtime_root_str: str,
    machine_name: str,
    task_id: str,
    ready_barrier_path: str,
    go_barrier_path: str,
    result_queue: Any,
) -> None:
    cfg = RootConfig(
        shared_root=Path(shared_root_str),
        project_root=Path(shared_root_str).parent,
        machine_name=machine_name,
        runtime_root=Path(runtime_root_str),
    )
    FileEventBarrier(Path(ready_barrier_path)).signal()
    FileEventBarrier(Path(go_barrier_path)).wait(timeout=10.0)
    attempt = claim_task(cfg, task_id, [0])
    result_queue.put(attempt.attempt_id if attempt is not None else None)


def _fresh_process_reload_check(
    shared_root: Path, runtime_root: Path, machine_name: str, task_id: str
) -> dict[str, Any]:
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from qqtools.plugins.qexp.config_types import RootConfig\n"
        "from qqtools.plugins.qexp.runtime.tasks import load_task\n"
        "from qqtools.plugins.qexp.runtime.ready_v3.store import list_dirty_markers\n"
        "cfg = RootConfig(shared_root=Path(sys.argv[1]), project_root=Path(sys.argv[1]).parent, machine_name=sys.argv[2], runtime_root=Path(sys.argv[3]))\n"
        "t = load_task(cfg, sys.argv[4])\n"
        "print(json.dumps({\n"
        "  'projection': t.state['projection'],\n"
        "  'paused': t.is_paused,\n"
        "  'active_claim': t.claim_control.get('active_claim') is not None,\n"
        "  'ready_generation': t.ready_generation,\n"
        "  'revision': t.meta['revision'],\n"
        "  'dirty_markers': len(list_dirty_markers(cfg)),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(shared_root), machine_name, str(runtime_root), task_id],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_cli_submit_pause_move_placement_resume_claim_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg1, rt1, cfg2, _rt2 = _setup_two_machine_ranked_project(tmp_path)
    prefix = ["--machine-runtime-root", str(rt1.root), "--project", str(cfg1.project_root)]

    code, _out, err = _invoke_cli(
        [*prefix, "group", "create", "exp", "--worker", "g1", "--worker", "g2", "--json"],
        capsys=capsys,
    )
    assert code == 0, err

    code, out, err = _invoke_cli(
        [*prefix, "run", "--group", "exp", "--no-activate", "--json", "--", "python", "-c", "print(1)"],
        capsys=capsys,
    )
    assert code == 0, err
    t1_id = json.loads(out)["task_ids"][0]

    code, out, err = _invoke_cli(
        [*prefix, "run", "--group", "exp", "--no-activate", "--json", "--", "python", "-c", "print(2)"],
        capsys=capsys,
    )
    assert code == 0, err
    t2_id = json.loads(out)["task_ids"][0]

    t1 = load_task(cfg1, t1_id)
    t2 = load_task(cfg1, t2_id)
    gen0 = t1.ready_generation
    assert t1.queue_rank is not None and t2.queue_rank is not None and t1.queue_rank < t2.queue_rank
    assert _bucket_contains_task(cfg1, t1_id)

    # pause
    code, out, err = _invoke_cli([*prefix, "task", "pause", t1_id, "--json"], capsys=capsys)
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    t1_paused = load_task(cfg1, t1_id)
    assert t1_paused.is_paused is True
    assert t1_paused.ready_generation == gen0 + 1
    assert not _bucket_contains_task(cfg1, t1_id)

    # move --back while paused
    code, out, err = _invoke_cli([*prefix, "task", "move", t1_id, "--back", "--json"], capsys=capsys)
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    t1_moved = load_task(cfg1, t1_id)
    assert t1_moved.queue_rank is not None and t1_moved.queue_rank > t2.queue_rank
    assert t1_moved.ready_generation == gen0 + 2
    assert t1_moved.is_paused is True
    assert not _bucket_contains_task(cfg1, t1_id)

    # placement set --worker g2
    code, out, err = _invoke_cli(
        [*prefix, "task", "placement", "set", t1_id, "--worker", "g2", "--json"],
        capsys=capsys,
    )
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    t1_placed = load_task(cfg1, t1_id)
    assert t1_placed.placement == {"mode": "machines", "machines": ["g2"]}
    assert t1_placed.ready_generation == gen0 + 3

    # resume
    code, out, err = _invoke_cli([*prefix, "task", "resume", t1_id, "--json"], capsys=capsys)
    assert code == 0, err
    assert json.loads(out)["counts"]["accepted"] == 1
    t1_resumed = load_task(cfg1, t1_id)
    assert t1_resumed.is_paused is False
    assert t1_resumed.ready_generation == gen0 + 4
    assert _bucket_contains_task(cfg1, t1_id)
    assert list_dirty_markers(cfg1) == []

    # claim: g1 is excluded by placement, g2 succeeds
    assert claim_task(cfg1, t1_id, [0]) is None
    attempt = claim_task(cfg2, t1_id, [0])
    assert attempt is not None
    assert attempt.machine_name == "g2"
    assert load_task(cfg2, t1_id).state["projection"] == "running"
    assert not _bucket_contains_task(cfg2, t1_id)
    assert list_dirty_markers(cfg2) == []


def test_cli_failed_retry_claim_preserves_back_rank_allocation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("qqtools.plugins.qexp.cli.porcelain_handlers.ensure_local_agent_active", lambda *a, **kw: None)
    cfg1, rt1, _cfg2, _rt2 = _setup_two_machine_ranked_project(tmp_path)
    prefix = ["--machine-runtime-root", str(rt1.root), "--project", str(cfg1.project_root)]

    code, out, err = _invoke_cli(
        [*prefix, "run", "--no-activate", "--json", "--", "python", "-c", "print(1)"],
        capsys=capsys,
    )
    assert code == 0, err
    t1_id = json.loads(out)["task_ids"][0]

    code, out, err = _invoke_cli(
        [*prefix, "run", "--no-activate", "--json", "--", "python", "-c", "print(2)"],
        capsys=capsys,
    )
    assert code == 0, err
    t2_id = json.loads(out)["task_ids"][0]

    attempt1 = claim_task(cfg1, t1_id, [0])
    assert attempt1 is not None
    fail_attempt(cfg1, t1_id, attempt1.attempt_id, attempt1.current_fencing_token, "failed_in_test")

    t1_failed = load_task(cfg1, t1_id)
    t2_queued = load_task(cfg1, t2_id)
    assert t1_failed.state["projection"] == "failed"
    assert t2_queued.queue_rank is not None

    code, out, err = _invoke_cli([*prefix, "retry", t1_id, "--yes", "--json"], capsys=capsys)
    assert code == 0, err
    assert isinstance(json.loads(out), dict)

    t1_retried = load_task(cfg1, t1_id)
    assert t1_retried.state["projection"] == "queued"
    assert t1_retried.is_paused is False
    assert t1_retried.ready_generation == t1_failed.ready_generation + 1
    assert t1_retried.queue_rank is not None and t1_retried.queue_rank > t2_queued.queue_rank
    assert _bucket_contains_task(cfg1, t1_id)
    assert list_dirty_markers(cfg1) == []

    attempt2 = claim_task(cfg1, t1_id, [0])
    assert attempt2 is not None
    assert attempt2.attempt_number == 2


def test_cli_queued_group_cancel_preserves_generation_and_group_metadata_does_not_rewrite_tasks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("qqtools.plugins.qexp.cli.project_handlers.ensure_local_agent_active", lambda *a, **kw: None)
    cfg1, rt1, _cfg2, _rt2 = _setup_two_machine_ranked_project(tmp_path)
    prefix = ["--machine-runtime-root", str(rt1.root), "--project", str(cfg1.project_root)]

    code, _out, err = _invoke_cli(
        [*prefix, "group", "create", "exp", "--worker", "g1", "--worker", "g2", "--json"],
        capsys=capsys,
    )
    assert code == 0, err

    code, out, err = _invoke_cli(
        [*prefix, "run", "--group", "exp", "--no-activate", "--json", "--", "python", "-c", "print(1)"],
        capsys=capsys,
    )
    assert code == 0, err
    t1_id = json.loads(out)["task_ids"][0]

    code, out, err = _invoke_cli(
        [*prefix, "run", "--group", "exp", "--no-activate", "--json", "--", "python", "-c", "print(2)"],
        capsys=capsys,
    )
    assert code == 0, err
    t2_id = json.loads(out)["task_ids"][0]

    t1_path = task_path(cfg1.shared_root, t1_id)
    t2_path = task_path(cfg1.shared_root, t2_id)
    t1_bytes_before = t1_path.read_bytes()
    t2_bytes_before = t2_path.read_bytes()

    # Group-only metadata mutations MUST NOT rewrite member Tasks
    for argv in (
        [*prefix, "group", "pause", "exp", "--json"],
        [*prefix, "group", "resume", "exp", "--json"],
        [*prefix, "group", "worker", "set", "exp", "g2", "--role", "borrow", "--json"],
    ):
        code, _out, err = _invoke_cli(argv, capsys=capsys)
        assert code == 0, err

    assert t1_path.read_bytes() == t1_bytes_before
    assert t2_path.read_bytes() == t2_bytes_before

    t1_before_cancel = load_task(cfg1, t1_id)
    gen0 = t1_before_cancel.ready_generation
    rev_before = t1_before_cancel.meta["revision"]

    _discover_group(cfg1, "exp")
    code, out, err = _invoke_cli([*prefix, "group", "cancel", "exp", "--json"], capsys=capsys)
    assert code == 0, err
    op_id = json.loads(out)["cancellation_operation"]["operation_id"]

    for _ in range(100):
        current = read_json(locate_operation_path(cfg1, "group_control", op_id))["group_control"]
        if current["state"] == "completed":
            break
        reconcile_group_cancel_operations(cfg1, "exp")
    assert current["state"] == "completed"

    t1_after = load_task(cfg1, t1_id)
    t2_after = load_task(cfg1, t2_id)
    assert t1_after.state["projection"] == "cancelled"
    assert t1_after.state["reason"] == "group_cancelled"
    assert t1_after.ready_generation == gen0
    assert t1_after.meta["revision"] == rev_before + 1
    assert t2_after.state["projection"] == "cancelled"
    assert t2_after.ready_generation == gen0
    assert not _bucket_contains_task(cfg1, t1_id)
    assert not _bucket_contains_task(cfg1, t2_id)
    assert list_dirty_markers(cfg1) == []
    assert ReadyIndex(cfg1).inspect_health() == []


@pytest.mark.parametrize("control_kind", ["pause", "move", "cancel"])
def test_barrier_concurrent_claim_vs_queue_control_disk_reload(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    control_kind: str,
) -> None:
    cfg1, rt1, _cfg2, _rt2 = _setup_two_machine_ranked_project(tmp_path)
    prefix = ["--machine-runtime-root", str(rt1.root), "--project", str(cfg1.project_root)]

    code, out, err = _invoke_cli(
        [*prefix, "run", "--no-activate", "--json", "--", "python", "-c", "print(1)"],
        capsys=capsys,
    )
    assert code == 0, err
    task_id = json.loads(out)["task_ids"][0]
    gen0 = load_task(cfg1, task_id).ready_generation

    ready_barrier = tmp_path / f"ready_{control_kind}.barrier"
    go_barrier = tmp_path / f"go_{control_kind}.barrier"
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    worker = ctx.Process(
        target=_worker_claim_race_proc,
        args=(
            str(cfg1.shared_root),
            str(cfg1.runtime_root),
            "g1",
            task_id,
            str(ready_barrier),
            str(go_barrier),
            result_queue,
        ),
    )
    worker.start()
    try:
        FileEventBarrier(ready_barrier).wait(timeout=10.0)
        FileEventBarrier(go_barrier).signal()
        if control_kind == "pause":
            ctrl_res = pause_tasks(cfg1, [task_id])
        elif control_kind == "move":
            ctrl_res = move_tasks(cfg1, [task_id], position="back")
        else:
            cancel_task(cfg1, task_id)
            ctrl_res = None
        worker.join(timeout=15.0)
        assert worker.exitcode == 0
        claim_attempt_id = result_queue.get(timeout=5.0)
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5.0)

    reloaded = _fresh_process_reload_check(cfg1.shared_root, cfg1.runtime_root, "g1", task_id)
    assert reloaded["dirty_markers"] == 0

    if claim_attempt_id is not None:
        # Claim won first, OR move won first and Claim ran right after it.
        assert not _bucket_contains_task(cfg1, task_id)
        assert reloaded["projection"] == "running"
        assert reloaded["active_claim"] is True
        if control_kind == "pause":
            assert ctrl_res is not None
            assert ctrl_res["counts"]["accepted"] == 0
            assert ctrl_res["counts"]["failed"] == 1
        elif control_kind == "move":
            assert ctrl_res is not None
            if ctrl_res["counts"]["accepted"] == 1:
                assert reloaded["ready_generation"] == gen0 + 1
            else:
                assert ctrl_res["counts"]["failed"] == 1
                assert reloaded["ready_generation"] == gen0
    else:
        # Queue control won first.
        assert reloaded["active_claim"] is False
        if control_kind == "pause":
            assert not _bucket_contains_task(cfg1, task_id)
            assert reloaded["projection"] == "queued"
            assert reloaded["paused"] is True
            assert reloaded["ready_generation"] == gen0 + 1
        elif control_kind == "move":
            assert _bucket_contains_task(cfg1, task_id)
            assert reloaded["projection"] == "queued"
            assert reloaded["paused"] is False
            assert reloaded["ready_generation"] == gen0 + 1
        else:
            assert not _bucket_contains_task(cfg1, task_id)
            assert reloaded["projection"] == "cancelled"
            assert reloaded["ready_generation"] == gen0
