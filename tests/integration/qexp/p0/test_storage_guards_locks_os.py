"""P0 fault-injection invariants: storage guards, lock hierarchy, slot leases, OS env, and DAG closure."""

from __future__ import annotations

import fcntl
import json
import os
import posixpath
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.storage import (
    BlobStore,
    DirectoryScanner,
    LockHierarchy,
    LockKey,
    OccupiedSlotInfo,
    SlotLeasePool,
    StagingArea,
    VersionedCasCell,
    Won,
    assert_lock_stack_empty,
    atomic_replace_json,
    ensure_lock_file,
    forbid_root_io_guard,
    probe_lock_held,
    read_bytes_limited,
    read_json_limited,
    read_only_guard,
    scan_directory_lex_page,
)
from qqtools.plugins.qexp.storage.errors import (
    IoBoundaryViolationError,
    LockFileReplacedError,
    LockOrderViolationError,
    ReadOnlyViolationError,
    StorageConfigurationError,
)
from qqtools.plugins.qexp.storage.os_env import (
    classify_filesystem_mount,
    current_process_scope,
    observe_exact_process,
    observe_exact_process_group,
    observe_process_identity,
    require_persistent_local_fs,
)
from tests.unit.qexp.gates.manifests import LANDED_FILES

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SRC_ROOT = _REPO_ROOT / "src"
_QEXP_V2_ROOT = _SRC_ROOT / "qqtools" / "plugins" / "qexp"


def _norm_abs_bytes(candidate: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> bytes:
    raw = os.fsencode(os.fspath(candidate))
    if not raw.startswith(b"/"):
        raw = posixpath.join(os.fsencode(os.getcwd()), raw)
    norm = posixpath.normpath(raw)
    if norm.startswith(b"//") and not norm.startswith(b"///"):
        return norm[1:]
    return norm


def _matches_prefix_bytes(norm_path: bytes, norm_root: bytes) -> bool:
    if norm_root == b"/":
        return True
    return norm_path == norm_root or norm_path.startswith(norm_root + b"/")


def _collect_tree_inodes(root: Path) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        st = os.lstat(dirpath)
        inodes.add((st.st_dev, st.st_ino))
        for name in (*dirnames, *filenames):
            entry_st = os.lstat(os.path.join(dirpath, name))
            inodes.add((entry_st.st_dev, entry_st.st_ino))
    return inodes


def _is_pid_dead_or_zombie(pid: int) -> bool:
    observed = observe_process_identity(pid)
    if observed.state == "absent":
        return True
    if observed.state == "present" and observed.stat is not None:
        return observed.stat.state_char in {"Z", "X", "x"}
    return False


def _wait_until(predicate: Callable[[], bool], *, timeout: float = 5.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _terminate_external_pid(pid: int, *, timeout: float = 5.0) -> None:
    if _is_pid_dead_or_zombie(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    if _wait_until(lambda: _is_pid_dead_or_zombie(pid), timeout=timeout):
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    _wait_until(lambda: _is_pid_dead_or_zombie(pid), timeout=timeout)


def _seed_root_fixtures(root: Path) -> tuple[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    atomic_replace_json(root / "file.json", {"secret": root.name}, max_bytes=4096)
    ensure_lock_file(root / "item.lock")
    blob_ref = BlobStore(root / "blobs").put_bytes(f"blob:{root.name}".encode("utf-8"))
    cell = VersionedCasCell(
        root / "cell",
        StagingArea(root / ".tmp", "rt-seed", "g1"),
    )
    outcome = cell.cas_publish(
        expected_rev=0,
        payload={"seeded": True, "root": root.name},
        tx_id="tx-seed-1",
        commit_nonce="0123456789abcdef0123456789abcdef",
        causal_chain_verifier=lambda _rev, _tx, _nonce: True,
    )
    assert isinstance(outcome, Won)
    return blob_ref.sha256, root.name


# ---------------------------------------------------------------------------
# Scenario 1: forbid_root_io_guard(process_wide=True) + multi-thread +
#             multi-hop symlink + surrogateescape + zero-NFS-lstat/stat/fstat/open
# ---------------------------------------------------------------------------


def test_p0_l0_forbid_root_io_guard_multithread_symlink_and_zero_nfs_lstat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden_root = tmp_path / "forbidden_\u00e9"
    local_root = tmp_path / "local"
    local_a = local_root / "a"
    local_b = local_root / "b"
    dot_qexp_root = local_root / "proj" / ".qexp"
    allowed_dir = local_root / "allowed"
    for directory in (local_a, local_b, allowed_dir):
        directory.mkdir(parents=True, exist_ok=True)

    forbidden_blob_sha, _ = _seed_root_fixtures(forbidden_root)
    qexp_blob_sha, _ = _seed_root_fixtures(dot_qexp_root)
    allowed_ro_file = allowed_dir / "ro_target.json"
    atomic_replace_json(allowed_ro_file, {"v": 1}, max_bytes=4096)

    # Alternate UTF-8 surrogateescape spelling of forbidden_root.
    surrogate_root = Path(os.fspath(tmp_path) + "/forbidden_\udcc3\udca9")
    assert os.fsencode(surrogate_root) == os.fsencode(forbidden_root)

    # Multi-hop relative symlink chains:
    #   local/a/link1     -> ../b/link2     -> ../../forbidden_é/file.json
    #   local/a/dir_link1 -> ../b/dir_link2 -> ../../forbidden_é
    link2 = local_b / "link2"
    os.symlink(Path("..") / ".." / forbidden_root.name / "file.json", link2)
    link1 = local_a / "link1"
    os.symlink(Path("..") / "b" / "link2", link1)

    dir_link2 = local_b / "dir_link2"
    os.symlink(Path("..") / ".." / forbidden_root.name, dir_link2)
    dir_link1 = local_a / "dir_link1"
    os.symlink(Path("..") / "b" / "dir_link2", dir_link1)

    # Snapshot all forbidden and .qexp inodes before installing spies or guards.
    forbidden_inodes = _collect_tree_inodes(forbidden_root)
    qexp_inodes = _collect_tree_inodes(dot_qexp_root)
    protected_inodes = forbidden_inodes | qexp_inodes

    forbidden_parent_st = os.lstat(forbidden_root.parent)
    qexp_parent_st = os.lstat(dot_qexp_root.parent)
    protected_parent_leaves = {
        (forbidden_parent_st.st_dev, forbidden_parent_st.st_ino, os.fsencode(forbidden_root.name)),
        (qexp_parent_st.st_dev, qexp_parent_st.st_ino, b".qexp"),
    }
    forbidden_root_bytes = _norm_abs_bytes(forbidden_root)
    qexp_root_bytes = _norm_abs_bytes(dot_qexp_root)

    real_lstat = os.lstat
    real_stat = os.stat
    real_fstat = os.fstat
    real_open = os.open

    spy_lock = threading.Lock()
    all_calls: list[tuple[str, str]] = []
    protected_hits: list[tuple[str, object]] = []

    def _record_path_call(op: str, target: Any, kwargs: dict[str, Any]) -> None:
        if isinstance(target, int):
            st = real_fstat(target)
            with spy_lock:
                all_calls.append((op, f"fd:{target}"))
                if (st.st_dev, st.st_ino) in protected_inodes:
                    protected_hits.append((op, f"fd:{target}"))
            return

        raw_name = os.fsencode(os.fspath(target))
        dir_fd = kwargs.get("dir_fd")
        hit = False
        if dir_fd is not None:
            dir_st = real_fstat(dir_fd)
            dir_key = (dir_st.st_dev, dir_st.st_ino)
            if dir_key in protected_inodes or (dir_key[0], dir_key[1], raw_name) in protected_parent_leaves:
                hit = True
        else:
            norm = _norm_abs_bytes(raw_name)
            if _matches_prefix_bytes(norm, forbidden_root_bytes) or _matches_prefix_bytes(norm, qexp_root_bytes):
                hit = True
        with spy_lock:
            all_calls.append((op, repr(raw_name)))
            if hit:
                protected_hits.append((op, raw_name))

    def _spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        _record_path_call("lstat", path, kwargs)
        return real_lstat(path, *args, **kwargs)

    def _spy_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        _record_path_call("stat", path, kwargs)
        return real_stat(path, *args, **kwargs)

    def _spy_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        with spy_lock:
            all_calls.append(("fstat", f"fd:{fd}"))
            if (st.st_dev, st.st_ino) in protected_inodes:
                protected_hits.append(("fstat", f"fd:{fd}"))
        return st

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        _record_path_call("open", path, kwargs)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _spy_lstat)
    monkeypatch.setattr(os, "stat", _spy_stat)
    monkeypatch.setattr(os, "fstat", _spy_fstat)
    monkeypatch.setattr(os, "open", _spy_open)

    def _build_operations(
        label: str,
        file_path: Path,
        base_dir: Path,
        blob_sha: str,
    ) -> list[tuple[str, Callable[[], object]]]:
        lock_path = base_dir / "item.lock"
        cell = VersionedCasCell(
            base_dir / "cell",
            StagingArea(base_dir / ".tmp", "rt-probe", "g1"),
        )
        blobs = BlobStore(base_dir / "blobs")

        def _scan_dir() -> object:
            with DirectoryScanner(base_dir) as scanner:
                return scanner.take(10)

        def _lock_shared() -> object:
            with LockHierarchy().shared(LockKey("shared", 10, lock_path), create=False) as acq:
                return acq

        def _lock_exclusive() -> object:
            with LockHierarchy().exclusive(LockKey("shared", 10, lock_path), create=False) as acq:
                return acq

        return [
            (f"{label}:read_bytes_limited", lambda: read_bytes_limited(file_path, max_bytes=4096)),
            (f"{label}:read_json_limited", lambda: read_json_limited(file_path, max_bytes=4096)),
            (f"{label}:directory_scanner", _scan_dir),
            (f"{label}:scan_directory_lex_page", lambda: scan_directory_lex_page(base_dir, limit=10)),
            (f"{label}:probe_lock_held", lambda: probe_lock_held(lock_path)),
            (f"{label}:lock_shared", _lock_shared),
            (f"{label}:lock_exclusive", _lock_exclusive),
            (f"{label}:cas_read_latest", lambda: cell.read_latest()),
            (f"{label}:blob_get_bytes", lambda: blobs.get_bytes(blob_sha)),
            (f"{label}:atomic_replace_json", lambda: atomic_replace_json(file_path, {"bad": True}, max_bytes=4096)),
        ]

    operations = (
        _build_operations("direct", forbidden_root / "file.json", forbidden_root, forbidden_blob_sha)
        + _build_operations("surrogateescape", surrogate_root / "file.json", surrogate_root, forbidden_blob_sha)
        + _build_operations("multihop_symlink", link1, dir_link1, forbidden_blob_sha)
        + _build_operations("dot_qexp", dot_qexp_root / "file.json", dot_qexp_root, qexp_blob_sha)
    )

    def _run_in_bg(fn: Callable[[], object]) -> BaseException | None:
        outcome: list[BaseException] = []

        def _target() -> None:
            try:
                fn()
            except BaseException as exc:  # pragma: no cover - asserted below
                outcome.append(exc)

        t = threading.Thread(target=_target)
        t.start()
        t.join(timeout=10.0)
        assert not t.is_alive(), "background thread did not terminate"
        return outcome[0] if outcome else None

    fg_outer = forbid_root_io_guard([forbidden_root], reason="same_io_reason", process_wide=True)
    fg_inner = forbid_root_io_guard([forbidden_root], reason="same_io_reason", process_wide=True)
    pred_guard = forbid_root_io_guard(lambda p: ".qexp" in p.parts, reason="dot_qexp_guard", process_wide=True)
    rg_outer = read_only_guard("same_ro_reason", process_wide=True)
    rg_inner = read_only_guard("same_ro_reason", process_wide=True)

    entered: list[Any] = []
    try:
        for cm in (fg_outer, fg_inner, pred_guard, rg_outer, rg_inner):
            cm.__enter__()
            entered.append(cm)

        # Guard installation must execute zero lstat/stat/fstat/open syscalls.
        assert all_calls == []

        barrier = threading.Barrier(4)
        results_lock = threading.Lock()
        results: list[tuple[int, str, BaseException | None]] = []

        def _worker(worker_id: int) -> None:
            barrier.wait(timeout=5.0)
            local_results: list[tuple[int, str, BaseException | None]] = []
            for op_name, op_fn in operations:
                try:
                    op_fn()
                except BaseException as exc:  # pragma: no cover - asserted below
                    local_results.append((worker_id, op_name, exc))
                else:
                    local_results.append((worker_id, op_name, None))
            with results_lock:
                results.extend(local_results)

        threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)
            assert not thread.is_alive(), "stress worker thread hung"

        assert len(results) == 4 * len(operations)
        failures = [
            (wid, name, repr(exc)) for wid, name, exc in results if not isinstance(exc, IoBoundaryViolationError)
        ]
        assert failures == []
        assert protected_hits == []

        # Out-of-order exit of outer process_wide guards keeps inner guards active.
        fg_outer.__exit__(None, None, None)
        entered.remove(fg_outer)
        assert isinstance(
            _run_in_bg(lambda: read_bytes_limited(forbidden_root / "file.json", max_bytes=4096)),
            IoBoundaryViolationError,
        )
        assert protected_hits == []

        rg_outer.__exit__(None, None, None)
        entered.remove(rg_outer)
        assert isinstance(
            _run_in_bg(lambda: atomic_replace_json(allowed_ro_file, {"v": 2}, max_bytes=4096)),
            ReadOnlyViolationError,
        )

        # Removing both IO guards restores reads on forbidden_root while rg_inner remains active.
        fg_inner.__exit__(None, None, None)
        entered.remove(fg_inner)
        pred_guard.__exit__(None, None, None)
        entered.remove(pred_guard)
        assert read_json_limited(forbidden_root / "file.json", max_bytes=4096) == {"secret": forbidden_root.name}
        assert isinstance(
            _run_in_bg(lambda: atomic_replace_json(allowed_ro_file, {"v": 2}, max_bytes=4096)),
            ReadOnlyViolationError,
        )

        rg_inner.__exit__(None, None, None)
        entered.remove(rg_inner)
        atomic_replace_json(allowed_ro_file, {"v": 2}, max_bytes=4096)
        assert read_json_limited(allowed_ro_file, max_bytes=4096) == {"v": 2}
    finally:
        for cm in reversed(entered):
            cm.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# Scenario 2: LockHierarchy multi-thread contention, cross-instance stack,
#             cross-domain refusal, rejected cross-thread exit, inode swap
# ---------------------------------------------------------------------------


def test_p0_l0_lock_hierarchy_contention_cross_instance_and_inode_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_10 = LockKey("local", 10, tmp_path / "local" / "scheduler.lock")
    local_40 = LockKey("local", 40, tmp_path / "local" / "local_admission.lock")
    local_60 = LockKey("local", 60, tmp_path / "local" / "attempt_control.lock")
    shared_50 = LockKey("shared", 50, tmp_path / "shared" / "task.lock")
    for key in (local_10, local_40, local_60, shared_50):
        ensure_lock_file(key.path)

    barrier = threading.Barrier(2)
    release_event = threading.Event()
    holder_errors: list[BaseException] = []

    def _holder_thread() -> None:
        try:
            with LockHierarchy().exclusive(local_40, create=False) as acq:
                assert acq.acquired
                barrier.wait(timeout=5.0)
                assert release_event.wait(timeout=10.0)
        except BaseException as exc:  # pragma: no cover - asserted below
            holder_errors.append(exc)
            release_event.set()

    holder = threading.Thread(target=_holder_thread)
    holder.start()
    try:
        barrier.wait(timeout=5.0)

        h1 = LockHierarchy()
        h2 = LockHierarchy()

        # LOCK_NB on contended LOCAL_ADMISSION(40) yields immediately (< 5ms wall / < 1ms typical).
        yield_samples_ms: list[float] = []
        for _ in range(5):
            t0 = time.monotonic()
            with h1.exclusive(local_40, blocking=False) as acq:
                yield_samples_ms.append((time.monotonic() - t0) * 1000.0)
                assert acq.acquired is False
                assert acq.reason == "contended"
        assert yield_samples_ms[0] < 5.0
        assert min(yield_samples_ms) < 1.0

        # Independent ATTEMPT_CONTROL(60) acquires and releases cleanly with zero blocking on 40.
        ctrl_t0 = time.monotonic()
        with h1.exclusive(local_60, blocking=False) as ctrl_acq:
            ctrl_elapsed_ms = (time.monotonic() - ctrl_t0) * 1000.0
            assert ctrl_acq.acquired is True
        assert ctrl_elapsed_ms < 5.0
        assert_lock_stack_empty()

        # Cross-instance LockHierarchy enforces one thread-local stack and rejects cross-domain + cross-thread exit.
        shared_cm = h1.exclusive(shared_50, create=False)
        assert shared_cm.__enter__().acquired is True
        try:
            with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
                with h2.exclusive(local_10, create=False):
                    pass

            wrong_thread_errors: list[BaseException] = []

            def _bad_exit() -> None:
                try:
                    shared_cm.__exit__(None, None, None)
                except BaseException as exc:  # pragma: no cover - asserted below
                    wrong_thread_errors.append(exc)

            bad_thread = threading.Thread(target=_bad_exit)
            bad_thread.start()
            bad_thread.join(timeout=5.0)
            assert not bad_thread.is_alive()
            assert len(wrong_thread_errors) == 1
            assert isinstance(wrong_thread_errors[0], LockOrderViolationError)
            assert "cross_thread_lock_release_forbidden" in str(wrong_thread_errors[0])
            assert probe_lock_held(shared_50.path) == "held"
            h2.assert_held(shared_50, min_mode="exclusive")
        finally:
            shared_cm.__exit__(None, None, None)
        assert probe_lock_held(shared_50.path) == "free"
        assert_lock_stack_empty()
    finally:
        release_event.set()
        holder.join(timeout=5.0)
    assert holder_errors == []

    # Post-lock parent directory rename + recreate raises LockFileReplacedError.
    swap_parent = tmp_path / "swap_parent"
    swap_parent.mkdir()
    swap_moved = tmp_path / "swap_parent_moved"
    swap_lock = swap_parent / "item.lock"
    ensure_lock_file(swap_lock)

    real_flock = fcntl.flock
    swapped = False

    def _swap_parent_after_flock(fd: int, operation: int) -> None:
        nonlocal swapped
        real_flock(fd, operation)
        if not swapped and (operation & fcntl.LOCK_EX):
            swapped = True
            os.rename(swap_parent, swap_moved)
            swap_parent.mkdir()
            (swap_parent / "item.lock").write_bytes(b"")

    monkeypatch.setattr(fcntl, "flock", _swap_parent_after_flock)
    try:
        with pytest.raises(LockFileReplacedError, match="parent directory replaced"):
            with LockHierarchy().exclusive(LockKey("local", 20, swap_lock), create=False):
                pytest.fail("must not enter body after parent directory swap")
    finally:
        monkeypatch.setattr(fcntl, "flock", real_flock)
    assert_lock_stack_empty()
    assert probe_lock_held(swap_lock) == "free"


def test_p0_l0_st13_twenty_second_hold_sub_ms_nonblocking_yield(tmp_path: Path) -> None:
    local_40 = LockKey("local", 40, tmp_path / "local" / "local_admission.lock")
    local_60 = LockKey("local", 60, tmp_path / "local" / "attempt_control.lock")
    ensure_lock_file(local_40.path)
    ensure_lock_file(local_60.path)

    acquired_event = threading.Event()
    holder_errors: list[BaseException] = []
    hold_duration_seconds: list[float] = []

    def _hold_twenty_seconds() -> None:
        try:
            with LockHierarchy().exclusive(local_40, create=False) as acq:
                assert acq.acquired is True
                hold_start = time.perf_counter()
                acquired_event.set()
                time.sleep(20.0)
                hold_duration_seconds.append(time.perf_counter() - hold_start)
        except BaseException as exc:  # pragma: no cover - asserted below
            holder_errors.append(exc)
            acquired_event.set()

    holder = threading.Thread(target=_hold_twenty_seconds)
    holder.start()
    try:
        assert acquired_event.wait(timeout=5.0)
        assert holder_errors == []

        main_locks = LockHierarchy()
        t0 = time.perf_counter()
        with main_locks.exclusive(local_40, blocking=False) as acq:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert acq.acquired is False
            assert acq.reason == "contended"
        assert elapsed_ms < 1.0, f"expected single-shot LOCK_NB yield < 1.0ms, got {elapsed_ms:.3f}ms"

        assert holder.is_alive()
        with main_locks.exclusive(local_60, blocking=False) as ctrl_acq:
            assert ctrl_acq.acquired is True
        assert_lock_stack_empty()
    finally:
        holder.join(timeout=30.0)

    assert not holder.is_alive()
    assert holder_errors == []
    assert len(hold_duration_seconds) == 1
    assert hold_duration_seconds[0] >= 20.0

    with LockHierarchy().exclusive(local_40, blocking=False) as after_acq:
        assert after_acq.acquired is True
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# Scenario 3: SlotLeasePool real subprocess pass_fds across launcher exit
# ---------------------------------------------------------------------------


def test_p0_l0_slot_lease_pool_pass_fds_across_launcher_exit(tmp_path: Path) -> None:
    slot_dir = tmp_path / "isolation_slots"
    launcher_code = """
import json
import os
import subprocess
import sys
from pathlib import Path

slot_dir = Path(sys.argv[1])
src_root = sys.argv[2]
sys.path.insert(0, src_root)

from qqtools.plugins.qexp.storage.locks import SlotLeasePool

pool = SlotLeasePool(slot_dir, capacity=4)
records = []
for i in range(4):
    tag = f"worker-{i}".encode("ascii")
    acquired = pool.try_acquire_inheritable(owner_tag=tag, create=True)
    if acquired is None:
        raise RuntimeError(f"failed to acquire slot {i}")
    slot_index, fd = acquired
    if not os.get_inheritable(fd):
        raise RuntimeError(f"slot fd {fd} is not inheritable")
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(60)"],
        pass_fds=(fd,),
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    os.close(fd)
    records.append({"slot_index": slot_index, "pid": proc.pid, "tag": tag.decode("ascii")})

print(json.dumps(records), flush=True)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", launcher_code, str(slot_dir), str(_SRC_ROOT)],
        check=True,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    records = json.loads(completed.stdout.strip())
    assert len(records) == 4
    worker_pids = [int(item["pid"]) for item in records]

    try:
        # Launcher controller process has exited cleanly; fresh pool sees all 4 slots locked.
        fresh_pool = SlotLeasePool(slot_dir, capacity=4)
        assert fresh_pool.try_acquire_inheritable(owner_tag=b"worker-5") is None
        expected_infos = tuple(
            OccupiedSlotInfo(slot_index=int(item["slot_index"]), raw_tag=str(item["tag"]).encode("ascii"))
            for item in records
        )
        assert fresh_pool.probe_occupied() == expected_infos
        for item in records:
            slot_idx = int(item["slot_index"])
            expected_tag = str(item["tag"]).encode("ascii")
            assert fresh_pool.is_slot_occupied(slot_idx) is True
            assert fresh_pool.read_slot_tag(slot_idx) == expected_tag
            slot_file = slot_dir / f"worker-slot-{slot_idx}.lock"
            assert stat.S_IMODE(os.lstat(slot_file).st_mode) == 0o600
        assert_lock_stack_empty()

        # Terminate 1 worker -> freed slot immediately becomes acquirable.
        freed_idx = int(records[1]["slot_index"])
        freed_pid = int(records[1]["pid"])
        _terminate_external_pid(freed_pid, timeout=5.0)
        assert _wait_until(lambda: not fresh_pool.is_slot_occupied(freed_idx), timeout=5.0)

        reacquired = fresh_pool.try_acquire_inheritable(owner_tag=b"worker-replacement")
        assert reacquired is not None
        new_idx, new_fd = reacquired
        try:
            assert new_idx == freed_idx
            assert fresh_pool.read_slot_tag(freed_idx) == b"worker-replacement"
        finally:
            os.close(new_fd)

        # Terminate remaining 3 workers -> all 4 slots free and clean.
        for item in records:
            pid = int(item["pid"])
            if pid != freed_pid:
                _terminate_external_pid(pid, timeout=5.0)
        assert _wait_until(lambda: fresh_pool.probe_occupied() == (), timeout=5.0)
        for i in range(4):
            assert fresh_pool.is_slot_occupied(i) is False
            assert fresh_pool.read_slot_tag(i) is None
    finally:
        for pid in worker_pids:
            _terminate_external_pid(pid, timeout=5.0)


# ---------------------------------------------------------------------------
# Scenario 4: os_env process-group zombie leader, PR_SET_PDEATHSIG, FS gate
# ---------------------------------------------------------------------------


def test_p0_l0_os_env_pgrp_zombie_pdeathsig_and_persistent_fs(tmp_path: Path) -> None:
    scope = current_process_scope()

    # 4a. Session leader exits into zombie state while child stays alive in the same pgrp.
    exit_flag = tmp_path / "leader_exit.flag"
    leader_code = """
import pathlib
import subprocess
import sys
import time

flag_path = pathlib.Path(sys.argv[1])
child = subprocess.Popen(
    [sys.executable, "-I", "-c", "import time; time.sleep(60)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    close_fds=True,
)
print(child.pid, flush=True)
deadline = time.monotonic() + 20.0
while time.monotonic() < deadline and not flag_path.exists():
    time.sleep(0.01)
"""
    leader = subprocess.Popen(
        [sys.executable, "-I", "-c", leader_code, str(exit_flag)],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    child_pid: int | None = None
    try:
        assert leader.stdout is not None
        child_pid = int(leader.stdout.readline().strip())
        leader_id = observe_process_identity(leader.pid)
        assert leader_id.state == "present" and leader_id.stat is not None
        leader_ticks = leader_id.stat.start_time_ticks
        assert leader_id.stat.pgrp == leader.pid

        child_id = observe_process_identity(child_pid)
        assert child_id.state == "present" and child_id.stat is not None
        assert child_id.stat.pgrp == leader.pid

        # Trigger leader exit WITHOUT reaping leader yet -> zombie leader + live child.
        exit_flag.write_text("exit\n", encoding="utf-8")
        assert _wait_until(
            lambda: (
                observe_exact_process(
                    leader.pid,
                    leader_ticks,
                    expected_boot_id=scope.boot_id,
                    expected_pid_ns_inode=scope.pid_ns_inode,
                    expected_host_id=scope.host_id,
                ).state
                == "exited_zombie"
            ),
            timeout=5.0,
        )
        assert (
            observe_exact_process(
                leader.pid,
                leader_ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "exited_zombie"
        )
        assert (
            observe_exact_process_group(
                leader.pid,
                leader_ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "alive"
        )

        # Terminate child -> pgrp probe must now report exited_zombie while leader remains unreaped.
        _terminate_external_pid(child_pid, timeout=5.0)
        assert _wait_until(
            lambda: (
                observe_exact_process_group(
                    leader.pid,
                    leader_ticks,
                    expected_boot_id=scope.boot_id,
                    expected_pid_ns_inode=scope.pid_ns_inode,
                    expected_host_id=scope.host_id,
                ).state
                == "exited_zombie"
            ),
            timeout=5.0,
        )

        # Reap leader -> pgrp probe must now report exited_absent.
        leader.wait(timeout=5.0)
        assert (
            observe_exact_process_group(
                leader.pid,
                leader_ticks,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            ).state
            == "exited_absent"
        )
    finally:
        if child_pid is not None:
            _terminate_external_pid(child_pid, timeout=5.0)
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=5.0)
        for stream in (leader.stdout, leader.stderr):
            if stream is not None:
                stream.close()

    # 4b. Direct arm_parent_death_signal returns True in a real child.
    direct_pdeath_code = """
import os
import signal
import sys

sys.path.insert(0, sys.argv[1])
from qqtools.plugins.qexp.storage.os_env import arm_parent_death_signal

print(arm_parent_death_signal(os.getppid(), signal.SIGTERM), flush=True)
"""
    direct_res = subprocess.run(
        [sys.executable, "-I", "-c", direct_pdeath_code, str(_SRC_ROOT)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert direct_res.stdout.strip() == "True"

    # 4c. Intermediate parent SIGKILL delivers SIGTERM to grandchild via PR_SET_PDEATHSIG.
    armed_file = tmp_path / "grandchild_armed.txt"
    sigterm_file = tmp_path / "grandchild_sigterm.txt"
    mid_code = """
import pathlib
import subprocess
import sys
import time

src_root, armed_path, sigterm_path = sys.argv[1], sys.argv[2], sys.argv[3]
grandchild_code = '''
import os
import pathlib
import signal
import sys
import time

src_root, armed_path, sigterm_path = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, src_root)
from qqtools.plugins.qexp.storage.os_env import arm_parent_death_signal

def _on_term(_signum, _frame):
    pathlib.Path(sigterm_path).write_text("got_sigterm", encoding="utf-8")
    os._exit(0)

signal.signal(signal.SIGTERM, _on_term)
armed = arm_parent_death_signal(os.getppid(), signal.SIGTERM)
pathlib.Path(armed_path).write_text(f"{os.getpid()}:{armed}", encoding="utf-8")
time.sleep(60)
'''
gc = subprocess.Popen(
    [sys.executable, "-I", "-c", grandchild_code, src_root, armed_path, sigterm_path],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    close_fds=True,
)
time.sleep(60)
"""
    mid_proc = subprocess.Popen(
        [sys.executable, "-I", "-c", mid_code, str(_SRC_ROOT), str(armed_file), str(sigterm_file)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    grandchild_pid: int | None = None
    try:
        assert _wait_until(armed_file.exists, timeout=10.0)
        pid_text, armed_text = armed_file.read_text(encoding="utf-8").split(":", 1)
        grandchild_pid = int(pid_text)
        assert armed_text == "True"

        kill_t0 = time.monotonic()
        os.kill(mid_proc.pid, signal.SIGKILL)
        mid_proc.wait(timeout=5.0)

        assert _wait_until(sigterm_file.exists, timeout=5.0)
        assert (time.monotonic() - kill_t0) < 5.0
        assert sigterm_file.read_text(encoding="utf-8") == "got_sigterm"
        assert _wait_until(lambda: _is_pid_dead_or_zombie(grandchild_pid), timeout=5.0)
    finally:
        if grandchild_pid is not None:
            _terminate_external_pid(grandchild_pid, timeout=5.0)
        if mid_proc.poll() is None:
            mid_proc.kill()
            mid_proc.wait(timeout=5.0)

    # 4d. require_persistent_local_fs rejects tmpfs/ramfs/nfs/nfs4; classify marks tmpfs local_volatile.
    mounts = {
        "tmpfs": tmp_path / "mnt_tmpfs",
        "ramfs": tmp_path / "mnt_ramfs",
        "nfs": tmp_path / "mnt_nfs",
        "nfs4": tmp_path / "mnt_nfs4",
        "ext4": tmp_path / "mnt_ext4",
    }
    lines = []
    for idx, (fstype, mnt_path) in enumerate(mounts.items(), start=10):
        mnt_path.mkdir()
        real_mnt = os.path.realpath(mnt_path)
        lines.append(f"{idx} 1 0:{idx} / {real_mnt} rw - {fstype} src-{fstype} rw")
    mountinfo_text = "\n".join(lines) + "\n"

    tmpfs_info = classify_filesystem_mount(mounts["tmpfs"], mountinfo_text=mountinfo_text)
    assert tmpfs_info.fstype == "tmpfs"
    assert tmpfs_info.locality == "local_volatile"

    for rejected_fs in ("tmpfs", "ramfs", "nfs", "nfs4"):
        with pytest.raises(StorageConfigurationError):
            require_persistent_local_fs(mounts[rejected_fs], mountinfo_text=mountinfo_text)

    ext4_info = require_persistent_local_fs(mounts["ext4"], mountinfo_text=mountinfo_text)
    assert ext4_info.fstype == "ext4"
    assert ext4_info.locality == "local_persistent"


# ---------------------------------------------------------------------------
# Scenario 5: Combined ST-14 & T1 L0 isolation and golden-boundary closure
# ---------------------------------------------------------------------------


def test_p0_l0_st14_and_t1_isolation_and_dag_closure() -> None:
    probe_code = """
import importlib
import json
import sys
from pathlib import Path

src_root = Path(sys.argv[1])
target_subpkg = sys.argv[2]
forbidden_subpkg = sys.argv[3]
sys.path.insert(0, str(src_root))

mod = importlib.import_module(f"qqtools.plugins.qexp.{target_subpkg}")
loaded = sorted(sys.modules)
forbidden_prefix = f"qqtools.plugins.qexp.{forbidden_subpkg}"
forbidden_hits = [name for name in loaded if name == forbidden_prefix or name.startswith(forbidden_prefix + ".")]
legacy_hits = [
    name
    for name in loaded
    if name == "qqtools.plugins.qexp_v2" or name.startswith("qqtools.plugins.qexp_v2.")
]
all_names = list(mod.__all__)
missing = [name for name in all_names if not hasattr(mod, name)]
private = [name for name in all_names if name.startswith("_")]

print(
    json.dumps(
        {
            "file": mod.__file__,
            "export_count": len(all_names),
            "forbidden_hits": forbidden_hits,
            "legacy_hits": legacy_hits,
            "missing": missing,
            "private": private,
        }
    )
)
"""
    for target, forbidden, expected_count in (("kernel", "storage", 176), ("storage", "kernel", 146)):
        completed = subprocess.run(
            [sys.executable, "-I", "-c", probe_code, str(_SRC_ROOT), target, forbidden],
            check=True,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        payload = json.loads(completed.stdout.strip())
        origin = Path(payload["file"])
        expected_dir = _QEXP_V2_ROOT / target
        assert origin.parent == expected_dir
        assert payload["export_count"] == expected_count
        assert payload["forbidden_hits"] == []
        assert payload["legacy_hits"] == []
        assert payload["missing"] == []
        assert payload["private"] == []

    landed_py_files = sorted(p.relative_to(_QEXP_V2_ROOT).as_posix() for p in _QEXP_V2_ROOT.rglob("*.py"))
    l0_py_files = [
        rel for rel in landed_py_files if rel in {"__init__.py", "_pkg.py"} or rel.startswith(("kernel/", "storage/"))
    ]
    assert len(l0_py_files) == 21
    assert set(landed_py_files) == LANDED_FILES
