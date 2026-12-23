"""Integration tests for ``storage/locks.py`` and ``storage/blobs.py`` (ST-09, ST-11, ST-13)."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.storage.blobs import BlobRef, BlobStore
from qqtools.plugins.qexp.storage.errors import (
    BlobCorruptionError,
    InvalidFileTypeError,
    IoBoundaryViolationError,
    LockFileReplacedError,
    LockOrderViolationError,
    MutationFenceError,
    ReadOnlyViolationError,
    RecordSizeError,
    SymlinkRejectedError,
)
from qqtools.plugins.qexp.storage.locks import (
    LockHierarchy,
    LockKey,
    OccupiedSlotInfo,
    SlotLeasePool,
    assert_lock_stack_empty,
    ensure_lock_file,
    observe_lock_contention,
    probe_lock_held,
)
from qqtools.plugins.qexp.storage.store import (
    DirectorySyncBatch,
    MutationFence,
    fenced_mutations,
    forbid_root_io_guard,
    read_only_guard,
    sha256_bytes,
)


class _RecordingObserver:
    def __init__(self, *, fail: bool = False) -> None:
        self.starts: list[tuple[str, str]] = []
        self.ends: list[tuple[str, str, bool, int]] = []
        self._fail = fail

    def on_wait_start(self, key: LockKey, mode: str) -> None:
        self.starts.append((key.canonical_path, mode))
        if self._fail:
            raise RuntimeError("observer start boom")

    def on_wait_end(self, key: LockKey, mode: str, acquired: bool, waited_ns: int) -> None:
        self.ends.append((key.canonical_path, mode, acquired, waited_ns))
        if self._fail:
            raise RuntimeError("observer end boom")


# ---------------------------------------------------------------------------
# ST-09: LockKey, ensure_lock_file, probe_lock_held, and LockHierarchy
# ---------------------------------------------------------------------------


def test_lock_key_validation_and_lexical_canonical_path(tmp_path: Path) -> None:
    target = Path(f"//{tmp_path.as_posix().lstrip('/')}/a//b/../c.lock")
    key = LockKey("shared", 10, target)
    assert key.canonical_path == f"{tmp_path.as_posix()}/a/c.lock"
    assert not key.canonical_path.startswith("//")

    with pytest.raises(ValueError):
        LockKey("bogus", 10, tmp_path / "a.lock")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LockKey("shared", True, tmp_path / "a.lock")
    with pytest.raises(ValueError):
        LockKey("shared", -1, tmp_path / "a.lock")
    with pytest.raises(TypeError):
        LockKey("shared", 10, "a.lock")  # type: ignore[arg-type]


def test_lock_hierarchy_adversarial_ordering_and_stack_assertions(tmp_path: Path) -> None:
    locks = LockHierarchy()
    g_key = LockKey("shared", 40, tmp_path / "shared" / "group.lock")
    t_key = LockKey("shared", 50, tmp_path / "shared" / "task.lock")
    t_wrong_rank = LockKey("shared", 55, tmp_path / "shared" / "task.lock")
    local_40 = LockKey("local", 40, tmp_path / "local" / "admission.lock")

    # 1. Rank inversion (50 -> 40)
    with locks.exclusive(t_key, create=True) as acq:
        assert acq.acquired
        assert not acq.is_missing
        assert locks.is_domain_held("shared")
        assert not locks.is_domain_held("local")
        assert locks.held_locks() == ((t_key, "exclusive"),)
        locks.assert_held(t_key, min_mode="exclusive")
        with pytest.raises(LockOrderViolationError, match="lock_order_inversion"):
            with locks.exclusive(g_key, create=True):
                pass
        # 2. Duplicate lock (EX -> EX)
        with pytest.raises(LockOrderViolationError, match="duplicate_lock_forbidden"):
            with locks.exclusive(t_key, create=True):
                pass
        # 3. Inconsistent rank for same canonical path
        with pytest.raises(LockOrderViolationError, match="inconsistent_rank_for_path"):
            with locks.shared(t_wrong_rank, create=True):
                pass
        # 4. Cross-domain (shared 50 -> local 40)
        with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
            with locks.exclusive(local_40, create=True):
                pass
        # 5. Stack-empty assertions fail while held
        with pytest.raises(LockOrderViolationError, match="lock_stack_not_empty"):
            locks.assert_stack_empty()
        with pytest.raises(LockOrderViolationError, match="lock_stack_not_empty"):
            assert_lock_stack_empty()

    locks.assert_stack_empty()
    assert_lock_stack_empty()

    # 6. Cross-domain (local 40 -> shared 50)
    with locks.exclusive(local_40, create=True):
        with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
            with locks.exclusive(t_key, create=True):
                pass

    # Step 1 raised before touching disk, so g_key was never created.
    assert not g_key.path.exists()
    ensure_lock_file(g_key.path)

    # 7. SH -> EX upgrade rejected, assert_held(min_mode="exclusive") fails while shared
    with locks.shared(g_key, create=False) as acq:
        assert acq.acquired
        locks.assert_held(g_key, min_mode="shared")
        with pytest.raises(LockOrderViolationError, match="exclusive lock required"):
            locks.assert_held(g_key, min_mode="exclusive")
        with pytest.raises(LockOrderViolationError, match="lock_upgrade_forbidden"):
            with locks.exclusive(g_key, create=False):
                pass
        with pytest.raises(LockOrderViolationError, match="duplicate_lock_forbidden"):
            with locks.shared(g_key, create=False):
                pass

    # 8. Cross-instance ordering matrix on the SAME OS thread shares one stack (P0 #5)
    other_hierarchy = LockHierarchy()
    with other_hierarchy.exclusive(t_key, create=False):
        with pytest.raises(LockOrderViolationError, match="lock_order_inversion"):
            with locks.exclusive(g_key, create=False):
                pass
        with pytest.raises(LockOrderViolationError, match="duplicate_lock_forbidden"):
            with locks.exclusive(t_key, create=False, blocking=False):
                pass
        with pytest.raises(LockOrderViolationError, match="inconsistent_rank_for_path"):
            with locks.shared(t_wrong_rank, create=False):
                pass
        with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
            with locks.exclusive(local_40, create=False):
                pass
        locks.assert_held(t_key, min_mode="exclusive")
        assert locks.is_domain_held("shared")
        assert locks.held_locks() == ((t_key, "exclusive"),)
        with pytest.raises(LockOrderViolationError, match="lock_stack_not_empty"):
            locks.assert_stack_empty()
        with pytest.raises(LockOrderViolationError, match="lock_stack_not_empty"):
            assert_lock_stack_empty()
    assert_lock_stack_empty()

    with other_hierarchy.shared(g_key, create=False):
        with pytest.raises(LockOrderViolationError, match="lock_upgrade_forbidden"):
            with locks.exclusive(g_key, create=False, blocking=False):
                pass
        with pytest.raises(LockOrderViolationError, match="duplicate_lock_forbidden"):
            with locks.shared(g_key, create=False, blocking=False):
                pass
    assert_lock_stack_empty()

    with other_hierarchy.exclusive(local_40, create=False):
        with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
            with locks.exclusive(t_key, create=False):
                pass
    assert_lock_stack_empty()


def test_lock_hierarchy_threading_local_isolation(tmp_path: Path) -> None:
    locks = LockHierarchy()
    key = LockKey("local", 40, tmp_path / "local_admission.lock")
    other_key = LockKey("shared", 50, tmp_path / "shared_task.lock")
    ensure_lock_file(key.path)
    ensure_lock_file(other_key.path)

    thread_result: list[Exception | str] = []
    ready = threading.Event()
    release = threading.Event()

    def _worker() -> None:
        try:
            # Main thread holds local(40); worker thread has its own empty threading.local() stack.
            assert_lock_stack_empty()
            locks.assert_stack_empty()
            assert not locks.is_domain_held("local")
            with locks.exclusive(other_key, create=False) as acq:
                assert acq.acquired
                ready.set()
                assert release.wait(timeout=5.0)
            assert_lock_stack_empty()
            thread_result.append("ok")
        except Exception as exc:
            thread_result.append(exc)
            ready.set()

    with locks.exclusive(key, create=False):
        worker = threading.Thread(target=_worker)
        worker.start()
        assert ready.wait(timeout=5.0)
        assert locks.is_domain_held("local")
        assert not locks.is_domain_held("shared")
        release.set()
        worker.join(timeout=5.0)

    assert thread_result == ["ok"]
    assert_lock_stack_empty()


def test_lock_guards_missing_file_and_probe_zero_forbidden_syscalls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    locks = LockHierarchy()
    missing_path = tmp_path / "ro" / "missing.lock"
    key = LockKey("shared", 10, missing_path)

    # read_only_guard blocks EX and create=True, allows SH(create=False) -> is_missing
    with read_only_guard("test_ro"):
        with pytest.raises(ReadOnlyViolationError):
            ensure_lock_file(missing_path)
        with pytest.raises(ReadOnlyViolationError):
            with locks.exclusive(key, create=False):
                pass
        with pytest.raises(ReadOnlyViolationError):
            with locks.shared(key, create=True):
                pass
        with locks.shared(key, create=False) as acq:
            assert not acq.acquired
            assert acq.reason == "missing_lock_file"
            assert acq.is_missing
        assert not missing_path.exists()

    # MutationFence blocks lock creation under fenced root
    fenced_path = tmp_path / "fenced" / "item.lock"
    with fenced_mutations(MutationFence(tmp_path / "fenced", lambda: (_ for _ in ()).throw(RuntimeError("stale")))):
        with pytest.raises(MutationFenceError):
            ensure_lock_file(fenced_path)
        with pytest.raises(MutationFenceError):
            with locks.exclusive(LockKey("shared", 20, fenced_path), create=True):
                pass
        assert not fenced_path.exists()

    # forbid_root_io_guard(process_wide=True) blocks LockHierarchy AND probe_lock_held with 0 syscalls
    forbidden_root = tmp_path / "forbidden_nfs"
    forbidden_lock = forbidden_root / "locks" / "schema.lock"
    real_open = os.open
    real_lstat = os.lstat
    real_stat = os.stat
    touched_forbidden: list[str] = []

    def _check_arg(arg: object) -> None:
        if isinstance(arg, (str, bytes, os.PathLike)):
            text = os.fsdecode(os.fspath(arg))
            if str(forbidden_root) in text:
                touched_forbidden.append(text)

    def _spy_open(path, *args, **kwargs):
        _check_arg(path)
        return real_open(path, *args, **kwargs)

    def _spy_lstat(path, *args, **kwargs):
        _check_arg(path)
        return real_lstat(path, *args, **kwargs)

    def _spy_stat(path, *args, **kwargs):
        _check_arg(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", _spy_open)
    monkeypatch.setattr(os, "lstat", _spy_lstat)
    monkeypatch.setattr(os, "stat", _spy_stat)

    bg_errors: list[BaseException] = []
    with forbid_root_io_guard([forbidden_root], process_wide=True):
        with pytest.raises(IoBoundaryViolationError):
            probe_lock_held(forbidden_lock)
        with pytest.raises(IoBoundaryViolationError):
            with locks.shared(LockKey("shared", 10, forbidden_lock), create=False):
                pass

        def _bg() -> None:
            try:
                probe_lock_held(forbidden_lock)
            except BaseException as exc:
                bg_errors.append(exc)

        t = threading.Thread(target=_bg)
        t.start()
        t.join(timeout=5.0)

    assert len(bg_errors) == 1
    assert isinstance(bg_errors[0], IoBoundaryViolationError)
    assert touched_forbidden == []

    # Probe returns missing -> free -> held -> free without creating files
    live_lock = tmp_path / "probe" / "live.lock"
    assert probe_lock_held(live_lock) == "missing"
    assert not live_lock.exists()
    ensure_lock_file(live_lock, private=True)
    mode = os.lstat(live_lock).st_mode & 0o777
    assert mode == 0o600
    assert probe_lock_held(live_lock) == "free"
    with locks.exclusive(LockKey("local", 10, live_lock), create=False):
        assert probe_lock_held(live_lock) == "held"
    assert probe_lock_held(live_lock) == "free"

    # Symlink rejected on both probe and acquire
    sym_lock = tmp_path / "probe" / "sym.lock"
    sym_lock.symlink_to(live_lock)
    with pytest.raises(SymlinkRejectedError):
        probe_lock_held(sym_lock)
    with pytest.raises(SymlinkRejectedError):
        with locks.shared(LockKey("local", 10, sym_lock), create=False):
            pass


def test_lock_inode_replacement_raises_and_releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock_path = tmp_path / "replaced.lock"
    ensure_lock_file(lock_path)
    locks = LockHierarchy()
    key = LockKey("local", 20, lock_path)

    real_flock = fcntl.flock

    def _replace_during_flock(fd: int, operation: int) -> None:
        real_flock(fd, operation)
        if operation & fcntl.LOCK_EX:
            tmp_replacement = tmp_path / "replacement.lock"
            tmp_replacement.write_bytes(b"")
            os.replace(tmp_replacement, lock_path)

    monkeypatch.setattr(fcntl, "flock", _replace_during_flock)

    with pytest.raises(LockFileReplacedError):
        with locks.exclusive(key, create=False):
            pytest.fail("must not enter body after inode replacement")

    assert_lock_stack_empty()
    monkeypatch.setattr(fcntl, "flock", real_flock)
    assert probe_lock_held(lock_path) == "free"


def test_lock_rejected_cross_thread_and_non_lifo_exits_keep_lock_held(tmp_path: Path) -> None:
    locks = LockHierarchy()
    outer_key = LockKey("shared", 40, tmp_path / "outer.lock")
    inner_key = LockKey("shared", 50, tmp_path / "inner.lock")
    ensure_lock_file(outer_key.path)
    ensure_lock_file(inner_key.path)

    # (a) Cross-thread __exit__ raises without unlocking or popping owner's stack.
    outer_cm = locks.exclusive(outer_key, create=False)
    acq = outer_cm.__enter__()
    assert acq.acquired
    wrong_thread_errors: list[BaseException] = []

    def _bad_exit() -> None:
        try:
            outer_cm.__exit__(None, None, None)
        except BaseException as exc:
            wrong_thread_errors.append(exc)

    t = threading.Thread(target=_bad_exit)
    t.start()
    t.join(timeout=5.0)
    assert len(wrong_thread_errors) == 1
    assert isinstance(wrong_thread_errors[0], LockOrderViolationError)
    assert "cross_thread_lock_release_forbidden" in str(wrong_thread_errors[0])
    assert probe_lock_held(outer_key.path) == "held"
    locks.assert_held(outer_key, min_mode="exclusive")

    # (b) Non-LIFO __exit__ on owning thread raises without unlocking outer lock.
    inner_cm = locks.exclusive(inner_key, create=False)
    assert inner_cm.__enter__().acquired
    with pytest.raises(LockOrderViolationError, match="lock_stack_lifo_violation"):
        outer_cm.__exit__(None, None, None)
    assert probe_lock_held(outer_key.path) == "held"
    assert probe_lock_held(inner_key.path) == "held"
    assert locks.held_locks() == ((outer_key, "exclusive"), (inner_key, "exclusive"))

    # Valid LIFO unwind on owning thread unlocks cleanly and empties stacks.
    inner_cm.__exit__(None, None, None)
    assert probe_lock_held(inner_key.path) == "free"
    assert probe_lock_held(outer_key.path) == "held"
    outer_cm.__exit__(None, None, None)
    assert probe_lock_held(outer_key.path) == "free"
    locks.assert_stack_empty()
    assert_lock_stack_empty()


def test_lock_and_slot_detect_detached_renamed_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # LockHierarchy parent rename + recreate right after flock succeeds (P0 #7)
    parent = tmp_path / "lock_dir"
    parent.mkdir()
    moved = tmp_path / "lock_dir_moved"
    lock_path = parent / "item.lock"
    ensure_lock_file(lock_path)

    real_flock = fcntl.flock
    swapped = False

    def _swap_parent_after_flock(fd: int, operation: int) -> None:
        nonlocal swapped
        real_flock(fd, operation)
        if not swapped and (operation & fcntl.LOCK_EX):
            swapped = True
            os.rename(parent, moved)
            parent.mkdir()
            (parent / "item.lock").write_bytes(b"")

    monkeypatch.setattr(fcntl, "flock", _swap_parent_after_flock)
    locks = LockHierarchy()
    with pytest.raises(LockFileReplacedError, match="parent directory replaced"):
        with locks.exclusive(LockKey("local", 20, lock_path), create=False):
            pytest.fail("must not enter body after parent directory swap")
    assert_lock_stack_empty()
    monkeypatch.setattr(fcntl, "flock", real_flock)
    assert probe_lock_held(lock_path) == "free"

    # SlotLeasePool parent rename + recreate right after flock succeeds (P0 #7)
    slot_dir = tmp_path / "slots"
    slot_dir.mkdir()
    slot_moved = tmp_path / "slots_moved"
    slot_file = slot_dir / "worker-slot-0.lock"
    ensure_lock_file(slot_file, mode=0o600)
    slot_swapped = False

    def _swap_slot_parent_after_flock(fd: int, operation: int) -> None:
        nonlocal slot_swapped
        real_flock(fd, operation)
        if not slot_swapped and (operation & fcntl.LOCK_EX):
            slot_swapped = True
            os.rename(slot_dir, slot_moved)
            slot_dir.mkdir()
            recreated = slot_dir / "worker-slot-0.lock"
            recreated.write_bytes(b"")
            os.chmod(recreated, 0o600)

    monkeypatch.setattr(fcntl, "flock", _swap_slot_parent_after_flock)
    pool = SlotLeasePool(slot_dir, capacity=1)
    with pytest.raises(LockFileReplacedError, match="parent directory replaced"):
        pool.try_acquire_inheritable(owner_tag=b"tag", create=False)
    monkeypatch.setattr(fcntl, "flock", real_flock)
    assert pool.is_slot_occupied(0) is False


def test_acquire_many_sorted_order_and_nonblocking_rollback(tmp_path: Path) -> None:
    locks = LockHierarchy()
    k1 = LockKey("shared", 40, tmp_path / "g1.lock")
    k2 = LockKey("shared", 50, tmp_path / "t1.lock")
    k3 = LockKey("shared", 50, tmp_path / "t2.lock")
    for k in (k1, k2, k3):
        ensure_lock_file(k.path)

    # Passed unsorted -> acquired in strict (rank, canonical_path) ascending order.
    with locks.acquire_many([k3, k1, k2], "exclusive") as acquired:
        assert acquired is True
        assert locks.held_locks() == (
            (k1, "exclusive"),
            (k2, "exclusive"),
            (k3, "exclusive"),
        )
    assert_lock_stack_empty()

    # Duplicate and cross-domain inputs rejected
    with pytest.raises(LockOrderViolationError, match="duplicate_lock_forbidden"):
        with locks.acquire_many([k1, k1], "exclusive"):
            pass
    with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
        with locks.acquire_many([k1, LockKey("local", 40, tmp_path / "l.lock")], "exclusive"):
            pass

    # Guard precedence (P1 #11): boundary > read-only > domain/duplicate/order
    forbidden_root = tmp_path / "forbidden_batch"
    fk = LockKey("shared", 40, forbidden_root / "dup.lock")
    mixed_local = LockKey("local", 50, tmp_path / "local.lock")
    with forbid_root_io_guard([forbidden_root]):
        with pytest.raises(IoBoundaryViolationError):
            with locks.acquire_many([fk, fk], "exclusive"):
                pass
        with pytest.raises(IoBoundaryViolationError):
            with locks.acquire_many([mixed_local, fk], "exclusive"):
                pass
        with read_only_guard("ro_batch"):
            with pytest.raises(IoBoundaryViolationError):
                with locks.acquire_many([k1, fk], "exclusive"):
                    pass
    with read_only_guard("ro_batch_only"):
        with pytest.raises(ReadOnlyViolationError):
            with locks.acquire_many([k1, k1], "exclusive"):
                pass

    # Hold k3 in another thread; non-blocking acquire_many must roll back k1 and k2 and yield False.
    held = threading.Event()
    stop = threading.Event()

    def _holder() -> None:
        other = LockHierarchy()
        with other.exclusive(k3, create=False):
            held.set()
            stop.wait(timeout=5.0)

    t = threading.Thread(target=_holder)
    t.start()
    assert held.wait(timeout=5.0)
    try:
        with locks.acquire_many([k3, k1, k2], "exclusive", blocking=False) as acquired:
            assert acquired is False
            assert_lock_stack_empty()
            assert probe_lock_held(k1.path) == "free"
            assert probe_lock_held(k2.path) == "free"
    finally:
        stop.set()
        t.join(timeout=5.0)


def test_lock_contention_observer_and_exception_isolation(tmp_path: Path) -> None:
    key = LockKey("local", 40, tmp_path / "obs.lock")
    ensure_lock_file(key.path)
    locks = LockHierarchy()
    obs = _RecordingObserver()
    failing_obs = _RecordingObserver(fail=True)

    held = threading.Event()
    stop = threading.Event()

    def _holder() -> None:
        other = LockHierarchy()
        with other.exclusive(key, create=False):
            held.set()
            stop.wait(timeout=5.0)

    t = threading.Thread(target=_holder)
    t.start()
    assert held.wait(timeout=5.0)
    try:
        with observe_lock_contention(obs), observe_lock_contention(failing_obs):
            with locks.exclusive(key, blocking=False) as acq:
                assert not acq.acquired
                assert acq.reason == "contended"
    finally:
        stop.set()
        t.join(timeout=5.0)

    assert len(obs.starts) == 1
    assert len(obs.ends) == 1
    assert obs.ends[0][0] == key.canonical_path
    assert obs.ends[0][1] == "exclusive"
    assert obs.ends[0][2] is False
    assert obs.ends[0][3] >= 0

    with observe_lock_contention(failing_obs):
        with locks.exclusive(key, blocking=False) as acq:
            assert acq.acquired
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# ST-13: LOCK_NB fast yield and SlotLeasePool subprocess inheritance
# ---------------------------------------------------------------------------


def test_lock_nb_fast_yield_and_independent_attempt_control(tmp_path: Path) -> None:
    admission_key = LockKey("local", 40, tmp_path / "local_admission.lock")
    control_key = LockKey("local", 60, tmp_path / "attempt_control.lock")
    ensure_lock_file(admission_key.path)
    ensure_lock_file(control_key.path)

    held = threading.Event()
    stop = threading.Event()

    def _hold_admission() -> None:
        holder = LockHierarchy()
        with holder.exclusive(admission_key, create=False):
            held.set()
            stop.wait(timeout=10.0)

    t = threading.Thread(target=_hold_admission)
    t.start()
    assert held.wait(timeout=5.0)
    try:
        main_locks = LockHierarchy()
        start = time.monotonic()
        with main_locks.exclusive(admission_key, blocking=False) as acq:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            assert not acq.acquired
            assert acq.reason == "contended"
        yield_samples_ms = [elapsed_ms]
        for _ in range(4):
            t0 = time.monotonic()
            with main_locks.exclusive(admission_key, blocking=False) as acq:
                yield_samples_ms.append((time.monotonic() - t0) * 1000.0)
                assert not acq.acquired
                assert acq.reason == "contended"
        assert min(yield_samples_ms) < 1.0
        with main_locks.exclusive(control_key, blocking=False) as ctrl_acq:
            assert ctrl_acq.acquired
    finally:
        stop.set()
        t.join(timeout=5.0)
    assert_lock_stack_empty()


def test_slot_lease_pool_inherits_across_parent_fd_close(tmp_path: Path) -> None:
    slot_dir = tmp_path / "isolation"
    pool = SlotLeasePool(slot_dir, capacity=4)
    assert pool.probe_occupied() == ()
    assert pool.is_slot_occupied(0) is False
    assert pool.read_slot_tag(0) is None

    children: list[tuple[int, subprocess.Popen[bytes], bytes]] = []
    try:
        for i in range(4):
            tag = f"worker-epoch-{i}".encode("ascii")
            acquired = pool.try_acquire_inheritable(owner_tag=tag, create=True)
            assert acquired is not None
            slot_idx, fd = acquired
            assert slot_idx == i
            assert os.get_inheritable(fd) is True
            proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                pass_fds=(fd,),
            )
            # Simulate parent restart: close parent's fd copy immediately!
            os.close(fd)
            children.append((slot_idx, proc, tag))

        # Fresh pool instance must still observe all 4 slots occupied via inherited fds.
        fresh_pool = SlotLeasePool(slot_dir, capacity=4)
        assert fresh_pool.try_acquire_inheritable(owner_tag=b"overflow", create=True) is None
        occupied = fresh_pool.probe_occupied()
        assert occupied == tuple(OccupiedSlotInfo(slot_index=i, raw_tag=tag) for i, _, tag in children)
        for slot_idx, _, tag in children:
            assert fresh_pool.is_slot_occupied(slot_idx) is True
            assert fresh_pool.read_slot_tag(slot_idx) == tag

        # Pool operations never touch LockHierarchy stack.
        assert_lock_stack_empty()

        # Terminate slot 1 child -> slot 1 becomes free immediately while others remain held.
        freed_idx, freed_proc, _ = children[1]
        freed_proc.terminate()
        freed_proc.wait(timeout=5.0)

        reacquired = fresh_pool.try_acquire_inheritable(owner_tag=b"replacement-1", create=True)
        assert reacquired is not None
        new_idx, new_fd = reacquired
        try:
            assert new_idx == freed_idx
            assert fresh_pool.read_slot_tag(freed_idx) == b"replacement-1"
            fresh_pool.write_tag(new_fd, b"updated-tag-1")
            assert fresh_pool.read_slot_tag(freed_idx) == b"updated-tag-1"
        finally:
            os.close(new_fd)
    finally:
        for _, proc, _ in children:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


@pytest.mark.parametrize("create_flag", [True, False])
def test_slot_lease_pool_enforces_0600_on_reused_slot_file(tmp_path: Path, create_flag: bool) -> None:
    slot_dir = tmp_path / "slots_mode"
    slot_dir.mkdir()
    slot_file = slot_dir / "worker-slot-0.lock"
    slot_file.write_bytes(b"stale")
    os.chmod(slot_file, 0o644)
    assert (os.lstat(slot_file).st_mode & 0o777) == 0o644

    pool = SlotLeasePool(slot_dir, capacity=1)
    acquired = pool.try_acquire_inheritable(owner_tag=b"owner-0600", create=create_flag)
    assert acquired is not None
    slot_idx, fd = acquired
    try:
        assert slot_idx == 0
        assert (os.fstat(fd).st_mode & 0o777) == 0o600
        assert (os.lstat(slot_file).st_mode & 0o777) == 0o600
        assert pool.read_slot_tag(0) == b"owner-0600"
    finally:
        os.close(fd)


def test_slot_lease_pool_validation_and_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        SlotLeasePool(tmp_path, 0)
    with pytest.raises(ValueError):
        SlotLeasePool(tmp_path, True)
    with pytest.raises(ValueError):
        SlotLeasePool(tmp_path, 2, prefix="../bad")

    pool = SlotLeasePool(tmp_path / "guarded", capacity=2)
    with read_only_guard("ro"):
        with pytest.raises(ReadOnlyViolationError):
            pool.try_acquire_inheritable(owner_tag=b"x")
    with forbid_root_io_guard([tmp_path / "guarded"]):
        with pytest.raises(IoBoundaryViolationError):
            pool.probe_occupied()
        with pytest.raises(IoBoundaryViolationError):
            pool.is_slot_occupied(0)
        with pytest.raises(IoBoundaryViolationError):
            pool.read_slot_tag(0)
        with pytest.raises(IoBoundaryViolationError):
            pool.try_acquire_inheritable(owner_tag=b"x")


# ---------------------------------------------------------------------------
# ST-11: BlobStore
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shard_prefix_len", [0, 2])
def test_blob_store_roundtrip_and_sharding(tmp_path: Path, shard_prefix_len: int) -> None:
    store = BlobStore(tmp_path / f"blobs-{shard_prefix_len}", shard_prefix_len=shard_prefix_len)
    payload_bytes = b"hello content-addressed world"
    ref = store.put_bytes(payload_bytes)
    assert isinstance(ref, BlobRef)
    assert ref.sha256 == sha256_bytes(payload_bytes)
    assert ref.size_bytes == len(payload_bytes)
    if shard_prefix_len == 0:
        assert ref.path == tmp_path / "blobs-0" / f"{ref.sha256}.json"
    else:
        assert ref.path == tmp_path / "blobs-2" / ref.sha256[:2] / f"{ref.sha256}.json"

    assert store.get_bytes(ref.sha256) == payload_bytes
    assert store.get_bytes(ref.sha256, ensure_durable=True) == payload_bytes
    assert store.verify(ref.sha256) is True
    assert store.verify(ref.sha256, ensure_durable=True) is True

    doc = {"kind": "spec", "values": [1, 2, True], "label": "α"}
    with DirectorySyncBatch() as batch:
        jref = store.put_json(doc, dir_sync_batch=batch)
    assert store.get_json(jref.sha256) == doc

    missing_digest = "0" * 64
    assert store.verify(missing_digest) is False
    assert store.delete_unreferenced(missing_digest) is False
    assert store.delete_unreferenced(ref.sha256) is True
    assert store.verify(ref.sha256) is False
    assert store.delete_unreferenced(ref.sha256) is False


def test_blob_store_eexist_reuse_refreshes_timestamps(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs")
    data = b'{"reused":true}'
    ref = store.put_bytes(data)

    old_epoch = 1_600_000_000
    os.utime(ref.path, (old_epoch, old_epoch))
    before = os.lstat(ref.path)
    assert before.st_mtime_ns == old_epoch * 1_000_000_000
    time.sleep(0.01)

    with DirectorySyncBatch() as batch:
        ref2 = store.put_bytes(data, dir_sync_batch=batch)
    assert ref2 == ref
    after = os.lstat(ref.path)
    assert after.st_ino == before.st_ino
    assert after.st_mtime_ns > before.st_mtime_ns
    assert after.st_ctime_ns > before.st_ctime_ns


@pytest.mark.parametrize("mode", ["bytes", "json"])
@pytest.mark.parametrize("swap_point", ["after_read", "during_utime"])
def test_blob_store_eexist_reuse_rejects_replaced_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    swap_point: str,
) -> None:
    store = BlobStore(tmp_path / "blobs")
    doc = {"authentic": True}
    if mode == "bytes":
        payload = b'{"authentic":true}'
        ref = store.put_bytes(payload)
    else:
        ref = store.put_json(doc)

    real_read = os.read
    real_utime = os.utime
    swapped = False

    def _replace_with_corrupt() -> None:
        replacement = tmp_path / "corrupt_blob.tmp"
        replacement.write_bytes(b"{}")
        os.replace(replacement, ref.path)

    def _spy_read(fd: int, n: int) -> bytes:
        nonlocal swapped
        data = real_read(fd, n)
        if swap_point == "after_read" and not swapped and data:
            swapped = True
            _replace_with_corrupt()
        return data

    def _spy_utime(path, times=None, *args, **kwargs):
        nonlocal swapped
        result = real_utime(path, times, *args, **kwargs)
        if swap_point == "during_utime" and not swapped and isinstance(path, int):
            swapped = True
            _replace_with_corrupt()
        return result

    monkeypatch.setattr(os, "read", _spy_read)
    monkeypatch.setattr(os, "utime", _spy_utime)

    with pytest.raises(BlobCorruptionError, match="inode replaced during reuse"):
        if mode == "bytes":
            store.put_bytes(b'{"authentic":true}')
        else:
            store.put_json(doc)
    assert swapped is True
    assert store.verify(ref.sha256) is False


@pytest.mark.parametrize("mode", ["bytes", "json"])
@pytest.mark.parametrize("use_batch", [False, True])
def test_blob_store_eexist_reuse_rejects_replaced_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    use_batch: bool,
) -> None:
    blobs_dir = tmp_path / "blobs"
    moved_dir = tmp_path / "blobs_moved"
    store = BlobStore(blobs_dir)
    doc = {"authentic": True}
    payload = b'{"authentic":true}'
    ref = store.put_bytes(payload) if mode == "bytes" else store.put_json(doc)

    real_utime = os.utime
    swapped = False

    def _swap_parent_at_utime(path, times=None, *args, **kwargs):
        nonlocal swapped
        if not swapped and isinstance(path, int):
            swapped = True
            os.rename(blobs_dir, moved_dir)
            blobs_dir.mkdir()
            (blobs_dir / ref.path.name).write_bytes(b"{}")
        return real_utime(path, times, *args, **kwargs)

    monkeypatch.setattr(os, "utime", _swap_parent_at_utime)

    batch = DirectorySyncBatch() if use_batch else None
    try:
        with pytest.raises(BlobCorruptionError, match="blob_parent_or_entry_replaced_during_reuse"):
            if mode == "bytes":
                store.put_bytes(payload, dir_sync_batch=batch)
            else:
                store.put_json(doc, dir_sync_batch=batch)
    finally:
        if batch is not None:
            batch.flush()
    assert swapped is True
    assert store.verify(ref.sha256) is False


def test_blob_store_rejects_invalid_digest_tampering_and_oversize(tmp_path: Path) -> None:
    store = BlobStore(tmp_path / "blobs", max_bytes=64)

    for bad_digest in ("../etc/passwd", "A" * 64, "0" * 63, "0" * 64 + "\n", "g" * 64):
        with pytest.raises(BlobCorruptionError):
            store.get_bytes(bad_digest)
        with pytest.raises(BlobCorruptionError):
            store.verify(bad_digest)
        with pytest.raises(BlobCorruptionError):
            store.delete_unreferenced(bad_digest)

    with pytest.raises(RecordSizeError):
        store.put_bytes(b"x" * 65)

    # Tampered existing blob detected on BOTH get_* and EEXIST put_*
    data = b"authentic-bytes"
    ref = store.put_bytes(data)
    ref.path.write_bytes(b"corrupted-bytes")

    with pytest.raises(BlobCorruptionError):
        store.get_bytes(ref.sha256)
    with pytest.raises(BlobCorruptionError):
        store.put_bytes(data)
    assert store.verify(ref.sha256) is False


def test_blob_store_rejects_symlink_and_respects_io_boundary(tmp_path: Path) -> None:
    blobs_root = tmp_path / "blobs"
    store = BlobStore(blobs_root)
    digest = sha256_bytes(b"target")
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"target")
    blobs_root.mkdir()
    (blobs_root / f"{digest}.json").symlink_to(outside)

    with pytest.raises(SymlinkRejectedError):
        store.get_bytes(digest)
    with pytest.raises(SymlinkRejectedError):
        store.put_bytes(b"target")
    with pytest.raises(SymlinkRejectedError):
        store.delete_unreferenced(digest)
    assert store.verify(digest) is False

    # IoBoundaryViolationError must propagate even from verify()
    with forbid_root_io_guard([blobs_root]):
        with pytest.raises(IoBoundaryViolationError):
            store.verify(digest)

    # Invalid shard_prefix_len / max_bytes / file type checks
    with pytest.raises(ValueError):
        BlobStore(tmp_path, shard_prefix_len=9)
    with pytest.raises(ValueError):
        BlobStore(tmp_path, max_bytes=0)

    fifo_digest = sha256_bytes(b"fifo")
    os.mkfifo(blobs_root / f"{fifo_digest}.json")
    with pytest.raises(InvalidFileTypeError):
        store.get_bytes(fifo_digest)
    with pytest.raises(InvalidFileTypeError):
        store.delete_unreferenced(fifo_digest)
