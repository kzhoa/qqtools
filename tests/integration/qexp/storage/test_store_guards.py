"""Integration tests for ``qexp_v2.storage.store`` runtime guards (ST-09 / AA-02 / AA-03)."""

from __future__ import annotations

import contextvars
import errno
import os
import posixpath
import threading
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.storage.errors import IoBoundaryViolationError, MutationFenceError, ReadOnlyViolationError
from qqtools.plugins.qexp.storage.store import (
    DirectorySyncBatch,
    DurableStore,
    MutationFence,
    assert_writable,
    atomic_replace_advisory,
    atomic_replace_bytes,
    atomic_replace_json,
    check_io_boundary,
    check_mutation_fence,
    create_if_absent_bytes,
    create_if_absent_json,
    ensure_directory,
    ensure_file_and_parent_durable,
    fenced_mutations,
    forbid_root_io_guard,
    fsync_directory,
    open_directory_nofollow,
    read_bytes_limited,
    read_bytes_limited_at,
    read_json_limited,
    read_json_limited_at,
    read_only_guard,
    unlink_if_same_inode,
)


def _norm_abs_bytes(candidate: object) -> bytes:
    raw = os.fsencode(os.fspath(candidate))  # type: ignore[arg-type]
    if not raw.startswith(b"/"):
        raw = posixpath.join(os.fsencode(os.getcwd()), raw)
    norm = posixpath.normpath(raw)
    return norm[1:] if norm.startswith(b"//") and not norm.startswith(b"///") else norm


def _is_at_or_under(
    candidate: object,
    root: Path,
    *,
    dir_inode: tuple[int, int] | None = None,
    root_inode: tuple[int, int] | None = None,
    root_parent_inode: tuple[int, int] | None = None,
) -> bool:
    if isinstance(candidate, int):
        return False
    norm_root = _norm_abs_bytes(root)
    if dir_inode is not None:
        if root_inode is not None and dir_inode == root_inode:
            return True
        raw_name = os.fsencode(os.fspath(candidate))  # type: ignore[arg-type]
        if root_parent_inode is not None and dir_inode == root_parent_inode and raw_name == os.fsencode(root.name):
            return True
        return False
    norm_cand = _norm_abs_bytes(candidate)
    return norm_cand == norm_root or norm_cand.startswith(norm_root + b"/")


def _run_in_thread(fn: Any) -> BaseException | None:
    captured: list[BaseException] = []

    def target() -> None:
        try:
            fn()
        except BaseException as exc:  # pragma: no cover - captured for assertions
            captured.append(exc)

    thread = threading.Thread(target=target)
    thread.start()
    thread.join(timeout=10.0)
    assert not thread.is_alive(), "background thread did not finish"
    return captured[0] if captured else None


def test_mutation_fence_construction_has_zero_stat_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    real_lstat = os.lstat
    real_stat = os.stat

    def spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        calls.append(path)
        return real_lstat(path, *args, **kwargs)

    def spy_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        calls.append(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", spy_lstat)
    monkeypatch.setattr(os, "stat", spy_stat)

    fence = MutationFence(root=tmp_path / "a" / ".." / "fenced", before_write=lambda: None)
    assert fence.root == tmp_path / "fenced"
    assert calls == []

    with pytest.raises(TypeError):
        MutationFence(root=tmp_path / "fenced", before_write="not-callable")  # type: ignore[arg-type]


def test_mutation_fence_blocks_only_matching_root_mutations(tmp_path: Path) -> None:
    fenced_root = tmp_path / "fenced"
    sibling_root = tmp_path / "fenced2"
    fenced_root.mkdir()
    sibling_root.mkdir()

    existing_file = fenced_root / "record.json"
    atomic_replace_json(existing_file, {"ok": True}, max_bytes=1024)
    st = os.lstat(existing_file)

    allow_writes = False
    calls = 0

    def before_write() -> None:
        nonlocal calls
        calls += 1
        if not allow_writes:
            raise MutationFenceError("epoch_stale")

    fence = MutationFence(root=fenced_root, before_write=before_write)
    store = DurableStore()

    with fenced_mutations(fence):
        # Reads and directory fsync remain allowed under MutationFence.
        assert read_json_limited(existing_file, max_bytes=1024) == {"ok": True}
        assert read_bytes_limited(existing_file, max_bytes=1024) == b'{"ok":true}'
        with open_directory_nofollow(fenced_root):
            pass
        fsync_directory(fenced_root)

        # Sibling prefix outside fence.root is allowed.
        outside = sibling_root / "ok.json"
        atomic_replace_json(outside, {"outside": True}, max_bytes=1024)
        assert read_json_limited(outside, max_bytes=1024) == {"outside": True}

        # Every mutating operation inside fence.root is blocked (including double-slash path).
        for action in (
            lambda: atomic_replace_bytes(existing_file, b"{}"),
            lambda: atomic_replace_json(existing_file, {"x": 1}, max_bytes=1024),
            lambda: atomic_replace_advisory(existing_file, b"{}"),
            lambda: create_if_absent_bytes(fenced_root / "new.bin", b"data"),
            lambda: create_if_absent_json(fenced_root / "new.json", {"x": 1}, max_bytes=1024),
            lambda: create_if_absent_bytes(sibling_root / "staged.bin", b"data", staging_dir=fenced_root),
            lambda: ensure_directory(fenced_root / "sub"),
            lambda: unlink_if_same_inode(existing_file, st.st_dev, st.st_ino),
            lambda: store.atomic_replace_json(existing_file, {"x": 2}, max_bytes=1024),
            lambda: check_mutation_fence(Path("/" + os.fspath(existing_file))),
        ):
            with pytest.raises(MutationFenceError, match="epoch_stale"):
                action()

    # Fence popped cleanly on exit.
    assert calls >= 10
    atomic_replace_json(existing_file, {"after": True}, max_bytes=1024)
    assert read_json_limited(existing_file, max_bytes=1024) == {"after": True}


def test_mutation_fence_wraps_errors_nests_and_cleans_up_on_exception(tmp_path: Path) -> None:
    root = tmp_path / "fenced"
    root.mkdir()
    order: list[str] = []

    outer = MutationFence(root=root, before_write=lambda: order.append("outer"))
    inner = MutationFence(root=root, before_write=lambda: order.append("inner"))

    with fenced_mutations(None):
        check_mutation_fence(root / "a.json")

    with fenced_mutations(outer):
        with fenced_mutations(inner):
            check_mutation_fence(root / "a.json")
    assert order == ["outer", "inner"]

    def raise_runtime() -> None:
        raise RuntimeError("boom")

    with fenced_mutations(MutationFence(root=root, before_write=raise_runtime)):
        with pytest.raises(MutationFenceError, match="boom") as exc_info:
            check_mutation_fence(root / "a.json")
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    with pytest.raises(ValueError, match="escape"):
        with fenced_mutations(MutationFence(root=root, before_write=lambda: (_ for _ in ()).throw(AssertionError()))):
            raise ValueError("escape")

    # No leaked fence after exception.
    atomic_replace_bytes(root / "ok.bin", b"ok")


def test_mutation_fence_blocks_writes_through_symlink_aliases_and_dotdot(tmp_path: Path) -> None:
    fenced_root = tmp_path / "fenced"
    sub = fenced_root / "sub"
    outside = tmp_path / "outside"
    sub.mkdir(parents=True)
    outside.mkdir()
    existing = fenced_root / "record.json"
    atomic_replace_json(existing, {"v": 1}, max_bytes=128)
    st = os.lstat(existing)

    alias = tmp_path / "alias"
    alias.symlink_to(fenced_root)
    sub_alias = tmp_path / "sub_alias"
    sub_alias.symlink_to(sub)
    dangling_into_fenced = tmp_path / "dangling_into_fenced"
    dangling_into_fenced.symlink_to(fenced_root / "future.bin")

    fence = MutationFence(root=fenced_root, before_write=lambda: (_ for _ in ()).throw(MutationFenceError("denied")))
    with fenced_mutations(fence):
        for action in (
            lambda: atomic_replace_advisory(alias / "record.json", b"bad"),
            lambda: atomic_replace_advisory(sub_alias / ".." / "record.json", b"bad"),
            lambda: atomic_replace_bytes(alias / "record.json", b"bad"),
            lambda: atomic_replace_bytes(sub_alias / ".." / "record.json", b"bad"),
            lambda: atomic_replace_json(alias / "record.json", {"v": 2}, max_bytes=128),
            lambda: create_if_absent_bytes(alias / "new.bin", b"bad"),
            lambda: create_if_absent_bytes(sub_alias / ".." / "new.bin", b"bad"),
            lambda: create_if_absent_json(alias / "new.json", {"x": 1}, max_bytes=128),
            lambda: create_if_absent_bytes(outside / "staged.bin", b"bad", staging_dir=alias),
            lambda: create_if_absent_bytes(outside / "staged2.bin", b"bad", staging_dir=sub_alias / ".."),
            lambda: ensure_directory(alias / "newdir"),
            lambda: ensure_directory(sub_alias / ".." / "newdir"),
            lambda: unlink_if_same_inode(alias / "record.json", st.st_dev, st.st_ino),
            lambda: unlink_if_same_inode(sub_alias / ".." / "record.json", st.st_dev, st.st_ino),
            lambda: atomic_replace_advisory(dangling_into_fenced, b"bad"),
        ):
            with pytest.raises(MutationFenceError, match="denied"):
                action()

    assert read_json_limited(existing, max_bytes=128) == {"v": 1}
    assert sorted(p.name for p in fenced_root.iterdir()) == ["record.json", "sub"]
    assert sorted(p.name for p in outside.iterdir()) == []


def test_read_only_guard_scoped_allows_reads_and_blocks_all_mutations(tmp_path: Path) -> None:
    target = tmp_path / "data.json"
    atomic_replace_json(target, {"v": 1}, max_bytes=1024)
    st = os.lstat(target)
    store = DurableStore()

    with read_only_guard("query_facade"):
        # Reads and read-only durability checks remain allowed.
        assert read_json_limited(target, max_bytes=1024) == {"v": 1}
        assert read_bytes_limited(target, max_bytes=1024) == b'{"v":1}'
        with open_directory_nofollow(tmp_path):
            pass
        fsync_directory(tmp_path)
        ensure_file_and_parent_durable(target, max_bytes=1024)

        for action in (
            lambda: atomic_replace_bytes(target, b"{}"),
            lambda: atomic_replace_json(target, {"v": 2}, max_bytes=1024),
            lambda: atomic_replace_advisory(target, b"{}"),
            lambda: create_if_absent_bytes(tmp_path / "c.bin", b"x"),
            lambda: create_if_absent_json(tmp_path / "c.json", {"x": 1}, max_bytes=1024),
            lambda: ensure_directory(tmp_path / "newdir"),
            lambda: ensure_directory(tmp_path),  # Even existing dir is blocked under read_only_guard.
            lambda: unlink_if_same_inode(target, st.st_dev, st.st_ino),
            lambda: unlink_if_same_inode(tmp_path / "missing_parent" / "x", 1, 2),
            lambda: store.create_if_absent_bytes(tmp_path / "d.bin", b"y"),
            lambda: assert_writable(target),
        ):
            with pytest.raises(ReadOnlyViolationError, match="query_facade"):
                action()

        # Scoped guard does NOT affect unrelated threads, but DOES follow copy_context().
        assert _run_in_thread(lambda: atomic_replace_bytes(tmp_path / "thread_ok.bin", b"ok")) is None
        ctx = contextvars.copy_context()
        with pytest.raises(ReadOnlyViolationError, match="query_facade"):
            ctx.run(assert_writable, target)

    atomic_replace_json(target, {"v": 3}, max_bytes=1024)
    assert read_json_limited(target, max_bytes=1024) == {"v": 3}


def test_read_only_guard_process_wide_and_token_identity_removal(tmp_path: Path) -> None:
    target = tmp_path / "file.bin"

    g1 = read_only_guard("same_reason", process_wide=True)
    g2 = read_only_guard("same_reason", process_wide=True)
    g1.__enter__()
    g2.__enter__()
    try:
        err = _run_in_thread(lambda: atomic_replace_bytes(target, b"blocked"))
        assert isinstance(err, ReadOnlyViolationError)
        err_mkdir = _run_in_thread(lambda: ensure_directory(tmp_path / "sub"))
        assert isinstance(err_mkdir, ReadOnlyViolationError)
        err_unlink = _run_in_thread(lambda: unlink_if_same_inode(target, 1, 2))
        assert isinstance(err_unlink, ReadOnlyViolationError)

        # Out-of-order exit of g1 removes only g1's token; g2 stays active.
        g1.__exit__(None, None, None)
        err_after_g1 = _run_in_thread(lambda: atomic_replace_bytes(target, b"still_blocked"))
        assert isinstance(err_after_g1, ReadOnlyViolationError)
    finally:
        g2.__exit__(None, None, None)

    # Fully lifted once both tokens exit.
    atomic_replace_bytes(target, b"ok")
    assert read_bytes_limited(target, max_bytes=64) == b"ok"

    # Also verify out-of-order token removal on ContextVar scope.
    c1 = read_only_guard("same_ctx", process_wide=False)
    c2 = read_only_guard("same_ctx", process_wide=False)
    c1.__enter__()
    c2.__enter__()
    try:
        c1.__exit__(None, None, None)
        with pytest.raises(ReadOnlyViolationError, match="same_ctx"):
            assert_writable(target)
    finally:
        c2.__exit__(None, None, None)
    assert_writable(target)


def _open_dir_ctx(path: Path) -> None:
    with open_directory_nofollow(path):
        pass


def test_forbid_root_io_guard_blocks_all_primitives_and_predicates(tmp_path: Path) -> None:
    forbidden = tmp_path / "forbidden"
    allowed = tmp_path / "forbidden2"
    forbidden.mkdir()
    allowed.mkdir()
    secret_file = forbidden / "secret.json"
    atomic_replace_json(secret_file, {"s": 1}, max_bytes=1024)
    st = os.lstat(secret_file)
    store = DurableStore()

    with pytest.raises(TypeError):
        with forbid_root_io_guard(forbidden):  # type: ignore[arg-type]
            pass
    with pytest.raises(TypeError):
        with forbid_root_io_guard(os.fspath(forbidden)):  # type: ignore[arg-type]
            pass

    batch_pre = DirectorySyncBatch()
    batch_pre.add(forbidden)

    with forbid_root_io_guard([forbidden], reason="no_shared_io"):
        # Sibling prefix outside forbidden root remains usable.
        allowed_file = allowed / "ok.json"
        atomic_replace_json(allowed_file, {"ok": 1}, max_bytes=1024)
        assert read_json_limited(allowed_file, max_bytes=1024) == {"ok": 1}

        for action in (
            lambda: read_bytes_limited(secret_file, max_bytes=1024),
            lambda: read_json_limited(secret_file, max_bytes=1024),
            lambda: _open_dir_ctx(forbidden),
            lambda: fsync_directory(forbidden),
            lambda: ensure_file_and_parent_durable(secret_file, max_bytes=1024),
            lambda: DirectorySyncBatch().add(forbidden),
            lambda: batch_pre.flush(),
            lambda: ensure_directory(forbidden / "sub"),
            lambda: create_if_absent_bytes(forbidden / "new.bin", b"x"),
            lambda: create_if_absent_json(forbidden / "new.json", {"x": 1}, max_bytes=1024),
            lambda: create_if_absent_bytes(allowed / "staged.bin", b"x", staging_dir=forbidden),
            lambda: atomic_replace_bytes(secret_file, b"{}"),
            lambda: atomic_replace_json(secret_file, {"s": 2}, max_bytes=1024),
            lambda: atomic_replace_advisory(secret_file, b"{}"),
            lambda: unlink_if_same_inode(secret_file, st.st_dev, st.st_ino),
            lambda: store.read_json_limited(secret_file, max_bytes=1024),
            lambda: check_io_boundary(Path("/" + os.fspath(secret_file))),
        ):
            with pytest.raises(IoBoundaryViolationError) as exc_info:
                action()
            assert exc_info.value.reason == "no_shared_io"

    # Predicate fallback (e.g., .qexp component) and fail-closed predicate error.
    dot_qexp = tmp_path / "proj" / ".qexp"
    dot_qexp.mkdir(parents=True)
    alias_qexp = tmp_path / "local_alias_qexp"
    os.symlink(dot_qexp, alias_qexp)

    with forbid_root_io_guard(lambda p: ".qexp" in p.parts, reason="dot_qexp_forbidden"):
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            read_bytes_limited(dot_qexp / "state.json", max_bytes=64)
        assert exc_info.value.reason == "dot_qexp_forbidden"
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            read_bytes_limited(alias_qexp / "state.json", max_bytes=64)
        assert exc_info.value.reason == "dot_qexp_forbidden"

    def broken_predicate(_: Path) -> bool:
        raise RuntimeError("predicate_boom")

    with forbid_root_io_guard(broken_predicate, reason="pred_guard"):
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            check_io_boundary(allowed / "ok.json")
        assert exc_info.value.reason == "pred_guard:predicate_error"


def test_forbid_root_io_guard_process_wide_and_token_identity_removal(tmp_path: Path) -> None:
    forbidden = tmp_path / "forbidden"
    forbidden.mkdir()
    secret = forbidden / "secret.bin"
    atomic_replace_bytes(secret, b"secret")

    g1 = forbid_root_io_guard([forbidden], reason="same", process_wide=True)
    g2 = forbid_root_io_guard([forbidden], reason="same", process_wide=True)
    g1.__enter__()
    g2.__enter__()
    try:
        for fn in (
            lambda: read_bytes_limited(secret, max_bytes=64),
            lambda: atomic_replace_bytes(secret, b"overwrite"),
            lambda: _open_dir_ctx(forbidden),
            lambda: fsync_directory(forbidden),
        ):
            err = _run_in_thread(fn)
            assert isinstance(err, IoBoundaryViolationError)

        # Out-of-order exit of g1 keeps g2 active.
        g1.__exit__(None, None, None)
        err_after_g1 = _run_in_thread(lambda: read_bytes_limited(secret, max_bytes=64))
        assert isinstance(err_after_g1, IoBoundaryViolationError)
    finally:
        g2.__exit__(None, None, None)

    assert read_bytes_limited(secret, max_bytes=64) == b"secret"

    c1 = forbid_root_io_guard([forbidden], reason="same_ctx", process_wide=False)
    c2 = forbid_root_io_guard([forbidden], reason="same_ctx", process_wide=False)
    c1.__enter__()
    c2.__enter__()
    try:
        c1.__exit__(None, None, None)
        with pytest.raises(IoBoundaryViolationError):
            check_io_boundary(secret)
    finally:
        c2.__exit__(None, None, None)
    check_io_boundary(secret)


def test_forbid_root_io_guard_zero_nfs_lstat_and_symlink_escapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = tmp_path / "forbidden_root"
    local_root = tmp_path / "local"
    local_a = local_root / "a"
    local_b = local_root / "b"
    forbidden.mkdir()
    local_a.mkdir(parents=True)
    local_b.mkdir(parents=True)

    target_file = forbidden / "target.json"
    atomic_replace_json(target_file, {"secret": True}, max_bytes=1024)

    # Single-hop absolute alias -> forbidden_root.
    alias = local_root / "alias"
    os.symlink(forbidden, alias)

    # Multi-hop relative symlink chain: local/a/link1 -> ../b/link2 -> ../../forbidden_root/target.json
    link2 = local_b / "link2"
    os.symlink(Path("..") / ".." / "forbidden_root" / "target.json", link2)
    link1 = local_a / "link1"
    os.symlink(Path("..") / "b" / "link2", link1)

    # Dangling symlink pointing into forbidden_root.
    dangling_forbidden = local_root / "dangling_forbidden"
    os.symlink(Path("..") / "forbidden_root" / "nonexistent.json", dangling_forbidden)

    # Symlink traversing forbidden_root then bouncing back with "..".
    sneaky = local_root / "sneaky"
    os.symlink(f"{forbidden}/../local/ok.json", sneaky)

    # Symlink cycle (fails closed with symlink_depth_exceeded).
    cyc_a = local_root / "cyc_a"
    cyc_b = local_root / "cyc_b"
    os.symlink(cyc_b, cyc_a)
    os.symlink(cyc_a, cyc_b)

    # Legitimate dangling symlink to a local non-forbidden missing path.
    dangling_local = local_root / "dangling_local"
    os.symlink(local_root / "missing_local.json", dangling_local)

    forbidden_st = os.lstat(forbidden)
    forbidden_parent_st = os.lstat(forbidden.parent)
    forbidden_inode = (forbidden_st.st_dev, forbidden_st.st_ino)
    forbidden_parent_inode = (forbidden_parent_st.st_dev, forbidden_parent_st.st_ino)

    stat_calls: list[tuple[str, object, tuple[int, int] | None]] = []
    real_lstat = os.lstat
    real_stat = os.stat
    real_fstat = os.fstat

    def _capture_dir_inode(kwargs: dict[str, Any]) -> tuple[int, int] | None:
        dfd = kwargs.get("dir_fd")
        if dfd is None:
            return None
        fd_st = real_fstat(dfd)
        return (fd_st.st_dev, fd_st.st_ino)

    def spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        stat_calls.append(("lstat", path, _capture_dir_inode(kwargs)))
        return real_lstat(path, *args, **kwargs)

    def spy_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        stat_calls.append(("stat", path, _capture_dir_inode(kwargs)))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", spy_lstat)
    monkeypatch.setattr(os, "stat", spy_stat)

    with forbid_root_io_guard([forbidden], reason="forbid_nfs", process_wide=True):
        # Zero lstat/stat calls during installation.
        assert stat_calls == []

        for blocked_path in (
            target_file,
            alias / "target.json",
            alias / ".." / "local" / "ok.json",
            link1,
            dangling_forbidden,
            sneaky,
            forbidden / ".." / "local" / "ok.json",
        ):
            with pytest.raises(IoBoundaryViolationError) as exc_info:
                read_bytes_limited(blocked_path, max_bytes=1024)
            assert exc_info.value.reason == "forbid_nfs"

        # Symlink cycle fails closed.
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            read_bytes_limited(cyc_a, max_bytes=1024)
        assert exc_info.value.reason == "forbid_nfs:symlink_depth_exceeded"

        # Zero lstat/stat calls ever touched forbidden_root or any path beneath it.
        forbidden_hits = [
            (op, p)
            for op, p, dir_inode in stat_calls
            if _is_at_or_under(
                p,
                forbidden,
                dir_inode=dir_inode,
                root_inode=forbidden_inode,
                root_parent_inode=forbidden_parent_inode,
            )
        ]
        assert forbidden_hits == []

        # Local non-forbidden dangling symlink is not falsely rejected as a boundary violation.
        check_io_boundary(dangling_local)


def test_forbid_root_io_guard_enforces_descriptor_relative_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = tmp_path / "forbidden"
    allowed = tmp_path / "allowed"
    forbidden.mkdir()
    allowed.mkdir()
    atomic_replace_json(forbidden / "secret.json", {"secret": True}, max_bytes=128)
    atomic_replace_json(allowed / "blocked.json", {"blocked": True}, max_bytes=128)
    sym_to_forbidden = allowed / "sym_secret.json"
    sym_to_forbidden.symlink_to(forbidden / "secret.json")

    real_open = os.open
    real_fstat = os.fstat
    real_lstat = os.lstat
    opened_names: list[bytes] = []
    fstat_fds: list[int] = []
    child_lstats: list[tuple[int, bytes]] = []

    def spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if kwargs.get("dir_fd") is not None:
            opened_names.append(os.fsencode(os.fspath(path)))
        return real_open(path, flags, *args, **kwargs)

    def spy_fstat(fd: int) -> os.stat_result:
        fstat_fds.append(fd)
        return real_fstat(fd)

    def spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        dfd = kwargs.get("dir_fd")
        if dfd is not None:
            child_lstats.append((dfd, os.fsencode(os.fspath(path))))
        return real_lstat(path, *args, **kwargs)

    # Pre-opened verified dir_fd becomes forbidden once guard is installed: 0 fstat/lstat/open.
    with open_directory_nofollow(forbidden) as preopened_fd:
        monkeypatch.setattr(os, "open", spy_open)
        monkeypatch.setattr(os, "fstat", spy_fstat)
        monkeypatch.setattr(os, "lstat", spy_lstat)
        with forbid_root_io_guard([forbidden], reason="no_fd_read", process_wide=True):
            for fn in (
                lambda: read_bytes_limited_at(preopened_fd, "secret.json", max_bytes=128),
                lambda: read_json_limited_at(preopened_fd, "secret.json", max_bytes=128),
            ):
                with pytest.raises(IoBoundaryViolationError) as exc_info:
                    fn()
                assert exc_info.value.reason == "no_fd_read"
            err = _run_in_thread(lambda: read_json_limited_at(preopened_fd, "secret.json", max_bytes=128))
            assert isinstance(err, IoBoundaryViolationError)
        monkeypatch.setattr(os, "open", real_open)
        monkeypatch.setattr(os, "fstat", real_fstat)
        monkeypatch.setattr(os, "lstat", real_lstat)
    assert fstat_fds == []
    assert child_lstats == []
    assert b"secret.json" not in opened_names

    # Externally supplied raw dir_fd fails closed with 0 fstat/lstat/open.
    raw_fd = real_open(os.fspath(allowed), os.O_RDONLY | os.O_DIRECTORY)
    try:
        monkeypatch.setattr(os, "open", spy_open)
        monkeypatch.setattr(os, "fstat", spy_fstat)
        monkeypatch.setattr(os, "lstat", spy_lstat)
        with forbid_root_io_guard([forbidden], reason="no_ext_fd"):
            for fn in (
                lambda: read_bytes_limited_at(raw_fd, "blocked.json", max_bytes=128),
                lambda: read_json_limited_at(raw_fd, "blocked.json", max_bytes=128),
            ):
                with pytest.raises(IoBoundaryViolationError) as exc_info:
                    fn()
                assert exc_info.value.reason == "unverified_dir_fd_under_io_boundary"
        monkeypatch.setattr(os, "open", real_open)
        monkeypatch.setattr(os, "fstat", real_fstat)
        monkeypatch.setattr(os, "lstat", real_lstat)
    finally:
        os.close(raw_fd)
    assert fstat_fds == []
    assert child_lstats == []
    assert b"blocked.json" not in opened_names

    # Forbidden child and symlink-to-forbidden inside an allowed verified dir_fd.
    with open_directory_nofollow(allowed) as allowed_fd:
        monkeypatch.setattr(os, "open", spy_open)
        monkeypatch.setattr(os, "fstat", spy_fstat)
        monkeypatch.setattr(os, "lstat", spy_lstat)
        with forbid_root_io_guard(lambda p: p.name == "blocked.json", reason="pred_child"):
            with pytest.raises(IoBoundaryViolationError, match="pred_child"):
                read_json_limited_at(allowed_fd, "blocked.json", max_bytes=128)
        assert fstat_fds == []
        assert child_lstats == []
        with forbid_root_io_guard([forbidden], reason="sym_child"):
            with pytest.raises(IoBoundaryViolationError, match="sym_child"):
                read_bytes_limited_at(allowed_fd, "sym_secret.json", max_bytes=128)
        monkeypatch.setattr(os, "open", real_open)
        monkeypatch.setattr(os, "fstat", real_fstat)
        monkeypatch.setattr(os, "lstat", real_lstat)
    assert b"blocked.json" not in opened_names
    assert b"sym_secret.json" not in opened_names

    # Renamed allowed directory moved beneath forbidden root (with and without recreated old pathname).
    movable = tmp_path / "movable"
    movable.mkdir()
    atomic_replace_json(movable / "f.json", {}, max_bytes=64)
    with open_directory_nofollow(movable) as movable_fd:
        os.rename(movable, forbidden / "moved")
        # Without recreating old pathname:
        child_lstats.clear()
        opened_names.clear()
        monkeypatch.setattr(os, "open", spy_open)
        monkeypatch.setattr(os, "lstat", spy_lstat)
        with forbid_root_io_guard([forbidden], reason="moved_guard"):
            for fn in (
                lambda: read_bytes_limited_at(movable_fd, "f.json", max_bytes=64),
                lambda: read_json_limited_at(movable_fd, "f.json", max_bytes=64),
            ):
                with pytest.raises(IoBoundaryViolationError) as exc_info:
                    fn()
                assert exc_info.value.reason == "moved_guard:dir_fd_provenance_changed"
            # With a fresh directory recreated at the old pathname:
            movable.mkdir()
            for fn in (
                lambda: read_bytes_limited_at(movable_fd, "f.json", max_bytes=64),
                lambda: read_json_limited_at(movable_fd, "f.json", max_bytes=64),
            ):
                with pytest.raises(IoBoundaryViolationError) as exc_info:
                    fn()
                assert exc_info.value.reason == "moved_guard:dir_fd_provenance_changed"
        monkeypatch.setattr(os, "open", real_open)
        monkeypatch.setattr(os, "lstat", real_lstat)
    assert (movable_fd, b"f.json") not in child_lstats
    assert b"f.json" not in opened_names


def test_pinned_parent_relocation_blocked_under_guard_and_fence(tmp_path: Path) -> None:
    dir_d = tmp_path / "D"
    dir_d.mkdir()

    def _run_relocation_case(
        case_name: str,
        *,
        use_guard: bool,
        use_fence: bool,
        recreate_a: bool,
        expected_exc: type[BaseException],
    ) -> None:
        dir_a = tmp_path / f"A_{case_name}"
        moved = dir_d / f"moved_{case_name}"
        dir_a.mkdir()
        target = dir_a / "f"

        def _relocate(_st: os.stat_result) -> None:
            os.rename(dir_a, moved)
            if recreate_a:
                dir_a.mkdir()

        def _execute() -> None:
            atomic_replace_bytes(target, b"new", before_replace=_relocate)

        with pytest.raises(expected_exc):
            if use_guard and use_fence:
                with (
                    forbid_root_io_guard([dir_d], reason="ban_d", process_wide=True),
                    fenced_mutations(
                        MutationFence(
                            root=dir_d,
                            before_write=lambda: (_ for _ in ()).throw(MutationFenceError("fence_d")),
                        )
                    ),
                ):
                    _execute()
            elif use_guard:
                with forbid_root_io_guard([dir_d], reason="ban_d", process_wide=True):
                    _execute()
            else:
                with fenced_mutations(
                    MutationFence(
                        root=dir_d,
                        before_write=lambda: (_ for _ in ()).throw(MutationFenceError("fence_d")),
                    )
                ):
                    _execute()

        assert not (moved / "f").exists()
        assert not target.exists()

    _run_relocation_case(
        "guard_only", use_guard=True, use_fence=False, recreate_a=True, expected_exc=IoBoundaryViolationError
    )
    _run_relocation_case(
        "guard_no_recreate", use_guard=True, use_fence=False, recreate_a=False, expected_exc=IoBoundaryViolationError
    )
    _run_relocation_case(
        "fence_only", use_guard=False, use_fence=True, recreate_a=True, expected_exc=MutationFenceError
    )
    _run_relocation_case("both", use_guard=True, use_fence=True, recreate_a=True, expected_exc=IoBoundaryViolationError)


def test_forbid_root_io_guard_normalizes_surrogateescape_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonical_dir = tmp_path / "é"
    canonical_dir.mkdir()
    secret = canonical_dir / "secret.bin"
    secret.write_bytes(b"top-secret")
    alt_dir = Path(os.fspath(tmp_path) + "/\udcc3\udca9")
    alias = tmp_path / "alias_alt"
    os.symlink(os.fsencode(alt_dir), os.fsencode(alias))

    canon_st = os.lstat(canonical_dir)
    parent_st = os.lstat(tmp_path)
    canon_inode = (canon_st.st_dev, canon_st.st_ino)
    parent_inode = (parent_st.st_dev, parent_st.st_ino)

    meta_hits: list[tuple[str, object]] = []
    real_lstat = os.lstat
    real_stat = os.stat
    real_fstat = os.fstat

    def _record_meta(op: str, path: Any, kwargs: dict[str, Any]) -> None:
        dfd = kwargs.get("dir_fd")
        dir_inode = None if dfd is None else ((fd_st := real_fstat(dfd)).st_dev, fd_st.st_ino)
        if _is_at_or_under(
            path,
            canonical_dir,
            dir_inode=dir_inode,
            root_inode=canon_inode,
            root_parent_inode=parent_inode,
        ):
            meta_hits.append((op, path))

    monkeypatch.setattr(os, "lstat", lambda p, *a, **kw: (_record_meta("lstat", p, kw), real_lstat(p, *a, **kw))[1])
    monkeypatch.setattr(os, "stat", lambda p, *a, **kw: (_record_meta("stat", p, kw), real_stat(p, *a, **kw))[1])

    with forbid_root_io_guard([canonical_dir], reason="utf8_bytes"):
        for blocked in (alt_dir / "secret.bin", alias / "secret.bin"):
            with pytest.raises(IoBoundaryViolationError) as exc_info:
                read_bytes_limited(blocked, max_bytes=64)
            assert exc_info.value.reason == "utf8_bytes"
    assert meta_hits == []

    # Reverse direction: guard registered with surrogateescape blocks canonical spelling.
    with forbid_root_io_guard([alt_dir], reason="alt_guard"):
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            read_bytes_limited(secret, max_bytes=64)
        assert exc_info.value.reason == "alt_guard"
    assert meta_hits == []


def test_forbid_root_io_guard_anchored_descent_defeats_ancestor_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = tmp_path / "forbidden"
    forbidden.mkdir()
    atomic_replace_bytes(forbidden / "target.bin", b"secret-from-forbidden")

    # Case 1: swap ancestor to symlink -> forbidden between lstat and open.
    mid = tmp_path / "mid"
    mid_moved = tmp_path / "mid_moved"
    mid.mkdir()
    (mid / "target.bin").write_bytes(b"local-data")
    real_lstat = os.lstat
    real_fstat = os.fstat
    swapped = False

    def _swap_after_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        nonlocal swapped
        st = real_lstat(path, *args, **kwargs)
        dfd = kwargs.get("dir_fd")
        if not swapped and dfd is not None and os.fsencode(path) == b"mid":
            parent_st = real_fstat(dfd)
            tmp_st = real_lstat(tmp_path)
            if (parent_st.st_dev, parent_st.st_ino) == (tmp_st.st_dev, tmp_st.st_ino):
                swapped = True
                os.rename(mid, mid_moved)
                os.symlink(forbidden, mid)
        return st

    monkeypatch.setattr(os, "lstat", _swap_after_lstat)
    with forbid_root_io_guard([forbidden], reason="swap_guard"):
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            read_bytes_limited(mid / "target.bin", max_bytes=64)
        assert exc_info.value.reason.startswith("swap_guard:stat_failed:")
    assert swapped
    monkeypatch.setattr(os, "lstat", real_lstat)

    # Case 2: swap ancestor after parent_fd is opened and before final os.open of leaf.
    mid2 = tmp_path / "mid2"
    mid2_moved = tmp_path / "mid2_moved"
    mid2.mkdir()
    (mid2 / "target.bin").write_bytes(b"local-data-2")
    mid2_st = os.lstat(mid2)
    real_open = os.open
    swapped2 = False

    def _swap_before_leaf_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal swapped2
        dfd = kwargs.get("dir_fd")
        if not swapped2 and dfd is not None and os.fsencode(path) == b"target.bin":
            fd_st = real_fstat(dfd)
            if (fd_st.st_dev, fd_st.st_ino) == (mid2_st.st_dev, mid2_st.st_ino):
                swapped2 = True
                os.rename(mid2, mid2_moved)
                os.symlink(forbidden, mid2)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _swap_before_leaf_open)
    with forbid_root_io_guard([forbidden], reason="swap_guard"):
        assert read_bytes_limited(mid2 / "target.bin", max_bytes=64) == b"local-data-2"
    assert swapped2


def test_forbid_root_io_guard_blocks_generated_tmp_predicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "doc.json"
    target.write_bytes(b'{"v":1}')
    real_open = os.open
    tmp_opens: list[bytes] = []

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        raw = os.fsencode(os.fspath(path))
        if raw.endswith(b".tmp"):
            tmp_opens.append(raw)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _spy_open)

    with forbid_root_io_guard(lambda p: p.suffix == ".tmp", reason="no_tmp"):
        for action in (
            lambda: create_if_absent_bytes(tmp_path / "new.bin", b"x"),
            lambda: create_if_absent_json(tmp_path / "new.json", {"x": 1}, max_bytes=64),
            lambda: atomic_replace_bytes(target, b'{"v":2}'),
            lambda: atomic_replace_advisory(target, b'{"v":2}'),
        ):
            with pytest.raises(IoBoundaryViolationError) as exc_info:
                action()
            assert exc_info.value.reason == "no_tmp"
    assert tmp_opens == []

    def _boom_on_tmp(p: Path) -> bool:
        if p.suffix == ".tmp":
            raise RuntimeError("tmp predicate failure")
        return False

    with forbid_root_io_guard(_boom_on_tmp, reason="pred_tmp"):
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            create_if_absent_bytes(tmp_path / "new2.bin", b"x")
        assert exc_info.value.reason == "pred_tmp:predicate_error"
    assert tmp_opens == []


def test_forbid_root_io_guard_fails_closed_on_unreadable_local_dir_and_guard_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = tmp_path / "forbidden"
    local = tmp_path / "local"
    unreadable = local / "unreadable"
    forbidden.mkdir()
    unreadable.mkdir(parents=True)
    local_st = os.lstat(local)
    local_inode = (local_st.st_dev, local_st.st_ino)

    real_lstat = os.lstat
    real_fstat = os.fstat
    real_open = os.open

    def deny_unreadable(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        dfd = kwargs.get("dir_fd")
        if dfd is not None:
            fd_st = real_fstat(dfd)
            if (fd_st.st_dev, fd_st.st_ino) == local_inode and os.fsencode(path) == b"unreadable":
                raise PermissionError(errno.EACCES, "permission denied", path)
        elif _norm_abs_bytes(path) == _norm_abs_bytes(unreadable):
            raise PermissionError(errno.EACCES, "permission denied", path)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", deny_unreadable)

    fence_called = False

    def fence_cb() -> None:
        nonlocal fence_called
        fence_called = True
        raise MutationFenceError("fence_hit")

    with (
        forbid_root_io_guard([forbidden], reason="boundary_first"),
        read_only_guard("ro_second"),
        fenced_mutations(MutationFence(root=tmp_path, before_write=fence_cb)),
    ):
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            read_bytes_limited(unreadable / "file.json", max_bytes=64)
        assert exc_info.value.reason == f"boundary_first:stat_failed:{errno.EACCES}"

        # Guard order: boundary -> read_only -> mutation_fence.
        with pytest.raises(IoBoundaryViolationError, match="boundary_first"):
            atomic_replace_bytes(forbidden / "x.bin", b"1")
        assert not fence_called

        with pytest.raises(ReadOnlyViolationError, match="ro_second"):
            atomic_replace_bytes(local / "x.bin", b"1")
        assert not fence_called

    # Also verify os.open EACCES during non-following descent fails closed under guard.
    monkeypatch.setattr(os, "lstat", real_lstat)

    def deny_unreadable_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        dfd = kwargs.get("dir_fd")
        if dfd is not None:
            fd_st = real_fstat(dfd)
            if (fd_st.st_dev, fd_st.st_ino) == local_inode and os.fsencode(path) == b"unreadable":
                raise PermissionError(errno.EACCES, "permission denied", path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny_unreadable_open)
    with forbid_root_io_guard([forbidden], reason="open_boundary"):
        with pytest.raises(IoBoundaryViolationError) as exc_info:
            with open_directory_nofollow(unreadable):
                pass
        assert exc_info.value.reason == f"open_boundary:stat_failed:{errno.EACCES}"
