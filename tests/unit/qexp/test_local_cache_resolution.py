"""Unit tests for local-FS detection, unified cache resolution, and UNSET identity."""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import init_shared_root, manifest, submission_contracts, submit
from qqtools.plugins.qexp.cli import completion
from qqtools.plugins.qexp.infrastructure import cache_path
from qqtools.plugins.qexp.runtime.observation import local_cache, projection


def _mountinfo(*entries: tuple[str, str, str]) -> str:
    """Build synthetic `/proc/self/mountinfo` text from `(mount_point, fstype, optional)` triples."""
    lines: list[str] = []
    for idx, (mount_point, fstype, optional) in enumerate(entries, start=1):
        opt = f" {optional}" if optional else ""
        lines.append(f"{idx} 0 8:{idx} / {mount_point} rw,relatime{opt} - {fstype} /dev/sda{idx} rw")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "fstype",
    ["tmpfs", "ext4", "ext3", "ext2", "xfs", "btrfs", "zfs", "f2fs", "overlay", "ramfs"],
)
def test_is_local_fs_allows_all_whitelisted_types(fstype: str) -> None:
    text = _mountinfo(("/", fstype, "shared:1"))
    assert cache_path.is_local_fs("/work/cache", mountinfo_text=text) is True
    assert local_cache.is_local_fs("/work/cache", mountinfo_text=text) is True


@pytest.mark.parametrize(
    "fstype",
    ["nfs", "nfs4", "lustre", "hcufs", "gpfs", "ceph", "cifs", "fuse.sshfs", "fuse.alluxio-fuse", "autofs", "mystery"],
)
def test_is_local_fs_rejects_network_and_unknown_types(fstype: str) -> None:
    text = _mountinfo(("/", "ext4", ""), ("/mnt/shared", fstype, "master:2"))
    assert cache_path.is_local_fs("/mnt/shared/user/rt", mountinfo_text=text) is False


def test_is_local_fs_parses_variable_optional_fields_and_octal_escapes() -> None:
    text = (
        "10 1 0:1 / / rw,relatime - ext4 /dev/sda1 rw\n"
        "11 10 0:2 / /mnt/local\\040space\\011tab rw,relatime shared:1 master:2 propagate_from:3 - xfs /dev/sdb1 rw\n"
        "12 10 0:3 / /mnt/net\\040share\\134dir rw,relatime - nfs4 server:/exp rw\n"
        "malformed line without separator\n"
        "13 10 0:4 / - ext4\n"
    )
    assert cache_path.is_local_fs("/mnt/local space\ttab/cache", mountinfo_text=text) is True
    assert cache_path.is_local_fs("/mnt/net share\\dir/cache", mountinfo_text=text) is False


def test_is_local_fs_matches_by_path_components_and_stacked_last_mount() -> None:
    text = _mountinfo(
        ("/", "nfs4", ""),
        ("/home", "ext4", ""),
        ("/home2", "lustre", ""),
        ("/mnt/stacked", "ext4", ""),
        ("/mnt/stacked", "nfs", "shared:9"),
        ("/mnt/stacked2", "nfs", ""),
        ("/mnt/stacked2", "tmpfs", ""),
    )
    # /home must NOT prefix-match /home2
    assert cache_path.is_local_fs("/home/alice/.qexp", mountinfo_text=text) is True
    assert cache_path.is_local_fs("/home2/alice/.qexp", mountinfo_text=text) is False
    # Stacked mounts at identical mountpoint pick the last entry
    assert cache_path.is_local_fs("/mnt/stacked/sub", mountinfo_text=text) is False
    assert cache_path.is_local_fs("/mnt/stacked2/sub", mountinfo_text=text) is True


def test_is_local_fs_handles_unreadable_mountinfo_and_btrfs_without_st_dev(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cache_path, "_MOUNTINFO_PATH", tmp_path / "missing_mountinfo")
    assert cache_path.is_local_fs(tmp_path) is False

    # Never rely on stat().st_dev (e.g., btrfs subvolumes have distinct anonymous st_dev)
    def forbid_stat(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("is_local_fs must not inspect st_dev via os.stat/Path.stat")

    monkeypatch.setattr(os, "stat", forbid_stat)
    monkeypatch.setattr(Path, "stat", forbid_stat)
    text = _mountinfo(("/", "btrfs", ""))
    assert cache_path.is_local_fs("/subvol/a/b", mountinfo_text=text) is True


def test_is_local_fs_resolves_existing_ancestor_symlink_without_mkdir(tmp_path: Path) -> None:
    nfs_target = tmp_path / "nfs_real"
    nfs_target.mkdir()
    link_dir = tmp_path / "link_home"
    link_dir.symlink_to(nfs_target)
    candidate = link_dir / "does_not_exist" / "nested"

    text = _mountinfo(("/", "ext4", ""), (str(nfs_target.resolve()), "nfs4", ""))
    assert cache_path.is_local_fs(candidate, mountinfo_text=text) is False
    assert not (nfs_target / "does_not_exist").exists()


def test_writable_resolver_mkdir_precedes_is_local_fs_for_autofs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    rt = tmp_path / "auto_rt"
    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp", runtime_root=rt)

    real_mkdir = Path.mkdir
    real_is_local = cache_path.is_local_fs

    def spy_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        if self == rt:
            events.append("mkdir")
        return real_mkdir(self, *args, **kwargs)

    def spy_is_local(path: object, *args: object, **kwargs: object) -> bool:
        if Path(path) == rt:
            events.append("is_local_fs")
        return real_is_local(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", spy_mkdir)
    monkeypatch.setattr(cache_path, "is_local_fs", spy_is_local)
    text = _mountinfo(("/", "ext4", ""))
    resolved = cache_path.resolve_cache_db_path(cfg, mountinfo_text=text)
    assert resolved is not None
    assert events[:2] == ["mkdir", "is_local_fs"]


def test_fallback_order_cache_root_xdg_and_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nfs_rt = tmp_path / "nfs_rt"
    local_cr = tmp_path / "local_cr"
    local_xdg = tmp_path / "local_xdg"
    local_xdg.mkdir(mode=0o700)
    local_xdg.chmod(0o700)

    cfg = SimpleNamespace(shared_root=tmp_path / ".qexp", runtime_root=nfs_rt)
    mountinfo = _mountinfo(
        ("/", "ext4", ""),
        (str(nfs_rt.resolve()), "hcufs", ""),
        ("/tmp", "tmpfs", ""),
    )

    # 1. Explicit QEXP_CACHE_ROOT wins over XDG_RUNTIME_DIR and /tmp when runtime_root is non-local
    monkeypatch.setenv("QEXP_CACHE_ROOT", str(local_cr))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(local_xdg))
    fake_tmp = tmp_path / "fake_tmp"
    fake_tmp.mkdir()
    monkeypatch.setattr(cache_path, "_TMP_ROOT", fake_tmp)
    mountinfo = _mountinfo(
        ("/", "nfs4", ""),
        (str(local_cr.resolve()), "ext4", ""),
        (str(local_xdg.resolve()), "tmpfs", ""),
        (str(fake_tmp.resolve()), "tmpfs", ""),
    )

    p1 = cache_path.resolve_cache_db_path(cfg, mountinfo_text=mountinfo)
    assert p1 is not None and p1.parent == local_cr.resolve() / "observation-cache"

    # 2. If cache_root is non-local or unset, valid XDG_RUNTIME_DIR (uid + 0o700 + local) wins over /tmp
    monkeypatch.delenv("QEXP_CACHE_ROOT")
    p2 = cache_path.resolve_cache_db_path(cfg, mountinfo_text=mountinfo)
    assert p2 is not None and p2.parent == local_xdg.resolve() / "qqtools-qexp" / "observation-cache"

    # 3. XDG_RUNTIME_DIR with wrong mode (0o755) is rejected (and never chmod'd!) -> falls back to /tmp
    local_xdg.chmod(0o755)
    p3 = cache_path.resolve_cache_db_path(cfg, mountinfo_text=mountinfo)
    assert stat.S_IMODE(local_xdg.stat().st_mode) == 0o755
    assert p3 is not None and p3.parent == fake_tmp.resolve() / f"qqtools-qexp-{os.getuid()}" / "observation-cache"

    # 4. XDG_RUNTIME_DIR owned by another uid is rejected -> falls back to /tmp
    local_xdg.chmod(0o700)
    resolved_xdg = local_xdg.resolve()
    real_lstat = os.lstat

    def fake_lstat(path: os.PathLike[str] | str, *args: object, **kwargs: object) -> os.stat_result:
        res = real_lstat(path, *args, **kwargs)
        if Path(path) == resolved_xdg:
            return os.stat_result(
                (res.st_mode, res.st_ino, res.st_dev, res.st_nlink, os.getuid() + 1, res.st_gid, res.st_size, 0, 0, 0)
            )
        return res

    monkeypatch.setattr(os, "lstat", fake_lstat)
    p4 = cache_path.resolve_cache_db_path(cfg, mountinfo_text=mountinfo)
    assert p4 is not None and p4.parent == fake_tmp.resolve() / f"qqtools-qexp-{os.getuid()}" / "observation-cache"


def test_all_network_fs_falls_back_to_memory_with_diagnostic_and_no_delete_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "nfs_rt")
    epoch = projection.read_state(cfg)["generation"]
    submit(cfg, ["echo", "mem"], task_id="memtask00001", name="mem-job", group="g1")

    monkeypatch.delenv("QEXP_CACHE_ROOT", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    all_nfs_mountinfo = _mountinfo(("/", "nfs4", ""), ("/tmp", "lustre", ""))

    assert cache_path.resolve_cache_db_path(cfg, mountinfo_text=all_nfs_mountinfo) is None

    with caplog.at_level(logging.WARNING, logger=local_cache.__name__):
        with local_cache.LocalObservationCache(cfg, mountinfo_text=all_nfs_mountinfo) as cache:
            assert cache.db_path is None
            cache.sync(epoch)
            assert cache.phase_counts()["queued"] == 1
            assert cache.query_candidates(name="mem-job")[0] == ("memtask00001",)

    assert any(":memory:" in rec.message and "cache_root" in rec.message for rec in caplog.records)
    assert not (cfg.runtime_root / "observation-cache").exists()


def test_observation_cache_subdir_enforces_0700_without_chmodding_runtime_root(tmp_path: Path) -> None:
    rt = tmp_path / "rt_0755"
    rt.mkdir(mode=0o755)
    rt.chmod(0o755)
    obs_dir = rt / "observation-cache"
    obs_dir.mkdir(mode=0o755)
    obs_dir.chmod(0o755)

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=rt)
    text = _mountinfo(("/", "ext4", ""))
    with local_cache.LocalObservationCache(cfg, mountinfo_text=text) as cache:
        assert cache.db_path is not None
        assert cache.db_path.parent == obs_dir.resolve()

    # runtime_root stays 0o755; observation-cache is tightened to 0o700
    assert stat.S_IMODE(rt.stat().st_mode) == 0o755
    assert stat.S_IMODE(obs_dir.stat().st_mode) == 0o700


def test_corrupt_db_is_not_unlinked_and_legacy_nfs_cache_is_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    rt = tmp_path / "rt"
    cr = tmp_path / "backup_cr"
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=rt)
    pid = cache_path._project_id_from_shared_root(cfg.shared_root)

    obs_dir = rt / "observation-cache"
    obs_dir.mkdir(parents=True, mode=0o700)
    corrupt_db = obs_dir / f"{pid}.sqlite3"
    corrupt_db.write_bytes(b"not a valid sqlite database")

    monkeypatch.setenv("QEXP_CACHE_ROOT", str(cr))
    local_mountinfo = _mountinfo(("/", "ext4", ""))
    with caplog.at_level(logging.WARNING, logger=local_cache.__name__):
        with local_cache.LocalObservationCache(cfg, mountinfo_text=local_mountinfo) as cache:
            assert cache.db_path == cr.resolve() / "observation-cache" / f"{pid}.sqlite3"
    assert corrupt_db.exists()
    assert corrupt_db.read_bytes() == b"not a valid sqlite database"
    assert any(str(corrupt_db) in rec.message for rec in caplog.records)

    # Legacy file on non-local runtime_root is never deleted when falling back
    nfs_mountinfo = _mountinfo(("/", "ext4", ""), (str(rt.resolve()), "nfs", ""))
    with local_cache.LocalObservationCache(cfg, mountinfo_text=nfs_mountinfo) as cache2:
        assert cache2.db_path == cr.resolve() / "observation-cache" / f"{pid}.sqlite3"
    assert corrupt_db.exists()


def test_completion_uses_unified_resolver_readonly_without_mkdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    machine_rt = tmp_path / "machine_rt"
    cfg = init_shared_root(proj_dir / ".qexp", "gpu-1", runtime_root=tmp_path / "init_rt")
    pid = cache_path._project_id_from_shared_root(cfg.shared_root)

    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("QEXP_CACHE_ROOT", raising=False)
    monkeypatch.setattr(cache_path, "_TMP_ROOT", tmp_path / "fake_tmp")
    local_mountinfo = _mountinfo(("/", "ext4", ""))
    mountinfo_file = tmp_path / "mountinfo"
    mountinfo_file.write_text(local_mountinfo, encoding="utf-8")
    monkeypatch.setattr(cache_path, "_MOUNTINFO_PATH", mountinfo_file)

    # Populate observation cache in machine_rt/projects/<pid>/observation-cache/<pid>.sqlite3
    project_local_rt = machine_rt / "projects" / pid
    project_cfg = SimpleNamespace(shared_root=cfg.shared_root, runtime_root=project_local_rt)
    with local_cache.LocalObservationCache(project_cfg, mountinfo_text=local_mountinfo) as cache:
        cache._conn.execute(
            "INSERT INTO task_obs(task_id, name, phase, phase_changed_at, created_at, deleted) "
            "VALUES('cached000001', 'from-local-rt', 'running', '2026-12-11T00:00:00Z', '2026-12-11T00:00:00Z', 0)"
        )

    # Read-only completion must find that cache without calling mkdir
    def forbid_mkdir(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("completion must never call mkdir")

    monkeypatch.setattr(Path, "mkdir", forbid_mkdir)
    monkeypatch.setattr(os, "mkdir", forbid_mkdir)

    items = completion._read_recent_tasks(
        cfg.shared_root,
        deadline=1e12,
        machine_runtime_root=machine_rt,
    )
    assert items == [("cached000001", "from-local-rt · running")]


def test_local_runtime_root_skips_fallback_mkdir_and_mountinfo_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = tmp_path / "local_rt"
    xdg = tmp_path / "xdg_dir"
    xdg.mkdir(mode=0o700)
    xdg.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg))
    monkeypatch.setenv("QEXP_CACHE_ROOT", str(tmp_path / "unused_cr"))

    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=rt)
    mountinfo = _mountinfo(("/", "ext4", ""))
    mkdir_targets: list[Path] = []
    real_mkdir = Path.mkdir
    real_os_mkdir = os.mkdir

    def spy_path_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        mkdir_targets.append(self)
        return real_mkdir(self, *args, **kwargs)

    def spy_os_mkdir(path: os.PathLike[str] | str, *args: object, **kwargs: object) -> None:
        mkdir_targets.append(Path(path))
        return real_os_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", spy_path_mkdir)
    monkeypatch.setattr(os, "mkdir", spy_os_mkdir)

    with local_cache.LocalObservationCache(cfg, mountinfo_text=mountinfo) as cache:
        assert (
            cache.db_path
            == rt.resolve()
            / "observation-cache"
            / f"{cache_path._project_id_from_shared_root(cfg.shared_root)}.sqlite3"
        )

    assert not (xdg / "qqtools-qexp").exists()
    assert not (tmp_path / "unused_cr").exists()
    assert all(target.is_relative_to(rt) or target.is_relative_to(rt.resolve()) for target in mkdir_targets)


def test_corrupt_db_closes_sqlite_connection_without_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    closed_flags: list[bool] = []
    real_connect = sqlite3.connect

    class _TrackingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def close(self) -> None:
            closed_flags.append(True)
            self._inner.close()

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    monkeypatch.setattr(local_cache.sqlite3, "connect", lambda *a, **kw: _TrackingConn(real_connect(*a, **kw)))
    bad_db = tmp_path / "bad.sqlite3"
    bad_db.write_bytes(b"corrupt")
    with pytest.raises(sqlite3.DatabaseError):
        local_cache._connect(bad_db)
    assert closed_flags == [True]


def test_completion_falls_through_missing_local_runtime_cache_to_symlinked_cache_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    machine_rt = tmp_path / "local_machine_rt"
    machine_rt.mkdir()
    real_cr = tmp_path / "real_cache_root"
    real_cr.mkdir()
    link_cr = tmp_path / "symlink_cache_root"
    link_cr.symlink_to(real_cr)

    cfg = init_shared_root(proj_dir / ".qexp", "gpu-1", runtime_root=tmp_path / "init_rt")

    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(cache_path, "_TMP_ROOT", tmp_path / "fake_tmp")
    local_mountinfo = _mountinfo(("/", "ext4", ""))
    mountinfo_file = tmp_path / "mountinfo"
    mountinfo_file.write_text(local_mountinfo, encoding="utf-8")
    monkeypatch.setattr(cache_path, "_MOUNTINFO_PATH", mountinfo_file)

    # Populate cache only in symlinked cache_root while local machine_rt has no cache file yet
    fallback_cfg = SimpleNamespace(shared_root=cfg.shared_root, runtime_root=None, cache_root=link_cr)
    with local_cache.LocalObservationCache(fallback_cfg, mountinfo_text=local_mountinfo) as cache:
        cache._conn.execute(
            "INSERT INTO task_obs(task_id, name, phase, phase_changed_at, created_at, deleted) "
            "VALUES('fall00000001', 'from-symlink-cr', 'queued', '2026-12-11T00:00:00Z', '2026-12-11T00:00:00Z', 0)"
        )

    monkeypatch.setenv("QEXP_CACHE_ROOT", str(link_cr))

    def forbid_mkdir(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("completion must never call mkdir")

    monkeypatch.setattr(Path, "mkdir", forbid_mkdir)
    monkeypatch.setattr(os, "mkdir", forbid_mkdir)

    items = completion._read_recent_tasks(
        cfg.shared_root,
        deadline=1e12,
        machine_runtime_root=machine_rt,
    )
    assert items == [("fall00000001", "from-symlink-cr · queued")]


def test_unset_identity_preserved_across_manifest_reexport() -> None:
    assert manifest.UNSET is submission_contracts.UNSET
