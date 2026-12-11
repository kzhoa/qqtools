from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import conftest


def _case_directory_generator(nodeid: str, name: str) -> Generator[Path, None, None]:
    request = SimpleNamespace(node=SimpleNamespace(nodeid=nodeid, name=name))
    return conftest.tmp_path.__wrapped__(request)


def test_test_tmp_base_prefers_usable_system_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    system_root = tmp_path / "system-tmp"
    fallback_root = tmp_path / "repository-tmp"
    monkeypatch.setattr(conftest, "_is_usable_temp_root", lambda root: root == system_root)

    selected = conftest._select_test_tmp_base(system_root, fallback_root)

    assert selected == system_root
    assert not fallback_root.exists()


def test_test_tmp_base_falls_back_when_system_root_is_unusable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    system_root = tmp_path / "system-tmp"
    fallback_root = tmp_path / "repository-tmp"
    monkeypatch.setattr(conftest, "_is_usable_temp_root", lambda root: root == fallback_root)

    selected = conftest._select_test_tmp_base(system_root, fallback_root)

    assert selected == fallback_root


def test_test_tmp_base_falls_back_when_system_root_cannot_bind_unix_sockets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system_root = tmp_path / "system-tmp"
    fallback_root = tmp_path / "repository-tmp"
    original_socket = conftest.socket.socket

    class SocketWithoutSystemRootAccess:
        def __init__(self, *args, **kwargs) -> None:
            self._socket = original_socket(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            self._socket.close()

        def bind(self, address: str) -> None:
            if str(system_root) in address:
                raise PermissionError("system root denies Unix sockets")
            Path(address).touch()

    monkeypatch.setattr(conftest.socket, "socket", SocketWithoutSystemRootAccess)

    selected = conftest._select_test_tmp_base(system_root, fallback_root)

    assert selected == fallback_root


def test_test_tmp_base_fails_clearly_when_neither_root_is_usable(tmp_path: Path) -> None:
    system_root = tmp_path / "system-tmp"
    fallback_root = tmp_path / "repository-tmp"
    system_root.write_text("not a directory", encoding="utf-8")
    fallback_root.write_text("not a directory", encoding="utf-8")

    with pytest.raises(RuntimeError, match="No usable test temporary root"):
        conftest._select_test_tmp_base(system_root, fallback_root)


def test_tmp_path_keeps_evidence_when_artifact_retention_is_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conftest, "TMP_ROOT", tmp_path / "artifacts")
    monkeypatch.setenv(conftest.PRESERVE_TEST_ARTIFACTS_ENV, "1")
    case_directory = _case_directory_generator("tests/integration/test_flow.py::test_failure", "test_failure")

    retained_path = next(case_directory)
    (retained_path / "runtime.log").write_text("diagnostic evidence", encoding="utf-8")

    with pytest.raises(StopIteration):
        next(case_directory)

    assert (retained_path / "runtime.log").read_text(encoding="utf-8") == "diagnostic evidence"


def test_tmp_path_cleans_evidence_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conftest, "TMP_ROOT", tmp_path / "artifacts")
    monkeypatch.delenv(conftest.PRESERVE_TEST_ARTIFACTS_ENV, raising=False)
    case_directory = _case_directory_generator("tests/integration/test_flow.py::test_failure", "test_failure")

    cleaned_path = next(case_directory)
    (cleaned_path / "runtime.log").write_text("diagnostic evidence", encoding="utf-8")

    with pytest.raises(StopIteration):
        next(case_directory)

    assert not cleaned_path.exists()


def test_default_system_tmp_root_prefers_dev_shm_when_linux_and_spacious(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(conftest.sys, "platform", "linux")
    monkeypatch.setattr(
        conftest.os,
        "statvfs",
        lambda path: SimpleNamespace(f_bavail=4 * 1024 * 1024, f_frsize=1024),
    )
    monkeypatch.setattr(conftest, "_is_usable_temp_root", lambda root: root == Path("/dev/shm"))

    assert conftest._default_system_test_tmp_root() == Path("/dev/shm").resolve()


def test_default_system_tmp_root_falls_back_to_tmp_when_dev_shm_low_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(conftest.sys, "platform", "linux")
    monkeypatch.setattr(
        conftest.os,
        "statvfs",
        lambda path: SimpleNamespace(f_bavail=1024, f_frsize=1024),
    )

    assert conftest._default_system_test_tmp_root() == Path("/tmp").resolve()


def test_default_system_tmp_root_honors_explicit_tmpdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom-tmp"
    monkeypatch.setenv("TMPDIR", str(custom))

    assert conftest._default_system_test_tmp_root() == custom.resolve()


def test_sweep_stale_session_temp_roots_removes_only_dead_pids(tmp_path: Path) -> None:
    base = tmp_path / "shm"
    proc_root = tmp_path / "proc"
    base.mkdir()
    proc_root.mkdir()

    dead_dir = base / "qqtools-pytest-999999-deadbeef"
    live_pid = 123456
    live_dir = base / f"qqtools-pytest-{live_pid}-feedface"
    own_dir = base / f"qqtools-pytest-{conftest.os.getpid()}-cafebabe"
    unrelated_dir = base / "other-dir"
    for directory in (dead_dir, live_dir, own_dir, unrelated_dir):
        directory.mkdir()
    (proc_root / str(live_pid)).mkdir()

    conftest._sweep_stale_session_temp_roots(base, proc_root=proc_root)

    assert not dead_dir.exists()
    assert live_dir.exists()
    assert own_dir.exists()
    assert unrelated_dir.exists()


@pytest.mark.parametrize("failure_attr", ["rep_setup", "rep_call", "rep_teardown", "_qexp_teardown_failed"])
def test_lifecycle_artifacts_preserved_only_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_attr: str
) -> None:
    monkeypatch.setattr(conftest, "TMP_ROOT", tmp_path / "artifacts")
    monkeypatch.delenv(conftest.PRESERVE_TEST_ARTIFACTS_ENV, raising=False)
    config = SimpleNamespace(_has_lifecycle_artifacts=False)
    node = SimpleNamespace(
        nodeid="tests/integration/qexp/test_agent_lifecycle_independence.py::test_case",
        name="test_case",
        path=Path("tests/integration/qexp/test_agent_lifecycle_independence.py"),
    )
    if failure_attr == "_qexp_teardown_failed":
        setattr(node, failure_attr, True)
    else:
        setattr(node, failure_attr, SimpleNamespace(failed=True))

    case_directory = conftest.tmp_path.__wrapped__(SimpleNamespace(node=node, config=config))
    retained_path = next(case_directory)
    (retained_path / "agent.log").write_text("evidence", encoding="utf-8")

    with pytest.raises(StopIteration):
        next(case_directory)

    assert retained_path.exists()
    assert (retained_path.parent / conftest._PRESERVE_ARTIFACTS_MARKER).exists()
    assert config._has_lifecycle_artifacts is True


def test_sweep_stale_session_temp_roots_preserves_marked_and_env_guarded_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "shm"
    proc_root = tmp_path / "proc"
    base.mkdir()
    proc_root.mkdir()

    unmarked_dead = base / "qqtools-pytest-999998-deadbeef"
    marked_dead = base / "qqtools-pytest-999999-feedface"
    unmarked_dead.mkdir()
    marked_dead.mkdir()
    conftest._mark_session_root_preserved(marked_dead)

    monkeypatch.setenv(conftest.PRESERVE_TEST_ARTIFACTS_ENV, "1")
    conftest._sweep_stale_session_temp_roots(base, proc_root=proc_root)
    assert unmarked_dead.exists()
    assert marked_dead.exists()

    monkeypatch.delenv(conftest.PRESERVE_TEST_ARTIFACTS_ENV, raising=False)
    conftest._sweep_stale_session_temp_roots(base, proc_root=proc_root)
    assert not unmarked_dead.exists()
    assert marked_dead.exists()


def test_lifecycle_artifacts_cleaned_when_passing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conftest, "TMP_ROOT", tmp_path / "artifacts")
    monkeypatch.delenv(conftest.PRESERVE_TEST_ARTIFACTS_ENV, raising=False)
    config = SimpleNamespace(_has_lifecycle_artifacts=False)
    node = SimpleNamespace(
        nodeid="tests/integration/qexp/test_agent_lifecycle_independence.py::test_pass",
        name="test_pass",
        path=Path("tests/integration/qexp/test_agent_lifecycle_independence.py"),
        rep_setup=SimpleNamespace(failed=False),
        rep_call=SimpleNamespace(failed=False),
    )

    case_directory = conftest.tmp_path.__wrapped__(SimpleNamespace(node=node, config=config))
    cleaned_path = next(case_directory)
    (cleaned_path / "agent.log").write_text("evidence", encoding="utf-8")

    with pytest.raises(StopIteration):
        next(case_directory)

    assert not cleaned_path.exists()
    assert config._has_lifecycle_artifacts is False
