"""Idle Job never signals a PID after its ownership identity changes."""

import errno
import fcntl
import signal
import uuid

import pytest

from qqtools.plugins.qexp.agent import idle_job_guardian as guardian
from qqtools.plugins.qexp.agent import idle_job_linux as linux
from qqtools.plugins.qexp.agent import idle_job_process as process
from qqtools.plugins.qexp.agent import idle_job_records as records
from qqtools.plugins.qexp.infrastructure.process import ProcessIdentityRead
from qqtools.plugins.qexp.runtime.store import atomic_replace


@pytest.mark.parametrize("changes_after_open", [False, True])
def test_reused_pid_is_not_signalled(monkeypatch, changes_after_open):
    identities = iter(
        [ProcessIdentityRead("present", 10), ProcessIdentityRead("present", 11)]
        if changes_after_open
        else [ProcessIdentityRead("present", 11)]
    )
    monkeypatch.setattr(linux, "current_boot_id", lambda: "boot")
    monkeypatch.setattr(linux, "read_process_identity", lambda _pid: next(identities))
    opened = []
    closed = []
    sent = []
    monkeypatch.setattr(linux.os, "pidfd_open", lambda pid, flags: opened.append(pid) or 99)
    monkeypatch.setattr(linux.os, "close", closed.append)
    monkeypatch.setattr(linux.signal, "pidfd_send_signal", lambda *args: sent.append(args))
    assert not linux.signal_exact_process(123, 10, "boot", signal.SIGTERM)
    assert sent == []
    assert opened == ([123] if changes_after_open else [])
    assert closed == ([99] if changes_after_open else [])


def test_unknown_process_identity_is_not_signal_authority(monkeypatch):
    monkeypatch.setattr(linux, "current_boot_id", lambda: "boot")
    monkeypatch.setattr(
        process, "read_process_identity", lambda _pid: ProcessIdentityRead("unknown", reason="read_failed")
    )
    sent = []
    monkeypatch.setattr(linux.signal, "pidfd_send_signal", lambda *args: sent.append(args))
    assert not linux.signal_exact_process(123, 10, "boot", signal.SIGTERM)
    assert sent == []


def test_orphan_reaping_preserves_leader_failure_status(monkeypatch):
    observations = iter([(123, 7 << 8), (456, 0), (0, 0)])
    monkeypatch.setattr(linux.os, "waitpid", lambda _pid, _flags: next(observations))
    assert guardian._reap_orphan_children(123) == 7


def _write_record(directory, kind, **record):
    atomic_replace(directory / f"{kind}.json", {f"idle_job_{kind}": record})


@pytest.fixture
def instance(tmp_path, monkeypatch):
    identity = {"runtime_id": "machine", "instance_id": uuid.uuid4().hex, "boot_id": str(uuid.uuid4())}
    _write_record(
        tmp_path,
        "intent",
        **identity,
        version=2,
        command=["qexp-idle-test"],
        working_directory=str(tmp_path),
        gpu_ids=[0],
        stop_timeout_seconds=1.0,
        parent_pid=100,
        parent_start_ticks=10,
    )
    monkeypatch.setattr(process, "current_boot_id", lambda: identity["boot_id"])
    return tmp_path, identity


def _register_guardian(directory, identity):
    _write_record(
        directory,
        "process",
        **identity,
        version=1,
        supervisor_pid=200,
        supervisor_start_ticks=20,
        pid=300,
        start_time_ticks=30,
        process_group_id=300,
        started_at="2026-12-15T00:00:00Z",
    )


@pytest.mark.parametrize(
    ("group_error", "exited"),
    [(None, False), (errno.ESRCH, True), (errno.EPERM, False), (errno.ENOSYS, False)],
)
def test_registered_group_requires_positive_absence_even_if_leader_pid_was_reused(
    instance, monkeypatch, group_error, exited
):
    directory, identity = instance
    _register_guardian(directory, identity)
    group_probes = []

    def probe_group(pgid, signum):
        group_probes.append((pgid, signum))
        if group_error is not None:
            raise OSError(group_error, "injected group probe result")

    monkeypatch.setattr(process, "read_process_identity", lambda _pid: ProcessIdentityRead("present", 31))
    monkeypatch.setattr(process.os, "killpg", probe_group)
    assert process.idle_job_processes_exited(directory) is exited
    assert group_probes == [(300, 0)]


def test_registered_group_from_previous_boot_needs_no_live_probe(instance, monkeypatch):
    directory, identity = instance
    _register_guardian(directory, identity)
    monkeypatch.setattr(process, "current_boot_id", lambda: str(uuid.uuid4()))

    def probe_group(*args):
        pytest.fail("a previous boot must not probe a reused process group")

    monkeypatch.setattr(process.os, "killpg", probe_group)
    assert process.idle_job_processes_exited(directory)


@pytest.mark.parametrize("register_during_probe", [False, True])
def test_after_supervisor_exit_rereads_guardian_registration(instance, monkeypatch, register_during_probe):
    directory, identity = instance
    _write_record(directory, "supervisor", **identity, version=1, pid=200, start_time_ticks=20)
    group_probes = []

    def read_supervisor(pid):
        assert pid == 200
        if register_during_probe:
            _register_guardian(directory, identity)
        return ProcessIdentityRead("absent")

    monkeypatch.setattr(process, "read_process_identity", read_supervisor)
    monkeypatch.setattr(process.os, "killpg", lambda pgid, signum: group_probes.append((pgid, signum)))
    observation = process.observe_idle_job_process(directory)
    assert observation.presence == ("present" if register_during_probe else "absent")
    assert (observation.registration is not None) is register_during_probe
    assert not observation.command_started
    assert group_probes == ([(300, 0)] if register_during_probe else [])


def test_after_parent_exit_rereads_supervisor_and_guardian_registrations(instance, monkeypatch):
    directory, identity = instance
    identities_checked = []

    def read_identity(pid):
        identities_checked.append(pid)
        if pid == 100:
            _write_record(directory, "supervisor", **identity, version=1, pid=200, start_time_ticks=20)
        elif pid == 200:
            _register_guardian(directory, identity)
        return ProcessIdentityRead("absent")

    monkeypatch.setattr(process, "read_process_identity", read_identity)
    monkeypatch.setattr(process.os, "killpg", lambda _pgid, _signum: None)
    observation = process.observe_idle_job_process(directory)
    assert observation.presence == "present"
    assert observation.registration["pid"] == 300
    assert identities_checked == [100, 200]
    assert not (directory / "instance.lock").exists()


@pytest.mark.parametrize("seal", [False, True])
def test_no_registration_requires_parent_absence_or_launch_failure_and_free_lock(instance, monkeypatch, seal):
    directory, identity = instance
    parent = ProcessIdentityRead("present", 10) if seal else ProcessIdentityRead("absent")
    monkeypatch.setattr(process, "read_process_identity", lambda _pid: parent)
    if seal:
        assert not process.idle_job_processes_exited(directory)
        _write_record(
            directory,
            "exit",
            **identity,
            version=1,
            reason="launch_failed",
            returncode=None,
            exited_at="2026-12-15T00:00:00Z",
        )
    with (directory / "instance.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not process.idle_job_processes_exited(directory)
    assert process.idle_job_processes_exited(directory)


@pytest.mark.parametrize("failure", ["malformed", "foreign", "unreadable", "dangling_link", "invalid_witness"])
def test_uncertain_guardian_record_never_falls_back_to_absent_parent(instance, monkeypatch, failure):
    directory, identity = instance
    monkeypatch.setattr(process, "read_process_identity", lambda _pid: ProcessIdentityRead("absent"))
    if failure == "malformed":
        (directory / "process.json").write_text("{}")
    elif failure == "dangling_link":
        (directory / "process.json").symlink_to("missing")
    elif failure == "invalid_witness":
        _register_guardian(directory, identity)
        registration = process.read_idle_job_process(directory)
        _write_record(directory, "process", **registration, command_started=1)
        monkeypatch.setattr(process.os, "killpg", lambda *_: pytest.fail("invalid registration reached group probe"))
    elif failure == "foreign":
        _register_guardian(directory, {**identity, "runtime_id": "foreign"})
    else:
        _register_guardian(directory, identity)
        read_json = records.read_json_limited

        def fail_process_read(path, **kwargs):
            if path == directory / "process.json":
                raise PermissionError(errno.EACCES, "injected process record read error", path)
            return read_json(path, **kwargs)

        monkeypatch.setattr(records, "read_json_limited", fail_process_read)
    error = PermissionError if failure == "unreadable" else ValueError
    if failure == "foreign":
        assert process.read_idle_job_process(directory)["runtime_id"] == "foreign"
    else:
        with pytest.raises(error):
            process.read_idle_job_process(directory)
    assert not process.idle_job_processes_exited(directory)


def test_missing_guardian_record_is_distinct_from_an_invalid_record(instance):
    directory, _identity = instance
    assert process.read_idle_job_process(directory) is None
    with pytest.raises(FileNotFoundError):
        records.read_supervisor_record(directory)
