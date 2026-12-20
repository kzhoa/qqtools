"""Recovery residency preserves finite work and admits beyond-window bindings."""

import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from qqtools.plugins.qexp.agent.bindings import ProjectBinding
from qqtools.plugins.qexp.agent.project_io.controller import RECOVERY_IO_OPERATIONS
from qqtools.plugins.qexp.agent.recovery_enrollment import RecoveryEnrollment, _Capture


def test_65th_binding_cannot_evict_unfinished_work_but_can_replace_a_parked_owner(monkeypatch):
    bindings = tuple(
        ProjectBinding.from_canonical_paths(
            project_id=f"project-{index}",
            shared_root=Path(f"/projects/{index}"),
            machine_name="gpu-1",
            registration_generation=f"generation-{index}",
            runtime_instance_id="runtime",
            runtime_root="/machine",
        )
        for index in range(65)
    )
    runtime = SimpleNamespace(
        _scheduler_authority_pid=os.getpid(),
        load_registry_snapshot=lambda: (0, bindings),
    )
    polled_operations: list[tuple[str, dict[str, object]]] = []

    def advance_recovery_io(operation, _bindings, _revision, parameters):
        polled_operations.append((operation, dict(parameters)))
        return {}

    controller = SimpleNamespace(
        executor=SimpleNamespace(unresolved_requests=lambda: ()),
        advance_recovery_io=advance_recovery_io,
    )
    enrollment = RecoveryEnrollment(runtime)
    monkeypatch.setattr(enrollment, "_owned", lambda *_args: nullcontext())
    for _ in range(34):
        enrollment.advance(controller, bindings, 0)
        assert len(enrollment._captures) <= 64
    assert [op for op, _params in polled_operations[: len(RECOVERY_IO_OPERATIONS)]] == list(RECOVERY_IO_OPERATIONS)
    assert any(params == {} for _op, params in polled_operations[: len(RECOVERY_IO_OPERATIONS)])
    assert set(enrollment._captures) == set(bindings[:64])
    enrollment._captures[bindings[0]].is_parked = True
    for _ in range(17):
        enrollment.advance(controller, bindings, 0)
    assert bindings[-1] in enrollment._captures
    assert bindings[0] not in enrollment._captures
    assert len(enrollment._captures) == 64
    enrollment.stop()
    assert not enrollment._captures


def test_stale_domain_result_discards_cached_authority_and_restarts_from_durable_admission():
    binding = ProjectBinding.from_canonical_paths("project", Path("/project"), "gpu-1")
    enrollment = RecoveryEnrollment(SimpleNamespace())
    closed = []
    capture = _Capture(
        binding,
        operation="recovery_source_hold",
        parameters={"capture_id": "obsolete"},
        processes=SimpleNamespace(close=lambda: closed.append("processes")),
        evidence=SimpleNamespace(close=lambda: closed.append("evidence")),
        proof={"obsolete": True},
    )
    enrollment._apply(capture, {"state": "stale", "hold": None})
    assert closed == ["processes", "evidence"]
    assert capture.is_parked
    assert capture.operation == "recovery_admission" and capture.parameters == {}
    assert capture.processes is None and capture.evidence is None and capture.proof is None


def test_wait_for_active_writer_capture_completion_waits_until_completed(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent import lifecycle
    from qqtools.plugins.qexp.runtime import responsibility_completion

    binding = ProjectBinding.from_canonical_paths("project", tmp_path / "shared", "gpu-1")
    project_root = tmp_path / "runtime" / "projects" / "project"
    project_root.mkdir(parents=True)
    runtime = SimpleNamespace(project_paths=lambda _pid: {"root": project_root})

    reads = iter([None, None, {"capture_id": "done"}])
    sleeps: list[float] = []
    monkeypatch.setattr(lifecycle, "_active_machine_identity", lambda _rt: {"pid": 12345})
    monkeypatch.setattr(responsibility_completion, "read_capture_completion", lambda _root: next(reads))
    monkeypatch.setattr(lifecycle.time, "sleep", lambda seconds: sleeps.append(seconds))

    lifecycle._wait_for_active_writer_capture_completion(runtime, [binding], timeout=2.0)
    assert len(sleeps) == 2


def test_wait_for_active_writer_capture_completion_skips_when_agent_stopped(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.agent import lifecycle

    binding = ProjectBinding.from_canonical_paths("project", tmp_path / "shared", "gpu-1")
    runtime = SimpleNamespace(project_paths=lambda _pid: {"root": tmp_path})
    sleeps: list[float] = []
    monkeypatch.setattr(lifecycle, "_active_machine_identity", lambda _rt: None)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda seconds: sleeps.append(seconds))

    lifecycle._wait_for_active_writer_capture_completion(runtime, [binding], timeout=2.0)
    assert sleeps == []
