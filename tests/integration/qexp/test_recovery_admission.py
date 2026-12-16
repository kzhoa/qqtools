"""Root admission fencing requires durable preparation of every participant."""

import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent import recovery_admission
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.recovery_admission import fence_recovery_admission
from qqtools.plugins.qexp.runtime.locks import schema_lock
from qqtools.plugins.qexp.runtime.responsibility_store import DurableIO
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.upgrade import UpgradeCoordinator

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def project(tmp_path):
    cfg = init_shared_root(tmp_path / ".qexp", "machine-a", runtime_root=tmp_path / "legacy-a")
    runtime = MachineRuntime(tmp_path / "runtime-a")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    return runtime, binding, cfg


def prepare(runtime, binding):
    with runtime.scheduler_authority() as owns:
        assert owns
        assert runtime.prepare_recovery_registration(binding)


def fence(runtime, binding):
    with runtime.scheduler_authority() as owns:
        assert owns
        return fence_recovery_admission(runtime, binding)


def schema_path(cfg):
    return cfg.shared_root / "schema" / "version.json"


def registration_path(cfg):
    return cfg.shared_root / "machines" / cfg.machine_name / "registration.json"


def add_peer(cfg, tmp_path):
    peer_cfg = init_shared_root(cfg.shared_root, "machine-b", runtime_root=tmp_path / "legacy-b")
    runtime = MachineRuntime(tmp_path / "runtime-b")
    binding = runtime.add_binding(cfg.shared_root, "machine-b")
    return runtime, binding, peer_cfg


def test_caller_needs_owned_prepared_registration_and_current_binding(project):
    runtime, binding, cfg = project
    with pytest.raises(RuntimeError, match="scheduler authority"):
        fence_recovery_admission(runtime, binding)
    assert fence(runtime, binding).blockers == ("local_registration_not_prepared",)
    prepare(runtime, binding)
    runtime.set_enabled(binding.project_id, False)
    assert fence(runtime, binding).blockers == ("binding_changed",)
    assert read_json(schema_path(cfg))["schema"]["required_capabilities"] == ["task-events-v2", "ranked-queue-v1"]


def test_schema_contention_defers_without_deadlocking_registered_claims(project):
    runtime, binding, cfg = project
    prepare(runtime, binding)
    with schema_lock(cfg.shared_root):
        assert fence(runtime, binding).blockers == ("schema_busy",)
    assert fence(runtime, binding).is_fenced


@pytest.mark.parametrize("prepared", [False, True])
def test_expired_recovery_inspection_reports_independent_blockers(project, prepared):
    runtime, binding, cfg = project
    if prepared:
        prepare(runtime, binding)
    path = registration_path(cfg)
    envelope = read_json(path)
    envelope["registration"]["eligibility_expires_at"] = "2000-01-01T00:00:00Z"
    atomic_replace(path, envelope)
    view = recovery_admission.inspect_recovery_admission(runtime, binding)
    blockers = ["registration_expired"] if prepared else ["local_registration_not_prepared", "registration_expired"]
    assert view == {"state": "waiting", "blockers": blockers, "diagnostic_only": True}
    assert read_json(path) == envelope
