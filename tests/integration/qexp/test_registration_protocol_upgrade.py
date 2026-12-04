"""Registration rollback and recovery preserve authority."""

from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.layout import load_machine_registration

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture
def registered(tmp_path):
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "old", runtime_root=tmp_path / "legacy")
    runtime = MachineRuntime(tmp_path / "machine")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    return runtime, binding, cfg


def test_recovery_preparation_keeps_target_envelope_and_generation(registered):
    runtime, binding, cfg = registered
    original = load_machine_registration(cfg)["registration"]
    assert original["version"] == 3
    assert original["recovery_protocol"] is None
    with runtime.scheduler_authority() as acquired:
        assert acquired
        assert runtime.prepare_recovery_registration(binding)
    prepared = load_machine_registration(cfg)["registration"]
    assert prepared["version"] == prepared["protocol_version"] == 3
    assert prepared["generation"] == original["generation"]
    assert prepared["recovery_protocol"] == "qexp-local-responsibility-v1"
    assert runtime.registration_status(binding)["write_eligible"]


def test_first_registration_rollback_retries_after_registry_restore(tmp_path, monkeypatch):
    import os

    cfg = init_shared_root(tmp_path / "project" / ".qexp", "old", runtime_root=tmp_path / "legacy")
    runtime = MachineRuntime(tmp_path / "machine")
    runtime.ensure_layout()
    revision, bindings = runtime.load_registry()
    assert bindings == []
    journal = runtime.paths["registration_transaction"]
    runtime.registration._save_registration_transaction(
        revision=revision, bindings=bindings, registrations=[(cfg, None)], machine_records=[]
    )
    unlink = os.unlink

    class Interrupted(BaseException):
        pass

    def interrupt(path, *args, **kwargs):
        if Path(path) == journal:
            raise Interrupted
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "unlink", interrupt)
        with runtime.registry_guard(), pytest.raises(Interrupted):
            runtime.registration.rollback_pending_locked()
    assert runtime.load_registry()[1] == []
    assert journal.exists()
    with runtime.registry_guard():
        runtime.registration.rollback_pending_locked()
    assert not journal.exists()
    assert runtime.load_registry()[1] == []
