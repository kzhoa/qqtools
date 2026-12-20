"""Validate the failure boundary between authoritative writers and Idle Guard."""

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.runtime.store import read_json

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_cutover_rejects_replaced_project_identity(tmp_path):
    from qqtools.plugins.qexp import layout
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime.store import atomic_replace

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "test")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "test")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    schema_path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(schema_path)
    identity_path = cfg.shared_root / "project" / "identity.json"
    identity = read_json(identity_path)
    identity["project"]["project_id"] = "deadcafe"
    atomic_replace(identity_path, identity)
    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "admin",
                "upgrade",
                "advance",
                "--project",
                binding.project_id,
                "--enable-idle-job-activation-writers",
            ]
        )
        != 0
    )
    assert read_json(schema_path) == schema
