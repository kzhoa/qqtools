"""Retired-generation recovery through the same public commands administrators use."""

import json
import shlex
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.inventory import load_inventory
from qqtools.plugins.qexp.agent.setup import (
    initialize_machine,
    initialize_project,
    register_projects,
    set_project_enablement,
)
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.runtime.project_activation_consumers import (
    read_consumer_progress,
    register_consumer,
    retire_consumer,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture(params=["explicit", "default"])
def enrolled(tmp_path, request):
    runtime = MachineRuntime(tmp_path / "custom runtime")
    initialize_machine(runtime, "frozen")
    project = tmp_path / "my project"
    initialize_project(project)
    options = {"machine_name": "g3"} if request.param == "explicit" else {}
    register_projects(runtime, [project], **options)
    from qqtools.plugins.qexp.agent.config import set_agent_config

    set_agent_config(runtime, name="changed-default", agent_mode="on_demand")
    binding = runtime.resolve_project_binding(project / ".qexp")
    return runtime, binding


def retire(runtime, binding):
    identity = dict(
        runtime_id=runtime.instance_id,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
    )
    register_consumer(binding.shared_root, **identity, process_fence="agent-one")
    retire_consumer(binding.shared_root, **identity, process_fence="agent-one")
    return identity


def recover(runtime, binding, capsys, *options):
    code = main(
        [
            "--machine-runtime-root",
            str(runtime.root),
            "project",
            "recover",
            binding.project_id,
            *options,
            "--format=json",
        ]
    )
    output = capsys.readouterr()
    return code, json.loads(output.out)


def test_recovery_requires_distinct_rebind_and_enable_authorizations(enrolled, capsys):
    runtime, old = enrolled
    retired = retire(runtime, old)
    before = load_inventory(runtime)[1][0]
    code, preview = recover(runtime, old, capsys)
    assert code == 0
    operation = preview["operation_id"]
    options = ["--operation-id", operation, "--expected", preview["expected"], "--authorize-rebind"]
    code, repaired = recover(runtime, old, capsys, *options)
    assert code == 0
    after = runtime.resolve_project_binding(old.shared_root)
    inventory = load_inventory(runtime)[1][0]
    assert (inventory.name_source, inventory.name_override) == (before.name_source, before.name_override)
    assert after.machine_name == old.machine_name and after.enabled is False
    assert after.registration_generation != old.registration_generation
    assert read_consumer_progress(old.shared_root, **retired)["project_activation_consumer"]["state"] == "retired"
    assert (
        read_consumer_progress(
            old.shared_root, **(retired | {"registration_generation": after.registration_generation})
        )
        is None
    )
    restarted = MachineRuntime(runtime.root)
    refused = set_project_enablement(restarted, old.project_id, True)
    assert refused["status"] == "not_committed"
    assert operation in json.dumps(refused)
    code, _ = recover(
        runtime, old, capsys, "--operation-id", operation, "--confirm-generation", old.registration_generation
    )
    assert code != 0
    assert restarted.resolve_project_binding(old.shared_root) == after
    confirm = ["--operation-id", operation, "--confirm-generation", after.registration_generation]
    code, enabled = recover(runtime, old, capsys, *confirm)
    assert code == 0
    assert restarted.resolve_project_binding(old.shared_root).enabled is True
    assert str(runtime.root) in json.dumps(enabled)
    assert "start" in json.dumps(enabled)

    code, queried = recover(restarted, old, capsys)
    assert code == 0
    assert queried["operation_id"] == operation and queried["status"] == "enabled_awaiting_agent"
    assert [shlex.split(command) for command in queried["next_actions"]] == [
        ["qexp", "--machine-runtime-root", str(runtime.root), "agent", action] for action in ("status", "start")
    ]
    set_project_enablement(runtime, old.project_id, False)
    recover(runtime, old, capsys, *confirm)
    disabled = restarted.resolve_project_binding(old.shared_root)
    assert not disabled.enabled and disabled.registration_generation == after.registration_generation
    assert disabled.recovery_confirmed_at
    assert recover(restarted, old, capsys)[1]["status"] == "enabled_committed"
    retire(restarted, disabled)
    code, fresh = recover(restarted, old, capsys)
    assert code == 0 and fresh["status"] == "preview" and fresh["operation_id"] != operation
    assert fresh["old_generation"] == disabled.registration_generation


def test_unretired_or_busy_binding_cannot_be_replaced(enrolled, capsys):
    runtime, old = enrolled
    code, _ = recover(runtime, old, capsys)
    assert code != 0
    retire(runtime, old)
    code, preview = recover(runtime, old, capsys)
    assert code == 0
    evidence = runtime.paths["active"] / "existing-work.json"
    atomic_replace(
        evidence,
        {
            "reservation": {
                "reservation_id": "existing-work",
                "project_id": old.project_id,
                "runtime_instance_id": runtime.instance_id,
            }
        },
    )
    snapshot = evidence.read_bytes()
    code, _ = recover(
        runtime,
        old,
        capsys,
        "--operation-id",
        preview["operation_id"],
        "--expected",
        preview["expected"],
        "--authorize-rebind",
    )
    assert code != 0
    assert runtime.resolve_project_binding(old.shared_root) == old
    assert evidence.read_bytes() == snapshot


def test_two_authorized_previews_cannot_both_replace(enrolled, capsys):
    from qqtools.plugins.qexp.agent.project_recovery import recover_project

    runtime, old = enrolled
    retire(runtime, old)
    previews = [recover(runtime, old, capsys)[1] for _ in range(2)]
    assert previews[0]["operation_id"] != previews[1]["operation_id"]
    barrier = Barrier(2)

    def execute(preview):
        barrier.wait(timeout=10)
        return recover_project(
            MachineRuntime(runtime.root),
            old.project_id,
            operation_id=preview["operation_id"],
            expected=preview["expected"],
            authorize_rebind=True,
        )

    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(execute, previews))
    successor = runtime.resolve_project_binding(old.shared_root)
    assert successor.registration_generation != old.registration_generation
    assert not successor.enabled
    assert (
        sum(
            outcome.get("registration_generation") == successor.registration_generation
            and outcome["status"] not in {"blocked", "not_committed"}
            for outcome in outcomes
        )
        == 1
    )


@pytest.mark.parametrize("interrupt_enable", [False, True])
def test_response_loss_after_registry_commit_replays_exact_operation(enrolled, capsys, monkeypatch, interrupt_enable):
    import os
    from pathlib import Path

    runtime, old = enrolled
    retire(runtime, old)
    code, preview = recover(runtime, old, capsys)
    assert code == 0
    operation = preview["operation_id"]
    execute = ["--operation-id", operation, "--authorize-rebind", "--expected", preview["expected"]]
    options = execute
    if interrupt_enable:
        assert recover(runtime, old, capsys, *execute)[0] == 0
        successor = runtime.resolve_project_binding(old.shared_root)
        options = ["--operation-id", operation, "--confirm-generation", successor.registration_generation]

    original = os.replace

    class PowerLoss(BaseException):
        pass

    def interrupt(source, destination, *args, **kwargs):
        original(source, destination, *args, **kwargs)
        if Path(destination) == runtime.paths["registry"]:
            candidate = runtime.resolve_project_binding(old.shared_root)
            if (
                candidate.registration_generation != old.registration_generation
                and candidate.enabled == interrupt_enable
            ):
                raise PowerLoss()

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(PowerLoss):
            recover(runtime, old, capsys, *options)
    restarted = MachineRuntime(runtime.root)
    durable = restarted.resolve_project_binding(old.shared_root)
    assert durable.registration_generation != old.registration_generation
    assert durable.enabled == interrupt_enable
    assert recover(restarted, old, capsys, *options)[0] == 0
    assert restarted.resolve_project_binding(old.shared_root) == durable


def test_enable_guard_persists_through_precheck_failure_and_restart(enrolled, tmp_path, monkeypatch):
    from threading import Event

    from qqtools.plugins.qexp.agent import project_recovery as recovery

    runtime, old = enrolled
    retire(runtime, old)
    peer = tmp_path / "other"
    initialize_project(peer)
    register_projects(runtime, [peer], machine_name="peer")
    assert set_project_enablement(runtime, peer, False)["status"] == "committed"
    plan = recovery.recover_project(runtime, old.project_id)
    entered, release = Event(), Event()

    def stall(*args):
        entered.set()
        release.wait(5)
        raise OSError("injected offline read failure")

    with monkeypatch.context() as patch:
        patch.setattr(recovery, "_offline_precheck", stall)
        with ThreadPoolExecutor() as pool:
            result = pool.submit(
                recovery.recover_project,
                runtime,
                old.project_id,
                operation_id=plan["operation_id"],
                expected=plan["expected"],
                authorize_rebind=True,
            )
            try:
                assert entered.wait(3)
                restarted = MachineRuntime(runtime.root)
                refusal = set_project_enablement(restarted, old.project_id, True)
                assert refusal["status"] == "not_committed" and refusal["operation_id"] == plan["operation_id"]
                assert set_project_enablement(restarted, peer, True)["status"] == "committed"
            finally:
                release.set()
            assert result.result(timeout=3)["reason"] == "recovery_precheck_failed"
    restarted = MachineRuntime(runtime.root)
    assert set_project_enablement(restarted, old.project_id, True)["status"] == "not_committed"
    assert not restarted.resolve_project_binding(old.shared_root).enabled
    from qqtools.plugins.qexp.runtime import project_readiness as store
    from qqtools.plugins.qexp.runtime.records import utc_now
    from qqtools.plugins.qexp.runtime.registration_authority import RegistrationIdentity

    successor = restarted.resolve_project_binding(old.shared_root)
    cfg = successor.root_config()
    identity = RegistrationIdentity(
        successor.project_id, successor.registration_generation, restarted.instance_id, str(restarted.root)
    )
    failed = store.read_project_readiness(cfg, successor.machine_name)
    assert failed["reason"] == "recovery_precheck_failed"
    assert (
        store.publish_project_readiness(
            cfg,
            identity,
            status="recovering",
            reason="recovery_waiting_precheck",
            process_fence="delayed-worker",
            confirmed_at=utc_now(),
            before_write=lambda: None,
        )
        is None
    )
    assert store.read_project_readiness(cfg, successor.machine_name)["last_confirmed_at"] == failed["last_confirmed_at"]
    resumed = recovery.recover_project(restarted, old.project_id, operation_id=plan["operation_id"])
    assert resumed["status"] == "awaiting_confirmation"
    assert set_project_enablement(restarted, old.project_id, True)["status"] == "not_committed"


def test_shared_registration_delay_leaves_other_machine_bindings_manageable(enrolled, tmp_path, monkeypatch):
    from threading import Event

    from qqtools.plugins.qexp.agent import project_recovery as recovery

    runtime, old = enrolled
    peer = tmp_path / "peer"
    initialize_project(peer)
    register_projects(runtime, [peer], machine_name="g2")
    retire(runtime, old)
    plan = recovery.recover_project(runtime, old.project_id)
    # Hold the live shared operation after the conditional journal write.
    entered, release = Event(), Event()
    original = recovery.save_machine_registration

    def stalled(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(recovery, "save_machine_registration", stalled)
    with ThreadPoolExecutor() as pool:
        operation = pool.submit(
            recovery.recover_project,
            runtime,
            old.project_id,
            operation_id=plan["operation_id"],
            expected=plan["expected"],
            authorize_rebind=True,
        )
        try:
            assert entered.wait(3)
            assert set_project_enablement(MachineRuntime(runtime.root), peer, False)["status"] == "committed"
        finally:
            release.set()
        assert operation.result(timeout=3)["status"] == "awaiting_confirmation"
    assert not runtime.resolve_project_binding(peer / ".qexp").enabled
    assert json.loads(runtime.paths["registry"].read_text())["registry"]["version"] == 3


def test_live_agent_with_unverifiable_identity_cannot_upgrade_registry(enrolled, capsys):
    from qqtools.plugins.qexp.runtime.locks import exclusive

    runtime, old = enrolled
    retire(runtime, old)
    code, preview = recover(runtime, old, capsys)
    assert code == 0
    before = runtime.paths["registry"].read_bytes()
    with exclusive(runtime.paths["scheduler_lock"], blocking=False) as held:
        assert held
        code, result = recover(
            runtime,
            old,
            capsys,
            "--operation-id",
            preview["operation_id"],
            "--authorize-rebind",
            "--expected",
            preview["expected"],
        )
        assert code != 0 and result["status"] == "blocked"
    assert runtime.paths["registry"].read_bytes() == before
    assert runtime.resolve_project_binding(old.shared_root) == old


def test_delayed_confirmation_cannot_overwrite_next_recovery(enrolled, monkeypatch):
    from qqtools.plugins.qexp.agent import project_recovery as recovery

    runtime, old = enrolled
    retire(runtime, old)

    def execute(plan):
        return recovery.recover_project(
            runtime, old.project_id, operation_id=plan["operation_id"], expected=plan["expected"], authorize_rebind=True
        )

    first = recovery.recover_project(runtime, old.project_id)
    repaired = execute(first)
    pending = recovery._read_current(runtime.root, old.project_id)
    recovery.recover_project(
        runtime, old.project_id, operation_id=first["operation_id"], confirm_generation=repaired["new_generation"]
    )
    enabled = runtime.resolve_project_binding(old.shared_root)
    retire(runtime, enabled)
    second = recovery.recover_project(runtime, old.project_id)

    def interrupt(*_):
        raise OSError("interrupted after preparing next operation")

    with monkeypatch.context() as patch:
        patch.setattr(recovery, "_publish_successor", interrupt)
        assert execute(second)["status"] == "outcome_unknown"

    with recovery._local_recovery_commit(runtime, old.project_id) as state:
        replayed = recovery._replay_enabled(runtime, pending, state[0], *state[3:])
    assert replayed["operation_id"] == first["operation_id"]
    assert recovery._read_current(runtime.root, old.project_id).operation_id == second["operation_id"]
    assert execute(second)["status"] == "awaiting_confirmation"


def test_timed_out_precheck_requires_retry_and_preserves_guard(enrolled, monkeypatch):
    from threading import Event

    from qqtools.plugins.qexp.agent import project_recovery as recovery

    runtime, old = enrolled
    retire(runtime, old)
    plan = recovery.recover_project(runtime, old.project_id)
    release = Event()
    with monkeypatch.context() as patch:
        patch.setattr(recovery, "PRECHECK_TIMEOUT_SECONDS", 0.05)
        patch.setattr(recovery, "_offline_precheck", lambda *_: release.wait(5))
        try:
            result = recovery.recover_project(
                runtime,
                old.project_id,
                operation_id=plan["operation_id"],
                expected=plan["expected"],
                authorize_rebind=True,
            )
            assert result["reason"] == "recovery_precheck_timeout"
            assert set_project_enablement(runtime, old.project_id, True)["status"] == "not_committed"
        finally:
            release.set()
    assert (
        recovery.recover_project(runtime, old.project_id, operation_id=plan["operation_id"])["status"]
        == "awaiting_confirmation"
    )
