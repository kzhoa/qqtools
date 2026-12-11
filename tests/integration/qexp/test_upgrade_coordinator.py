from __future__ import annotations

from pathlib import Path
from threading import Event, Thread

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_exit import can_exit_when_idle
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.agent.upgrade_discovery import (
    MachineUpgradeBudget,
    advance_registered_upgrades,
    discover_registered_upgrades,
)
from qqtools.plugins.qexp.runtime.locks import exclusive
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.upgrade import (
    DeterministicUpgradeError,
    MigrationPlugin,
    MigrationRegistry,
    MigrationSpec,
    PhaseResult,
    UpgradeCoordinator,
)

pytestmark = pytest.mark.integration


class _OnlinePlugin(MigrationPlugin):
    spec = MigrationSpec(
        name="test-online",
        source_protocol="schema-7",
        target_protocol="schema-7-online",
        compatible_readers=("schema-7", "schema-7-online"),
        compatible_writers=("schema-7", "schema-7-online"),
        phases=("expansion", "backfill", "audit", "activation"),
        work_budget=2,
    )

    def is_applicable(self, cfg) -> bool:
        del cfg
        return True

    def terminal_invariant_holds(self, cfg) -> bool:
        del cfg
        return True

    def backfill(self, context) -> PhaseResult:
        if context.journal["upgrade"]["migrations"][self.spec.name].get("cursor") is None:
            return PhaseResult("progressed", work_items=2, cursor="task-2")
        return PhaseResult("complete", work_items=1, cursor="task-2")

    def plan_repair(self, context, target: str):
        return {
            "target": target,
            "observed_revisions": {"projection": 1},
            "evidence": ["authoritative-test-record"],
            "intended_changes": ["rebuild projection"],
            "snapshot_ready": True,
        }

    def apply_repair(self, context, plan):
        return {"applied": True, "target": plan["target"]}

    def validate_repair(self, context, plan):
        return PhaseResult("complete", detail={"validated": plan["target"]})


def _config(tmp_path: Path):
    return init_shared_root(
        tmp_path / "project" / ".qexp",
        "gpu-1",
        runtime_root=tmp_path / "project-runtime",
    )


def test_online_migration_is_durable_and_phase_bounded(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    registry = MigrationRegistry([_OnlinePlugin()])
    coordinator = UpgradeCoordinator(cfg, registry=registry, holder_id="machine-a")

    assert coordinator.status()["state"] == "idle"
    assert coordinator.discover()["state"] == "runnable"
    assert coordinator.advance()["phase"] == "backfill"
    assert coordinator.advance()["phase"] == "backfill"
    assert coordinator.advance()["phase"] == "audit"
    assert coordinator.advance()["phase"] == "activation"
    assert coordinator.advance()["state"] == "completed"
    assert coordinator.status()["pending"] is False


def test_pause_repair_and_resume_are_explicit_and_restart_safe(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    registry = MigrationRegistry([_OnlinePlugin()])
    coordinator = UpgradeCoordinator(cfg, registry=registry, holder_id="operator")
    coordinator.discover()

    assert coordinator.request_pause("inspect evidence")["state"] == "paused"
    repair = coordinator.inspect_repair("test-online")
    assert repair["state"] == "planned"
    assert coordinator.apply_repair(repair["repair_id"])["state"] == "applied"
    assert coordinator.validate_repair(repair["repair_id"])["state"] == "validated"
    assert coordinator.resume()["state"] == "runnable"
    assert UpgradeCoordinator(cfg, registry=registry).status()["state"] == "runnable"


@pytest.fixture
def online_migration(monkeypatch):
    from dataclasses import replace

    from qqtools.plugins.qexp.runtime.upgrade import framework

    plugin = _OnlinePlugin()
    plugin.spec = replace(
        plugin.spec, max_records_per_slice=1, max_metadata_ops_per_slice=8, max_io_bytes_per_slice=64 * 1024
    )
    monkeypatch.setattr(framework, "DEFAULT_MIGRATIONS", MigrationRegistry([plugin]))


def test_registered_machines_resume_the_same_plugin_journal(tmp_path, monkeypatch, capsys):
    import json

    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime.upgrade import framework

    cfg = _config(tmp_path)
    machines = []
    for name in ("first", "second"):
        machine = MachineRuntime(tmp_path / name)
        initialize_machine(machine, name)
        machine.add_binding(cfg.shared_root, name)
        machines.append(machine)

    monkeypatch.setattr(framework, "DEFAULT_MIGRATIONS", MigrationRegistry([_OnlinePlugin()]))

    def admin(machine, action, *options):
        argv = [
            "--machine-runtime-root",
            str(machine.root),
            "admin",
            "upgrade",
            action,
            "--project",
            str(cfg.shared_root),
            "--format",
            "json",
            *options,
        ]
        assert main(argv) == 0
        return json.loads(capsys.readouterr().out)

    first, second = machines
    assert admin(first, "advance")["state"] == "runnable"
    assert admin(second, "pause", "--reason", "inspect backfill")["state"] == "paused"
    assert admin(MachineRuntime(first.root), "status")["state"] == "paused"
    repair_id = admin(first, "plan", "--target", "test-online")["repair_id"]
    assert admin(second, "apply", "--repair-id", repair_id)["state"] == "applied"
    assert admin(first, "validate", "--repair-id", repair_id)["state"] == "validated"
    assert admin(first, "resume")["state"] == "runnable"
    for machine in [second, first] * 4:
        if admin(machine, "advance")["state"] == "completed":
            break
    assert admin(second, "status")["state"] == "completed"


def test_machine_upgrade_discovery_is_cached_until_registry_changes(
    tmp_path: Path, monkeypatch, online_migration
) -> None:
    cfg = _config(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)

    first = discover_registered_upgrades(runtime)
    assert first["pending_project_ids"]

    def should_not_probe(*args, **kwargs):
        raise AssertionError("waiting upgrade was probed from the agent loop")

    monkeypatch.setattr(UpgradeCoordinator, "status", should_not_probe)
    cached = discover_registered_upgrades(runtime)
    assert cached["pending_project_ids"] == first["pending_project_ids"]


def test_cached_upgrade_discovery_does_not_iterate_unchanged_registry(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    discover_registered_upgrades(runtime)
    revision, bindings = runtime.load_registry_snapshot()

    class IterationForbidden(tuple):
        def __iter__(self):
            raise AssertionError("unchanged discovery iterated the full registry")

    monkeypatch.setattr(runtime, "load_registry_snapshot", lambda: (revision, IterationForbidden(bindings)))

    cached = discover_registered_upgrades(runtime)

    assert cached["all_roots_complete"] is True


def test_concurrent_upgrade_discovery_retries_after_registry_change(tmp_path: Path, monkeypatch) -> None:
    first_cfg = _config(tmp_path / "first")
    second_cfg = _config(tmp_path / "second")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(first_cfg.shared_root, first_cfg.machine_name)
    discover_registered_upgrades(runtime)
    entered = Event()
    release = Event()
    original_discover = UpgradeCoordinator.discover
    first_call = True

    def delayed_discover(coordinator):
        nonlocal first_call
        if first_call:
            first_call = False
            entered.set()
            assert release.wait(5)
        return original_discover(coordinator)

    monkeypatch.setattr(UpgradeCoordinator, "discover", delayed_discover)
    result = []
    worker = Thread(target=lambda: result.append(discover_registered_upgrades(runtime, force=True)))
    worker.start()
    assert entered.wait(5)
    runtime.add_binding(second_cfg.shared_root, second_cfg.machine_name)
    stale = discover_registered_upgrades(runtime)
    assert stale["discovery_stale"] is True
    assert runtime.upgrade_discovery_unknown is True
    release.set()
    worker.join(5)

    assert not worker.is_alive()
    revision, bindings = runtime.load_registry_snapshot()
    assert runtime.upgrade_registry_revision == revision
    assert runtime.upgrade_discovery_unknown is False
    assert {item["project_id"] for item in result[0]["projects"]} == {binding.project_id for binding in bindings}


def test_busy_upgrade_discovery_fails_closed_during_cache_publication(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    discover_registered_upgrades(runtime)
    runtime.last_cycle_had_demand = False
    assert can_exit_when_idle(runtime, has_consumed_binding=True)
    entered = Event()
    release = Event()
    original_setattr = MachineRuntime.__setattr__
    pause_publication = True

    def delayed_setattr(self, name, value):
        original_setattr(self, name, value)
        if self is runtime and pause_publication and name == "upgrade_pending_projects":
            entered.set()
            assert release.wait(5)

    monkeypatch.setattr(MachineRuntime, "__setattr__", delayed_setattr)
    result = []
    worker = Thread(target=lambda: result.append(discover_registered_upgrades(runtime, force=True)))
    worker.start()
    assert entered.wait(5)

    stale = discover_registered_upgrades(runtime)

    assert stale["discovery_stale"] is True
    assert stale["aggregate_state"] == "unknown"
    assert runtime.upgrade_discovery_unknown is True
    assert not can_exit_when_idle(runtime, has_consumed_binding=True)
    pause_publication = False
    release.set()
    worker.join(5)
    assert not worker.is_alive()
    assert runtime.upgrade_discovery_unknown is False
    assert result[0]["all_roots_complete"] is True


def test_upgrade_advance_rebuilds_until_registry_revision_is_stable(tmp_path: Path, monkeypatch) -> None:
    configs = [_config(tmp_path / name) for name in ("first", "second", "third")]
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(configs[0].shared_root, configs[0].machine_name)
    original_discover = UpgradeCoordinator.discover
    calls = 0

    def changing_discover(coordinator):
        nonlocal calls
        calls += 1
        if calls <= 2:
            cfg = configs[calls]
            runtime.add_binding(cfg.shared_root, cfg.machine_name)
        return original_discover(coordinator)

    monkeypatch.setattr(UpgradeCoordinator, "discover", changing_discover)

    advance_registered_upgrades(runtime, force_discovery=True)

    revision, bindings = runtime.load_registry_snapshot()
    assert runtime.upgrade_registry_revision == revision
    assert runtime.upgrade_discovery_unknown is False
    assert set(runtime.upgrade_discovery_projects) == {binding.project_id for binding in bindings}


def test_machine_budget_rotates_projects_without_losing_queued_work(tmp_path: Path, online_migration) -> None:
    first_cfg = _config(tmp_path / "first")
    second_cfg = _config(tmp_path / "second")
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(first_cfg.shared_root, first_cfg.machine_name)
    runtime.add_binding(second_cfg.shared_root, second_cfg.machine_name)
    budget = MachineUpgradeBudget(
        max_projects=1,
        max_slices=1,
        max_records=1,
        max_metadata_ops=8,
        max_io_bytes=64 * 1024,
    )

    first = advance_registered_upgrades(runtime, budget=budget)
    second = advance_registered_upgrades(runtime, budget=budget)

    assert first["projects"][0]["project_id"] != second["projects"][0]["project_id"]
    assert first["budget_used"] == {
        "records": 1,
        "metadata_ops": 8,
        "io_bytes": 64 * 1024,
        "workers": 1,
        "queued_work": 1,
    }
    _revision, bindings = runtime.load_registry()
    assert set(first["pending_project_ids"]) == {binding.project_id for binding in bindings}


def test_advance_recomputes_aggregate_after_final_slice(tmp_path: Path, monkeypatch) -> None:
    from qqtools.plugins.qexp.agent import upgrade_discovery as machine_upgrade

    cfg = _config(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    runtime.upgrade_runnable_projects = {binding.project_id}
    monkeypatch.setattr(
        machine_upgrade,
        "discover_registered_upgrades",
        lambda *_args, **_kwargs: {
            "projects": [{"project_id": binding.project_id, "state": "runnable", "pending": True}],
            "pending_project_ids": [binding.project_id],
            "runnable_project_ids": [binding.project_id],
            "discovery_source": "machine_registry",
        },
    )
    monkeypatch.setattr(
        UpgradeCoordinator,
        "status",
        lambda _self: {
            "migrations": [
                {
                    "state": "runnable",
                    "max_records_per_slice": 1,
                    "max_metadata_ops_per_slice": 1,
                    "max_io_bytes_per_slice": 1,
                }
            ]
        },
    )
    monkeypatch.setattr(
        UpgradeCoordinator,
        "advance",
        lambda _self: {
            "project_id": binding.project_id,
            "state": "complete",
            "pending": False,
            "can_run": False,
            "admission_blocked": False,
            "blockers": [],
        },
    )

    result = advance_registered_upgrades(runtime)

    assert result["pending_project_ids"] == []
    assert result["aggregate_state"] == "complete"
    assert result["all_roots_complete"] is True


def test_inaccessible_discovery_is_retained_and_reprobed(tmp_path: Path, monkeypatch, online_migration) -> None:
    cfg = _config(tmp_path)
    runtime = MachineRuntime(tmp_path / "machine-runtime")
    initialize_machine(runtime, "gpu-1", agent_mode="on_demand")
    runtime.add_binding(cfg.shared_root, cfg.machine_name)
    original_discover = UpgradeCoordinator.discover

    def inaccessible(*args, **kwargs):
        raise OSError("temporary shared storage outage")

    monkeypatch.setattr(UpgradeCoordinator, "discover", inaccessible)
    first = discover_registered_upgrades(runtime)
    assert first["pending_project_ids"]
    advanced = advance_registered_upgrades(runtime, force_discovery=True)
    assert advanced["projects"] == []
    assert advanced["aggregate_state"] == "inaccessible"
    assert advanced["inaccessible_projects"]
    assert advanced["all_roots_complete"] is False
    monkeypatch.setattr(UpgradeCoordinator, "discover", original_discover)
    runtime.upgrade_probe_deadlines[next(iter(runtime.upgrade_pending_projects))] = 0.0
    recovered = discover_registered_upgrades(runtime)
    assert recovered["pending_project_ids"]
    assert runtime.upgrade_runnable_projects


def test_pause_intent_survives_a_busy_coordinator(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    registry = MigrationRegistry([_OnlinePlugin()])
    coordinator = UpgradeCoordinator(cfg, registry=registry)
    coordinator.discover()
    lock_path = shared_paths(cfg.shared_root)["locks"] / "upgrade.lock"
    with exclusive(lock_path):
        paused = coordinator.request_pause("stop after this slice")
        assert paused["state"] == "pause_pending"
    restarted = UpgradeCoordinator(cfg, registry=registry)
    assert restarted.advance()["state"] == "paused"


def test_registry_sorts_dependencies_and_rejects_cycles() -> None:
    class Z(MigrationPlugin):
        spec = MigrationSpec("z", "schema-7", "z", ("schema-7",), ("schema-7",))

    class A(MigrationPlugin):
        spec = MigrationSpec("a", "schema-7", "a", ("schema-7",), ("schema-7",), dependencies=("z",))

    assert [plugin.spec.name for plugin in MigrationRegistry([A(), Z()]).values()] == ["z", "a"]

    class Loop(MigrationPlugin):
        spec = MigrationSpec("loop", "schema-7", "loop", ("schema-7",), ("schema-7",), dependencies=("loop",))

    with pytest.raises(ValueError, match="itself"):
        MigrationRegistry([Loop()])


def test_repair_snapshot_write_cannot_exceed_migration_io_budget(tmp_path: Path) -> None:
    apply_calls: list[str] = []

    class OversizedRepairSnapshot(MigrationPlugin):
        spec = MigrationSpec(
            "oversized-repair-snapshot",
            "schema-7",
            "oversized-repair-snapshot",
            ("schema-7",),
            ("schema-7",),
            max_io_bytes_per_slice=32,
        )

        def is_applicable(self, cfg) -> bool:
            del cfg
            return True

        def plan_repair(self, context, target: str):
            del context
            return {
                "target": target,
                "evidence": ["test-record"],
                "intended_changes": ["test-repair"],
                "snapshot_ready": True,
            }

        def repair_snapshot(self, context):
            del context
            return {"payload": "x" * 4096}

        def apply_repair(self, context, plan):
            del context, plan
            apply_calls.append("called")
            return {"applied": True}

    cfg = _config(tmp_path)
    coordinator = UpgradeCoordinator(cfg, registry=MigrationRegistry([OversizedRepairSnapshot()]))
    coordinator.discover()
    coordinator.request_pause("test oversized repair snapshot")
    repair = coordinator.inspect_repair("oversized-repair-snapshot")

    with pytest.raises(DeterministicUpgradeError, match="I/O bytes budget"):
        coordinator.apply_repair(repair["repair_id"])

    snapshot_path = shared_paths(cfg.shared_root)["upgrade_repairs"] / f"{repair['repair_id']}.snapshot.json"
    assert not snapshot_path.exists()
    assert apply_calls == []
    assert coordinator.status()["repair"]["state"] == "planned"


def test_upgrade_storage_rejects_actual_json_write_over_io_budget(tmp_path: Path) -> None:
    class OverIoBudget(MigrationPlugin):
        spec = MigrationSpec(
            "over-io-budget",
            "schema-7",
            "over-io-budget",
            ("schema-7",),
            ("schema-7",),
            max_io_bytes_per_slice=32,
        )

        def is_applicable(self, cfg) -> bool:
            del cfg
            return True

        def expansion(self, context) -> PhaseResult:
            context.storage.atomic_replace(
                context.cfg.shared_root / "operations" / "too-large.json", {"value": "x" * 64}
            )
            return PhaseResult("complete")

    coordinator = UpgradeCoordinator(_config(tmp_path), registry=MigrationRegistry([OverIoBudget()]))
    coordinator.discover()
    status = coordinator.advance()
    assert status["state"] == "repair_required"
    assert "I/O bytes budget" in status["blockers"][0]


def test_phase_cannot_bypass_storage_budget_with_global_json_store(tmp_path: Path) -> None:
    class BypassStorage(MigrationPlugin):
        spec = MigrationSpec(
            "bypass-storage",
            "schema-7",
            "bypass-storage",
            ("schema-7",),
            ("schema-7",),
            max_io_bytes_per_slice=32,
        )

        def is_applicable(self, cfg) -> bool:
            del cfg
            return True

        def expansion(self, context) -> PhaseResult:
            atomic_replace(context.cfg.shared_root / "operations" / "bypass.json", {"value": "x" * 4096})
            return PhaseResult("complete")

    coordinator = UpgradeCoordinator(_config(tmp_path), registry=MigrationRegistry([BypassStorage()]))
    coordinator.discover()
    status = coordinator.advance()
    assert status["state"] == "repair_required"
    assert "must use UpgradeContext.storage" in status["blockers"][0]


def test_activation_predicate_cannot_bypass_storage_budget(tmp_path: Path) -> None:
    class PredicateBypass(MigrationPlugin):
        spec = MigrationSpec(
            "predicate-bypass",
            "schema-7",
            "predicate-bypass",
            ("schema-7",),
            ("schema-7",),
            phases=("audit", "activation"),
        )

        def is_applicable(self, cfg) -> bool:
            del cfg
            return True

        def activation_ready(self, context) -> bool:
            atomic_replace(
                context.cfg.shared_root / "operations" / "predicate-bypass.json",
                {"value": "unmetered"},
            )
            return True

    coordinator = UpgradeCoordinator(_config(tmp_path), registry=MigrationRegistry([PredicateBypass()]))
    coordinator.discover()
    assert coordinator.advance()["phase"] == "activation"

    status = coordinator.advance()
    assert status["state"] == "repair_required"
    assert "migration callbacks must use UpgradeContext.storage" in status["blockers"][0]


def test_phase_result_cannot_exceed_the_declared_record_budget(tmp_path: Path) -> None:
    class OverBudget(MigrationPlugin):
        spec = MigrationSpec(
            "over-budget",
            "schema-7",
            "over-budget",
            ("schema-7",),
            ("schema-7",),
            work_budget=1,
            max_records_per_slice=1,
        )

        def is_applicable(self, cfg) -> bool:
            del cfg
            return True

        def expansion(self, context) -> PhaseResult:
            del context
            return PhaseResult("complete", work_items=2)

    coordinator = UpgradeCoordinator(_config(tmp_path), registry=MigrationRegistry([OverBudget()]))
    coordinator.discover()
    status = coordinator.advance()
    assert status["state"] == "repair_required"
    assert "record budget" in status["blockers"][0]


def test_terminal_invariant_alone_cannot_reconcile_an_unrelated_failure(tmp_path):
    cfg = _config(tmp_path)
    coordinator = UpgradeCoordinator(cfg, registry=MigrationRegistry([_OnlinePlugin()]))
    coordinator.discover()
    path = shared_paths(cfg.shared_root)["upgrade_journal"]
    journal = read_json(path)
    item = journal["upgrade"]["migrations"]["test-online"]
    item.update(state="repair_required", phase="audit", error="upgrade protocol manifest protocol is stale")
    atomic_replace(path, journal)
    before = path.read_bytes()
    assert coordinator.discover()["migration_blocked"]
    assert path.read_bytes() == before


def test_generated_upgrade_inspection_command_targets_registered_project(tmp_path: Path, capsys) -> None:
    import json
    import shlex

    from qqtools.plugins.qexp.agent.project_admin import register_project
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.commands.status import project_status

    runtime = MachineRuntime(tmp_path / "nondefault machine's root")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    cfg = init_shared_root(tmp_path / "selected project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    binding = register_project(runtime, cfg.shared_root, "gpu-1").binding
    journal = {
        "upgrade": {
            "version": 1,
            "project_id": binding.project_id,
            "shared_root": str(cfg.shared_root),
            "pause": {},
            "revision": 1,
            "updated_at": "2026-11-24T00:00:00Z",
            "migrations": {
                "task-dependencies-v2": {
                    "name": "task-dependencies-v2",
                    "state": "repair_required",
                    "phase": "backfill",
                    "admission_blocked": False,
                    "error": "diagnostic fixture requiring repair",
                }
            },
        }
    }
    atomic_replace(shared_paths(cfg.shared_root)["upgrade_journal"], journal)
    result = project_status(cfg, selection_source="explicit", machine_runtime=runtime)
    command = shlex.split(result["next_actions"][0])
    assert command[:3] == ["qexp", "--machine-runtime-root", str(runtime.root)]
    assert command[-2:] == ["--project", binding.project_id]
    assert main([*command[1:], "--format", "json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert binding.project_id in json.dumps(inspected)
    assert inspected["root_state"] == "ready"
    assert "repair_required" in json.dumps(inspected)
    assert any("task-dependencies-v2" in reason and "unsupported" in reason for reason in inspected["blockers"])


@pytest.mark.parametrize("damage", ["capability", "schema_version", "group_activation"])
def test_upgrade_status_reports_root_admission_failures(tmp_path: Path, capsys, damage: str) -> None:
    import json

    from qqtools.plugins.qexp.agent.project_admin import register_project
    from qqtools.plugins.qexp.cli.entrypoint import main

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    binding = register_project(runtime, cfg.shared_root, "gpu-1").binding
    paths = shared_paths(cfg.shared_root)
    if damage == "capability":
        path = paths["schema"] / "version.json"
        value = read_json(path)
        value["schema"]["required_capabilities"].append("unknown-extension")
        atomic_replace(path, value)
    elif damage == "schema_version":
        atomic_replace(paths["schema"] / "version.json", {"schema": {"version": 6}})
    else:
        (cfg.shared_root / "operations/group-service-v1/layout.json").unlink()
    direct = UpgradeCoordinator(cfg).status()
    assert direct["root_state"] == "unverified"
    assert direct["state"] == "repair_required"
    assert direct["pending"] and direct["admission_blocked"]
    with pytest.raises(RuntimeError):
        binding.root_config()
    discovered = discover_registered_upgrades(runtime, force=True)["projects"][0]
    assert discovered["state"] == "repair_required"
    assert discovered["pending"] and discovered["admission_blocked"]
    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "admin",
                "upgrade",
                "status",
                "--project",
                binding.project_id,
                "--format",
                "json",
            ]
        )
        == 0
    )
    status = json.loads(capsys.readouterr().out)
    assert status["state"] == "repair_required"
    assert status["pending"] and status["admission_blocked"]
    assert status["blockers"]


@pytest.mark.parametrize("record", ["schema", "group_layout"])
def test_upgrade_status_preserves_transient_io_failure(tmp_path: Path, monkeypatch, record: str) -> None:
    from qqtools.plugins.qexp.agent.project_admin import register_project
    from qqtools.plugins.qexp.runtime import project_format
    from qqtools.plugins.qexp.runtime.group_discovery import locator

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project" / ".qexp", "gpu-1", runtime_root=tmp_path / "partition")
    register_project(runtime, cfg.shared_root, "gpu-1")
    if record == "schema":
        record_path = shared_paths(cfg.shared_root)["schema"] / "version.json"
        module, reader = project_format, "read_json_limited"
    else:
        record_path = locator.group_service_root(cfg.shared_root) / "layout.json"
        module, reader = locator, "_read_json"
    read = getattr(module, reader)

    def fail_read(path, **kwargs):
        if path == record_path:
            raise OSError("transient storage failure")
        return read(path, **kwargs)

    monkeypatch.setattr(module, reader, fail_read)
    direct = UpgradeCoordinator(cfg).status()
    assert direct["state"] == "inaccessible"
    assert direct["pending"] and not direct["admission_blocked"]
    assert any("transient storage failure" in blocker for blocker in direct["blockers"])

    discovered = discover_registered_upgrades(runtime, force=True)["projects"][0]
    assert discovered["state"] == "inaccessible"
    assert discovered["pending"] and not discovered["admission_blocked"]
    assert any("transient storage failure" in blocker for blocker in discovered["blockers"])


def test_project_status_distinguishes_unavailable_attempt_log_from_upgrade_work(tmp_path: Path, capsys) -> None:
    import json

    from qqtools.plugins.qexp.agent.project_admin import register_project
    from qqtools.plugins.qexp.cli.entrypoint import main
    from qqtools.plugins.qexp.runtime.attempt_logs import new_generation

    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg = init_shared_root(tmp_path / "project/.qexp", "gpu-1", runtime_root=tmp_path / "partition")
    binding = register_project(runtime, cfg.shared_root, "gpu-1").binding
    generation = cfg.shared_root / "schema/attempt-log-generation.json"
    value = new_generation()
    value["attempt_log_generation"]["previously_verified_generation"] = read_json(generation)["attempt_log_generation"][
        "generation"
    ]
    atomic_replace(generation, value)
    assert (
        main(
            [
                "--machine-runtime-root",
                str(runtime.root),
                "admin",
                "upgrade",
                "status",
                "--project",
                binding.project_id,
                "--format",
                "json",
            ]
        )
        == 0
    )
    status = json.loads(capsys.readouterr().out)
    assert status["attempt_logs"]["reason"] == "current_attempt_log_unavailable"
    assert status["state"] == "idle" and status["pending"] is False
