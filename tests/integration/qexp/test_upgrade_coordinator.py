from __future__ import annotations

import json
from pathlib import Path
from threading import Event, Thread

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.idle_exit import can_exit_when_idle
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.task import submit as submit_task
from qqtools.plugins.qexp.layout import read_schema_version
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
    upgrade_journal_path,
)
from qqtools.plugins.qexp.runtime.upgrade.machine import (
    MachineUpgradeBudget,
    advance_registered_upgrades,
    discover_registered_upgrades,
    inspect_registered_upgrades,
)
from tests.helpers.qexp.legacy_attempt_logs import restore_pre_bridge_log_layout
from tests.helpers.qexp_discovery import isolated_group

pytestmark = pytest.mark.integration


class _OnlinePlugin(MigrationPlugin):
    spec = MigrationSpec(
        name="test-online",
        source_protocol="schema-6",
        target_protocol="schema-6-online",
        compatible_readers=("schema-6", "schema-6-online"),
        compatible_writers=("schema-6", "schema-6-online"),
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


def test_default_production_migration_activates_additive_capability(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest_path = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest_path.unlink()
    schema_path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(schema_path)
    schema["schema"].pop("protocol", None)
    atomic_replace(schema_path, schema)
    coordinator = UpgradeCoordinator(cfg)

    assert coordinator.discover()["state"] == "runnable"
    while coordinator.status()["pending"]:
        coordinator.advance()

    assert read_schema_version(cfg) == 6
    schema = read_json(schema_path)
    manifest = read_json(manifest_path)["upgrade_protocol_manifest"]
    assert "protocol" not in schema["schema"]
    assert manifest["protocol"] == "metadata:upgrade-journal-v1"
    assert manifest["schema_digest"]
    restarted = UpgradeCoordinator(cfg)
    assert restarted.status()["pending"] is False
    submitted = submit_task(cfg, ["echo", "upgrade-reload"])
    assert submitted.task_id


def test_machine_upgrade_discovery_is_cached_until_registry_changes(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    (cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json").unlink()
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


def test_machine_budget_rotates_projects_without_losing_queued_work(tmp_path: Path) -> None:
    first_cfg = _config(tmp_path / "first")
    second_cfg = _config(tmp_path / "second")
    (first_cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json").unlink()
    (second_cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json").unlink()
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
    from qqtools.plugins.qexp.runtime.upgrade import machine as machine_upgrade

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


def test_inaccessible_discovery_is_retained_and_reprobed(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    (cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json").unlink()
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
        spec = MigrationSpec("z", "schema-6", "z", ("schema-6",), ("schema-6",))

    class A(MigrationPlugin):
        spec = MigrationSpec("a", "schema-6", "a", ("schema-6",), ("schema-6",), dependencies=("z",))

    assert [plugin.spec.name for plugin in MigrationRegistry([A(), Z()]).values()] == ["z", "a"]

    class Loop(MigrationPlugin):
        spec = MigrationSpec("loop", "schema-6", "loop", ("schema-6",), ("schema-6",), dependencies=("loop",))

    with pytest.raises(ValueError, match="itself"):
        MigrationRegistry([Loop()])


def test_production_repair_plans_missing_manifest_and_rejects_schema_staleness(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest.unlink()
    coordinator = UpgradeCoordinator(cfg)
    coordinator.discover()
    assert coordinator.request_pause("inspect absent manifest")["state"] == "paused"
    repair = coordinator.inspect_repair("upgrade-journal-v1")
    assert repair["plan"]["manifest_missing"] is True
    schema_path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(schema_path)
    schema["schema"]["created_at"] = "changed-after-repair-plan"
    atomic_replace(schema_path, schema)
    with pytest.raises(Exception, match="schema version record changed"):
        coordinator.apply_repair(repair["repair_id"])


def test_production_audit_rejects_manifest_when_schema_changes_after_expansion(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest_path = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest_path.unlink()
    schema_path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(schema_path)
    schema["schema"].pop("protocol", None)
    atomic_replace(schema_path, schema)
    coordinator = UpgradeCoordinator(cfg)

    coordinator.discover()
    assert coordinator.advance()["phase"] == "audit"
    schema = read_json(schema_path)
    schema["schema"]["created_at"] = "changed-after-expansion"
    atomic_replace(schema_path, schema)

    status = coordinator.advance()
    assert status["state"] == "repair_required"
    assert "schema digest is stale" in status["blockers"][0]


def test_production_activation_rejects_schema_changed_after_audit(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest_path = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest_path.unlink()
    schema_path = cfg.shared_root / "schema" / "version.json"
    schema = read_json(schema_path)
    schema["schema"].pop("protocol", None)
    atomic_replace(schema_path, schema)
    coordinator = UpgradeCoordinator(cfg)

    coordinator.discover()
    assert coordinator.advance()["phase"] == "audit"
    assert coordinator.advance()["phase"] == "activation"
    schema = read_json(schema_path)
    schema["schema"]["created_at"] = "changed-after-audit"
    atomic_replace(schema_path, schema)

    status = coordinator.advance()
    assert status["state"] == "repair_required"
    assert "schema digest is stale" in status["blockers"][0]
    assert read_json(schema_path)["schema"].get("protocol") is None


def test_production_activation_keeps_schema_readable_by_strict_legacy_reader(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest_path = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest_path.unlink()
    coordinator = UpgradeCoordinator(cfg)

    coordinator.discover()
    while coordinator.status()["pending"]:
        coordinator.advance()

    schema = read_json(cfg.shared_root / "schema" / "version.json")["schema"]
    assert set(schema) == {
        "name",
        "version",
        "minimum_reader_version",
        "created_at",
        "writer_capabilities",
        "required_capabilities",
    }
    assert schema["writer_capabilities"] == ["ready-v1"]
    assert read_schema_version(cfg) == 6


def test_repair_validation_rejects_manifest_corrupted_after_apply(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest_path = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest_path.unlink()
    coordinator = UpgradeCoordinator(cfg)
    coordinator.discover()
    assert coordinator.request_pause("repair manifest")["state"] == "paused"
    repair = coordinator.inspect_repair("upgrade-journal-v1")
    coordinator.apply_repair(repair["repair_id"])
    atomic_replace(manifest_path, {"upgrade_protocol_manifest": {"capability": "corrupt"}})

    validated = coordinator.validate_repair(repair["repair_id"])
    assert validated["state"] == "validation_failed"
    journal = read_json(shared_paths(cfg.shared_root)["upgrade_journal"])
    assert "repair_terminal_invariant" in (journal["upgrade"]["migrations"]["upgrade-journal-v1"]["error"])


def test_repair_resume_rechecks_manifest_after_successful_validation(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest_path = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest_path.unlink()
    coordinator = UpgradeCoordinator(cfg)
    coordinator.discover()
    assert coordinator.request_pause("repair manifest")["state"] == "paused"
    repair = coordinator.inspect_repair("upgrade-journal-v1")
    coordinator.apply_repair(repair["repair_id"])
    assert coordinator.validate_repair(repair["repair_id"])["state"] == "validated"
    atomic_replace(manifest_path, {"upgrade_protocol_manifest": {"capability": "corrupt"}})

    with pytest.raises(DeterministicUpgradeError, match="repair_terminal_invariant"):
        coordinator.resume()
    assert coordinator.status()["state"] == "paused"
    assert coordinator.status()["pending"] is True


def test_repair_snapshot_write_cannot_exceed_migration_io_budget(tmp_path: Path) -> None:
    apply_calls: list[str] = []

    class OversizedRepairSnapshot(MigrationPlugin):
        spec = MigrationSpec(
            "oversized-repair-snapshot",
            "schema-6",
            "oversized-repair-snapshot",
            ("schema-6",),
            ("schema-6",),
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


def test_completed_production_migration_detects_missing_terminal_manifest(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    manifest_path = cfg.shared_root / "operations" / "upgrades" / "protocol-manifest.json"
    manifest_path.unlink()
    coordinator = UpgradeCoordinator(cfg)
    coordinator.discover()
    while coordinator.status()["pending"]:
        coordinator.advance()

    manifest_path.unlink()
    restarted = UpgradeCoordinator(cfg)
    assert restarted.status()["state"] == "repair_required"
    discovered = restarted.discover()
    assert discovered["state"] == "repair_required"
    assert discovered["pending"] is True
    assert discovered["migrations"][0]["state"] == "repair_required"


def test_upgrade_storage_rejects_actual_json_write_over_io_budget(tmp_path: Path) -> None:
    class OverIoBudget(MigrationPlugin):
        spec = MigrationSpec(
            "over-io-budget",
            "schema-6",
            "over-io-budget",
            ("schema-6",),
            ("schema-6",),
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
            "schema-6",
            "bypass-storage",
            ("schema-6",),
            ("schema-6",),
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
            "schema-6",
            "predicate-bypass",
            ("schema-6",),
            ("schema-6",),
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
            "schema-6",
            "over-budget",
            ("schema-6",),
            ("schema-6",),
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


@pytest.mark.parametrize("damage", [None, "schema", "unknown_writer"])
def test_released_manifest_before_ready_bootstrap_is_recognized_exactly(tmp_path, damage):
    from qqtools.plugins.qexp.runtime.upgrade.production import UpgradeJournalMigration, _digest

    cfg = _config(tmp_path)
    schema_path = cfg.shared_root / "schema/version.json"
    schema = read_json(schema_path)
    released_schema = {
        "schema": {key: value for key, value in schema["schema"].items() if key != "writer_capabilities"}
    }
    # Released bootstrap predates the later independently fenced capabilities.
    released_schema["schema"]["required_capabilities"] = [
        item
        for item in released_schema["schema"]["required_capabilities"]
        if item
        not in {
            "task-observation-v1",
            "submission-group-publication-v1",
            "task-dependencies-v2",
            "registration-replacement-v1",
            "group-working-set-v1",
            "idle-job-activation-writers-v1",
            "standard-attempt-logs-v1",
        }
    ]
    path = cfg.shared_root / "operations/upgrades/protocol-manifest.json"
    manifest = read_json(path)
    manifest["upgrade_protocol_manifest"]["schema_digest"] = _digest(released_schema)
    atomic_replace(path, manifest)
    if damage == "schema":
        schema["schema"]["created_at"] = "changed-base-schema"
    elif damage == "unknown_writer":
        schema["schema"]["writer_capabilities"].append("unknown-writer")
    atomic_replace(schema_path, schema)
    assert UpgradeJournalMigration().is_applicable(cfg) is (damage is not None)
    if damage is None:
        status = UpgradeCoordinator(cfg).discover()
        assert not status["pending"] and not status["migration_blocked"]
        assert read_json(path) == manifest


@pytest.mark.parametrize(
    "obstruction",
    [
        None,
        "pause",
        "pause_intent",
        "repair",
        "in_flight",
        "schema",
        "other_error",
        "other_phase",
        "schema_busy",
        "upgrade_busy",
        "pause_during_proof",
    ],
)
def test_released_false_positive_journal_reconciles_only_proven_terminal_state(tmp_path, monkeypatch, obstruction):
    from qqtools.plugins.qexp.runtime.upgrade import production

    cfg = _config(tmp_path)
    schema_path = cfg.shared_root / "schema/version.json"
    schema = read_json(schema_path)
    original = {"schema": {key: value for key, value in schema["schema"].items() if key != "writer_capabilities"}}
    manifest_path = cfg.shared_root / "operations/upgrades/protocol-manifest.json"
    manifest = read_json(manifest_path)
    # Keep this source fingerprint faithful to the actual released bootstrap.
    original["schema"]["required_capabilities"] = [
        item
        for item in original["schema"]["required_capabilities"]
        if item
        not in {
            "task-observation-v1",
            "submission-group-publication-v1",
            "task-dependencies-v2",
            "registration-replacement-v1",
            "group-working-set-v1",
            "idle-job-activation-writers-v1",
            "standard-attempt-logs-v1",
        }
    ]
    manifest["upgrade_protocol_manifest"]["schema_digest"] = production._digest(original)
    atomic_replace(manifest_path, manifest)
    coordinator = UpgradeCoordinator(cfg)
    # Reproduce the released peer's exact false-positive audit failure before
    # deploying the current terminal recognizer. No corrupt target data is repaired.
    with monkeypatch.context() as released:
        released.setattr(
            production, "_terminal_schema_matches", lambda value, fingerprint: fingerprint == production._digest(value)
        )
        assert coordinator.discover()["state"] == "runnable"
        assert coordinator.advance()["phase"] == "audit"
        assert coordinator.advance()["state"] == "repair_required"
    path = shared_paths(cfg.shared_root)["upgrade_journal"]
    journal = read_json(path)
    item = journal["upgrade"]["migrations"]["upgrade-journal-v1"]
    assert item["error"] == "upgrade protocol manifest protocol is stale"
    original_fence = item["fence_token"]
    if obstruction == "pause":
        journal["upgrade"]["pause"] = {"state": "requested", "reason": "operator inspection"}
    elif obstruction == "pause_intent":
        atomic_replace(shared_paths(cfg.shared_root)["upgrade_pause_intent"], {"pause_intent": {"state": "requested"}})
    elif obstruction == "repair":
        journal["upgrade"]["repair"] = {"state": "planned", "repair_id": "operator-repair"}
    elif obstruction == "in_flight":
        item["in_flight"] = True
    elif obstruction == "schema":
        schema["schema"]["created_at"] = "changed"
        atomic_replace(schema_path, schema)
    elif obstruction == "other_error":
        item["error"] = "an unrelated failure"
    elif obstruction == "other_phase":
        item["phase"], item["phase_index"] = "activation", 2
    atomic_replace(path, journal)
    before = path.read_bytes()
    assert coordinator.status()["pending"]
    assert path.read_bytes() == before  # Inspection must never perform recovery.
    if obstruction == "pause_during_proof":
        predicate = production.UpgradeJournalMigration.can_reconcile_terminal_state

        def request_pause(plugin, context):
            result = predicate(plugin, context)
            assert result
            context.storage.atomic_replace(
                shared_paths(cfg.shared_root)["upgrade_pause_intent"], {"pause_intent": {"state": "requested"}}
            )
            return result

        monkeypatch.setattr(production.UpgradeJournalMigration, "can_reconcile_terminal_state", request_pause)
    if obstruction in {"schema_busy", "upgrade_busy"}:
        from qqtools.plugins.qexp.runtime.paths import lock_path

        locked_path = (
            lock_path(cfg.shared_root, "schema")
            if obstruction == "schema_busy"
            else cfg.shared_root / "locks/upgrade.lock"
        )
        with exclusive(locked_path):
            status = UpgradeCoordinator(cfg).discover()
    else:
        status = UpgradeCoordinator(cfg).discover()
    if obstruction is not None:
        assert status["pending"]
        assert path.read_bytes() == before
        return
    assert not status["pending"] and not status["migration_blocked"]
    after = read_json(path)["upgrade"]["migrations"]["upgrade-journal-v1"]
    assert after["state"] == "completed" and after["completed_at"]
    assert after["fence_token"] > original_fence
    assert after["error"] is None and after["next_retry_at"] is None
    assert read_json(manifest_path) == manifest
    assert read_json(schema_path) == schema
    completed = path.read_bytes()
    assert not UpgradeCoordinator(cfg).discover()["pending"]
    assert path.read_bytes() == completed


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


@pytest.mark.parametrize(
    ("source_size", "released_limit"),
    [(20 * 1024, 16 * 1024), (192 * 1024, 64 * 1024)],
)
def test_group_service_size_false_positive_retries_same_activation_phase(
    tmp_path, monkeypatch, source_size, released_limit
):
    from qqtools.plugins.qexp.runtime.group_discovery import activation, locator

    monkeypatch.setattr(activation, "__version__", "1.3.22")
    cfg = isolated_group(tmp_path, tail=0)
    locator.ensure_group_service_layout(cfg)
    source = shared_paths(cfg.shared_root)["submissions"] / "released-large-source.json"
    encoded = json.dumps(
        {
            "submission": {
                "operation_id": source.stem,
                "state": "prepared",
                "target_group": "experiment",
            }
        },
        separators=(",", ":"),
    ).encode()
    source.write_bytes(encoded + b" " * (source_size - len(encoded)))
    coordinator = UpgradeCoordinator(cfg, holder_id="patched-agent")
    status = coordinator.discover()

    for _ in range(2_000):
        status = coordinator.advance(force_retry=True)
        activation_record_path = activation.activation_path(cfg.shared_root)
        if not activation_record_path.exists():
            continue
        record = read_json(activation_record_path)
        migration = next(item for item in status["migrations"] if item["name"] == "group-service-v1")
        if (
            migration["phase"] == "activation"
            and record["state"] == "building"
            and record["bootstrap"]["phase"] == "submissions"
        ):
            break
    else:
        raise AssertionError("Group service activation did not reach the Submission bootstrap")

    journal_path = upgrade_journal_path(cfg)
    journal = read_json(journal_path)
    item = journal["upgrade"]["migrations"]["group-service-v1"]
    preserved = {
        key: item.get(key)
        for key in (
            "phase",
            "phase_index",
            "cursor",
            "audit_evidence",
            "detail",
            "work_items",
            "retry_count",
            "completed_at",
        )
    }
    original_fence = item["fence_token"]
    item.update(
        state="repair_required",
        in_flight=False,
        error=f"JSON record exceeds its {released_limit}-byte limit: {source}.",
        blocker="legacy size failure",
        next_retry_at="2099-01-01T00:00:00Z",
        next_probe_at="2099-01-01T00:00:01Z",
        admission_blocked=True,
    )
    atomic_replace(journal_path, journal)

    recovered = UpgradeCoordinator(cfg, holder_id="replacement-agent").discover()
    recovered_item = next(item for item in recovered["migrations"] if item["name"] == "group-service-v1")
    assert recovered_item["state"] == "runnable"
    assert recovered_item["error"] is None
    assert recovered_item["fence_token"] == original_fence + 1
    assert recovered_item["holder_id"] == "replacement-agent"
    assert {key: recovered_item.get(key) for key in preserved} == preserved
    assert recovered_item["blocker"] is None
    assert recovered_item["next_retry_at"] is None
    assert recovered_item["next_probe_at"] is None
    assert recovered_item["admission_blocked"] is False
    assert recovered_item["historical_retry"]["error"] == (
        f"JSON record exceeds its {released_limit}-byte limit: {source}."
    )
    assert recovered_item["historical_retry"]["reconciled_at"].endswith("Z")

    for _ in range(2_000):
        if not recovered["pending"]:
            break
        recovered = UpgradeCoordinator(cfg).advance(force_retry=True)
    else:
        raise AssertionError("Recovered Group service activation did not converge")

    assert recovered["state"] == "completed"
    assert activation.is_group_service_active(cfg.shared_root)


@pytest.mark.parametrize("obstruction", ["other_error", "oversized", "symlink"])
def test_group_service_size_failure_retry_rejects_unproven_source(tmp_path, monkeypatch, obstruction):
    from qqtools.plugins.qexp.runtime.group_discovery import activation, locator

    monkeypatch.setattr(activation, "__version__", "1.3.22")
    cfg = isolated_group(tmp_path, tail=0)
    locator.ensure_group_service_layout(cfg)
    source = shared_paths(cfg.shared_root)["submissions"] / "candidate.json"
    source.write_text('{"submission":{"operation_id":"candidate","state":"prepared","target_group":"demo"}}')
    coordinator = UpgradeCoordinator(cfg)
    status = coordinator.discover()
    for _ in range(2_000):
        status = coordinator.advance(force_retry=True)
        activation_record_path = activation.activation_path(cfg.shared_root)
        if not activation_record_path.exists():
            continue
        record = read_json(activation_record_path)
        migration = next(item for item in status["migrations"] if item["name"] == "group-service-v1")
        if (
            migration["phase"] == "activation"
            and record["state"] == "building"
            and record["bootstrap"]["phase"] == "submissions"
        ):
            break
    else:
        raise AssertionError("Group service activation did not reach the Submission bootstrap")

    if obstruction == "oversized":
        source.write_bytes(b"{}" + b" " * (64 * 1024))
    elif obstruction == "symlink":
        source.unlink()
        source.symlink_to(cfg.shared_root / "schema/version.json")
    journal_path = upgrade_journal_path(cfg)
    journal = read_json(journal_path)
    item = journal["upgrade"]["migrations"]["group-service-v1"]
    item.update(
        state="repair_required",
        in_flight=False,
        error=(
            "an unrelated failure"
            if obstruction == "other_error"
            else f"JSON record exceeds its 16384-byte limit: {source}."
        ),
    )
    atomic_replace(journal_path, journal)
    before = journal_path.read_bytes()

    blocked = UpgradeCoordinator(cfg).discover()

    assert blocked["state"] == "repair_required"
    assert journal_path.read_bytes() == before


def test_late_legacy_migration_keeps_its_canonical_journal_during_log_enrollment(tmp_path, monkeypatch):
    from qqtools.plugins.qexp.runtime.upgrade import attempt_logs
    from qqtools.plugins.qexp.runtime.upgrade.attempt_logs import StandardAttemptLogsMigration

    cfg = _config(tmp_path)
    restore_pre_bridge_log_layout(cfg)
    monkeypatch.setattr(attempt_logs, "__version__", "1.3.35")
    registry = MigrationRegistry([StandardAttemptLogsMigration()])
    coordinator = UpgradeCoordinator(cfg, registry=registry)
    coordinator.discover()
    path = upgrade_journal_path(cfg)
    before = read_json(path)["upgrade"]
    assert before["migrations"] == {}
    assert before["standard_attempt_log_migration"]["name"] == "standard-attempt-logs-v1"

    registry.register(_OnlinePlugin())
    coordinator.discover()
    saved = read_json(path)
    assert set(saved["upgrade"]["migrations"]) == {"test-online"}
    assert saved["upgrade"]["standard_attempt_log_migration"] == before["standard_attempt_log_migration"]
    # A released coordinator serializes the same journal after changing only
    # its known row. The bridge observes that exact cursor on the next read.
    saved["upgrade"]["migrations"]["test-online"]["cursor"] = "released-checkpoint"
    atomic_replace(path, saved)
    rows = {row["name"]: row for row in coordinator.status()["migrations"]}
    assert rows["test-online"]["cursor"] == "released-checkpoint"
    assert rows["standard-attempt-logs-v1"]["phase"] == "audit"
