"""Focused regression tests for Round-3 registration/lifecycle fixes (A-4, B-5, B-6, B-7, B-8, B-16)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp.app.cli.output import CliOutput, OutputKind, RenderContext, render
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.commands import setup_lifecycle
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.entry import worker as worker_mod
from qqtools.plugins.qexp.isolation.contracts import ValidateAndRenewRegistrationRequestPayload
from qqtools.plugins.qexp.kernel import (
    BootId,
    ClockObservation,
    ClockProviderKind,
    Incarnation,
    PrincipalKind,
    ReasonRef,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.machine import BusyLockYield, MachinePaths, ProjectBinding, ProjectRegistry, RegistryError
from qqtools.plugins.qexp.project import (
    ProjectStore,
    RegistrationOutcome,
    RegistrationRenewRequest,
    RetireMachineRequest,
)
from qqtools.plugins.qexp.storage import DurableStore


def _setup_runtime_and_project(tmp_path: Path, machine: str = "node-a") -> tuple[Path, Path, ProjectBinding]:
    rt = tmp_path / "runtime"
    shared = tmp_path / "proj" / ".qexp"
    setup_lifecycle.init_agent_runtime(rt, machine_name=machine, allow_volatile_for_test=True)
    setup_lifecycle.init_project(shared, machine_name=machine)
    binding = setup_lifecycle.register_project(
        rt, shared, enabled=True, machine_name=machine, allow_volatile_for_test=True
    )
    return rt, shared, binding


def _clock(at: datetime) -> ClockObservation:
    return ClockObservation(
        observation_id="obs-r3-test",
        provider=ClockProviderKind.CHRONY,
        observed_at=at,
        monotonic_observed_at=time.monotonic(),
        boot_id=BootId("00000000-0000-4000-8000-000000000001"),
        lower_error_seconds=0.0,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.005,
    )


def _cli_actor(binding: ProjectBinding) -> VerifiedActor:
    return VerifiedActor.for_principal(
        PrincipalKind.CLI,
        machine_name=binding.machine_name,
        runtime_id=binding.runtime_id,
        registration_generation=binding.binding_generation,
    )


def test_a4_register_project_sets_and_renews_bounded_lease_ttl(tmp_path: Path) -> None:
    """A-4a/b: register_project sets bounded lease_expires_at and repeat registration renews/backfills it."""
    rt, shared, binding = _setup_runtime_and_project(tmp_path)
    pstore = ProjectStore(shared, storage=DurableStore())
    reg = pstore.reader.read_machine_registration(binding.machine_name, ensure_durable=False)
    assert reg is not None
    assert reg.lease_expires_at is not None

    # Repeat registration on the same eligible runtime renews/advances revision and bounded expiry.
    first_expiry = reg.lease_expires_at
    binding_2 = setup_lifecycle.register_project(
        rt, shared, enabled=True, machine_name=binding.machine_name, allow_volatile_for_test=True
    )
    assert binding_2.binding_generation == binding.binding_generation
    reg_2 = pstore.reader.read_machine_registration(binding.machine_name, ensure_durable=False)
    assert reg_2 is not None
    assert reg_2.lease_expires_at is not None
    assert reg_2.rev > reg.rev
    assert reg_2.lease_expires_at >= first_expiry


def test_a4_worker_handle_registration_passes_ttl_only_on_renew(tmp_path: Path) -> None:
    """A-4c: worker _handle_registration passes authoritative lease_ttl_seconds only when action='renew'."""
    _rt, shared, binding = _setup_runtime_and_project(tmp_path)
    captured: list[RegistrationRenewRequest] = []
    real_store = ProjectStore(shared, storage=DurableStore())

    class _SpyStore:
        reader = real_store.reader

        def validate_and_renew_registration(
            self, req: RegistrationRenewRequest, *, actor: Any, fence: Any = None, budget: Any = None
        ) -> RegistrationOutcome:
            captured.append(req)
            return real_store.validate_and_renew_registration(req, actor=actor, fence=fence, budget=budget)

    ctx = SimpleNamespace(
        store=_SpyStore(),
        registration_generation=binding.binding_generation,
        actor=_cli_actor(binding),
        mutation_fence=None,
    )
    budget = WorkBudget(
        WorkBudgetPolicy(items_limit=10, operations_limit=10, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    reg_before = real_store.reader.read_machine_registration(binding.machine_name, ensure_durable=False)
    assert reg_before is not None
    results = []
    for action in ("validate", "renew"):
        env = SimpleNamespace(
            runtime_id=binding.runtime_id,
            payload=ValidateAndRenewRegistrationRequestPayload(
                action=action,
                machine_name=binding.machine_name,
                expected_registration_gen=binding.binding_generation,
            ),
        )
        res = worker_mod._handle_registration(ctx, env, budget)  # type: ignore[arg-type]
        assert res.payload is not None
        assert res.payload.eligible is True
        results.append(res.payload)

    assert len(captured) == 2
    assert captured[0].validate_only is True
    assert captured[0].lease_ttl_seconds is None
    assert results[0].registration_revision == reg_before.rev
    assert results[0].lease_expires_at == reg_before.lease_expires_at
    assert captured[1].validate_only is False
    assert captured[1].lease_ttl_seconds == pytest.approx(float(real_store.reader.read_lease_policy().ttl_seconds))
    assert results[1].registration_revision > reg_before.rev
    assert results[1].lease_expires_at is not None


def test_b8_retired_machine_reregister_with_adopt_existing_mints_fresh_generation(tmp_path: Path) -> None:
    """B-8: retired registration with retained local binding mints fresh generation on allow_supersede=True."""
    rt, shared, binding = _setup_runtime_and_project(tmp_path)
    pstore = ProjectStore(shared, storage=DurableStore())
    old_gen = binding.binding_generation
    future = datetime.now(timezone.utc) + timedelta(minutes=10)
    pstore.retire_machine(
        RetireMachineRequest(
            machine_name=binding.machine_name,
            expected_generation=old_gen,
            reason="test_retire",
            now_utc=future,
        ),
        actor=_cli_actor(binding),
        reclaimer_clock=_clock(future),
    )
    retired = pstore.reader.read_machine_registration(binding.machine_name, ensure_durable=False)
    assert retired is not None and retired.status == "retired"

    # Without allow_supersede, re-registration does not reuse the retired generation successfully.
    with pytest.raises(OperationalError):
        setup_lifecycle.register_project(
            rt, shared, machine_name=binding.machine_name, allow_supersede=False, allow_volatile_for_test=True
        )

    # With allow_supersede=True, register_project mints a fresh generation and succeeds.
    re_bound = setup_lifecycle.register_project(
        rt, shared, machine_name=binding.machine_name, allow_supersede=True, allow_volatile_for_test=True
    )
    assert re_bound.binding_generation != old_gen
    active = pstore.reader.read_machine_registration(binding.machine_name, ensure_durable=False)
    assert active is not None
    assert active.status == "eligible"
    assert active.registration_generation == re_bound.binding_generation
    assert active.lease_expires_at is not None

    # Also mint a fresh generation when local binding carries a different stale generation than the retired record.
    gen_prev = re_bound.binding_generation
    future_2 = datetime.now(timezone.utc) + timedelta(minutes=20)
    pstore.retire_machine(
        RetireMachineRequest(
            machine_name=binding.machine_name,
            expected_generation=gen_prev,
            reason="test_retire_mismatch",
            now_utc=future_2,
        ),
        actor=VerifiedActor.for_principal(
            PrincipalKind.CLI,
            machine_name=binding.machine_name,
            runtime_id=binding.runtime_id,
            registration_generation=gen_prev,
        ),
        reclaimer_clock=_clock(future_2),
    )
    stale_local_gen = Incarnation("gen-stale-local")
    reg = ProjectRegistry(MachinePaths.resolve(rt, allow_volatile_for_test=True))
    reg.upsert_binding(
        ProjectBinding(
            project_id=re_bound.project_id,
            shared_root=re_bound.shared_root,
            machine_name=re_bound.machine_name,
            enabled=False,
            binding_generation=stale_local_gen,
            runtime_id=re_bound.runtime_id,
            runtime_root=re_bound.runtime_root,
        )
    )
    re_bound_2 = setup_lifecycle.register_project(
        rt, shared, machine_name=binding.machine_name, allow_supersede=True, allow_volatile_for_test=True
    )
    assert re_bound_2.binding_generation not in {old_gen, gen_prev, stale_local_gen}


def test_b5_b6_enable_revalidates_shared_registration_and_outcome_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-5 & B-6: enable revalidates shared registration; disable stays local; outcome reports 4 states cleanly."""
    rt, shared, binding = _setup_runtime_and_project(tmp_path)
    pstore = ProjectStore(shared, storage=DurableStore())

    # Disable returns ProjectBinding for legacy callers and outcome dict for new callers.
    disabled = setup_lifecycle.disable_project(rt, shared, allow_volatile_for_test=True)
    assert isinstance(disabled, ProjectBinding)
    assert disabled.enabled is False

    # Retire shared registration; enable must fail closed and leave binding disabled.
    future = datetime.now(timezone.utc) + timedelta(minutes=10)
    pstore.retire_machine(
        RetireMachineRequest(
            machine_name=binding.machine_name,
            expected_generation=binding.binding_generation,
            reason="test_retire",
            now_utc=future,
        ),
        actor=_cli_actor(binding),
        reclaimer_clock=_clock(future),
    )
    with pytest.raises(OperationalError):
        setup_lifecycle.enable_project(rt, shared, allow_volatile_for_test=True)
    with pytest.raises(OperationalError):
        setup_lifecycle.set_project_enabled_outcome(rt, shared, True, allow_volatile_for_test=True)
    snap_after_refuse = ProjectRegistry(MachinePaths.resolve(rt, allow_volatile_for_test=True)).load_uncached()
    assert snap_after_refuse.bindings[0].enabled is False

    # Disable remains local-only (succeeds even when shared registration is retired).
    out_dis = setup_lifecycle.set_project_enabled_outcome(rt, shared, False, allow_volatile_for_test=True)
    assert out_dis["action"] == "project_disabled"
    assert out_dis["status"] == "committed"
    assert out_dis["requested_enabled"] is False
    assert out_dis["effective_enabled"] is False
    assert out_dis["inventory_converged"] is True
    assert out_dis["reason"] is None

    # Re-register to restore eligibility, then verify committed enable outcome.
    re_bound = setup_lifecycle.register_project(
        rt, shared, machine_name=binding.machine_name, allow_supersede=True, allow_volatile_for_test=True
    )
    assert re_bound.enabled is False
    out_en = setup_lifecycle.set_project_enabled_outcome(rt, shared, True, allow_volatile_for_test=True)
    assert out_en["action"] == "project_enabled"
    assert out_en["status"] == "committed"
    assert out_en["requested_enabled"] is True
    assert out_en["effective_enabled"] is True
    assert out_en["inventory_converged"] is True
    assert out_en["reason"] is None
    assert isinstance(out_en["registry_revision"], int)
    assert isinstance(out_en["inventory_revision"], int)

    # Simulate inventory_mirror_incomplete -> partially_committed.
    def _mirror_fail(*_a: Any, **_kw: Any) -> Any:
        raise RegistryError(
            "inventory_mirror_incomplete",
            "mirror failed",
            details={"registry_committed": True, "project_id": re_bound.project_id.value, "registry_revision": 99},
        )

    monkeypatch.setattr(ProjectRegistry, "set_enabled", _mirror_fail)
    out_partial = setup_lifecycle.set_project_enabled_outcome(rt, shared, False, allow_volatile_for_test=True)
    assert out_partial["status"] == "partially_committed"
    assert out_partial["effective_enabled"] is False
    assert out_partial["binding"]["enabled"] is False
    assert out_partial["inventory_converged"] is False
    assert out_partial["registry_revision"] == 99
    assert out_partial["inventory_revision"] is None
    assert out_partial["reason"] == "inventory_mirror_incomplete"

    # Simulate expected_revision_mismatch -> not_committed.
    def _cas_fail(*_a: Any, **_kw: Any) -> Any:
        raise RegistryError("expected_revision_mismatch", "stale rev")

    monkeypatch.setattr(ProjectRegistry, "set_enabled", _cas_fail)
    out_not = setup_lifecycle.set_project_enabled_outcome(rt, shared, False, allow_volatile_for_test=True)
    assert out_not["status"] == "not_committed"
    assert out_not["reason"] == "registry_not_committed"
    assert out_not["inventory_converged"] is None

    # Simulate BusyLockYield -> not_committed.
    def _busy_yield(*_a: Any, **_kw: Any) -> Any:
        return BusyLockYield("registry", ReasonRef("machine", "lock_busy"))

    monkeypatch.setattr(ProjectRegistry, "set_enabled", _busy_yield)
    out_busy = setup_lifecycle.set_project_enabled_outcome(rt, shared, False, allow_volatile_for_test=True)
    assert out_busy["status"] == "not_committed"
    assert out_busy["reason"] == "registry_not_committed"
    assert out_busy["inventory_converged"] is None


def test_b7_drain_parser_default_and_require_disabled_prerequisite(tmp_path: Path) -> None:
    """B-7: CLI --timeout defaults to None; drain_project(require_disabled=True) rejects enabled bindings."""
    parser = build_parser()
    args = parser.parse_args(["project", "drain", str(tmp_path)])
    assert args.wait is False
    assert args.timeout is None

    rt, shared, _binding = _setup_runtime_and_project(tmp_path)
    with pytest.raises(OperationalError) as exc_info:
        setup_lifecycle.drain_project(rt, shared, require_disabled=True, allow_volatile_for_test=True)
    assert exc_info.value.code == "binding_still_enabled"

    # Disable explicitly, then local-only drain must NOT invoke oneshot_port_factory.
    setup_lifecycle.disable_project(rt, shared, allow_volatile_for_test=True)
    called: list[bool] = []

    def _forbid_port(_rt: Path, _rid: Any) -> Any:
        called.append(True)
        raise AssertionError("oneshot_port_factory should not be called when wait=False and timeout_seconds=None")

    res = setup_lifecycle.drain_project(
        rt, shared, require_disabled=True, allow_volatile_for_test=True, oneshot_port_factory=_forbid_port
    )
    assert called == []
    assert res.outcome in {"drained", "partial"}


def test_b16_project_list_details_shows_inventory_divergence() -> None:
    """B-16: project list --details shows per-row Inventory status and divergence Notes."""
    diverged_payload = {
        "registry_revision": 4,
        "inventory_revision": 3,
        "projects": [
            {
                "project_id": "proj-a",
                "shared_root": "/tmp/a/.qexp",
                "machine_name": "node-a",
                "effective_enabled": False,
                "enabled": False,
                "inventory_enabled": True,
                "inventory_converged": False,
                "mount_available": True,
                "binding_generation": "gen-1",
            },
            {
                "project_id": "proj-b",
                "shared_root": "/tmp/b/.qexp",
                "machine_name": "node-a",
                "effective_enabled": True,
                "enabled": True,
                "inventory_enabled": True,
                "inventory_converged": True,
                "mount_available": True,
                "binding_generation": "gen-2",
            },
        ],
    }
    text = render(
        CliOutput(OutputKind.PROJECT_LIST, diverged_payload),
        RenderContext(details=True, color=False, unicode=False, terminal_width=180),
    )
    assert "Inventory" in text
    assert "enabled (diverged)" in text
    assert "synced" in text
    assert "effective: disabled, inventory: enabled" in text

    # Converged-only rows stay clean (Notes column pruned).
    converged_payload = {
        "registry_revision": 5,
        "inventory_revision": 5,
        "projects": [diverged_payload["projects"][1]],
    }
    clean_text = render(
        CliOutput(OutputKind.PROJECT_LIST, converged_payload),
        RenderContext(details=True, color=False, unicode=False, terminal_width=180),
    )
    assert "synced" in clean_text
    assert "Notes" not in clean_text
