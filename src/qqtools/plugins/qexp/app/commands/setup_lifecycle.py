"""Machine runtime setup, Format-7 project lifecycle, ``up``, ``down``, and ``CLI_DRAIN``."""

from __future__ import annotations

import os
import re
import secrets
import shlex
import socket
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from ..._pkg import module_path
from ...execution.ports import (
    CompletedTransitionEvent,
    ExecutionSyncResult,
    SyncOperationKey,
    SyncTicket,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
)
from ...execution.supervisor import AttemptSupervisor
from ...isolation.contracts import (
    BindingKey,
    IsolationReasonCode,
    ObserveScopeStateRequestPayload,
    OperationKind,
    PortRequest,
)
from ...isolation.oneshot import OneShotIsolatedPort
from ...kernel import (
    AcquisitionId,
    AuthorityStatus,
    ConflictError,
    EffectStatus,
    ExpectedRevision,
    FailClosedError,
    Incarnation,
    InstanceId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TxId,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
    format_utc_seconds,
)
from ...machine import (
    DEFAULT_MACHINE_RUNTIME_ROOT,
    AgentConfig,
    AgentLifecycleStore,
    AgentMode,
    BusyLockYield,
    CapacityLedger,
    CensusSnapshot,
    IdentityReplacementStore,
    LocalResponsibilityRecord,
    MachineConfigStore,
    MachineError,
    MachineIdentity,
    MachinePaths,
    ProjectBinding,
    ProjectRegistry,
    RecordUnlinked,
    RegistryError,
    RegistrySnapshot,
    ResponsibilityTransition,
    TransitionApplied,
    TransitionCasConflict,
    TransitionNotFound,
    diagnose_machine_identity,
)
from ...project import (
    FORMAT_VERSION,
    ProjectLayout,
    ProjectStore,
    RegisterMachineRequest,
    RegistrationRenewRequest,
    canonicalize_shared_root,
    read_project_identity,
    validate_project_schema,
)
from ...projections.observation.index import ObservationIndex
from ...storage import DurableStore, LockHierarchy, MutationFence, MutationFenceError, StorageError, os_env
from ..queries._task_io import PASSTHROUGH_ERRORS, assess_claim_ownership, is_supersede_attempt_eligible
from ..queries.facade import QueryFacade
from .context import resolve_project, runtime_root_flag
from .models import (
    AdoptionDisclosure,
    DownOutcome,
    DownResult,
    DrainOutcome,
    DrainResult,
    OperationalError,
    ProjectRegistrationResult,
    ProjectResolution,
    RemediationStep,
    UpPlan,
    UpResult,
    UsageError,
)

_MACHINE_NAME_BAD_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")
_DRAIN_BUDGET_OPS: Final[int] = 256
_DRAIN_POLL_SLEEP_S: Final[float] = 0.05
_ADOPTION_SCAN_MAX_TASKS: Final[int] = 2048
_ADOPTION_MAX_WARNINGS: Final[int] = 8


def _utc_now() -> str:
    return format_utc_seconds(datetime.now(timezone.utc))


def _coerce_machine_name(machine_name: MachineName | str | None) -> MachineName:
    if machine_name is None:
        raw = _MACHINE_NAME_BAD_RE.sub("-", socket.gethostname()).strip("-._") or "local"
        return MachineName(raw[:64])
    return machine_name if type(machine_name) is MachineName else MachineName(machine_name)


def _coerce_shared_root(shared_root: Path | str) -> Path:
    raw = Path(os.path.abspath(os.path.expanduser(os.fspath(shared_root))))
    return raw if raw.name == ".qexp" else raw / ".qexp"


def _resolve_up_control_root(paths: MachinePaths, target: Path | str) -> Path:
    """Resolve registered project ID or unique registered basename before raw path expansion."""
    raw = os.fspath(target)
    if raw and raw not in {".", ".."} and os.sep not in raw and (os.altsep is None or os.altsep not in raw):
        snap = None
        try:
            snap = ProjectRegistry(paths).load_uncached()
        except (MachineError, StorageError, ValidationError, OSError):
            snap = None
        if snap is not None:
            by_id = next((b for b in snap.bindings if b.project_id.value == raw), None)
            if by_id is not None:
                return Path(by_id.shared_root)
            basename_matches = [
                b
                for b in snap.bindings
                if (Path(b.shared_root).parent if Path(b.shared_root).name == ".qexp" else Path(b.shared_root)).name
                == raw
            ]
            if len(basename_matches) == 1:
                return Path(basename_matches[0].shared_root)
            if len(basename_matches) > 1:
                raise OperationalError(
                    f"Multiple registered projects match basename {raw!r}; pass an explicit path or project ID.",
                    code="ambiguous_project",
                )
    return _coerce_shared_root(target)


def _resolve_paths(
    runtime_root: Path | str, *, env: Mapping[str, str] | None = None, allow_volatile_for_test: bool = False
) -> MachinePaths:
    try:
        return MachinePaths.resolve(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    except (MachineError, ValidationError) as exc:
        raise OperationalError(f"Invalid machine runtime root: {exc}", code="invalid_runtime_root") from exc


def _cli_actor(
    name: MachineName, *, runtime_id: RuntimeId | None = None, reg_gen: Incarnation | None = None
) -> VerifiedActor:
    return VerifiedActor.for_principal(
        PrincipalKind.CLI, machine_name=name, runtime_id=runtime_id, registration_generation=reg_gen
    )


def _unwrap_busy(result: Any, operation: str) -> Any:
    if isinstance(result, BusyLockYield):
        raise OperationalError(
            f"Local lock {result.lock_name!r} is busy during {operation}; retry shortly.",
            code="local_lock_busy",
            reason=result.reason,
        )
    return result


def _project_res(
    shared_root: Path | str, project_id: ProjectId | None, machine_name: MachineName | None
) -> ProjectResolution:
    path = Path(shared_root)
    return ProjectResolution(path, path.parent, project_id, "cli", machine_name)


def _make_oneshot(
    paths: MachinePaths,
    runtime_id: RuntimeId,
    factory: Callable[[Path, RuntimeId], Any] | None,
) -> Any:
    if factory is not None:
        return factory(paths.root, runtime_id)
    return OneShotIsolatedPort(paths.root, runtime_id=runtime_id, worker_module=module_path("entry.worker"))


class _DrainResponsibilitySink:
    """Thin ``ResponsibilitySink`` delegating strictly to ``CapacityLedger`` for ``CLI_DRAIN``."""

    def __init__(self, ledger: CapacityLedger) -> None:
        self._ledger = ledger

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> Any:
        return self._ledger.read_census(max_records=max_records, blocking=blocking)

    def iter_responsibilities(self) -> Iterator[LocalResponsibilityRecord] | BusyLockYield:
        return self._ledger.list_responsibilities(blocking=False)

    def read_responsibility(self, acquisition_id: AcquisitionId) -> LocalResponsibilityRecord | None:
        return self._ledger.get_responsibility(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        transition: ResponsibilityTransition,
        *,
        capabilities: PrincipalCapabilities,
        op_id: OperationId,
        request_id: RequestId | None = None,
    ) -> TransitionAppliedImmediate | TransitionRejectedImmediate:
        outcome = self._ledger.apply_transition(
            acquisition_id, expected_rev, transition, capabilities=capabilities, blocking=False
        )
        if isinstance(outcome, BusyLockYield):
            return TransitionRejectedImmediate(op_id, acquisition_id, outcome.reason, outcome.lock_name)
        if isinstance(outcome, (TransitionApplied, RecordUnlinked, TransitionCasConflict, TransitionNotFound)):
            return TransitionAppliedImmediate(op_id, outcome)
        return TransitionRejectedImmediate(op_id, acquisition_id, ReasonRef("machine", "transition_rejected"))

    def poll_completed_transitions(self) -> Sequence[CompletedTransitionEvent]:
        return ()


class _NullSyncSink:
    """No-op ``ExecutionSyncSink`` for offline ``CLI_DRAIN`` (never emits online RPCs)."""

    def _reject(self, *_args: Any, **_kwargs: Any) -> SyncTicket:
        raise OperationalError("CLI_DRAIN does not submit online sync operations.", code="sync_forbidden")

    submit_sync_running = submit_close_unconsumed_launch = submit_commit_termination_signal = _reject
    submit_commit_terminal = submit_observe_attempt = submit_ack_release_due = submit_reconcile_tx = _reject

    def poll_results(self, *, max_items: int = 64) -> Sequence[ExecutionSyncResult]:
        return ()

    def inflight_keys(self) -> frozenset[SyncOperationKey]:
        return frozenset()


def init_agent_runtime(
    runtime_root: Path | str,
    *,
    machine_name: MachineName | str | None = None,
    agent_mode: AgentMode | None = None,
    loop_interval_s: float | None = None,
    detach_old_runtime: bool = False,
    confirm_replace: bool = False,
    seed: str | None = None,
    now_iso: str | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
) -> dict[str, Any]:
    """Initialize a fresh ``<MachineRuntime>`` or perform confirmed identity replacement."""
    if detach_old_runtime:
        raise OperationalError(
            "--detach-old-runtime is disabled until its isolated archive preservation contract is implemented; "
            "use confirmed identity replacement via qexp agent init.",
            code="detach_old_runtime_disabled",
        )
    if agent_mode is not None and agent_mode not in ("daemon", "on_demand"):
        raise UsageError(f"Unsupported agent_mode: {agent_mode!r}.", code="invalid_agent_mode")
    eff_mode: AgentMode = "daemon" if agent_mode is None else agent_mode
    eff_loop: float = 5.0 if loop_interval_s is None else float(loop_interval_s)
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    resolved_name, timestamp = _coerce_machine_name(machine_name), (_utc_now() if now_iso is None else now_iso)
    diag = diagnose_machine_identity(paths)
    if diag.status in ("corrupt", "host_mismatch", "legacy_or_conflict"):
        raise OperationalError(
            f"Machine identity at {paths.root} cannot be initialized ({diag.status}): {'; '.join(diag.issues)}",
            code=diag.status,
        )
    if diag.status in ("healthy", "incomplete_replacement"):
        if not confirm_replace:
            code = "incomplete_replacement" if diag.status == "incomplete_replacement" else "confirmation_required"
            raise OperationalError(
                f"Existing machine runtime at {paths.root} ({diag.status}) requires confirm_replace=True to replace identity.",
                code=code,
            )
        try:
            outcome = IdentityReplacementStore(paths).replace_identity(
                machine_name=resolved_name if machine_name is not None else None,
                agent_mode=agent_mode,
                loop_interval_s=loop_interval_s,
                seed=seed,
            )
        except (MachineError, StorageError, ValidationError) as exc:
            raise OperationalError(
                f"Identity replacement failed at {paths.root}: {exc}",
                code=getattr(exc, "code", "identity_replacement_failed"),
            ) from exc
        cfg_after = MachineConfigStore(paths).load_readonly()
        lc_after = AgentLifecycleStore(paths).read_lifecycle_readonly()
        snap_after = ProjectRegistry(paths).load_uncached()
        return {
            "runtime_root": str(paths.root),
            "runtime_id": outcome.new_runtime_id.value,
            "old_runtime_id": None if outcome.old_runtime_id is None else outcome.old_runtime_id.value,
            "machine_name": cfg_after.machine_name.value if cfg_after is not None else resolved_name.value,
            "agent_mode": cfg_after.agent_mode if cfg_after is not None else eff_mode,
            "lifecycle_state": lc_after.state if lc_after is not None else "STOPPED",
            "registry_revision": snap_after.revision.value,
            "binding_count": len(snap_after.bindings),
            "replaced": True,
            "archive_dir": None if outcome.archive_dir is None else str(outcome.archive_dir),
        }

    # Fresh initialization only.
    paths.ensure_layout()
    identity = MachineIdentity(paths).load_or_initialize(now_iso=timestamp, seed=seed)

    # Lifecycle must initialize before config/registry writes so fresh-runtime checks pass.
    lifecycle_store = AgentLifecycleStore(paths)
    if paths.agent_lifecycle_file.exists():
        lifecycle = lifecycle_store.read_lifecycle_readonly()
        if lifecycle is None:
            raise OperationalError("Agent lifecycle record is unreadable.", code="lifecycle_missing")
    else:
        lifecycle = _unwrap_busy(
            lifecycle_store.initialize_fresh(
                runtime_id=identity.runtime_id, registry_revision=Revision(0), now_iso=timestamp
            ),
            "initialize_lifecycle",
        )

    cfg_store = MachineConfigStore(paths)
    config = cfg_store.load_readonly()
    if config is None:
        cfg = AgentConfig(2, Revision(1), resolved_name, eff_mode, eff_loop, timestamp)
        config = _unwrap_busy(cfg_store.save_config(cfg), "save_agent_config")

    ledger = CapacityLedger(paths, runtime_id=identity.runtime_id, runtime_generation=1)
    if not ledger.observe_preemptible_lease_readonly().present:
        _unwrap_busy(
            ledger.initialize_preemptible_lease_slot(
                runtime_generation=1, capabilities=PrincipalCapabilities.MUTATE_CAPACITY
            ),
            "initialize_preemptible_lease",
        )
    snapshot = ProjectRegistry(paths).load_uncached()
    return {
        "runtime_root": str(paths.root),
        "runtime_id": identity.runtime_id.value,
        "machine_name": config.machine_name.value,
        "agent_mode": config.agent_mode,
        "lifecycle_state": lifecycle.state,
        "registry_revision": snapshot.revision.value,
        "binding_count": len(snapshot.bindings),
    }


def init_project(
    shared_root: Path | str,
    *,
    project_id: ProjectId | str | None = None,
    machine_name: MachineName | str | None = None,
    storage: DurableStore | None = None,
    created_at: datetime | None = None,
) -> ProjectResolution:
    """Initialize a Format-7 ``.qexp`` shared root via ``ProjectStore.initialize_project``."""
    control_root = _coerce_shared_root(shared_root)
    try:
        canonical = canonicalize_shared_root(control_root)
    except (StorageError, OSError, ValidationError) as exc:
        raise OperationalError(f"Invalid shared root {control_root}: {exc}", code="invalid_project_path") from exc
    name = _coerce_machine_name(machine_name)
    durable = storage if storage is not None else DurableStore()
    pstore = ProjectStore(canonical, storage=durable)
    actor = _cli_actor(name)
    try:
        identity = pstore.initialize_project(actor=actor, project_id=project_id, updated_at=created_at)
        obs_index = ObservationIndex(pstore.layout, storage=durable, locks=pstore.locks, project_store=pstore)
        for shard_idx in range(16):
            obs_index.bootstrap_shard_if_missing(f"{shard_idx:02x}", actor=actor)
    except (StorageError, ValidationError, ConflictError, OSError) as exc:
        raise OperationalError(
            f"Failed to initialize project at {canonical}: {exc}", code="project_init_failed"
        ) from exc
    return _project_res(canonical, identity.project_id, name)


def _require_initialized_runtime(paths: MachinePaths) -> tuple[Any, AgentConfig]:
    ident, cfg = MachineIdentity(paths).load_readonly(), MachineConfigStore(paths).load_readonly()
    if ident is None or cfg is None:
        raise OperationalError(
            f"Machine runtime at {paths.root} is not initialized.",
            code="runtime_not_initialized",
            remediation=(RemediationStep("Initialize local runtime", "qexp agent init"),),
        )
    return ident, cfg


def _validate_format7_root(control_root: Path, *, storage: DurableStore) -> tuple[Path, Any]:
    """Validate canonical Format-7 root while preserving ``unsupported_project_format`` guidance."""
    try:
        canonical = canonicalize_shared_root(control_root)
    except (StorageError, OSError, ValidationError) as exc:
        raise OperationalError(f"Invalid shared root {control_root}: {exc}", code="invalid_project_path") from exc
    if not ProjectLayout(canonical).schema_version_file.exists():
        raise OperationalError(
            f"Project root is not initialized: {canonical}",
            code="project_not_initialized",
            remediation=(RemediationStep("Initialize a Format-7 project", f"qexp project init {canonical}"),),
            details={"shared_root": str(canonical)},
        )
    try:
        validate_project_schema(canonical, storage=storage)
        identity = read_project_identity(canonical, storage=storage)
    except FailClosedError as exc:
        rem = (
            (
                RemediationStep(
                    "Follow the Format-7 L3 archive-and-reinitialize cutover runbook in docs/spec/qexp/qexp_upgrade_guide.md"
                ),
            )
            if exc.code == "unsupported_project_format"
            else ()
        )
        raise OperationalError(
            f"Project validation failed at {canonical}: {exc.message}",
            code=exc.code,
            remediation=rem,
            details={"shared_root": str(canonical), "expected_format": FORMAT_VERSION},
        ) from exc
    except (StorageError, ValidationError, OSError) as exc:
        raise OperationalError(
            f"Failed to read project metadata at {canonical}: {exc}", code="corrupt_project_schema"
        ) from exc
    if identity.canonical_shared_root != os.fspath(canonical):
        raise OperationalError(
            f"Project identity root mismatch at {canonical}: {identity.canonical_shared_root}",
            code="project_root_mismatch",
            details={"shared_root": str(canonical), "identity_root": identity.canonical_shared_root},
        )
    return canonical, identity


def _unknown_adoption_disclosure(
    *,
    machine_name: MachineName,
    previous_runtime_id: str | None,
    previous_registration_generation: str | None,
    new_registration_generation: str,
    warning: str,
) -> AdoptionDisclosure:
    return AdoptionDisclosure(
        adopted=True,
        machine_name=machine_name.value,
        previous_runtime_id=previous_runtime_id,
        previous_registration_generation=previous_registration_generation,
        new_registration_generation=new_registration_generation,
        active_claims_verified=False,
        active_claims_status="unknown",
        active_claims=(),
        warnings=(warning,),
    )


def _format_supersede_command(task_id: str, attempt_id: str, project_root_quoted: str) -> str:
    aid_arg = f"--supersede-attempt={attempt_id}" if attempt_id.startswith("-") else f"--supersede-attempt {attempt_id}"
    if task_id.startswith("-"):
        return f"qexp cancel {aid_arg} --project {project_root_quoted} -- {task_id}"
    return f"qexp cancel {task_id} {aid_arg} --project {project_root_quoted}"


def _scan_adoption_active_claims(
    pstore: ProjectStore,
    *,
    machine_name: MachineName,
    previous_runtime_id: str,
    previous_registration_generation: str,
    new_registration_generation: str,
    project_root: Path,
    max_tasks: int = _ADOPTION_SCAN_MAX_TASKS,
) -> AdoptionDisclosure:
    """Strictly read-only bounded scan for active claims held by a superseded registration."""
    warnings: list[str] = []
    claims: list[dict[str, Any]] = []
    verified = True
    tasks_dir = pstore.layout.tasks_dir

    def _add_warning(msg: str) -> None:
        if len(warnings) < _ADOPTION_MAX_WARNINGS:
            warnings.append(msg)

    try:
        if not tasks_dir.is_dir():
            return _unknown_adoption_disclosure(
                machine_name=machine_name,
                previous_runtime_id=previous_runtime_id,
                previous_registration_generation=previous_registration_generation,
                new_registration_generation=new_registration_generation,
                warning="Tasks directory is unavailable; active claims from prior registration could not be verified.",
            )
        entries: list[str] = []
        truncated = False
        with os.scandir(tasks_dir) as it:
            for entry in it:
                if len(entries) >= max_tasks:
                    truncated = True
                    break
                entries.append(entry.name)
    except PASSTHROUGH_ERRORS:
        raise
    except OSError as exc:
        return _unknown_adoption_disclosure(
            machine_name=machine_name,
            previous_runtime_id=previous_runtime_id,
            previous_registration_generation=previous_registration_generation,
            new_registration_generation=new_registration_generation,
            warning=f"Failed to scan tasks directory during adoption scan: {type(exc).__name__}.",
        )

    if truncated:
        verified = False
        _add_warning(
            f"Adoption scan capped at {max_tasks} task entries (additional entries exist); "
            "active claims could not be fully verified."
        )

    entries.sort()
    reg_cache: dict[str, tuple[Any | None, str | None]] = {}
    project_root_str = shlex.quote(os.fspath(project_root))

    for entry_name in entries:
        try:
            tid = TaskId(entry_name)
        except ValidationError:
            verified = False
            _add_warning(f"Unrecognized task entry {entry_name!r} encountered during adoption scan.")
            continue
        try:
            task = pstore.reader.read_task(tid, ensure_durable=False)
        except PASSTHROUGH_ERRORS:
            raise
        except (FailClosedError, StorageError, ValidationError, OSError, ValueError) as exc:
            verified = False
            _add_warning(f"Task {tid.value} unreadable during adoption scan ({type(exc).__name__}).")
            continue
        if task is None:
            verified = False
            _add_warning(f"Task {tid.value} aggregate missing during adoption scan.")
            continue
        if task.active_claim is None:
            continue
        claim = task.active_claim
        if (
            claim.machine_name != machine_name
            or claim.runtime_id.value != previous_runtime_id
            or claim.registration_generation.value != previous_registration_generation
        ):
            continue
        obs = assess_claim_ownership(pstore.reader, task, registration_cache=reg_cache)
        if obs is not None and obs.state == "unknown":
            verified = False
            _add_warning(f"Active claim ownership for task {tid.value} could not be verified.")
        eligible = is_supersede_attempt_eligible(task, obs)
        attempt_id = obs.attempt_id if eligible and obs is not None else None
        supersede_cmd = (
            _format_supersede_command(tid.value, attempt_id, project_root_str)
            if eligible and attempt_id is not None
            else None
        )
        phase = task.current_attempt.phase if task.current_attempt is not None else task.phase
        claims.append(
            {
                "task_id": tid.value,
                "attempt_id": attempt_id,
                "phase": phase,
                "claim_runtime_id": claim.runtime_id.value,
                "claim_registration_generation": claim.registration_generation.value,
                "supersede_eligible": eligible,
                "supersede_command": supersede_cmd,
            }
        )

    return AdoptionDisclosure(
        adopted=True,
        machine_name=machine_name.value,
        previous_runtime_id=previous_runtime_id,
        previous_registration_generation=previous_registration_generation,
        new_registration_generation=new_registration_generation,
        active_claims_verified=verified,
        active_claims_status="verified" if verified else "unknown",
        active_claims=tuple(claims),
        warnings=tuple(warnings),
    )


_UNSET_PROJECT_ID: Any = object()


def _reconcile_inventory_or_raise(registry: ProjectRegistry) -> None:
    try:
        _unwrap_busy(registry.reconcile_inventory_from_registry(), "reconcile_inventory_from_registry")
    except RegistryError as exc:
        rem = (
            (RemediationStep("Restore or repair projects-registry.json before replaying saved project inventory."),)
            if exc.code == "binding_registry_lost"
            else ()
        )
        raise OperationalError(
            f"Failed to reconcile saved project inventory: {exc}",
            code=exc.code,
            remediation=rem,
        ) from exc


def register_project_detailed(
    runtime_root: Path | str,
    shared_root: Path | str,
    *,
    enabled: bool | None = None,
    machine_name: MachineName | str | None = None,
    registration_generation: Incarnation | str | None = None,
    allow_supersede: bool = False,
    expected_project_id: ProjectId | str | None = None,
    require_existing_inventory: bool = False,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
    env: Mapping[str, str] | None = None,
) -> ProjectRegistrationResult:
    """Validate Format-7 identity, register machine in shared store, and return binding + adoption disclosure."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    ident, cfg = _require_initialized_runtime(paths)
    if machine_name is not None and _coerce_machine_name(machine_name) != cfg.machine_name:
        requested = _coerce_machine_name(machine_name)
        raise OperationalError(
            f"Machine name {requested.value!r} does not match initialized runtime identity {cfg.machine_name.value!r}.",
            code="machine_name_mismatch",
        )
    name = cfg.machine_name
    store = storage if storage is not None else DurableStore()
    canonical, project_identity = _validate_format7_root(_coerce_shared_root(shared_root), storage=store)
    if expected_project_id is not None:
        exp_pid = expected_project_id.value if type(expected_project_id) is ProjectId else str(expected_project_id)
        if project_identity.project_id.value != exp_pid:
            raise OperationalError(
                f"Mounted project at {canonical} has project_id {project_identity.project_id.value!r}, "
                f"expected saved inventory project_id {exp_pid!r}.",
                code="project_id_mismatch",
            )

    registry = ProjectRegistry(paths)
    snap_cur = registry.load_uncached()
    active_fence = snap_cur.active_recoveries.get(project_identity.project_id)
    if active_fence is not None:
        raise OperationalError(
            f"Cannot register or adopt project {project_identity.project_id.value!r} while recovery operation "
            f"{active_fence.operation_id.value!r} is active (phase={active_fence.phase}).",
            code="recovery_active",
            details={
                "project_id": project_identity.project_id.value,
                "operation_id": active_fence.operation_id.value,
                "recovery_phase": active_fence.phase,
            },
        )
    existing = next((b for b in snap_cur.bindings if b.project_id == project_identity.project_id), None)
    _reconcile_inventory_or_raise(registry)
    inv = registry.load_inventory()
    found_idx = registry._validate_inventory_membership(
        inv,
        project_identity.project_id,
        os.fspath(canonical),
        allow_create=existing is None and not require_existing_inventory,
    )
    if existing is not None:
        eff_enabled = existing.enabled
    elif enabled is not None:
        eff_enabled = enabled
    elif found_idx is not None:
        eff_enabled = bool(inv["entries"][found_idx].get("enabled", True))
    else:
        eff_enabled = True
    pstore = ProjectStore(canonical, storage=store)
    shared_reg = pstore.reader.read_machine_registration(name, ensure_durable=False)
    is_adoption = bool(
        allow_supersede
        and shared_reg is not None
        and (shared_reg.runtime_id != ident.runtime_id or shared_reg.status in {"retired", "superseded"})
    )
    prev_runtime_id = shared_reg.runtime_id.value if shared_reg is not None else None
    prev_reg_gen = shared_reg.registration_generation.value if shared_reg is not None else None
    prev_reg_rev = shared_reg.rev.value if shared_reg is not None else None
    prev_reg_status = shared_reg.status if shared_reg is not None else None
    committed_reg_rev: int | None = None
    ttl = float(pstore.reader.read_lease_policy().ttl_seconds)
    if registration_generation is not None:
        gen = (
            registration_generation
            if type(registration_generation) is Incarnation
            else Incarnation(registration_generation)
        )
    elif (
        allow_supersede
        and existing is not None
        and shared_reg is not None
        and shared_reg.status in {"retired", "superseded"}
    ):
        gen = Incarnation(f"gen-{secrets.token_hex(6)}")
    elif existing is not None:
        gen = existing.binding_generation
    else:
        gen = Incarnation(f"gen-{secrets.token_hex(6)}")

    def _assert_no_active_recovery(_path: Path | None = None) -> None:
        fresh_snap = registry.load_uncached()
        active_fence = fresh_snap.active_recoveries.get(project_identity.project_id)
        if active_fence is not None:
            raise MutationFenceError(
                "recovery_active",
                f"Cannot register or adopt project {project_identity.project_id.value!r} while recovery operation "
                f"{active_fence.operation_id.value!r} is active (phase={active_fence.phase}).",
            )
        if existing is not None:
            cur_b = next((b for b in fresh_snap.bindings if b.project_id == project_identity.project_id), None)
            if cur_b is not None and cur_b.recovery_operation_id is not None:
                raise MutationFenceError(
                    "recovery_active",
                    f"Cannot register or adopt project {project_identity.project_id.value!r} while binding is fenced "
                    f"for recovery operation {cur_b.recovery_operation_id.value!r}.",
                )

    recovery_fence = MutationFence(root=canonical, before_write=_assert_no_active_recovery)

    if shared_reg is None or shared_reg.runtime_id != ident.runtime_id or shared_reg.status != "eligible":
        other_eligible = [m for m in pstore.reader.list_eligible_machine_names(ensure_durable=False) if m != name]
        if other_eligible:
            try:
                pstore.validate_project_contract(check_multiwriter_qualification=True)
            except (FailClosedError, StorageError, ValidationError) as exc:
                raise OperationalError(
                    f"Cannot register second machine {name.value!r} in multi-writer project {canonical}: {exc}",
                    code=getattr(exc, "code", "mount_unqualified"),
                    remediation=(
                        RemediationStep(
                            f"Run qexp admin qualify-mount --project {canonical} --mode two_endpoint on both hosts before registering a second machine."
                        ),
                    ),
                ) from exc
        actor = _cli_actor(name, runtime_id=ident.runtime_id, reg_gen=gen)
        try:
            reg = pstore.register_machine(
                RegisterMachineRequest(
                    machine_name=name,
                    runtime_id=ident.runtime_id,
                    shared_root=canonical,
                    host_id=ident.host_id,
                    registration_generation=gen,
                    supersede_existing=allow_supersede,
                    lease_ttl_seconds=ttl,
                ),
                actor=actor,
                fence=recovery_fence,
            )
        except MutationFenceError as exc:
            raise OperationalError(str(exc), code="recovery_active") from exc
        except (ConflictError, FailClosedError, StorageError, ValidationError) as exc:
            code = getattr(exc, "code", "registration_conflict")
            rem = (
                (RemediationStep("Retire the old registration or pass explicit allow_supersede=True"),)
                if code == "machine_already_registered"
                else ()
            )
            raise OperationalError(
                f"Failed to register machine {name.value!r} in {canonical}: {exc}", code=code, remediation=rem
            ) from exc
        gen = reg.registration_generation
        committed_reg_rev = reg.rev.value
    else:
        gen = shared_reg.registration_generation
        actor = _cli_actor(name, runtime_id=ident.runtime_id, reg_gen=gen)
        try:
            renew_outcome = pstore.validate_and_renew_registration(
                RegistrationRenewRequest(
                    machine_name=name,
                    runtime_id=ident.runtime_id,
                    registration_generation=gen,
                    validate_only=False,
                    lease_ttl_seconds=ttl,
                ),
                actor=actor,
                fence=recovery_fence,
            )
        except MutationFenceError as exc:
            raise OperationalError(str(exc), code="recovery_active") from exc
        except (ConflictError, FailClosedError, StorageError, ValidationError) as exc:
            raise OperationalError(
                f"Failed to renew machine {name.value!r} in {canonical}: {exc}",
                code=getattr(exc, "code", "registration_renew_failed"),
            ) from exc
        if renew_outcome.status != "renewed":
            raise OperationalError(
                f"Failed to renew machine {name.value!r} in {canonical}: unexpected status {renew_outcome.status!r}.",
                code=renew_outcome.status or "registration_renew_failed",
                reason=renew_outcome.reason,
            )

    binding = ProjectBinding(
        project_id=project_identity.project_id,
        shared_root=os.fspath(canonical),
        machine_name=name,
        enabled=eff_enabled,
        binding_generation=gen,
        runtime_id=ident.runtime_id,
        runtime_root=os.fspath(paths.root),
    )
    snap_after = _unwrap_busy(
        registry.upsert_binding(
            binding,
            preserve_existing_enabled=True,
            require_existing_inventory=require_existing_inventory,
            expected_prior_binding=existing,
            expect_absent=(existing is None),
        ),
        "upsert_binding",
    )
    committed = next((b for b in snap_after.bindings if b.project_id == project_identity.project_id), None)
    if committed is None:
        raise OperationalError(
            f"Upsert succeeded but binding for {project_identity.project_id.value!r} is missing from snapshot.",
            code="registry_commit_inconsistent",
        )
    adoption: AdoptionDisclosure | None = None
    if is_adoption and prev_runtime_id is not None and prev_reg_gen is not None and prev_reg_rev is not None:
        expected_new_rev = prev_reg_rev + (2 if prev_reg_status == "eligible" else 1)
        if committed_reg_rev is None or committed_reg_rev != expected_new_rev:
            adoption = _unknown_adoption_disclosure(
                machine_name=name,
                previous_runtime_id=prev_runtime_id,
                previous_registration_generation=prev_reg_gen,
                new_registration_generation=gen.value,
                warning=(
                    "Prior machine registration changed concurrently during adoption; "
                    "active claims from the superseded registration could not be verified."
                ),
            )
        else:
            adoption = _scan_adoption_active_claims(
                pstore,
                machine_name=name,
                previous_runtime_id=prev_runtime_id,
                previous_registration_generation=prev_reg_gen,
                new_registration_generation=gen.value,
                project_root=canonical.parent,
            )
    elif allow_supersede and shared_reg is None and committed_reg_rev is not None and committed_reg_rev > 1:
        adoption = _unknown_adoption_disclosure(
            machine_name=name,
            previous_runtime_id=None,
            previous_registration_generation=None,
            new_registration_generation=gen.value,
            warning=(
                "A prior machine registration appeared concurrently during adoption; "
                "active claims could not be verified."
            ),
        )
    return ProjectRegistrationResult(binding=committed, adoption=adoption)


def register_project(
    runtime_root: Path | str,
    shared_root: Path | str,
    *,
    enabled: bool | None = None,
    machine_name: MachineName | str | None = None,
    registration_generation: Incarnation | str | None = None,
    allow_supersede: bool = False,
    expected_project_id: ProjectId | str | None = None,
    require_existing_inventory: bool = False,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
    env: Mapping[str, str] | None = None,
) -> ProjectBinding:
    """Validate Format-7 identity, register machine in shared store, and upsert local binding."""
    return register_project_detailed(
        runtime_root,
        shared_root,
        enabled=enabled,
        machine_name=machine_name,
        registration_generation=registration_generation,
        allow_supersede=allow_supersede,
        expected_project_id=expected_project_id,
        require_existing_inventory=require_existing_inventory,
        allow_volatile_for_test=allow_volatile_for_test,
        storage=storage,
        env=env,
    ).binding


def register_projects_from_pool(
    runtime_root: Path | str,
    *,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Enroll each project from saved inventory independently without overwriting live enablement."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    _require_initialized_runtime(paths)
    registry = ProjectRegistry(paths)
    _reconcile_inventory_or_raise(registry)
    inv = registry.load_inventory()
    entries = list(inv["entries"])
    if not entries:
        raise UsageError(
            "No projects found in saved project inventory for --from-pool.",
            code="missing_project_path",
        )
    registered: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for entry in entries:
        shared_root = str(entry.get("shared_root", ""))
        pid = entry.get("project_id")
        try:
            binding = register_project(
                paths.root,
                shared_root,
                expected_project_id=pid,
                require_existing_inventory=True,
                allow_volatile_for_test=allow_volatile_for_test,
                storage=storage,
                env=env,
            )
            registered.append(binding.to_dict())
        except (OperationalError, UsageError, MachineError, StorageError, ValidationError, OSError) as exc:
            failures.append(
                {
                    "project_id": pid,
                    "shared_root": shared_root,
                    "code": getattr(exc, "code", "registration_failed"),
                    "error": str(exc),
                }
            )
    snap = registry.load_uncached()
    return {
        "projects": registered,
        "registered": registered,
        "failures": failures,
        "count": len(registered),
        "failed_count": len(failures),
        "revision": snap.revision.value,
    }


def _lookup_binding(
    registry: ProjectRegistry, selector: Path | str, *, snapshot: RegistrySnapshot | None = None
) -> ProjectBinding:
    snap: RegistrySnapshot = registry.load_uncached() if snapshot is None else snapshot
    try:
        return registry.resolve_selector(snap, selector)
    except MachineError as exc:
        raise OperationalError(
            f"Project binding not found for {selector!r}: {exc}", code="project_not_registered"
        ) from exc


def _validate_shared_registration_for_enable(binding: ProjectBinding) -> None:
    pstore = ProjectStore(binding.shared_root, storage=DurableStore())
    actor = _cli_actor(
        binding.machine_name,
        runtime_id=binding.runtime_id,
        reg_gen=binding.binding_generation,
    )
    try:
        outcome = pstore.validate_and_renew_registration(
            RegistrationRenewRequest(
                machine_name=binding.machine_name,
                runtime_id=binding.runtime_id,
                registration_generation=binding.binding_generation,
                validate_only=True,
            ),
            actor=actor,
        )
    except (ConflictError, FailClosedError, StorageError, ValidationError, OSError) as exc:
        raise OperationalError(
            f"Shared registration validation failed for {binding.project_id.value!r}: {exc}",
            code=getattr(exc, "code", "registration_not_eligible"),
        ) from exc
    if outcome.status != "valid":
        raise OperationalError(
            f"Cannot enable {binding.project_id.value!r}: shared registration is not eligible ({outcome.status}).",
            code=outcome.status or "registration_not_eligible",
            reason=outcome.reason,
        )


def _prepare_set_project_enabled(
    runtime_root: Path | str,
    selector: Path | str,
    enabled: bool,
    *,
    allow_volatile_for_test: bool,
    env: Mapping[str, str] | None,
) -> tuple[ProjectRegistry, RegistrySnapshot, ProjectBinding]:
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    registry = ProjectRegistry(paths)
    snap = registry.load_uncached()
    binding = _lookup_binding(registry, selector, snapshot=snap)
    if enabled:
        rt_flag = runtime_root_flag(paths.root, env=env)
        cfg = MachineConfigStore(paths).load_readonly()
        if cfg is not None and binding.machine_name != cfg.machine_name:
            raise OperationalError(
                f"Project binding machine name {binding.machine_name.value!r} does not match "
                f"configured local machine name {cfg.machine_name.value!r}.",
                code="name_mismatch",
                details={
                    "binding_machine_name": binding.machine_name.value,
                    "configured_machine_name": cfg.machine_name.value,
                },
                remediation=(
                    RemediationStep(
                        "Rename local machine back to match the binding",
                        f"qexp {rt_flag}agent name --set-to {shlex.quote(binding.machine_name.value)}",
                    ),
                    RemediationStep(
                        "Or disable, drain, remove, and re-register the mismatched binding",
                        f"qexp {rt_flag}project disable {shlex.quote(str(binding.shared_root))} "
                        f"&& qexp {rt_flag}project drain {shlex.quote(str(binding.shared_root))} "
                        f"&& qexp {rt_flag}project remove {shlex.quote(str(binding.shared_root))} "
                        f"&& qexp {rt_flag}project register {shlex.quote(str(binding.shared_root))}",
                    ),
                ),
            )
        active_fence = snap.active_recoveries.get(binding.project_id)
        if active_fence is not None:
            raise OperationalError(
                f"Cannot enable {binding.project_id.value!r} while recovery operation "
                f"{active_fence.operation_id.value!r} is active (phase={active_fence.phase}).",
                code="recovery_active",
                details={
                    "project_id": binding.project_id.value,
                    "operation_id": active_fence.operation_id.value,
                    "recovery_phase": active_fence.phase,
                },
                remediation=(
                    RemediationStep(
                        "Inspect or continue the pending rebind recovery",
                        f"qexp {rt_flag}admin rebind {shlex.quote(binding.project_id.value)}",
                    ),
                ),
            )
        _validate_shared_registration_for_enable(binding)
    return registry, snap, binding


def _set_project_enabled(
    runtime_root: Path | str,
    selector: Path | str,
    enabled: bool,
    *,
    allow_volatile_for_test: bool,
    env: Mapping[str, str] | None,
) -> tuple[RegistrySnapshot, ProjectBinding]:
    registry, snap, binding = _prepare_set_project_enabled(
        runtime_root, selector, enabled, allow_volatile_for_test=allow_volatile_for_test, env=env
    )
    op = "enable_project" if enabled else "disable_project"
    return _unwrap_busy(
        registry.set_enabled(
            binding.project_id,
            enabled,
            expected_machine_name=binding.machine_name,
            expected_revision=ExpectedRevision(snap.revision),
            expected_binding=binding,
        ),
        op,
    )


def set_project_enabled_outcome(
    runtime_root: Path | str,
    project_selector: Path | str,
    enabled: bool,
    *,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Enable or disable a local binding and return the durable 4-state outcome payload."""
    action = "project_enabled" if enabled else "project_disabled"
    registry, snap, binding = _prepare_set_project_enabled(
        runtime_root, project_selector, enabled, allow_volatile_for_test=allow_volatile_for_test, env=env
    )

    def _not_committed_payload() -> dict[str, Any]:
        return {
            "action": action,
            "status": "not_committed",
            "requested_enabled": enabled,
            "effective_enabled": binding.enabled,
            "registry_revision": snap.revision.value,
            "inventory_revision": None,
            "inventory_converged": None,
            "reason": "registry_not_committed",
            "binding": binding.to_dict(),
        }

    def _outcome_unknown_payload(*, visible_revision: int | None = None) -> dict[str, Any]:
        return {
            "action": action,
            "status": "outcome_unknown",
            "requested_enabled": enabled,
            "effective_enabled": None,
            "registry_revision": visible_revision,
            "inventory_revision": None,
            "inventory_converged": None,
            "reason": "registry_outcome_unknown",
            "binding": binding.to_dict(),
        }

    def _confirm_pre_replace_not_committed() -> dict[str, Any]:
        """Allow ``not_committed`` only when uncached read proves exact pre-mutation state."""
        try:
            verified_snap = registry.load_uncached()
        except (RegistryError, StorageError, OSError):
            return _outcome_unknown_payload()
        found = next((b for b in verified_snap.bindings if b.project_id == binding.project_id), None)
        if found is not None and verified_snap.revision == snap.revision and found.enabled == binding.enabled:
            return _not_committed_payload()
        return _outcome_unknown_payload(visible_revision=verified_snap.revision.value)

    def _uncertain_post_replace_outcome() -> dict[str, Any]:
        """Post-replace/unknown failure must always return ``outcome_unknown``."""
        try:
            visible_rev = registry.load_uncached().revision.value
        except (RegistryError, StorageError, OSError):
            visible_rev = None
        return _outcome_unknown_payload(visible_revision=visible_rev)

    try:
        res = registry.set_enabled(
            binding.project_id,
            enabled,
            expected_machine_name=binding.machine_name,
            expected_revision=ExpectedRevision(snap.revision),
            expected_binding=binding,
        )
    except (RegistryError, StorageError, OSError) as exc:
        if isinstance(exc, RegistryError) and exc.code == "inventory_mirror_incomplete":
            return {
                "action": action,
                "status": "partially_committed",
                "requested_enabled": enabled,
                "effective_enabled": enabled,
                "registry_revision": (exc.details or {}).get("registry_revision"),
                "inventory_revision": None,
                "inventory_converged": False,
                "reason": "inventory_mirror_incomplete",
                "binding": {**binding.to_dict(), "enabled": enabled},
            }
        if isinstance(exc, RegistryError) and exc.code in {
            "project_not_found",
            "name_mismatch",
            "invalid_project_id",
            "invalid_enabled_flag",
            "invalid_machine_name",
        }:
            raise OperationalError(
                f"Failed to set project {binding.project_id.value!r} enabled={enabled}: {exc}",
                code=exc.code,
                reason=exc.reason,
            ) from exc
        if isinstance(exc, RegistryError) and exc.code == "recovery_active":
            raw_details = exc.details if isinstance(exc.details, Mapping) else {}
            phase = raw_details.get("recovery_phase") or raw_details.get("phase")
            details_out: dict[str, Any] = {"project_id": binding.project_id.value, **raw_details}
            if phase is not None:
                details_out["recovery_phase"] = phase
            rt_flag = runtime_root_flag(registry.paths.root, env=env)
            verb = "enable" if enabled else "disable"
            raise OperationalError(
                f"Cannot {verb} {binding.project_id.value!r}: recovery operation is active.",
                code="recovery_active",
                reason=exc.reason,
                details=details_out,
                remediation=(
                    RemediationStep(
                        "Inspect or continue the pending rebind recovery",
                        f"qexp {rt_flag}admin rebind {shlex.quote(binding.project_id.value)}",
                    ),
                ),
            ) from exc
        if isinstance(exc, RegistryError) and exc.code == "expected_revision_mismatch":
            return _confirm_pre_replace_not_committed()
        details = getattr(exc, "details", None)
        stage = getattr(exc, "publication_stage", None) or (
            details.get("publication_stage") if isinstance(details, Mapping) else None
        )
        if stage is None:
            stage = getattr(exc, "stage", None)
        if stage == "pre_replace":
            return _confirm_pre_replace_not_committed()
        return _uncertain_post_replace_outcome()
    if isinstance(res, BusyLockYield):
        return _confirm_pre_replace_not_committed()
    snap_after, updated = res
    inv_rev: Any = None
    try:
        inv_rev = registry.load_inventory().get("revision")
    except (RegistryError, StorageError, OSError):
        pass
    return {
        "action": action,
        "status": "committed",
        "requested_enabled": enabled,
        "effective_enabled": updated.enabled,
        "registry_revision": snap_after.revision.value,
        "inventory_revision": inv_rev,
        "inventory_converged": True,
        "reason": None,
        "binding": updated.to_dict(),
    }


def enable_project(
    runtime_root: Path | str,
    project_selector: Path | str,
    *,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ProjectBinding:
    """Enable scheduling admission for a registered local project binding."""
    return _set_project_enabled(
        runtime_root, project_selector, True, allow_volatile_for_test=allow_volatile_for_test, env=env
    )[1]


def disable_project(
    runtime_root: Path | str,
    project_selector: Path | str,
    *,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ProjectBinding:
    """Disable scheduling admission for a registered local project binding."""
    return _set_project_enabled(
        runtime_root, project_selector, False, allow_volatile_for_test=allow_volatile_for_test, env=env
    )[1]


def remove_project(
    runtime_root: Path | str,
    project_selector: Path | str,
    *,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> ProjectBinding | dict[str, Any]:
    """Remove a registered local binding (after drain) or an inventory-only entry."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    registry = ProjectRegistry(paths)
    snap = registry.load_uncached()
    try:
        binding = registry.resolve_selector(snap, project_selector)
    except RegistryError as exc:
        if exc.code != "project_not_found":
            raise OperationalError(
                f"Failed to resolve project selector {project_selector!r}: {exc}",
                code=exc.code,
            ) from exc
        try:
            removed = _unwrap_busy(registry.remove_inventory_entry(project_selector), "remove_inventory_entry")
        except MachineError as reg_exc:
            raise UsageError(
                f"No project binding or inventory entry matches {project_selector!r}: {reg_exc}",
                code=reg_exc.code,
            ) from reg_exc
        return {**removed, "inventory_only_removed": True}
    ledger = CapacityLedger(paths)

    def _probe(cur_binding: ProjectBinding) -> Sequence[ReasonRef]:
        blockers = list(ledger.binding_blockers(cur_binding.project_id, read_only=True))
        if cur_binding.enabled:
            blockers.append(ReasonRef("machine", "binding_still_enabled"))
        return tuple(blockers)

    try:
        return _unwrap_busy(
            registry.remove_binding(
                binding.project_id,
                binding_blocker_probe=_probe,
                expected_revision=ExpectedRevision(snap.revision),
                expected_binding=binding,
            ),
            "remove_project",
        )[1]
    except MachineError as exc:
        if exc.code == "inventory_mirror_incomplete":
            raise OperationalError(
                str(exc),
                code=exc.code,
                reason=exc.reason,
                details=exc.details,
            ) from exc
        raise OperationalError(
            f"Cannot remove project {binding.project_id.value!r} while active responsibilities remain: {exc}",
            code=exc.code,
            reason=exc.reason,
        ) from exc


def plan_up(
    runtime_root: Path | str,
    shared_root: Path | str,
    *,
    machine_name: MachineName | str | None = None,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
    facade: QueryFacade | None = None,
) -> UpPlan:
    """Build a strictly read-only preview of actions ``execute_up`` will perform."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    qfacade = facade if facade is not None else QueryFacade(paths.root, process_wide_guard=False)
    control_root = _resolve_up_control_root(paths, shared_root)

    def _inspect() -> UpPlan:
        steps: list[str] = []
        warnings: list[str] = []
        ident, cfg = MachineIdentity(paths).load_readonly(), MachineConfigStore(paths).load_readonly()
        if ident is not None and cfg is not None and machine_name is not None:
            requested = _coerce_machine_name(machine_name)
            if requested != cfg.machine_name:
                raise OperationalError(
                    f"Machine name {requested.value!r} does not match initialized runtime identity "
                    f"{cfg.machine_name.value!r}.",
                    code="machine_name_mismatch",
                )
        resolved_name = cfg.machine_name if cfg is not None else _coerce_machine_name(machine_name)
        if ident is None or cfg is None:
            steps.append("init_agent_runtime")

        need_init_project = not ProjectLayout(control_root).schema_version_file.exists()
        resolved_pid: ProjectId | None = None
        if need_init_project:
            steps.append("init_project")
            warnings.append("Project schema is absent; execute_up will initialize Format-7.")
        else:
            resolved_pid = resolve_project(
                project_arg=control_root,
                runtime_root=paths.root,
                env=env,
                storage=qfacade.store,
                allow_volatile_for_test=allow_volatile_for_test,
            ).project_id

        snap = ProjectRegistry(paths).load_uncached()
        binding = next(
            (
                b
                for b in snap.bindings
                if (
                    b.project_id == resolved_pid
                    if resolved_pid is not None
                    else b.shared_root == os.fspath(control_root)
                )
            ),
            None,
        )
        need_register, need_enable = (binding is None), (binding is not None and not binding.enabled)
        if need_register:
            steps.append("register_project")
        elif need_enable:
            steps.append("enable_project")

        lifecycle = AgentLifecycleStore(paths).read_lifecycle_readonly()
        owner = lifecycle.owner if lifecycle is not None else None
        owner_alive = (
            owner is not None
            and os_env.observe_exact_process(owner.pid, owner.start_ticks, expected_boot_id=owner.boot_id.value).state
            == "alive"
        )
        start_agent = lifecycle is None or lifecycle.state != "ACTIVE" or not owner_alive
        if start_agent:
            steps.append("start_agent")
        return UpPlan(
            project=_project_res(control_root, resolved_pid, resolved_name),
            runtime_root=str(paths.root),
            init_project=need_init_project,
            register_project=need_register,
            enable_project=need_enable,
            start_agent=start_agent,
            steps=tuple(steps),
            warnings=tuple(warnings),
        )

    return qfacade.run_read_only(_inspect)


def _observe_isolated(
    paths: MachinePaths,
    runtime_id: RuntimeId,
    binding: ProjectBinding,
    *,
    scope_kind: str,
    delegator: PrincipalKind,
    capabilities: PrincipalCapabilities,
    registry_revision: Revision,
    timeout_seconds: float,
    oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None,
    require_enabled_binding: bool = False,
) -> Any:
    port = _make_oneshot(paths, runtime_id, oneshot_port_factory)
    prefix = "up" if delegator is PrincipalKind.CLI else "drain"
    req = PortRequest(
        request_id=RequestId(f"{prefix}-{secrets.token_hex(8)}"),
        tx_id=TxId(f"tx-{prefix}-{secrets.token_hex(8)}"),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=BindingKey(runtime_id, binding.project_id, binding.binding_generation),
        canonical_shared_root=binding.shared_root,
        registry_revision=registry_revision,
        delegator_principal=delegator,
        actor_capabilities=capabilities,
        binding_enabled=binding.enabled,
        source_revisions={},
        payload=ObserveScopeStateRequestPayload(scope_kind=scope_kind, require_enabled_binding=require_enabled_binding),  # type: ignore[arg-type]
    )
    return port.execute(req, timeout_seconds=timeout_seconds)


def _extract_activation_outcome(act_res: Any) -> tuple[bool, str | None, str]:
    outcome = getattr(act_res, "outcome", None)
    if outcome is None and isinstance(act_res, Mapping) and "outcome" in act_res:
        outcome = act_res.get("outcome")
    if outcome is not None:
        text = str(outcome)
        detail = str(
            getattr(act_res, "detail", "") or (act_res.get("detail", "") if isinstance(act_res, Mapping) else "")
        )
        return text in ("started", "already_running", "handed_over"), text, detail
    if isinstance(act_res, Mapping) and "status" in act_res:
        text = str(act_res.get("status"))
        return text in ("active", "started", "already_running", "handed_over"), text, ""
    return True, "started", ""


def _extract_stop_outcome(stop_res: Any) -> tuple[bool, str, str]:
    if stop_res is None:
        return True, "stopped", ""
    outcome = getattr(stop_res, "outcome", None)
    if outcome is None and isinstance(stop_res, Mapping) and "outcome" in stop_res:
        outcome = stop_res.get("outcome")
    if outcome is not None:
        text = str(outcome)
        detail = str(
            getattr(stop_res, "detail", "") or (stop_res.get("detail", "") if isinstance(stop_res, Mapping) else "")
        )
        return text in ("stopped", "already_stopped"), text, detail
    return True, "stopped", ""


def _is_verified_observe_event(event: Any, *, scope_kind: str) -> bool:
    payload = getattr(event, "payload", None)
    return (
        event.authority_status is AuthorityStatus.CURRENT
        and event.effect_status is not EffectStatus.UNKNOWN
        and payload is not None
        and getattr(payload, "scope_kind", None) == scope_kind
        and getattr(payload, "verdict", None) is ProofVerdict.VERIFIED
    )


def _is_retryable_up_probe_event(event: Any) -> bool:
    payload = getattr(event, "payload", None)
    if (
        event.authority_status is not AuthorityStatus.CURRENT
        or event.effect_status is EffectStatus.UNKNOWN
        or payload is None
        or getattr(payload, "scope_kind", None) != "primary_demand"
        or getattr(payload, "verdict", None) is not ProofVerdict.UNVERIFIED
    ):
        return False
    reason = getattr(event, "reason", None)
    return reason is None or reason.code in {"index_unavailable", "telemetry_unavailable"}


def _probe_up_readiness(
    paths: MachinePaths,
    runtime_id: RuntimeId,
    binding: ProjectBinding,
    *,
    timeout_seconds: float,
    oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None,
) -> Any:
    """Wait within ``timeout_seconds`` for initial machine telemetry and a verified primary-demand probe."""
    budget_s = max(0.0, float(timeout_seconds))
    deadline = time.monotonic() + budget_s
    if oneshot_port_factory is None and budget_s > 0.0:
        summary_file = ProjectLayout(binding.shared_root).machine_state_file(binding.machine_name, "summary")
        pre_wait_deadline = min(deadline, time.monotonic() + min(budget_s * 0.6, max(0.0, budget_s - 1.0)))
        while not summary_file.exists():
            now = time.monotonic()
            if now >= pre_wait_deadline:
                break
            time.sleep(min(0.05, pre_wait_deadline - now))

    event: Any = None
    while True:
        remaining = max(0.05, deadline - time.monotonic()) if budget_s > 0.0 else 0.0
        probe_start = time.monotonic()
        event = _observe_isolated(
            paths,
            runtime_id,
            binding,
            scope_kind="primary_demand",
            delegator=PrincipalKind.CLI,
            capabilities=PrincipalCapabilities.OBSERVE,
            registry_revision=ProjectRegistry(paths).load_uncached().revision,
            timeout_seconds=remaining,
            oneshot_port_factory=oneshot_port_factory,
            require_enabled_binding=True,
        )
        probe_dur = time.monotonic() - probe_start
        if _is_verified_observe_event(event, scope_kind="primary_demand") or not _is_retryable_up_probe_event(event):
            return event
        min_retry_budget = 0.05 if oneshot_port_factory is not None else max(0.5, probe_dur)
        left = deadline - time.monotonic()
        if left <= min_retry_budget:
            return event
        time.sleep(min(0.15, (left - min_retry_budget) * 0.5))


def _check_local_quiescence(ledger: CapacityLedger, quiescence: Any) -> tuple[bool, ReasonRef | None]:
    if not ledger.census_summary().census_complete:
        boot = ledger.run_cold_start_census(blocking=False)
        if isinstance(boot, BusyLockYield):
            return False, boot.reason
    census = ledger.read_census(blocking=False)
    if isinstance(census, BusyLockYield):
        return False, census.reason
    if not isinstance(census, CensusSnapshot):
        return False, ReasonRef("machine", "census_unavailable")
    summary = census.summary
    if not summary.census_complete:
        return False, ReasonRef("machine", "census_incomplete")
    if summary.capacity_uncertain:
        return False, ReasonRef("machine", "capacity_uncertain")
    if summary.corrupt_files:
        return False, ReasonRef("machine", "corrupt_responsibilities")
    if summary.backpressure_active:
        return False, ReasonRef("machine", "backpressure_active")
    if quiescence is not None and getattr(quiescence, "quiescent", None) is not True:
        return False, ReasonRef("machine", "local_not_quiescent")
    if quiescence is None and summary.total_records > 0:
        return False, ReasonRef("machine", "local_not_quiescent")
    return True, None


def execute_up(
    runtime_root: Path | str,
    shared_root: Path | str,
    *,
    machine_name: MachineName | str | None = None,
    agent_mode: AgentMode = "daemon",
    timeout_seconds: float | None = None,
    allow_supersede: bool = False,
    allow_init: bool = False,
    expected_shared_root: Path | str | None = None,
    expected_project_id: ProjectId | str | None = _UNSET_PROJECT_ID,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
    activate_cb: Callable[..., Any] | None = None,
    oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None = None,
) -> UpResult:
    """Execute ``plan_up`` actions, activate the local agent, and optionally probe readiness."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    plan = plan_up(
        paths.root, shared_root, machine_name=machine_name, allow_volatile_for_test=allow_volatile_for_test, env=env
    )
    if expected_shared_root is not None:
        exp_root = Path(expected_shared_root)
        if Path(plan.project.shared_root) != exp_root:
            raise OperationalError(
                f"Resolved shared root changed during replanning ({plan.project.shared_root!r} != {exp_root!r}); aborting.",
                code="up_plan_changed",
            )
    exp_pid: str | None = None
    if expected_project_id is not _UNSET_PROJECT_ID:
        if expected_project_id is None:
            if plan.project.project_id is not None:
                raise OperationalError(
                    f"Project at {plan.project.project_root} was already initialized as "
                    f"{plan.project.project_id.value!r} after preview; aborting.",
                    code="up_plan_changed",
                )
        else:
            exp_pid = expected_project_id.value if type(expected_project_id) is ProjectId else str(expected_project_id)
            act_pid = plan.project.project_id.value if plan.project.project_id is not None else None
            if act_pid != exp_pid:
                raise OperationalError(
                    f"Resolved project_id changed during replanning ({act_pid!r} != {exp_pid!r}); aborting.",
                    code="up_plan_changed",
                )
    if plan.init_project and not allow_init:
        raise OperationalError(
            f"Project is not initialized at {plan.project.project_root} and --init was not approved; aborting.",
            code="project_not_initialized",
            remediation=(RemediationStep("Initialize and bring up", f"qexp up --init {plan.project.project_root}"),),
        )
    completed: list[str] = []
    warnings = list(plan.warnings)
    adoption: AdoptionDisclosure | None = None

    if "init_agent_runtime" in plan.steps:
        init_agent_runtime(
            paths.root,
            machine_name=machine_name,
            agent_mode=agent_mode,
            env=env,
            allow_volatile_for_test=allow_volatile_for_test,
        )
        completed.append("init_agent_runtime")
    if plan.init_project:
        init_project(plan.project.shared_root, machine_name=machine_name)
        completed.append("init_project")
    did_register = False
    if plan.register_project or allow_supersede:
        reg_result = register_project_detailed(
            paths.root,
            plan.project.shared_root,
            enabled=True,
            machine_name=machine_name,
            allow_supersede=allow_supersede,
            expected_project_id=exp_pid,
            allow_volatile_for_test=allow_volatile_for_test,
            env=env,
        )
        binding = reg_result.binding
        adoption = reg_result.adoption
        if adoption is not None and adoption.warnings:
            warnings.extend(adoption.warnings)
        completed.append("register_project")
        did_register = True
        if not binding.enabled and plan.enable_project:
            binding = enable_project(
                paths.root, plan.project.shared_root, allow_volatile_for_test=allow_volatile_for_test, env=env
            )
            completed.append("enable_project")
    elif plan.enable_project:
        binding = enable_project(
            paths.root, plan.project.shared_root, allow_volatile_for_test=allow_volatile_for_test, env=env
        )
        completed.append("enable_project")
    else:
        binding = _lookup_binding(ProjectRegistry(paths), plan.project.shared_root)

    agent_started = False
    agent_status: str | None = None
    outcome = "ready"
    if activate_cb is not None:
        act_res = activate_cb(paths.root)
    else:
        from .activation import ensure_local_agent_active

        act_res = ensure_local_agent_active(paths.root, allow_volatile_for_test=allow_volatile_for_test)
    ok_act, agent_status, act_detail = _extract_activation_outcome(act_res)
    if not ok_act:
        outcome = "failed"
        msg = f"Local agent activation failed ({agent_status})"
        warnings.append(f"{msg}: {act_detail}" if act_detail else msg)
    else:
        completed.append("start_agent")
        agent_started = True

    if outcome == "ready" and timeout_seconds is not None:
        ident, _ = _require_initialized_runtime(paths)
        event = _probe_up_readiness(
            paths,
            ident.runtime_id,
            binding,
            timeout_seconds=timeout_seconds,
            oneshot_port_factory=oneshot_port_factory,
        )
        if not _is_verified_observe_event(event, scope_kind="primary_demand"):
            outcome = "partial"
            reason_text = event.reason.qualified if event.reason else "unverified_observation"
            warnings.append(f"Readiness probe incomplete: {reason_text}")

    if did_register and "register_project" not in plan.steps:
        if "init_project" in plan.steps:
            idx = plan.steps.index("init_project") + 1
        elif "init_agent_runtime" in plan.steps:
            idx = plan.steps.index("init_agent_runtime") + 1
        else:
            idx = 0
        plan_steps = (*plan.steps[:idx], "register_project", *plan.steps[idx:])
    else:
        plan_steps = plan.steps
    updated_plan = UpPlan(
        project=_project_res(binding.shared_root, binding.project_id, binding.machine_name),
        runtime_root=str(paths.root),
        init_project=plan.init_project,
        register_project=plan.register_project or did_register,
        enable_project=plan.enable_project,
        start_agent=plan.start_agent,
        steps=plan_steps,
        warnings=tuple(warnings),
    )
    return UpResult(
        outcome, updated_plan, tuple(completed), agent_started, agent_status, tuple(warnings), adoption=adoption
    )  # type: ignore[arg-type]


def _poll_drain_once(
    paths: MachinePaths,
    runtime_id: RuntimeId,
    binding: ProjectBinding,
    *,
    registry_revision: Revision,
    remaining_seconds: float,
    oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None,
) -> tuple[str, ReasonRef | None]:
    if remaining_seconds <= 0.0:
        return "timeout", IsolationReasonCode.ONESHOT_TIMEOUT.to_ref()
    caps = PrincipalCapabilities.OBSERVE | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    event = _observe_isolated(
        paths,
        runtime_id,
        binding,
        scope_kind="drain_status",
        delegator=PrincipalKind.CLI_DRAIN,
        capabilities=caps,
        registry_revision=registry_revision,
        timeout_seconds=remaining_seconds,
        oneshot_port_factory=oneshot_port_factory,
    )
    if event.reason == IsolationReasonCode.ONESHOT_TIMEOUT.to_ref():
        return "timeout", event.reason
    if not _is_verified_observe_event(event, scope_kind="drain_status"):
        return "unavailable", event.reason or ReasonRef("isolation", "unverified_observation")
    quiescent = getattr(event.payload, "quiescent", None)
    if quiescent is True:
        return "drained", None
    if quiescent is False:
        return "pending", event.reason
    return "unavailable", event.reason or ReasonRef("isolation", "unverified_observation")


def _poll_drain_shared(
    paths: MachinePaths,
    runtime_id: RuntimeId,
    binding: ProjectBinding,
    *,
    registry_revision: Revision,
    deadline: float,
    oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None,
) -> tuple[bool, ReasonRef | None]:
    while True:
        status, reason = _poll_drain_once(
            paths,
            runtime_id,
            binding,
            registry_revision=registry_revision,
            remaining_seconds=deadline - time.monotonic(),
            oneshot_port_factory=oneshot_port_factory,
        )
        if status == "drained":
            return True, None
        if status in ("timeout", "unavailable"):
            return False, reason
        sleep_s = min(_DRAIN_POLL_SLEEP_S, max(0.0, deadline - time.monotonic()))
        if sleep_s <= 0.0:
            return False, IsolationReasonCode.ONESHOT_TIMEOUT.to_ref()
        time.sleep(sleep_s)


def _drain_budget(deadline: float | None) -> WorkBudget:
    soft_ms = 5_000 if deadline is None else max(1, min(5_000, int(max(0.001, deadline - time.monotonic()) * 1000)))
    return WorkBudget(
        WorkBudgetPolicy(items_limit=_DRAIN_BUDGET_OPS, operations_limit=_DRAIN_BUDGET_OPS, soft_deadline_ms=soft_ms),
        clock_ns=time.monotonic_ns,
    )


def drain_project(
    runtime_root: Path | str,
    shared_root: Path | str,
    *,
    wait: bool = False,
    timeout_seconds: float | None = None,
    require_disabled: bool = False,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
    oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None = None,
    _deadline: float | None = None,
) -> DrainResult:
    """Disable admission (unless ``require_disabled=True``), run ``CLI_DRAIN`` settled cleanup, and optionally poll."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    registry = ProjectRegistry(paths)
    snap_cur = registry.load_uncached()
    binding = _lookup_binding(registry, shared_root, snapshot=snap_cur)
    ident, _ = _require_initialized_runtime(paths)
    if require_disabled and binding.enabled:
        raise OperationalError(
            "Project binding is still enabled; run `qexp project disable` before draining.",
            code="binding_still_enabled",
        )
    if binding.enabled:
        snap, disabled = _unwrap_busy(
            registry.set_enabled(
                binding.project_id,
                False,
                expected_machine_name=binding.machine_name,
                expected_revision=ExpectedRevision(snap_cur.revision),
                expected_binding=binding,
            ),
            "disable_for_drain",
        )
    else:
        snap, disabled = snap_cur, binding
    ledger = CapacityLedger(paths)
    supervisor = AttemptSupervisor(
        machine_root=paths.root,
        instance_id=InstanceId(secrets.token_hex(16)),
        capabilities=effective_capabilities(PrincipalKind.CLI_DRAIN),
        responsibilities=_DrainResponsibilitySink(ledger),
        sync_sink=_NullSyncSink(),
        launcher=None,
        locks=LockHierarchy(),
        storage=DurableStore(),
    )
    check_shared = wait or timeout_seconds is not None
    deadline = (
        _deadline
        if _deadline is not None
        else (
            time.monotonic() + (30.0 if timeout_seconds is None else float(timeout_seconds)) if check_shared else None
        )
    )
    total_retired = 0
    total_cleanups = 0
    total_deferred = 0
    last_skipped = 0
    last_quiescence: Any = None
    proj_res = _project_res(disabled.shared_root, disabled.project_id, disabled.machine_name)

    def _timeout_or_unavail(reason: ReasonRef | None, msg: str) -> DrainResult:
        is_timeout = reason is not None and reason.code in ("oneshot_timeout", "timeout")
        out_state: DrainOutcome = "timed_out" if is_timeout else "partial"
        det: dict[str, Any] = {
            "cleanups_advanced": total_cleanups,
            "retired_count": total_retired,
            "skipped_active_count": last_skipped,
            "deferred_lock_busy": total_deferred,
            "local_quiescent": False if last_quiescence is None else last_quiescence.quiescent,
            "state": "unavailable",
            "reason": {
                "namespace": reason.namespace if reason is not None else "isolation",
                "code": "timeout" if is_timeout else (reason.code if reason is not None else "unavailable"),
            },
        }
        if reason is not None:
            det["isolation_reason"] = reason.code
        rem = 0 if last_quiescence is None else last_quiescence.total_records
        return DrainResult(out_state, proj_res, total_retired, rem, (), (msg,), det)

    while True:
        budget = _drain_budget(deadline)
        boot = ledger.run_cold_start_census(blocking=False)
        if isinstance(boot, BusyLockYield):
            total_deferred += 1
            if not check_shared:
                details = {
                    "cleanups_advanced": total_cleanups,
                    "retired_count": total_retired,
                    "skipped_active_count": last_skipped,
                    "deferred_lock_busy": total_deferred,
                    "local_quiescent": False,
                    "state": "draining",
                    "reason": {"namespace": boot.reason.namespace, "code": boot.reason.code},
                }
                return DrainResult("partial", proj_res, total_retired, 0, (), (), details)
            assert deadline is not None
            sleep_s = min(_DRAIN_POLL_SLEEP_S, max(0.0, deadline - time.monotonic()))
            if sleep_s <= 0.0:
                return _timeout_or_unavail(IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(), "Drain convergence timed out.")
            time.sleep(sleep_s)
            continue
        supervisor.cold_start_census(budget)
        drain_step = supervisor.drain_settled(project_id=disabled.project_id, budget=budget)
        last_quiescence = supervisor.quiescence_summary(project_id=disabled.project_id)
        total_cleanups += drain_step.cleanups_advanced
        total_retired += drain_step.retired_count
        total_deferred += drain_step.deferred_lock_busy
        last_skipped = drain_step.skipped_active_count
        local_ok, local_reason = _check_local_quiescence(ledger, last_quiescence)
        if not check_shared:
            outcome: DrainOutcome = "drained" if local_ok and drain_step.skipped_active_count == 0 else "partial"
            details: dict[str, Any] = {
                "cleanups_advanced": total_cleanups,
                "retired_count": total_retired,
                "skipped_active_count": last_skipped,
                "deferred_lock_busy": total_deferred,
                "local_quiescent": local_ok,
                "state": "drained" if outcome == "drained" else "draining",
            }
            if local_reason is not None:
                details["reason"] = {"namespace": local_reason.namespace, "code": local_reason.code}
            return DrainResult(outcome, proj_res, total_retired, last_quiescence.total_records, (), (), details)

        assert deadline is not None
        shared_status, shared_reason = _poll_drain_once(
            paths,
            ident.runtime_id,
            disabled,
            registry_revision=snap.revision,
            remaining_seconds=deadline - time.monotonic(),
            oneshot_port_factory=oneshot_port_factory,
        )
        if shared_status in ("timeout", "unavailable"):
            msg = (
                "Shared drain verification timed out."
                if shared_status == "timeout"
                else "Shared drain verification unavailable."
            )
            return _timeout_or_unavail(shared_reason, msg)
        if local_ok and shared_status == "drained" and last_skipped == 0:
            details = {
                "cleanups_advanced": total_cleanups,
                "retired_count": total_retired,
                "skipped_active_count": last_skipped,
                "deferred_lock_busy": total_deferred,
                "local_quiescent": True,
                "state": "drained",
            }
            return DrainResult("drained", proj_res, total_retired, last_quiescence.total_records, (), (), details)
        sleep_s = min(_DRAIN_POLL_SLEEP_S, max(0.0, deadline - time.monotonic()))
        if sleep_s <= 0.0:
            return _timeout_or_unavail(IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(), "Drain convergence timed out.")
        time.sleep(sleep_s)


def execute_down(
    runtime_root: Path | str,
    shared_root: Path | str | None = None,
    *,
    wait: bool = False,
    stop_agent: bool = False,
    timeout_seconds: float | None = None,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
    stop_cb: Callable[..., Any] | None = None,
    oneshot_port_factory: Callable[[Path, RuntimeId], Any] | None = None,
) -> DownResult:
    """Disable admission, optionally drain, and guard ``stop_agent`` against undrained projects."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    registry = ProjectRegistry(paths)
    drain_res: DrainResult | None = None
    proj_res: ProjectResolution | None = None
    drained_binding_key: tuple[str, str, str, str] | None = None
    disabled = False
    deadline = (
        time.monotonic() + (30.0 if timeout_seconds is None else float(timeout_seconds))
        if (wait or stop_agent or timeout_seconds is not None)
        else None
    )

    if shared_root is not None:
        snap_cur = registry.load_uncached()
        binding = _lookup_binding(registry, shared_root, snapshot=snap_cur)
        _unwrap_busy(
            registry.set_enabled(
                binding.project_id,
                False,
                expected_machine_name=binding.machine_name,
                expected_revision=ExpectedRevision(snap_cur.revision),
                expected_binding=binding,
            ),
            "disable_for_down",
        )
        disabled = True
        proj_res = _project_res(binding.shared_root, binding.project_id, binding.machine_name)
        if wait or timeout_seconds is not None:
            drained_binding_key = (
                binding.runtime_id.value,
                binding.project_id.value,
                binding.binding_generation.value,
                binding.shared_root,
            )
            drain_res = drain_project(
                paths.root,
                binding.shared_root,
                wait=wait,
                timeout_seconds=timeout_seconds,
                require_disabled=True,
                allow_volatile_for_test=allow_volatile_for_test,
                env=env,
                oneshot_port_factory=oneshot_port_factory,
                _deadline=deadline,
            )

    agent_stopped = False
    stop_failure: tuple[str, str] | None = None
    if stop_agent:
        if drain_res is not None and drain_res.outcome != "drained":
            raise OperationalError(
                f"Refusing to stop local agent after incomplete drain ({drain_res.outcome}).",
                code="agent_stop_refused",
                details={"drain_outcome": drain_res.outcome, "drain_details": dict(drain_res.details)},
                remediation=(RemediationStep("Retry drain until quiescent", "qexp project drain <project> --wait"),),
            )
        snap = registry.load_uncached()
        still_enabled = [b.project_id.value for b in snap.bindings if b.enabled]
        if still_enabled:
            raise OperationalError(
                f"Refusing to stop local agent while enabled project(s) remain: {', '.join(still_enabled)}.",
                code="agent_stop_refused",
                details={"enabled_projects": still_enabled},
                remediation=(RemediationStep("Disable and drain all projects first", "qexp project drain <project>"),),
            )
        ledger = CapacityLedger(paths)
        local_ok, local_reason = _check_local_quiescence(ledger, None)
        if not local_ok:
            raise OperationalError(
                "Refusing to stop local agent while local responsibilities remain undrained or uncertain.",
                code="agent_stop_refused",
                reason=local_reason,
                details={"local_reason": local_reason.qualified if local_reason else "unknown"},
            )
        already_verified_key = (
            drained_binding_key
            if (drain_res is not None and drain_res.outcome == "drained" and (wait or timeout_seconds is not None))
            else None
        )
        pending_bindings = [
            b
            for b in snap.bindings
            if (b.runtime_id.value, b.project_id.value, b.binding_generation.value, b.shared_root)
            != already_verified_key
        ]
        if pending_bindings:
            assert deadline is not None
            ident, _ = _require_initialized_runtime(paths)
            for sibling in pending_bindings:
                s_ok, s_reason = _poll_drain_shared(
                    paths,
                    ident.runtime_id,
                    sibling,
                    registry_revision=snap.revision,
                    deadline=deadline,
                    oneshot_port_factory=oneshot_port_factory,
                )
                if not s_ok:
                    raise OperationalError(
                        f"Refusing to stop local agent: project {sibling.project_id.value!r} shared drain unverified.",
                        code="agent_stop_refused",
                        reason=s_reason,
                        details={
                            "project_id": sibling.project_id.value,
                            "shared_reason": s_reason.qualified if s_reason else "unavailable",
                        },
                    )
        snap_after = registry.load_uncached()
        reenabled = [b.project_id.value for b in snap_after.bindings if b.enabled]
        if reenabled:
            raise OperationalError(
                f"Refusing to stop local agent: project(s) re-enabled during drain: {', '.join(reenabled)}.",
                code="agent_stop_refused",
                details={"enabled_projects": reenabled},
            )
        verified_identities = {
            (b.runtime_id.value, b.project_id.value, b.binding_generation.value, b.shared_root, b.enabled)
            for b in snap.bindings
        }
        changed_bindings = [
            b.project_id.value
            for b in snap_after.bindings
            if (b.runtime_id.value, b.project_id.value, b.binding_generation.value, b.shared_root, b.enabled)
            not in verified_identities
        ]
        if changed_bindings:
            raise OperationalError(
                f"Refusing to stop local agent: project binding(s) changed during drain: {', '.join(changed_bindings)}.",
                code="agent_stop_refused",
                details={"unverified_projects": changed_bindings},
            )
        final_census = ledger.read_census(blocking=False, require_lock=True)
        if isinstance(final_census, BusyLockYield):
            raise OperationalError(
                "Refusing to stop local agent: local admission lock busy during final quiescence check.",
                code="agent_stop_refused",
                reason=final_census.reason,
            )
        fs = final_census.summary
        if (
            not fs.census_complete
            or fs.capacity_uncertain
            or bool(fs.corrupt_files)
            or fs.backpressure_active
            or fs.total_records > 0
        ):
            raise OperationalError(
                "Refusing to stop local agent: local responsibilities appeared or became uncertain during drain.",
                code="agent_stop_refused",
                details={"remaining_responsibilities": fs.total_records, "capacity_uncertain": fs.capacity_uncertain},
            )
        if stop_cb is not None:
            stop_res = stop_cb(paths.root)
        else:
            from .activation import stop_local_agent

            stop_res = stop_local_agent(paths.root, allow_volatile_for_test=allow_volatile_for_test)
        ok_stop, stop_status, stop_detail = _extract_stop_outcome(stop_res)
        if ok_stop:
            agent_stopped = True
        else:
            stop_failure = (stop_status, stop_detail)

    warnings = list(drain_res.warnings) if drain_res is not None else []
    if stop_failure is not None:
        outcome: DownOutcome = "failed"
        msg = f"Local agent stop failed ({stop_failure[0]})"
        warnings.append(f"{msg}: {stop_failure[1]}" if stop_failure[1] else msg)
    elif agent_stopped:
        outcome = "stopped"
    elif drain_res is not None and drain_res.outcome == "drained":
        outcome = "drained"
    elif drain_res is not None and drain_res.outcome in ("partial", "timed_out"):
        outcome = "partial"
    elif disabled:
        outcome = "disabled"
    else:
        outcome = "stopped"
    return DownResult(outcome, proj_res, agent_stopped, disabled, drain_res, tuple(warnings))


__all__ = (
    "disable_project",
    "drain_project",
    "enable_project",
    "execute_down",
    "execute_up",
    "init_agent_runtime",
    "init_project",
    "plan_up",
    "register_project",
    "register_project_detailed",
    "register_projects_from_pool",
    "remove_project",
    "set_project_enabled_outcome",
)
