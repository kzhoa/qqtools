"""Explicit administrative commands (mount qualification, recovery, repair, clean, Format-7 upgrade stub)."""

from __future__ import annotations

import errno
import os
import secrets
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

from ...agent.telemetry import FaultStore
from ...execution import evidence as exec_evidence
from ...execution import ports as exec_ports
from ...execution import process_probe as exec_probe
from ...execution import proofs as exec_proofs
from ...execution import reconciliation as exec_reconcile
from ...kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    ClockObservation,
    Digest,
    ExpectedRevision,
    FencingToken,
    Incarnation,
    InstanceId,
    LaunchId,
    LeasePolicy,
    MachineName,
    OperationId,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
    format_utc_seconds,
)
from ...kernel.clock import evaluate_probed_clock_capability
from ...machine import (
    BusyLockYield,
    CapacityLedger,
    CensusSnapshot,
    IdentityReplacementStore,
    LocalResponsibilityState,
    MachineError,
    MachineIdentity,
    MachinePaths,
    MarkLaunchUnverifiable,
    ProjectRegistry,
    RecoveryStore,
    SharedPrecheckOutcome,
    SharedRetirementEvidence,
    diagnose_machine_identity,
)
from ...project import (
    FORMAT_VERSION,
    CleanupPrepareRequest,
    CloseUnconsumedLaunchRequest,
    CommitTerminalRequest,
    ExpirePrelaunchRequest,
    MountQualificationRecord,
    ProjectStore,
    ProjectTruthReader,
    ReconcileTxRequest,
    RetireMachineRequest,
    SupersedeRequest,
    canonicalize_shared_root,
    read_project_identity,
)
from ...projections.dependencies.index import DependencyIndex
from ...projections.observation import ObservationQueryStore
from ...projections.observation.index import ObservationIndex
from ...projections.ready.index import ReadyIndex
from ...projections.ready.inspect import discover_owner_scopes
from ...projections.runner.audit import FullAuditCoordinator
from ...projections.runner.contracts import LocalCleanupPort, RunnerContext
from ...projections.runner.engine import ObligationRunner
from ...projections.sink import ProjectionSinkImpl
from ...storage import DurableStore, LockHierarchy, LockKey, StorageError, os_env
from ...storage.mount_qual import (
    FaultInjectedMountHooks,
    run_single_host_qualification_sim,
    run_two_endpoint_probe_side,
)
from ..notifications.delivery import CompositeProjectionSink, NotificationEventSink
from .models import MountQualificationCommandResult, OperationalError, UsageError
from .task_ops import LateBoundProjectionSink

_SCHEDULER_LOCK_RANK: Final[int] = 10
_CLI_DRAIN_ACTIONS: Final[frozenset[str]] = frozenset(
    {"close_unconsumed", "expire_prelaunch", "commit_terminal", "reconcile_tx"}
)

UpgradeAction = Literal["advance", "pause", "plan", "apply", "validate", "resume"]
_UPGRADE_ACTIONS: Final[frozenset[str]] = frozenset({"advance", "pause", "plan", "apply", "validate", "resume"})
_OFFLINE_GUIDANCE: Final[str] = (
    "Format-7 projects require no in-place upgrade. Use the external offline migration tool for legacy Format 5/6 roots."
)


@dataclass(frozen=True, slots=True)
class UpgradeActionResult:
    """Static Format-7 clean-break response for ``admin upgrade <action>``."""

    action: str
    code: str
    status: str
    schema_format: int
    active_upgrade: bool
    changed: bool
    message: str
    guidance: str
    shared_root: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "code": self.code,
            "status": self.status,
            "schema_format": self.schema_format,
            "active_upgrade": self.active_upgrade,
            "changed": self.changed,
            "message": self.message,
            "guidance": self.guidance,
            "shared_root": self.shared_root,
        }


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _control_root(shared_root: Path | str) -> Path:
    raw = Path(os.path.abspath(os.path.expanduser(os.fspath(shared_root))))
    return canonicalize_shared_root(raw if raw.name == ".qexp" else raw / ".qexp")


def _resolve_paths(
    runtime_root: Path | str, *, env: Mapping[str, str] | None = None, allow_volatile_for_test: bool = False
) -> MachinePaths:
    try:
        return MachinePaths.resolve(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    except (MachineError, ValidationError) as exc:
        raise OperationalError(f"Invalid machine runtime root: {exc}", code="invalid_runtime_root") from exc


def _cli_actor(
    machine_name: MachineName | str | None, *, runtime_id: RuntimeId | None = None, reg_gen: Incarnation | None = None
) -> VerifiedActor:
    name = machine_name if type(machine_name) is MachineName else MachineName(machine_name or "local")
    return VerifiedActor.for_principal(
        PrincipalKind.CLI, machine_name=name, runtime_id=runtime_id, registration_generation=reg_gen
    )


def _build_notifying_store(
    shared_root: Path | str,
    *,
    runtime_root: Path,
    project_id: str | None,
    machine_name: MachineName,
    storage: DurableStore,
    delivery_fence: Callable[[], None] | None,
    notifier_registry: Mapping[str, Any] | None,
    environ: Mapping[str, str] | None,
    require_class_a_for_multiwriter: bool | None = None,
) -> ProjectStore:
    effective_class_a = (
        ProjectTruthReader(shared_root, storage=storage).requires_class_a_multiwriter()
        if require_class_a_for_multiwriter is None
        else require_class_a_for_multiwriter
    )
    proxy = LateBoundProjectionSink()
    pstore = ProjectStore(
        shared_root,
        storage=storage,
        projection_sink=proxy,
        require_class_a_for_multiwriter=effective_class_a,
    )
    primary = ProjectionSinkImpl(pstore, default_actor=_cli_actor(machine_name), storage=storage, locks=pstore.locks)
    obs_store = ObservationQueryStore(
        primary.observation_index,
        reader=pstore.reader,
        storage=storage,
        locks=pstore.locks,
    )
    secondary = NotificationEventSink(
        pstore.layout,
        runtime_root,
        project_id=project_id,
        delivery_fence=delivery_fence,
        registry=notifier_registry,
        storage=storage,
        truth_reader=pstore.reader,
        query_store=obs_store,
        environ=environ,
        machine_name=machine_name.value,
    )
    proxy.bind(CompositeProjectionSink(primary, secondary))
    return pstore


def qualify_mount(
    shared_root: Path | str,
    *,
    runtime_root: Path | str | None = None,
    machine_name: MachineName | str | None = None,
    actor: VerifiedActor | None = None,
    mode: Literal["single_host_simulation", "two_endpoint"] = "single_host_simulation",
    role: Literal["alpha", "beta"] | None = None,
    probe_run_id: str | None = None,
    rounds: int = 32,
    barrier_timeout_seconds: float = 30.0,
    fault_hooks: FaultInjectedMountHooks | None = None,
    allow_volatile_for_test: bool = False,
    storage: DurableStore | None = None,
) -> MountQualificationCommandResult:
    """Run Class A mount probes and persist ``project/mount-qualification.json``."""
    canonical = _control_root(shared_root)
    store = storage if storage is not None else DurableStore()
    if role is not None or mode == "two_endpoint":
        if role is None or not probe_run_id:
            raise UsageError(
                "two_endpoint qualification requires both role and probe_run_id.", code="missing_probe_args"
            )
        report = run_two_endpoint_probe_side(
            role,
            canonical,
            probe_run_id,
            rounds=rounds,
            barrier_timeout_seconds=barrier_timeout_seconds,
            fault_hooks=fault_hooks,
        )
    else:
        report = run_single_host_qualification_sim(canonical, rounds=rounds, fault_hooks=fault_hooks)
    if runtime_root is not None:
        _resolve_paths(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
    record = MountQualificationRecord.from_report(report, canonical_shared_root=canonical)
    pstore = ProjectStore(canonical, storage=store)
    pstore.write_mount_qualification(record, actor=actor if actor is not None else _cli_actor(machine_name))
    qual_class = (
        "class_a"
        if record.qualified
        else ("single_host_simulation" if report.single_host_simulation else "unqualified")
    )
    checks = tuple(
        {"name": chk.name, "passed": chk.passed, "rounds_completed": chk.rounds_completed, "detail": chk.detail}
        for chk in report.checks
    )
    summary = (
        f"Mount qualified as Class A ({len(checks)} checks)."
        if record.qualified
        else f"Mount qualification recorded as {qual_class} (qualified=False)."
    )
    return MountQualificationCommandResult(
        str(canonical),
        qual_class,
        record.qualified,
        str(pstore.layout.mount_qualification_file),
        checks,
        tuple(report.failure_reasons),
        summary,
        report_digest=record.report_digest.value,
        qualified_at=record.qualified_at,
    )


def _read_bundle(runtime_root: Path, project_id: ProjectId, attempt_id: AttemptId) -> exec_reconcile.EvidenceBundle:
    ev_dir = exec_evidence.attempt_evidence_dir(runtime_root, project_id, attempt_id)
    readable = True
    proven_enoent = True
    try:
        os.lstat(ev_dir)
    except FileNotFoundError:
        return exec_reconcile.EvidenceBundle(evidence_dir_readable=True, missing_files_proven_enoent=True)
    except OSError as exc:
        if exc.errno != errno.ENOENT:
            return exec_reconcile.EvidenceBundle(evidence_dir_readable=False, missing_files_proven_enoent=False)
        return exec_reconcile.EvidenceBundle(evidence_dir_readable=True, missing_files_proven_enoent=True)

    readers = (
        exec_evidence.read_intent_pending,
        exec_evidence.read_launch_aborted,
        exec_evidence.read_launch_intent,
        exec_evidence.read_registration,
        exec_evidence.read_exit,
    )
    loaded: list[Any] = []
    for fn in readers:
        try:
            loaded.append(fn(runtime_root, project_id, attempt_id))
        except Exception:
            loaded.append(None)
            readable = False
            proven_enoent = False
    return exec_reconcile.EvidenceBundle(
        *loaded, evidence_dir_readable=readable, missing_files_proven_enoent=proven_enoent
    )


def _make_delivery_fence(
    paths: MachinePaths,
    *,
    shared_root: Path,
    project_id: ProjectId,
    expected_runtime_id: RuntimeId | None,
    expected_binding_gen: Incarnation | None,
    storage: DurableStore,
) -> Callable[[], None]:
    def _fence() -> None:
        if expected_runtime_id is not None:
            cur_ident = MachineIdentity(paths).load_readonly()
            if cur_ident is None or cur_ident.runtime_id != expected_runtime_id:
                raise OperationalError(
                    "Notification delivery fenced: runtime identity changed.", code="delivery_fenced"
                )
        if expected_binding_gen is not None:
            snap = ProjectRegistry(paths).load_uncached()
            binding = next((b for b in snap.bindings if b.project_id == project_id), None)
            if binding is None or binding.binding_generation != expected_binding_gen:
                raise OperationalError(
                    "Notification delivery fenced: binding generation changed.", code="delivery_fenced"
                )
            if expected_runtime_id is not None and binding.runtime_id != expected_runtime_id:
                raise OperationalError(
                    "Notification delivery fenced: binding runtime mismatch.", code="delivery_fenced"
                )
        try:
            actual_pid = read_project_identity(shared_root, storage=storage).project_id
        except (StorageError, OSError, ValidationError) as exc:
            raise OperationalError(
                f"Notification delivery fenced: project unreadable ({exc}).", code="delivery_fenced"
            ) from exc
        if actual_pid != project_id:
            raise OperationalError("Notification delivery fenced: project identity mismatch.", code="delivery_fenced")

    return _fence


def _find_local_record(
    paths: MachinePaths,
    project_id: ProjectId,
    task_id: TaskId,
    attempt_id: AttemptId,
    acquisition_id: AcquisitionId | None,
) -> Any:
    ledger = CapacityLedger(paths)
    census = ledger.read_census(blocking=False, require_lock=True)
    if isinstance(census, BusyLockYield):
        raise OperationalError(
            "Local admission lock is busy or unavailable; refusing unverified automatic recovery.",
            code="local_admission_busy_or_unverified",
            reason=census.reason,
        )
    if (
        not isinstance(census, CensusSnapshot)
        or census.summary.capacity_uncertain
        or bool(census.summary.corrupt_files)
    ):
        raise OperationalError(
            "Local responsibility census is uncertain or corrupt; refusing automatic recovery.",
            code="local_admission_busy_or_unverified",
        )
    for rec in census.records:
        ident = rec.identity
        same_attempt = ident.project_id == project_id and ident.task_id == task_id and ident.attempt_id == attempt_id
        if same_attempt:
            if acquisition_id is not None and rec.acquisition_id != acquisition_id:
                raise OperationalError(
                    "Supplied acquisition_id does not match local responsibility record.",
                    code="acquisition_id_mismatch",
                )
            return rec
        if acquisition_id is not None and rec.acquisition_id == acquisition_id:
            raise OperationalError(
                "Supplied acquisition_id belongs to a different attempt.",
                code="acquisition_id_mismatch",
            )
    return None


def _shared_attempt_obs(
    pstore: ProjectStore, task_id: TaskId, attempt_id: AttemptId
) -> exec_reconcile.SharedAttemptObservation:
    agg = pstore.reader.read_task(task_id)
    if agg is None:
        return exec_reconcile.SharedAttemptObservation(observed=False)
    cur = agg.current_attempt if (agg.current_attempt and agg.current_attempt.attempt_id == attempt_id) else None
    if cur is None:
        return exec_reconcile.SharedAttemptObservation(observed=True, task_phase=agg.phase)
    return exec_reconcile.SharedAttemptObservation(
        observed=True,
        task_phase=agg.phase,
        attempt_status=cur.phase,
        launch_consumed=cur.launch_consumed,
        winner_claimant=cur.launch_claimant,
    )


def _probe_bundle(
    bundle: exec_reconcile.EvidenceBundle,
) -> tuple[exec_probe.ProcessProbeResult | None, exec_probe.ProcessProbeResult | None]:
    w_claimant = (
        bundle.intent.claimant
        if bundle.intent is not None
        else (bundle.intent_pending.claimant if bundle.intent_pending is not None else None)
    )
    w_probe = exec_probe.probe_claimant_process(w_claimant) if w_claimant is not None else None
    pg_ident = (
        bundle.registration.process_identity
        if bundle.registration is not None
        else (bundle.exit_record.process_identity if bundle.exit_record is not None else None)
    )
    p_probe = exec_probe.probe_process_group(pg_ident) if pg_ident is not None else None
    return w_probe, p_probe


def _classify_auto_unstick(
    paths: MachinePaths,
    pstore: ProjectStore,
    pid: ProjectId,
    tid: TaskId,
    aid: AttemptId,
    acq_id: AcquisitionId | None,
    bundle: exec_reconcile.EvidenceBundle,
    *,
    tx_id: TxId | str | None,
    subject_kind: TxSubjectKind | None,
) -> str:
    if not bundle.evidence_dir_readable or not bundle.missing_files_proven_enoent:
        raise OperationalError(
            "Refusing automatic recovery: attempt evidence metadata is unreadable or corrupt.",
            code="evidence_metadata_unreadable",
        )
    obs = _shared_attempt_obs(pstore, tid, aid)
    w_probe, p_probe = _probe_bundle(bundle)
    rec = _find_local_record(paths, pid, tid, aid, acq_id)
    if rec is not None:
        if bundle.exit_record is not None:
            chk = exec_proofs.verify_exit_proof(rec, bundle.registration, bundle.exit_record)
            if chk.verdict is exec_proofs.ProofCheckVerdict.INVALID:
                raise OperationalError(
                    "Invalid or mismatched exit proof; refusing automatic terminal commit.",
                    code=chk.reason.code if chk.reason else "exit_proof_invalid",
                    reason=chk.reason,
                )
        plan = exec_reconcile.plan_attempt_reconciliation(
            rec,
            evidence=bundle,
            wrapper_probe=w_probe,
            pgid_probe=p_probe,
            shared_obs=obs,
            handoff_active=False,
            capabilities=effective_capabilities(PrincipalKind.CLI_DRAIN),
            now_utc=format_utc_seconds(_utc_now()),
        )
        if plan.state is LocalResponsibilityState.LAUNCH_UNVERIFIABLE:
            raise OperationalError(
                "Attempt is LAUNCH_UNVERIFIABLE; refusing automatic supersede/requeue.",
                code="launch_unverifiable",
                reason=plan.reason,
            )
        for act in plan.actions:
            if isinstance(act, exec_reconcile.SubmitResponsibilityTransition) and isinstance(
                act.transition, MarkLaunchUnverifiable
            ):
                raise OperationalError(
                    "Consumed launch lacks registration with dead wrapper; marked launch_unverifiable (no requeue).",
                    code="launch_unverifiable",
                    reason=plan.reason,
                )
            if isinstance(act, exec_reconcile.SubmitSharedSync):
                if isinstance(act.request, exec_ports.CloseUnconsumedLaunchRequest):
                    return "close_unconsumed"
                if isinstance(act.request, exec_ports.CommitTerminalRequest):
                    return "commit_terminal"
                if isinstance(act.request, exec_ports.ReconcileTxRequest):
                    return "reconcile_tx"
        if plan.blocked_by_capability:
            raise OperationalError(
                "Local responsibility recovery requires agent capacity authority.",
                code="requires_agent_capacity_authority",
                reason=plan.reason,
            )
        for act in plan.actions:
            if isinstance(act, exec_reconcile.RecordFault):
                raise OperationalError(
                    f"Reconciliation fault ({act.code}): {act.detail}",
                    code=act.code,
                    reason=act.reason,
                )
        fail_code = plan.reason.code if plan.reason is not None else "attempt_not_recoverable"
        raise OperationalError(
            f"Reconciliation plan does not authorize automatic CLI recovery ({fail_code}).",
            code=fail_code,
            reason=plan.reason,
        )

    if bundle.exit_record is not None:
        if p_probe is not None and p_probe.verdict is not exec_probe.ProbeVerdict.ABSENT:
            raise OperationalError(
                f"Cannot auto-commit terminal while process group is {p_probe.verdict.value}.",
                code="attempt_process_not_absent",
                reason=p_probe.reason,
            )
        if w_probe is not None and w_probe.verdict is not exec_probe.ProbeVerdict.ABSENT:
            raise OperationalError(
                f"Cannot auto-commit terminal while wrapper is {w_probe.verdict.value}.",
                code="attempt_process_not_absent",
                reason=w_probe.reason,
            )
        return "commit_terminal"
    if bundle.registration is not None:
        raise OperationalError(
            "Registered attempt has no exit proof; refusing automatic supersede/requeue.",
            code="attempt_process_not_absent"
            if p_probe is None or p_probe.verdict is not exec_probe.ProbeVerdict.ABSENT
            else "unstick_requires_explicit_action",
            reason=None if p_probe is None else p_probe.reason,
        )
    if bundle.launch_aborted is not None:
        if w_probe is not None and w_probe.verdict is not exec_probe.ProbeVerdict.ABSENT:
            raise OperationalError(
                f"Cannot auto-close aborted launch while wrapper is {w_probe.verdict.value}.",
                code="pending_creator_not_proven_absent",
                reason=w_probe.reason,
            )
        if bundle.launch_aborted.status == "COMPENSATED_CLOSED" and obs.launch_consumed is False:
            return "close_unconsumed"
        if obs.launch_consumed is True:
            raise OperationalError(
                "Launch was already consumed before abort recovery; preserving as launch_unverifiable.",
                code="launch_unverifiable",
            )
        raise OperationalError(
            "Aborted launch state requires explicit reconciliation action.",
            code="unstick_requires_explicit_action",
        )
    if bundle.intent is not None:
        if w_probe is None or w_probe.verdict is not exec_probe.ProbeVerdict.ABSENT:
            raise OperationalError(
                "Consumed launch intent creator is not proven absent; refusing automatic recovery.",
                code="attempt_process_not_absent",
                reason=None if w_probe is None else w_probe.reason,
            )
        raise OperationalError(
            "intent.json exists without registration.json and wrapper is absent; preserving as launch_unverifiable.",
            code="launch_unverifiable",
        )
    if bundle.intent_pending is not None:
        if w_probe is None or w_probe.verdict is not exec_probe.ProbeVerdict.ABSENT:
            raise OperationalError(
                "Pending-only creator is not proven absent; refusing automatic recovery.",
                code="pending_creator_not_proven_absent",
                reason=None if w_probe is None else w_probe.reason,
            )
        if obs.launch_consumed is True:
            if obs.winner_claimant is not None and obs.winner_claimant != bundle.intent_pending.claimant:
                raise OperationalError(
                    "Winner claimant mismatches intent_pending.json; refusing automatic recovery.",
                    code="winner_claimant_mismatch",
                )
            raise OperationalError(
                "Consumed-only launch has dead creator without intent.json; preserving as launch_unverifiable.",
                code="launch_unverifiable",
            )
        if obs.launch_consumed is False:
            return "close_unconsumed"
        raise OperationalError(
            "Cannot determine launch_consumed state for pending-only creator.",
            code="unstick_requires_explicit_action",
        )
    if tx_id is not None and subject_kind is not None:
        return "reconcile_tx"
    raise OperationalError(
        "Insufficient evidence for automatic unstick; specify an explicit recovery action.",
        code="unstick_requires_explicit_action",
    )


def unstick_attempt(
    shared_root: Path | str,
    runtime_root: Path | str,
    task_id: TaskId | str,
    attempt_id: AttemptId | str,
    *,
    action: Literal[
        "auto", "close_unconsumed", "expire_prelaunch", "supersede", "reconcile_tx", "commit_terminal"
    ] = "auto",
    machine_name: MachineName | str | None = None,
    acquisition_id: AcquisitionId | str | None = None,
    fencing_token: FencingToken | int | None = None,
    launch_id: LaunchId | str | None = None,
    tx_id: TxId | str | None = None,
    subject_kind: TxSubjectKind | None = None,
    terminal_phase: Literal["succeeded", "failed", "cancelled"] | None = None,
    target_phase: Literal["queued", "cancelled"] = "queued",
    reclaimer_clock: ClockObservation | None = None,
    reason: str = "admin_unstick",
    actor: VerifiedActor | None = None,
    delivery_fence: Callable[[], None] | None = None,
    notifier_registry: Mapping[str, Any] | None = None,
    allow_volatile_for_test: bool = False,
    require_class_a_for_multiwriter: bool | None = None,
    storage: DurableStore | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Recover a stuck prelaunch/attempt via L2 reconciliation and post-lock notifications."""
    paths = _resolve_paths(runtime_root, env=environ, allow_volatile_for_test=allow_volatile_for_test)
    tid = task_id if type(task_id) is TaskId else TaskId(task_id)
    aid = attempt_id if type(attempt_id) is AttemptId else AttemptId.parse(attempt_id)
    mname = machine_name if type(machine_name) is MachineName else MachineName(machine_name or "local")
    store = storage if storage is not None else DurableStore()
    canonical = _control_root(shared_root)
    pid = read_project_identity(canonical, storage=store).project_id
    ident = MachineIdentity(paths).load_readonly()
    binding = next((b for b in ProjectRegistry(paths).load_uncached().bindings if b.project_id == pid), None)
    eff_fence = (
        delivery_fence
        if delivery_fence is not None
        else _make_delivery_fence(
            paths,
            shared_root=canonical,
            project_id=pid,
            expected_runtime_id=None if ident is None else ident.runtime_id,
            expected_binding_gen=None if binding is None else binding.binding_generation,
            storage=store,
        )
    )
    pstore = _build_notifying_store(
        canonical,
        runtime_root=paths.root,
        project_id=pid.value,
        machine_name=mname,
        storage=store,
        delivery_fence=eff_fence,
        notifier_registry=notifier_registry,
        environ=environ,
        require_class_a_for_multiwriter=require_class_a_for_multiwriter,
    )
    acq_arg = (
        acquisition_id
        if type(acquisition_id) is AcquisitionId
        else (AcquisitionId(acquisition_id) if acquisition_id else None)
    )
    bundle = _read_bundle(paths.root, pid, aid)
    chosen = (
        _classify_auto_unstick(paths, pstore, pid, tid, aid, acq_arg, bundle, tx_id=tx_id, subject_kind=subject_kind)
        if action == "auto"
        else action
    )
    if actor is not None:
        resolved_actor = actor
    else:
        principal = PrincipalKind.CLI_DRAIN if chosen in _CLI_DRAIN_ACTIONS else PrincipalKind.CLI
        resolved_actor = VerifiedActor.for_principal(
            principal,
            machine_name=mname,
            runtime_id=None if ident is None else ident.runtime_id,
            registration_generation=None if binding is None else binding.binding_generation,
        )
    token = (
        fencing_token
        if type(fencing_token) is FencingToken
        else (FencingToken(fencing_token) if fencing_token is not None else None)
    )
    resolved_tx = (
        tx_id
        if type(tx_id) is TxId
        else (TxId(tx_id) if tx_id is not None else TxId(f"tx-unstick-{secrets.token_hex(8)}"))
    )
    if chosen == "close_unconsumed":
        ab = bundle.launch_aborted
        ip_clm = bundle.intent_pending.claimant if bundle.intent_pending is not None else None
        acq = acq_arg or (ab.acquisition_id if ab else (ip_clm.acquisition_id if ip_clm else None))
        lid = (
            launch_id
            if type(launch_id) is LaunchId
            else (
                LaunchId(launch_id) if launch_id else (ab.launch_id if ab else (ip_clm.launch_id if ip_clm else None))
            )
        )
        tok = token or (ab.fencing_token if ab else (ip_clm.fencing_token if ip_clm else None))
        if acq is None or lid is None or tok is None:
            raise UsageError("close_unconsumed requires acquisition_id, launch_id, and fencing_token.")
        out = pstore.close_unconsumed_launch(
            CloseUnconsumedLaunchRequest(tid, resolved_tx, aid, tok, mname, acq, lid, reason=reason),
            actor=resolved_actor,
        )
        return {"action": chosen, "task_id": tid.value, "attempt_id": aid.value, "outcome": str(out.status)}
    if chosen == "expire_prelaunch":
        if reclaimer_clock is None or token is None:
            raise UsageError("expire_prelaunch requires reclaimer_clock and fencing_token.")
        out = pstore.expire_prelaunch_claim(
            ExpirePrelaunchRequest(tid, aid, token, tx_id=resolved_tx, reason=reason),
            reclaimer_clock=reclaimer_clock,
            actor=resolved_actor,
        )
        return {"action": chosen, "task_id": tid.value, "attempt_id": aid.value, "outcome": str(out.status)}
    if chosen == "reconcile_tx":
        if subject_kind is None:
            raise UsageError("reconcile_tx requires subject_kind.")
        res = pstore.resolve_or_seal_tx(
            ReconcileTxRequest(tid, resolved_tx, subject_kind, attempt_id=aid, acquisition_id=acq_arg),
            actor=resolved_actor,
        )
        return {"action": chosen, "task_id": tid.value, "attempt_id": aid.value, "decision": res.decision.value}
    if chosen == "commit_terminal":
        ex = bundle.exit_record
        tok = token or (ex.fencing_token if ex is not None else None)
        if tok is None:
            raise UsageError("commit_terminal requires fencing_token.")
        phase = terminal_phase or ("succeeded" if ex and ex.observed_exit_code == 0 else "failed")
        req = CommitTerminalRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=tok,
            terminal_phase=phase,
            tx_id=resolved_tx,
            exit_code=None if ex is None else ex.observed_exit_code,
            signal=None if ex is None else ex.signal,
            reason=reason,
        )
        out = pstore.commit_terminal(req, actor=resolved_actor)
        return {
            "action": chosen,
            "task_id": tid.value,
            "attempt_id": aid.value,
            "terminal_phase": phase,
            "outcome": str(out.status),
        }
    if token is None:
        raise UsageError("supersede requires fencing_token.")
    sup = pstore.supersede_active_attempt(
        SupersedeRequest(tid, aid, token, tx_id=resolved_tx, target_phase=target_phase, reason=reason),
        actor=resolved_actor,
    )
    return {"action": "supersede", "task_id": tid.value, "attempt_id": aid.value, "outcome": str(sup.status)}


def observe_local_clock(policy: LeasePolicy | None = None) -> ClockObservation:
    """Probe local clock providers and evaluate capability under configured ``LeasePolicy``."""
    eff_policy = policy if policy is not None else LeasePolicy()
    providers = tuple(p.value for p in eff_policy.clock_provider_priority)
    results = os_env.probe_clock_providers(providers=providers)
    expected_boot_id = BootId(os_env.current_process_scope().boot_id)
    cap = evaluate_probed_clock_capability(
        results,
        policy=eff_policy,
        now_monotonic=time.monotonic(),
        expected_boot_id=expected_boot_id,
    )
    if cap.is_healthy and cap.observation is not None:
        return cap.observation
    raise OperationalError(
        f"No healthy local clock provider observation available ({cap.reason or 'unavailable'}).",
        code="clock_observation_unavailable",
    )


def preview_retire_machine(
    shared_root: Path | str,
    machine_name: MachineName | str,
    *,
    reclaimer_clock: ClockObservation | None = None,
    clock_skew_allowance_seconds: float | None = None,
    now_monotonic: float | None = None,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Read-only retirement preview capturing expected revision, lease expiry, and active ownership."""
    target = machine_name if type(machine_name) is MachineName else MachineName(machine_name)
    pstore = ProjectStore(shared_root, storage=storage if storage is not None else DurableStore())
    lease_policy = pstore.reader.read_lease_policy()
    clock = reclaimer_clock if reclaimer_clock is not None else observe_local_clock(policy=lease_policy)
    skew_allowance = (
        lease_policy.max_clock_skew_seconds
        if clock_skew_allowance_seconds is None
        else float(clock_skew_allowance_seconds)
    )
    report = pstore.inspect_retirement_evidence(
        target,
        reclaimer_clock=clock,
        clock_skew_allowance_seconds=skew_allowance,
        now_monotonic=now_monotonic,
    )
    rec = report.record
    if rec is None:
        raise OperationalError(f"Machine {target.value!r} is not registered in this project.", code="machine_not_found")
    return {
        "machine_name": rec.machine_name.value,
        "registration_generation": rec.registration_generation.value,
        "expected_revision": rec.rev.value,
        "status": rec.status,
        "lease_expires_at": rec.lease_expires_at,
        "can_retire": report.can_retire,
        "active_task_ids": [t.value for t in report.active_task_ids],
        "blockers": [b.qualified for b in report.blockers],
        "clock_observation_id": report.clock_observation_id,
        "inventory_digest": None if report.inventory_digest is None else report.inventory_digest.value,
    }


def retire_machine(
    shared_root: Path | str,
    machine_name: MachineName | str,
    *,
    expected_generation: Incarnation | str,
    reason: str,
    reclaimer_clock: ClockObservation | None = None,
    expected_revision: ExpectedRevision | int | None = None,
    expected_inventory_digest: Digest | str | None = None,
    clock_skew_allowance_seconds: float | None = None,
    now_monotonic: float | None = None,
    active_task_ids_observed: Sequence[TaskId | str] = (),
    actor: VerifiedActor | None = None,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Retire a machine registration via ``ProjectStore.retire_machine``."""
    target = machine_name if type(machine_name) is MachineName else MachineName(machine_name)
    gen = expected_generation if type(expected_generation) is Incarnation else Incarnation(expected_generation)
    obs_ids = tuple(tid if type(tid) is TaskId else TaskId(tid) for tid in active_task_ids_observed)
    exp_rev = ExpectedRevision(Revision(expected_revision)) if type(expected_revision) is int else expected_revision
    inv_digest = (
        Digest(expected_inventory_digest) if type(expected_inventory_digest) is str else expected_inventory_digest
    )
    pstore = ProjectStore(shared_root, storage=storage if storage is not None else DurableStore())
    lease_policy = pstore.reader.read_lease_policy()
    clock = reclaimer_clock if reclaimer_clock is not None else observe_local_clock(policy=lease_policy)
    skew_allowance = (
        lease_policy.max_clock_skew_seconds
        if clock_skew_allowance_seconds is None
        else float(clock_skew_allowance_seconds)
    )
    rec = pstore.retire_machine(
        RetireMachineRequest(
            target,
            gen,
            reason,
            active_task_ids_observed=obs_ids,
            now_monotonic=now_monotonic,
            expected_revision=exp_rev,
            clock_skew_allowance_seconds=skew_allowance,
            expected_inventory_digest=inv_digest,
        ),
        reclaimer_clock=clock,
        actor=actor if actor is not None else _cli_actor(target),
    )
    return {
        "machine_name": rec.machine_name.value,
        "status": rec.status,
        "registration_generation": rec.registration_generation.value,
        "retired_at": rec.retired_at,
        "retirement_reason": rec.retirement_reason,
    }


def rebind_project(
    runtime_root: Path | str,
    project_id: ProjectId | str,
    *,
    action: Literal[
        "preview",
        "prepare",
        "install_successor",
        "record_precheck",
        "confirm",
        "diagnose_identity",
        "replace_identity",
    ] = "preview",
    shared_proof: SharedRetirementEvidence | None = None,
    operation_id: OperationId | str | None = None,
    expected_digest: Digest | str | None = None,
    precheck_outcome: SharedPrecheckOutcome | None = None,
    confirm_generation: Incarnation | str | None = None,
    machine_name: MachineName | str | None = None,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Delegate retired-generation recovery strictly to ``RecoveryStore`` and identity helpers."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    if action == "diagnose_identity":
        diag = diagnose_machine_identity(paths)
        return {"status": diag.status, "runtime_root": diag.runtime_root, "issues": list(diag.issues)}
    if action == "replace_identity":
        mname = (
            None
            if machine_name is None
            else (machine_name if type(machine_name) is MachineName else MachineName(machine_name))
        )
        out = IdentityReplacementStore(paths).replace_identity(machine_name=mname)
        return {
            "action": action,
            "transaction_id": out.transaction_id.value,
            "new_runtime_id": out.new_runtime_id.value,
            "resumed": out.resumed,
        }

    pid = project_id if type(project_id) is ProjectId else ProjectId(project_id)
    registry = ProjectRegistry(paths)
    recovery = RecoveryStore(paths, registry, CapacityLedger(paths))
    if action == "preview":
        if shared_proof is None:
            raise UsageError("preview requires shared_proof.")
        prev = recovery.preview(pid, shared_proof)
        return {
            "action": action,
            "project_id": pid.value,
            "can_prepare": prev.can_prepare,
            "expected_digest": prev.expected_digest.value,
            "blockers": [b.qualified for b in prev.blockers],
        }
    if operation_id is None:
        raise UsageError(f"{action} requires operation_id.")
    op_id = operation_id if type(operation_id) is OperationId else OperationId(operation_id)
    if action == "prepare":
        if shared_proof is None or expected_digest is None:
            raise UsageError("prepare requires shared_proof and expected_digest.")
        dig = expected_digest if type(expected_digest) is Digest else Digest(expected_digest)
        op = recovery.prepare(pid, operation_id=op_id, expected_digest=dig, shared_proof=shared_proof)
        return {"action": action, "operation_id": op_id.value, "phase": getattr(op, "phase", "busy")}
    if action == "install_successor":
        op = recovery.install_disabled_successor(pid, op_id)
        return {"action": action, "operation_id": op_id.value, "phase": getattr(op, "phase", "busy")}
    if action == "record_precheck":
        if precheck_outcome is None:
            raise UsageError("record_precheck requires precheck_outcome.")
        op = recovery.record_precheck_result(pid, op_id, precheck_outcome)
        return {
            "action": action,
            "operation_id": op_id.value,
            "phase": getattr(op, "phase", "busy"),
            "precheck_passed": precheck_outcome.passed,
            "failure_reasons": list(precheck_outcome.failure_reasons),
            "status": "completed" if precheck_outcome.passed else "failed",
        }
    if confirm_generation is None:
        raise UsageError("confirm requires confirm_generation.")
    gen = confirm_generation if type(confirm_generation) is Incarnation else Incarnation(confirm_generation)
    receipt = recovery.confirm_enablement(pid, op_id, confirm_generation=gen)
    return {
        "action": action,
        "operation_id": op_id.value,
        "status": "confirmed" if hasattr(receipt, "receipt_digest") else "busy",
    }


def _run_obligations(
    pstore: ProjectStore,
    mname: MachineName,
    actor: VerifiedActor,
    *,
    max_steps: int,
    budget: WorkBudget | None,
    local_cleanup_port: LocalCleanupPort | None = None,
) -> tuple[int, bool]:
    pid = pstore.reader.read_project_identity().project_id
    runner = ObligationRunner()
    ctx = RunnerContext(
        project_id=pid,
        layout=pstore.layout,
        local_machine_name=mname,
        store=pstore,
        reader=pstore.reader,
        now_utc=_utc_now,
        locks=pstore.locks.hierarchy,
    )
    work_budget = (
        budget
        if budget is not None
        else WorkBudget(
            WorkBudgetPolicy(
                items_limit=max(64, max_steps * 16),
                operations_limit=max(64, max_steps * 16),
                soft_deadline_ms=5_000,
            ),
            clock_ns=time.monotonic_ns,
        )
    )
    for step in range(1, max_steps + 1):
        report = runner.advance_step(ctx, work_budget, actor=actor, local_cleanup_port=local_cleanup_port)
        if report.obligation_id is None and report.idle_clear:
            return step, True
    return max_steps, False


def repair_project(
    shared_root: Path | str,
    *,
    machine_name: MachineName | str | None = None,
    repair_ranks: bool = True,
    run_obligations: bool = True,
    rebuild_projections: bool = True,
    max_steps: int = 16,
    budget: WorkBudget | None = None,
    actor: VerifiedActor | None = None,
    require_class_a_for_multiwriter: bool | None = None,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Explicit opt-in L1/L2 repair (rank authority, obligations, and projection rebuilds)."""
    store = storage if storage is not None else DurableStore()
    mname = machine_name if type(machine_name) is MachineName else MachineName(machine_name or "local")
    resolved_actor = actor if actor is not None else _cli_actor(mname)
    effective_class_a = (
        ProjectTruthReader(shared_root, storage=store).requires_class_a_multiwriter()
        if require_class_a_for_multiwriter is None
        else require_class_a_for_multiwriter
    )
    pstore = ProjectStore(shared_root, storage=store, require_class_a_for_multiwriter=effective_class_a)
    rank_max = pstore.repair_rank_authority(actor=resolved_actor).max_rank if repair_ranks else None
    steps, drained = (
        _run_obligations(pstore, mname, resolved_actor, max_steps=max_steps, budget=budget)
        if run_obligations
        else (0, False)
    )
    rebuilt_obs = rebuilt_ready = rebuilt_deps = 0
    if rebuild_projections:
        from ...kernel import ExpectedRevision, Revision, ScopeKey, TxId
        from ...project.scope_fence import CommitScopeRebuildRequest
        from ...storage import canonical_json_digest

        pstore.materialize_pending_dependency_tx(actor=resolved_actor)
        graph = pstore.reader.read_dependency_graph(ensure_durable=True)
        for cat_key, cat_meta in (
            (
                ScopeKey("ready:catalog"),
                {
                    "owner_keys_digest": canonical_json_digest(
                        sorted(s.value for s in discover_owner_scopes(pstore.layout, reader=pstore.reader))
                    )
                },
            ),
            (ScopeKey("dep:graph"), {"covered_graph_rev": graph.graph_rev}),
        ):
            cat_snap = pstore.reader.read_scope_fence(cat_key, ensure_durable=True)
            if cat_snap is None or not cat_snap.pending_empty or cat_snap.covered_rev != cat_snap.rev.value:
                exp_r = 0 if cat_snap is None else cat_snap.rev.value
                clear_ids = () if cat_snap is None else tuple(i.tx_id for i in cat_snap.pending.values())
                with (
                    pstore.locks.shared(pstore.locks.schema_key(), create=False),
                    pstore.locks.exclusive(pstore.locks.scope_key(cat_key)),
                ):
                    pstore.commit_scope_rebuild(
                        CommitScopeRebuildRequest(
                            scope_key=cat_key,
                            expected_rev=ExpectedRevision(Revision(exp_r)),
                            tx_id=TxId(f"repair-{cat_key.value.replace(':', '-')}-{exp_r + 1}"),
                            covered_rev=exp_r + 1,
                            clear_tx_ids=clear_ids,
                            domain_meta=cat_meta,
                        ),
                        actor=resolved_actor,
                    )
        obs_idx = ObservationIndex(pstore.layout, storage=store, locks=pstore.locks, project_store=pstore)
        ready_idx = ReadyIndex(pstore.layout, storage=store, locks=pstore.locks, project_store=pstore)
        dep_idx = DependencyIndex(pstore.layout, storage=store, locks=pstore.locks, project_store=pstore)
        for shard in range(16):
            shard_hex = f"{shard:02x}"
            obs_idx.rebuild_shard(shard_hex, actor=resolved_actor)
            compact_budget = WorkBudget(
                WorkBudgetPolicy(
                    items_limit=1024,
                    operations_limit=1024,
                    bytes_limit=4 * 1024 * 1024,
                    soft_deadline_ms=5_000,
                ),
                clock_ns=time.monotonic_ns,
            )
            pstore.compact_authority_cell("scope", f"obs:{shard_hex}", budget=compact_budget, actor=resolved_actor)
            dep_idx.rebuild_shard(shard_hex, actor=resolved_actor)
            rebuilt_obs += 1
            rebuilt_deps += 1
        for owner_scope in discover_owner_scopes(pstore.layout, reader=pstore.reader):
            ready_idx.rebuild_owner(owner_scope, actor=resolved_actor)
            rebuilt_ready += 1
    return {
        "shared_root": str(pstore.layout.shared_root),
        "rank_repaired": repair_ranks,
        "rank_max": rank_max,
        "obligation_steps": steps,
        "obligations_drained": drained,
        "rebuilt_observation_shards": rebuilt_obs,
        "rebuilt_ready_owners": rebuilt_ready,
        "rebuilt_dependency_shards": rebuilt_deps,
    }


def audit_repair_project(
    shared_root: Path | str,
    *,
    machine_name: MachineName | str | None = None,
    max_work_items: int = 64,
    retry_intervention: bool = False,
    repair_projections: bool = True,
    budget: WorkBudget | None = None,
    actor: VerifiedActor | None = None,
    require_class_a_for_multiwriter: bool | None = None,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Run one bounded slice of the resumable 11-phase ``FullAuditCoordinator``."""
    if max_work_items < 1 or max_work_items > 64:
        raise UsageError("--max-work-items must be between 1 and 64.", code="invalid_argument")
    store = storage if storage is not None else DurableStore()
    mname = machine_name if type(machine_name) is MachineName else MachineName(machine_name or "local")
    resolved_actor = actor if actor is not None else _cli_actor(mname)
    effective_class_a = (
        ProjectTruthReader(shared_root, storage=store).requires_class_a_multiwriter()
        if require_class_a_for_multiwriter is None
        else require_class_a_for_multiwriter
    )
    pstore = ProjectStore(shared_root, storage=store, require_class_a_for_multiwriter=effective_class_a)
    work_budget = (
        budget
        if budget is not None
        else WorkBudget(
            WorkBudgetPolicy(
                items_limit=max_work_items,
                operations_limit=max_work_items,
                initial_batch_size=min(4, max_work_items),
                soft_deadline_ms=5_000,
            ),
            clock_ns=time.monotonic_ns,
        )
    )
    project_ident = pstore.reader.read_project_identity()
    runner_ctx = RunnerContext(
        project_id=project_ident.project_id,
        layout=pstore.layout,
        local_machine_name=mname,
        store=pstore,
        reader=pstore.reader,
        now_utc=_utc_now,
        locks=pstore.locks.hierarchy,
    )
    coordinator = FullAuditCoordinator(
        cursor_path=pstore.layout.obligations_dir / "full_audit_cursor.json",
        durable=store,
    )
    report = coordinator.advance(
        runner_ctx,
        work_budget,
        actor=resolved_actor,
        retry_intervention=retry_intervention,
        repair_projections=repair_projections,
    )
    complete = not report.incomplete
    blocked = [f.message for f in report.findings if f.severity in ("error", "critical")]
    warnings = [f.message for f in report.findings if f.severity == "warning"]
    repaired = [f.message for f in report.findings if f.severity == "info"]
    phase = report.phases_completed[-1] if report.phases_completed else None
    if blocked:
        message = "Repair blocked."
    elif complete:
        message = "Repair complete."
    else:
        message = "Repair incomplete; rerun to continue."
    return {
        "shared_root": str(pstore.layout.shared_root),
        "complete": complete,
        "incomplete": report.incomplete,
        "healthy": report.healthy,
        "next_cursor": report.next_cursor,
        "phases_completed": list(report.phases_completed),
        "phase": phase,
        "repaired": repaired,
        "repaired_count": len(repaired),
        "blocked": blocked,
        "blocked_count": len(blocked),
        "warnings": warnings,
        "retry_intervention": retry_intervention,
        "max_work_items": max_work_items,
        "message": message,
        "findings": [
            {
                "phase": f.phase,
                "severity": f.severity,
                "code": f.code,
                "message": f.message,
                "target_id": f.target_id,
            }
            for f in report.findings
        ],
    }


def _normalize_clean_waivers(
    waive_unregistered_machines: Sequence[MachineName | str] | Mapping[str, str],
    actor: VerifiedActor,
) -> dict[str, str]:
    if isinstance(waive_unregistered_machines, Mapping):
        return {(k.value if type(k) is MachineName else str(k)): str(v) for k, v in waive_unregistered_machines.items()}
    reason = f"cli_admin_clean_waiver:actor={actor.machine_name.value}"
    return {(m.value if type(m) is MachineName else str(m)): reason for m in waive_unregistered_machines}


def validate_clean_waivers(
    shared_root: Path | str,
    *,
    waive_unregistered_machines: Sequence[MachineName | str] | Mapping[str, str] = (),
    machine_name: MachineName | str | None = None,
    actor: VerifiedActor | None = None,
    require_class_a_for_multiwriter: bool | None = None,
    storage: DurableStore | None = None,
) -> Mapping[str, str]:
    """Validate unregistered-machine cleanup waivers in read-only preview mode."""
    if not waive_unregistered_machines:
        return {}
    store = storage if storage is not None else DurableStore()
    mname = machine_name if type(machine_name) is MachineName else MachineName(machine_name or "local")
    resolved_actor = actor if actor is not None else _cli_actor(mname)
    waiver_map = _normalize_clean_waivers(waive_unregistered_machines, resolved_actor)
    effective_class_a = (
        ProjectTruthReader(shared_root, storage=store).requires_class_a_multiwriter()
        if require_class_a_for_multiwriter is None
        else require_class_a_for_multiwriter
    )
    pstore = ProjectStore(shared_root, storage=store, require_class_a_for_multiwriter=effective_class_a)
    return pstore.validate_cleanup_waivers(
        waiver_map,
        local_machine_name=resolved_actor.machine_name,
        ensure_durable=False,
    )


def assess_cleanup_eligibility(
    shared_root: Path | str,
    *,
    task_ids: Sequence[TaskId | str] = (),
    require_class_a_for_multiwriter: bool | None = None,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Assess read-only cleanup eligibility for candidate tasks including retained dependents."""
    store = storage if storage is not None else DurableStore()
    effective_class_a = (
        ProjectTruthReader(shared_root, storage=store).requires_class_a_multiwriter()
        if require_class_a_for_multiwriter is None
        else require_class_a_for_multiwriter
    )
    pstore = ProjectStore(shared_root, storage=store, require_class_a_for_multiwriter=effective_class_a)
    coerced = tuple(t if type(t) is TaskId else TaskId(t) for t in task_ids)
    return pstore.assess_cleanup_eligibility(coerced)


def _resolve_superseded_cleanup_status(pstore: ProjectStore, rec: Any) -> str:
    """Classify a SUPERSEDED task_cleanup obligation strictly from the task tombstone's cleanup obligation."""
    if rec.obligation_kind != "task_cleanup" or not rec.target_id:
        return "waiting"
    try:
        tid = TaskId(rec.target_id)
    except ValidationError:
        return "waiting"
    tombstone = pstore.reader.read_task_tombstone(tid, ensure_durable=False)
    if tombstone is None or tombstone.task_id != tid:
        return "waiting"
    rep_id = tombstone.cleanup_obligation_id
    if rep_id == rec.obligation_id:
        return "waiting"
    rep = pstore.reader.read_obligation_item(rep_id, ensure_durable=False)
    if rep is None or rep.obligation_kind != "task_cleanup" or rep.target_id != rec.target_id:
        return "waiting"
    if rep.state == "COMPLETED":
        return "completed"
    if rep.state == "INTERVENTION":
        return "blocked"
    return "waiting"


def clean_project(
    shared_root: Path | str,
    *,
    task_ids: Sequence[TaskId | str] = (),
    machine_name: MachineName | str | None = None,
    prepare_only: bool = False,
    max_steps: int = 16,
    waive_unregistered_machines: Sequence[MachineName | str] | Mapping[str, str] = (),
    budget: WorkBudget | None = None,
    local_cleanup_port: LocalCleanupPort | None = None,
    actor: VerifiedActor | None = None,
    require_class_a_for_multiwriter: bool | None = None,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Prepare task cleanup tombstones and advance obligation/GC steps explicitly."""
    if max_steps < 1:
        raise UsageError("--max-work-items must be >= 1.", code="invalid_argument")
    store = storage if storage is not None else DurableStore()
    mname = machine_name if type(machine_name) is MachineName else MachineName(machine_name or "local")
    resolved_actor = actor if actor is not None else _cli_actor(mname)
    waiver_map = _normalize_clean_waivers(waive_unregistered_machines, resolved_actor)
    effective_class_a = (
        ProjectTruthReader(shared_root, storage=store).requires_class_a_multiwriter()
        if require_class_a_for_multiwriter is None
        else require_class_a_for_multiwriter
    )
    pstore = ProjectStore(shared_root, storage=store, require_class_a_for_multiwriter=effective_class_a)
    prepared = [
        pstore.prepare_task_cleanup(
            CleanupPrepareRequest(
                task_id=t if type(t) is TaskId else TaskId(t),
                operator_waived_unregistered_machine=waiver_map,
            ),
            actor=resolved_actor,
        ).obligation_id.value
        for t in task_ids
    ]
    steps = (
        0
        if prepare_only
        else _run_obligations(
            pstore, mname, resolved_actor, max_steps=max_steps, budget=budget, local_cleanup_port=local_cleanup_port
        )[0]
    )
    # Derive completion strictly from each requested obligation's terminal state, never runner idleness.
    obligation_states: dict[str, str] = {}
    completed_obs: list[str] = []
    waiting_obs: list[str] = []
    blocked_obs: list[str] = []
    for oid in prepared:
        rec = pstore.reader.read_obligation_item(OperationId(oid), ensure_durable=False)
        if rec is None:
            obligation_states[oid] = "missing"
            blocked_obs.append(oid)
            continue
        obligation_states[oid] = rec.state
        if rec.state == "COMPLETED":
            completed_obs.append(oid)
        elif rec.state == "INTERVENTION":
            blocked_obs.append(oid)
        elif rec.state == "SUPERSEDED":
            status = _resolve_superseded_cleanup_status(pstore, rec)
            if status == "completed":
                completed_obs.append(oid)
            elif status == "blocked":
                blocked_obs.append(oid)
            else:
                waiting_obs.append(oid)
        else:
            waiting_obs.append(oid)
    all_terminal = bool(not prepared or (len(completed_obs) == len(prepared) and not waiting_obs and not blocked_obs))
    return {
        "shared_root": str(pstore.layout.shared_root),
        "prepared_obligations": prepared,
        "waived_unregistered_machines": sorted(waiver_map),
        "obligation_steps": steps,
        "obligations_drained": False if (prepare_only and prepared) else all_terminal,
        "obligation_states": obligation_states,
        "completed_obligations": completed_obs,
        "waiting_obligations": waiting_obs,
        "blocked_obligations": blocked_obs,
    }


def repair_agent_diagnostics(
    runtime_root: Path | str,
    *,
    reset_faults: bool = True,
    clear_stale_instance: bool = False,
    allow_volatile_for_test: bool = False,
    env: Mapping[str, str] | None = None,
    storage: DurableStore | None = None,
) -> dict[str, Any]:
    """Explicitly reset local diagnostics files while holding Rank 10 ``scheduler.lock``."""
    paths = _resolve_paths(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    lock_key = LockKey("local", _SCHEDULER_LOCK_RANK, paths.scheduler_lock)
    with LockHierarchy().exclusive(lock_key, blocking=False, create=True) as acq:
        if not acq.acquired:
            raise OperationalError(
                "Refusing to repair agent diagnostics while scheduler.lock is held by a live agent.",
                code="agent_running",
            )
        store = storage if storage is not None else DurableStore()
        ident = MachineIdentity(paths).load_readonly()
        runtime_id = ident.runtime_id if ident is not None else RuntimeId("0" * 64)
        actions: list[str] = []
        store.ensure_directory(paths.diagnostics_dir, mode=0o755)
        if reset_faults:
            fresh_faults = FaultStore().to_payload(
                runtime_id=runtime_id,
                instance_id=InstanceId("0" * 32),
                sample_seq=1,
                persisted_at=format_utc_seconds(_utc_now()),
            )
            store.atomic_replace_json(paths.diagnostics_faults_file, fresh_faults, max_bytes=131_072, mode=0o644)
            actions.append("reset_faults")
        if clear_stale_instance and paths.diagnostics_instance_file.exists():
            st = os.lstat(paths.diagnostics_instance_file)
            if not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode):
                if store.unlink_if_same_inode(paths.diagnostics_instance_file, st.st_dev, st.st_ino, sync_parent=True):
                    actions.append("cleared_stale_instance")
        return {"runtime_root": str(paths.root), "actions": actions, "changed": bool(actions)}


def admin_upgrade_action(action: UpgradeAction, *, shared_root: Path | str | None = None) -> UpgradeActionResult:
    """Static Format-7 clean-break stub; never imports ``project/upgrade.py`` or writes disk."""
    if action not in _UPGRADE_ACTIONS:
        raise UsageError(
            f"Unsupported upgrade action {action!r}; expected one of {sorted(_UPGRADE_ACTIONS)}.",
            code="invalid_upgrade_action",
        )
    return UpgradeActionResult(
        action=action,
        code="NoActiveUpgrade",
        status="no_active_upgrade",
        schema_format=FORMAT_VERSION,
        active_upgrade=False,
        changed=False,
        message=f"No active upgrade to {action}; core runtime supports Format-{FORMAT_VERSION} only.",
        guidance=_OFFLINE_GUIDANCE,
        shared_root=None if shared_root is None else os.fspath(shared_root),
    )


__all__ = (
    "UpgradeAction",
    "UpgradeActionResult",
    "admin_upgrade_action",
    "assess_cleanup_eligibility",
    "clean_project",
    "observe_local_clock",
    "preview_retire_machine",
    "qualify_mount",
    "rebind_project",
    "repair_agent_diagnostics",
    "repair_project",
    "retire_machine",
    "unstick_attempt",
    "validate_clean_waivers",
)
