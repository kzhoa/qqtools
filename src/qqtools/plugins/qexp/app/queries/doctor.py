"""Strictly read-only Doctor and Admin inspection queries (L4.3).

All public functions run under ``facade.run_read_only(...)`` with zero writes,
zero directory creation, and ``create=False`` lock access only.
``inspect_upgrade_status`` is static Format-7 only (zero ``project/upgrade.py``).
``inspect_prelaunch_evidence`` reads ``schema_version=2`` evidence JSON files via
``O_NOFOLLOW`` ``storage`` primitives so ``app/queries/`` keeps zero imports
from ``execution/``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from ...kernel import (
    AcquisitionId,
    AttemptId,
    FailClosedError,
    FencingToken,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    ProcessIdentity,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    TaskId,
    ValidationError,
    WorkBudget,
    WorkBudgetPolicy,
    canonical_gpu_ids,
    parse_utc_strict,
    require_strict_bool,
    require_strict_int,
)
from ...machine import (
    CapacityLedger,
    MachineIdentity,
    MachinePaths,
    ProjectRegistry,
    RegistryError,
    detect_legacy_idle_markers,
)
from ...machine.responsibilities import ResponsibilityTransitionError
from ...project import FORMAT_VERSION, SCHEMA_MAX_BYTES, ProjectLayout, ProjectLockManager
from ...projections.coverage.vector import CoverageEnvelope, CoverageState, ProjectionReasonCode
from ...projections.ready.index import ReadyIndex
from ...projections.ready.inspect import discover_owner_scopes
from ...projections.runner.audit import FULL_AUDIT_PHASE_ORDER, ProjectAuditEngine
from ...storage import (
    InvalidFileTypeError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    open_directory_nofollow,
    read_json_limited_at,
)
from ...storage.locks import probe_lock_held
from ..notifications.store import resolve_policy
from ._task_io import READ_ERRORS as _TASK_READ_ERRORS
from ._task_io import (
    assess_claim_ownership,
    is_supersede_attempt_eligible,
    parse_tid,
    read_task_safe,
    supersede_attempt_hint,
)
from .agent_health import (
    _GUARD_ERRORS,
    _assess_binding_name_mismatch,
    _build_idle_summary,
    _build_local_context,
    _coverage_from_telemetry,
    _extract_fault_counters,
    _read_lifecycle_and_identity,
    _read_local_roster,
    _safe_observe_capacity,
    build_local_machine_assessment,
)
from .facade import QueryFacade
from .models import (
    BindingInspectView,
    DoctorCheckItem,
    HintAction,
    IntegrityVerifyView,
    MachineDoctorView,
    ObservationMeta,
    OperationInspectView,
    OwnershipObservationView,
    PrelaunchObservationView,
    ProjectDoctorView,
    ReadyIndexInspectView,
    UpgradeStatusView,
)

_EVIDENCE_SCHEMA_VERSION: Final[int] = 2
_DOCTOR_OWNERSHIP_SCAN_LIMIT: Final[int] = 20
_EVIDENCE_MAX_BYTES: Final[int] = 65_536
_VALID_ABORT_STATUSES: Final[frozenset[str]] = frozenset({"COMPENSATED_CLOSED", "REVOKED"})
_EVIDENCE_SPECS: Final[tuple[tuple[str, str, bool, frozenset[str]], ...]] = (
    (
        "intent_pending",
        "intent_pending.json",
        True,
        frozenset("schema_version kind task_id attempt_number claimant created_at".split()),
    ),
    (
        "launch_aborted",
        "launch_aborted.json",
        False,
        frozenset(
            "schema_version kind status project_id task_id attempt_id acquisition_id fencing_token launch_id runner_nonce cause revocation_proof sealed_by_instance_id created_at".split()
        ),
    ),
    (
        "intent",
        "intent.json",
        True,
        frozenset(
            "schema_version kind claimant task_id attempt_number assigned_gpus is_cpu_only command working_directory consume_winner_proof created_at".split()
        ),
    ),
    (
        "registration",
        "registration.json",
        False,
        frozenset(
            "schema_version kind project_id task_id attempt_id attempt_number acquisition_id fencing_token launch_id runner_nonce machine_name process_identity assigned_gpus is_cpu_only command working_directory process_created_at created_at".split()
        ),
    ),
    (
        "exit",
        "exit.json",
        False,
        frozenset(
            "schema_version kind project_id task_id attempt_id attempt_number acquisition_id fencing_token launch_id runner_nonce process_identity observed_exit_code signal observed_at".split()
        ),
    ),
)
_WINNER_PROOF_KEYS: Final[frozenset[str]] = frozenset({"cell_incarnation", "rev", "tx_id", "commit_nonce"})
_READ_ERRORS = (InvalidFileTypeError, RecordSizeError, StrictJsonError, SymlinkRejectedError, OSError)
_OFFLINE_HINT: Final[str] = (
    "No offline migration converter is shipped; follow the L3 archive-and-reinitialize cutover runbook "
    "in docs/spec/qexp/qexp_upgrade_guide.md."
)
_UNSUPPORTED_FMT: Final[ReasonRef] = ReasonRef("project", "unsupported_project_format")
_LOCK_MISSING: Final[ReasonRef] = ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
_INDEX_UNAVAIL: Final[ReasonRef] = ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()


class _DoctorLog:
    __slots__ = ("checks", "envelopes", "facade", "warnings")

    def __init__(self, facade: QueryFacade) -> None:
        self.facade = facade
        self.checks: list[DoctorCheckItem] = []
        self.envelopes: list[CoverageEnvelope] = []
        self.warnings: list[str] = []

    def add(
        self,
        name: str,
        status: str,
        summary: str,
        *,
        detail: str | None = None,
        reason: ReasonRef | None = None,
        fix_hint: str | None = None,
    ) -> None:
        self.checks.append(DoctorCheckItem(name, status, summary, detail, reason, fix_hint))

    def unverified(self, ns: str | ReasonRef, code: str | None = None, *, corrupt: bool = False) -> None:
        ref = ns if isinstance(ns, ReasonRef) else ReasonRef(ns, code or "unknown")
        self.envelopes.append(
            self.facade.unverified_coverage(ref, verdict=ProofVerdict.CORRUPT if corrupt else ProofVerdict.UNVERIFIED)
        )

    def fail_unver(self, name: str, summary: str, ref: ReasonRef, *, corrupt: bool = False) -> None:
        self.add(name, "fail", summary, reason=ref)
        self.unverified(ref, corrupt=corrupt)

    def coverage(self) -> CoverageEnvelope:
        return _merge_coverages(self.facade, self.envelopes)


def _merge_coverages(facade: QueryFacade, envelopes: list[CoverageEnvelope]) -> CoverageEnvelope:
    dirty = tuple(sorted({sk for env in envelopes for sk in env.dirty_scope_ids}))
    omitted = sum(env.omitted_count for env in envelopes)
    overflow = sum(env.overflow_count for env in envelopes)
    rescan = any(env.full_rescan_required for env in envelopes)
    for target in (CoverageState.UNVERIFIED, CoverageState.INCOMPLETE, CoverageState.PARTIAL):
        hit = next((env for env in envelopes if env.state is target), None)
        if hit is not None:
            return CoverageEnvelope(target, hit.verdict, hit.reason, dirty, omitted, overflow, rescan)
    return facade.verified_coverage()


def _typed_error_reason(exc: BaseException) -> ReasonRef:
    if isinstance(exc, FailClosedError) and exc.code == "schema_lock_unavailable":
        return _LOCK_MISSING
    return _INDEX_UNAVAIL


def _schema_error_reason(status: str) -> tuple[ReasonRef, ProofVerdict]:
    if status == "unsupported_format":
        return _UNSUPPORTED_FMT, ProofVerdict.UNVERIFIED
    if status == "schema_lock_unavailable":
        return _LOCK_MISSING, ProofVerdict.UNVERIFIED
    return ReasonRef("project", status), (
        ProofVerdict.CORRUPT if status == "corrupt_schema" else ProofVerdict.UNVERIFIED
    )


def _inspect_schema(facade: QueryFacade, layout: ProjectLayout) -> tuple[int | None, str, str]:
    """Classify schema status; delegate Format-7 validation to L1 ``read_project_schema``."""
    try:
        raw = facade.store.read_json_limited(
            layout.schema_version_file, max_bytes=SCHEMA_MAX_BYTES, record_type="project_schema"
        )
    except _GUARD_ERRORS:
        raise
    except FileNotFoundError:
        return None, "missing_schema", f"Schema file not found: {layout.schema_version_file}"
    except _READ_ERRORS as exc:
        return None, "corrupt_schema", f"Schema file unreadable or invalid: {exc}"
    if not isinstance(raw, Mapping):
        return None, "corrupt_schema", "Schema file must be a JSON object."
    raw_fmt = raw.get("format")
    if raw_fmt is None and isinstance(raw.get("schema"), Mapping):
        legacy_ver = raw["schema"].get("version")
        if type(legacy_ver) is int and legacy_ver >= 1:
            return (
                legacy_ver,
                "unsupported_format",
                f"Detected legacy qexp v1 project format (schema.version={legacy_ver}); "
                f"expected Format-{FORMAT_VERSION}. {_OFFLINE_HINT}",
            )
    if type(raw_fmt) is not int or raw_fmt < 1:
        return None, "corrupt_schema", f"Invalid schema format value: {raw_fmt!r}."
    if raw_fmt != FORMAT_VERSION:
        return (
            raw_fmt,
            "unsupported_format",
            f"Detected legacy Format-{raw_fmt}; expected Format-{FORMAT_VERSION}. {_OFFLINE_HINT}",
        )
    try:
        facade.project_reader(layout.shared_root).read_project_schema()
    except _GUARD_ERRORS:
        raise
    except FailClosedError as exc:
        code = "schema_lock_unavailable" if exc.code == "schema_lock_unavailable" else "corrupt_schema"
        return raw_fmt, code, str(exc)
    except (*_READ_ERRORS, ValidationError) as exc:
        return raw_fmt, "corrupt_schema", f"Schema validation failed: {exc}"
    return raw_fmt, "no_active_upgrade", f"Project schema is Format-{FORMAT_VERSION}; no active upgrade."


def _check_local_binding(log: _DoctorLog, paths: MachinePaths, layout: ProjectLayout, pid_str: str) -> None:
    try:
        hit = next((b for b in ProjectRegistry(paths).load_uncached().bindings if b.project_id.value == pid_str), None)
    except _GUARD_ERRORS:
        raise
    except (RegistryError, *_READ_ERRORS, ValidationError) as exc:
        log.add("local_binding", "warn", f"Local binding check failed: {exc}")
        return
    if hit is None:
        log.add("local_binding", "warn", "Project is not registered in local runtime registry.")
    elif hit.shared_root == os.fspath(layout.shared_root):
        _cfg_warnings: list[str] = []
        _, cfg, _, _ = _read_lifecycle_and_identity(paths, _cfg_warnings)
        configured_name = cfg.machine_name.value if cfg is not None else None
        mismatch = _assess_binding_name_mismatch(hit, configured_name)
        if mismatch is not None:
            opts = mismatch["repair_options"]
            log.add(
                "local_binding",
                "fail",
                (
                    f"Frozen binding machine name '{mismatch['binding_machine_name']}' "
                    f"does not match configured machine name '{mismatch['configured_machine_name']}'."
                ),
                detail=f"Repair options: {opts[0]} or {opts[1]}",
                reason=ReasonRef("machine", "name_mismatch"),
                fix_hint=opts[0],
            )
        else:
            log.add("local_binding", "pass", f"Bound as machine={hit.machine_name.value}.")
    else:
        log.add("local_binding", "fail", "Local binding shared_root mismatches project root.")


def _op_detail(kind: str, obj: Any) -> dict[str, Any]:
    if kind == "submission":
        return {
            "total_tasks": obj.total_tasks,
            "page_count": obj.page_count,
            "target_group": obj.target_group.value if obj.target_group else None,
            "aborted_reason": obj.aborted_reason,
            "updated_at": obj.updated_at,
        }
    return {
        "obligation_kind": obj.obligation_kind,
        "target_id": obj.target_id,
        "generation": obj.generation.value,
        "retry_count": obj.retry_count,
        "wait_scope": None if obj.wait_scope is None else obj.wait_scope.value,
        "updated_at": obj.updated_at,
    }


def _read_shared_binding(
    facade: QueryFacade, resolved_root: str, binding: Any
) -> tuple[str | None, str | None, dict[str, Any], bool | None]:
    reader = facade.project_reader(Path(resolved_root))
    ident = reader.read_project_identity()
    canon = ident.canonical_shared_root
    shared: dict[str, Any] = {"project_id": ident.project_id.value, "canonical_shared_root": canon}
    if binding is None:
        return ident.project_id.value, canon, shared, None
    reg = reader.read_machine_registration(binding.machine_name, ensure_durable=False)
    if reg is None:
        return ident.project_id.value, canon, shared, False
    shared["registration"] = {
        "machine_name": reg.machine_name.value,
        "runtime_id": reg.runtime_id.value,
        "registration_generation": reg.registration_generation.value,
        "canonical_shared_root": reg.canonical_shared_root,
        "status": reg.status,
    }
    ok = (
        ident.project_id == binding.project_id
        and canon == binding.shared_root
        and reg.runtime_id == binding.runtime_id
        and reg.registration_generation == binding.binding_generation
        and reg.status == "eligible"
    )
    return ident.project_id.value, canon, shared, ok


def inspect_upgrade_status(facade: QueryFacade, *, shared_root: Path | None = None) -> UpgradeStatusView:
    """Return static Format-7 upgrade status without importing ``project/upgrade.py``."""

    def _run() -> UpgradeStatusView:
        layout = facade.project_layout(shared_root)
        fmt, status, message = _inspect_schema(facade, layout)
        if status == "no_active_upgrade":
            return UpgradeStatusView(
                str(layout.shared_root), fmt, False, status, message, coverage=facade.verified_coverage()
            )
        reason, verdict = _schema_error_reason(status)
        cov = facade.unverified_coverage(reason, verdict=verdict)
        return UpgradeStatusView(
            str(layout.shared_root), fmt, False, status, message, coverage=cov, reason=reason, warnings=(message,)
        )

    return facade.run_read_only(_run)


def _check_machine_identity(log: _DoctorLog, paths: MachinePaths, ident: Any) -> None:
    try:
        cur_gen = MachineIdentity(paths).load_current_generation_readonly()
    except _GUARD_ERRORS:
        raise
    except Exception as exc:
        log.fail_unver(
            "identity",
            f"current-generation.json unreadable: {exc}",
            ReasonRef("machine", "identity_corrupt"),
            corrupt=True,
        )
        return
    if ident is None and cur_gen is None:
        log.add("identity", "warn", "Machine identity not initialized.")
        log.unverified("machine", "identity_missing")
    elif ident is None or cur_gen is None or cur_gen.runtime_id != ident.runtime_id:
        log.fail_unver(
            "identity",
            "identity.json and current-generation.json mismatch.",
            ReasonRef("machine", "runtime_id_mismatch"),
            corrupt=True,
        )
    else:
        log.add("identity", "pass", f"runtime_id={ident.runtime_id.value[:12]}")


def inspect_machine_doctor(
    facade: QueryFacade,
    *,
    runtime_root: Path | None = None,
    allow_volatile_for_test: bool = False,
    now_mono: float | None = None,
    now: float | None = None,
) -> MachineDoctorView:
    """Inspect local ``<MachineRuntime>`` health strictly read-only."""

    def _run() -> MachineDoctorView:
        log = _DoctorLog(facade)
        paths, ident, config, lifecycle, snapshot, agent_running, _, local_errors, warnings = _build_local_context(
            facade, runtime_root, allow_volatile_for_test=allow_volatile_for_test, now_mono=now_mono
        )
        log.warnings.extend(warnings)
        log.add("runtime_volume", "pass", f"Runtime root qualified at {paths.root}.")
        for err in local_errors:
            log.fail_unver(err.removesuffix("_unreadable"), f"Local {err}.", ReasonRef("machine", err), corrupt=True)
        if "identity_unreadable" not in local_errors:
            _check_machine_identity(log, paths, ident)
        for name, obj, msg in (
            ("config", config, f"machine={config.machine_name.value}, mode={config.agent_mode}" if config else ""),
            ("lifecycle", lifecycle, f"state={lifecycle.state}" if lifecycle else ""),
        ):
            if f"{name}_unreadable" not in local_errors:
                log.add(name, "warn" if obj is None else "pass", f"{name} not initialized." if obj is None else msg)

        roster_known, bindings = _read_local_roster(paths, log.warnings)
        if roster_known:
            configured_name = config.machine_name.value if config is not None else None
            mismatches = [m for b in bindings if (m := _assess_binding_name_mismatch(b, configured_name)) is not None]
            if mismatches:
                first = mismatches[0]
                opts = first["repair_options"]
                log.add(
                    "registry",
                    "warn",
                    (
                        f"{len(bindings)} binding(s) loaded; {len(mismatches)} name mismatch(es) "
                        f"(binding={first['binding_machine_name']}, configured={first['configured_machine_name']})."
                    ),
                    detail=f"Repair options: {opts[0]} or {opts[1]}",
                    reason=ReasonRef("machine", "name_mismatch"),
                    fix_hint=opts[0],
                )
            else:
                log.add("registry", "pass", f"{len(bindings)} binding(s) loaded.")
        else:
            log.fail_unver(
                "registry",
                "projects-registry.json unreadable.",
                ReasonRef("machine", "registry_corrupt"),
                corrupt=True,
            )

        legacy = detect_legacy_idle_markers(paths)
        log.add(
            "legacy_idle_markers",
            "fail" if legacy else "pass",
            f"Legacy idle markers present: {', '.join(legacy)}." if legacy else "No legacy idle markers detected.",
            reason=ReasonRef("machine", "legacy_idle_layout_detected") if legacy else None,
        )

        occ, lease_obs = _safe_observe_capacity(
            facade, paths, allow_volatile_for_test=allow_volatile_for_test, warnings=log.warnings
        )
        capacity_uncertain = occ is None or occ.capacity_uncertain
        backpressure_active = occ is not None and occ.backpressure_active
        if capacity_uncertain:
            log.fail_unver(
                "capacity", "Capacity ledger uncertain or unreadable.", ReasonRef("machine", "capacity_uncertain")
            )
        else:
            log.add("capacity", "pass", f"held_gpus={len(occ.held_gpu_ids)}, held_cpus={occ.held_cpu_slots}")

        idle = _build_idle_summary(
            paths,
            lease_obs=lease_obs,
            agent_live=bool(agent_running),
            agent_mode=config.agent_mode if config is not None else None,
            runtime_id=ident.runtime_id if ident is not None else None,
            instance_id=lifecycle.owner.instance_id.value if lifecycle and lifecycle.owner else None,
            now=now,
            warnings=log.warnings,
        )

        _, overflow_count, full_rescan = _extract_fault_counters(snapshot)
        tel_cov = _coverage_from_telemetry(
            facade, snapshot, overflow_count=overflow_count, full_rescan_required=full_rescan, local_errors=local_errors
        )
        telemetry_coverage = snapshot.telemetry_coverage if snapshot is not None else "unavailable"
        summary_health = snapshot.summary_health_state if snapshot is not None else "unknown"
        assessment = build_local_machine_assessment(
            local_errors=local_errors,
            lifecycle_state=lifecycle.state if lifecycle is not None else None,
            agent_running=agent_running,
            capacity_uncertain=capacity_uncertain,
            backpressure_active=backpressure_active,
            telemetry_coverage=telemetry_coverage,
            summary_health=summary_health,
            overflow_count=overflow_count,
            full_rescan=full_rescan,
            roster_known=roster_known,
            bindings=bindings,
            idle_summary=idle,
        )
        log.envelopes.append(tel_cov)
        if snapshot is None or snapshot.telemetry_coverage == "unavailable":
            log.add("telemetry", "warn", "Telemetry files unavailable.", reason=tel_cov.reason)
        elif overflow_count > 0 or full_rescan:
            log.add(
                "telemetry",
                "fail",
                f"Fault store overflow ({overflow_count}); full rescan required.",
                reason=tel_cov.reason,
            )
        elif snapshot.telemetry_coverage == "partial":
            log.add("telemetry", "warn", "Telemetry snapshot is partial across files.", reason=tel_cov.reason)
        elif snapshot.summary_health_state != "healthy":
            log.add("telemetry", "fail", f"summary_health={snapshot.summary_health_state}", reason=tel_cov.reason)
        else:
            log.add("telemetry", "pass", f"summary_health={snapshot.summary_health_state}")

        try:
            resolve_policy(paths.root, store=facade.store, locks=facade.locks)
            log.add("notification_policy", "pass", "Notification policy readable.")
        except _GUARD_ERRORS:
            raise
        except Exception as exc:
            log.add("notification_policy", "warn", f"Notification policy unreadable: {exc}")

        core_locks = (
            paths.scheduler_lock,
            paths.agent_lifecycle_lock,
            paths.config_lock,
            paths.registry_lock,
            paths.local_admission_lock,
        )
        missing = [p.name for p in core_locks if probe_lock_held(p) == "missing"]
        if missing:
            log.add("local_locks", "warn", f"Missing local lock files: {', '.join(missing)}.", reason=_LOCK_MISSING)
            log.unverified(_LOCK_MISSING)
        else:
            log.add("local_locks", "pass", "All core local lock files present.")

        cov = log.coverage()
        healthy = all(c.status != "fail" for c in log.checks) and cov.state is CoverageState.VERIFIED
        hints = () if healthy else (HintAction("Inspect agent status", "qexp agent status"),)
        meta = ObservationMeta(runtime_root=str(paths.root), coverage=cov, warnings=tuple(log.warnings))
        return MachineDoctorView(
            str(paths.root),
            healthy=healthy,
            checks=tuple(log.checks),
            intake=assessment["intake"],
            recovery=assessment["recovery"],
            requires_action=assessment["requires_action"],
            roster_known=assessment["roster_known"],
            projects=assessment["projects"],
            issues=assessment["issues"],
            capabilities=assessment["capabilities"],
            coverage=cov,
            reason=cov.reason,
            warnings=tuple(log.warnings),
            meta=meta,
            hints=hints,
        )

    return facade.run_read_only(_run)


def _check_project_internals(log: _DoctorLog, layout: ProjectLayout, reader: Any) -> str | None:
    project_id_str: str | None = None
    try:
        identity = reader.read_project_identity()
        project_id_str = identity.project_id.value
        matched = identity.canonical_shared_root == os.fspath(layout.shared_root)
        log.add(
            "identity",
            "pass" if matched else "fail",
            f"project_id={project_id_str}"
            if matched
            else f"canonical_shared_root mismatch: {identity.canonical_shared_root!r}.",
            reason=None if matched else ReasonRef("project", "project_root_mismatch"),
        )
    except _GUARD_ERRORS:
        raise
    except Exception as exc:
        log.fail_unver("identity", f"Identity unreadable: {exc}", _typed_error_reason(exc))

    try:
        mq = reader.read_mount_qualification()
        eligible_machines = reader.list_eligible_machine_names(ensure_durable=False)
        multiwriter = len(eligible_machines) >= 2
        if mq is None:
            if multiwriter:
                log.fail_unver(
                    "mount_qualification",
                    f"Multi-writer project ({len(eligible_machines)} machines) missing Class A mount certificate.",
                    ReasonRef("project", "mount_unqualified"),
                )
            else:
                log.add(
                    "mount_qualification",
                    "warn",
                    "Single-host mode (Class A mount qualification required before registering a second machine).",
                    fix_hint="qexp admin qualify-mount",
                )
        elif not mq.qualified:
            msg = f"Mount qualification incomplete (mode={mq.qualification_mode})."
            if multiwriter or mq.qualification_mode == "two_endpoint":
                log.fail_unver("mount_qualification", msg, ReasonRef("project", "mount_unqualified"))
            else:
                log.add("mount_qualification", "warn", msg, fix_hint="qexp admin qualify-mount")
        else:
            log.add("mount_qualification", "pass", "Class A mount qualification valid.")
    except _GUARD_ERRORS:
        raise
    except Exception as exc:
        log.add("mount_qualification", "fail", f"Mount qualification unreadable: {exc}")

    try:
        from ...kernel import ScopeKey

        catalog = reader.read_scope_catalog(ensure_durable=False)
        dirty_pending: list[ScopeKey] = []
        dirty_stale: list[ScopeKey] = []
        if not catalog.pending_empty:
            dirty_pending.append(catalog.scope_key)
        elif catalog.covered_rev != catalog.rev.value:
            dirty_stale.append(catalog.scope_key)
        for shard in range(16):
            obs_key = ScopeKey(f"obs:{shard:02x}")
            obs_snap = reader.read_scope_fence(obs_key, ensure_durable=False)
            if obs_snap is None:
                continue
            if not obs_snap.pending_empty:
                dirty_pending.append(obs_key)
            elif obs_snap.covered_rev != obs_snap.rev.value:
                dirty_stale.append(obs_key)
        dep_graph_key = ScopeKey("dep:graph")
        dep_snap = reader.read_scope_fence(dep_graph_key, ensure_durable=False)
        if dep_snap is not None:
            if not dep_snap.pending_empty:
                dirty_pending.append(dep_graph_key)
            elif dep_snap.covered_rev != dep_snap.rev.value:
                dirty_stale.append(dep_graph_key)
        if not dirty_pending and not dirty_stale:
            log.add("scope_fences", "pass", "Scope catalog and observation shard fences clean.")
        else:
            all_dirty = tuple(sorted({*dirty_pending, *dirty_stale}))
            reason_code = ProjectionReasonCode.PENDING_WRITES if dirty_pending else ProjectionReasonCode.INDEX_NOT_READY
            sample = ", ".join(sk.value for sk in all_dirty[:6])
            suffix = f" (+{len(all_dirty) - 6} more)" if len(all_dirty) > 6 else ""
            log.add(
                "scope_fences",
                "fail",
                f"Dirty scope fence(s): {sample}{suffix}.",
                reason=reason_code.to_ref(),
                fix_hint="qexp admin repair",
            )
            log.envelopes.append(log.facade.incomplete_coverage(reason_code.to_ref(), dirty_scope_ids=all_dirty))
    except _GUARD_ERRORS:
        raise
    except Exception as exc:
        log.fail_unver("scope_fences", f"Scope catalog unreadable: {exc}", _typed_error_reason(exc))

    try:
        outbox = reader.read_obligation_outbox(ensure_durable=False)
        log.add("obligation_outbox", "pass", f"Obligation outbox readable ({outbox.active_slot_count} active slot(s)).")
    except _GUARD_ERRORS:
        raise
    except Exception as exc:
        log.fail_unver("obligation_outbox", f"Obligation outbox unreadable: {exc}", _typed_error_reason(exc))

    return project_id_str


def _check_active_claim_ownership(
    log: _DoctorLog,
    facade: QueryFacade,
    layout: ProjectLayout,
    reader: Any,
) -> tuple[HintAction, ...]:
    """Bounded read-only check of active holder-bound claims against shared registrations."""
    try:
        summary = facade.observation_query_store(layout.shared_root).dashboard_summary(
            total_limit=0,
            active_limit=_DOCTOR_OWNERSHIP_SCAN_LIMIT,
            recent_failed_limit=0,
            recent_terminal_limit=0,
            budget=facade.cli_query_budget(),
        )
    except _GUARD_ERRORS:
        raise
    except _TASK_READ_ERRORS as exc:
        ref = ReasonRef("query", "claim_ownership_incomplete")
        log.add("claim_ownership", "warn", f"Active claim ownership check skipped: {exc}", reason=ref)
        log.unverified(ref)
        return ()

    degraded_cov = summary.coverage.state is not CoverageState.VERIFIED
    if degraded_cov:
        log.envelopes.append(summary.coverage)

    reg_cache: dict[str, tuple[Any | None, str | None]] = {}
    unsupervised: list[tuple[OwnershipObservationView, bool]] = []
    unknown: list[OwnershipObservationView] = []
    unreadable_tasks: list[str] = []
    assessed = 0
    for row in summary.active_sample:
        tid = parse_tid(row.task_id)
        if tid is None:
            unreadable_tasks.append(str(row.task_id))
            continue
        task, read_err = read_task_safe(reader, tid)
        if read_err is not None or task is None:
            unreadable_tasks.append(tid.value)
            continue
        obs = assess_claim_ownership(reader, task, registration_cache=reg_cache)
        if obs is None:
            continue
        assessed += 1
        if obs.unsupervised:
            unsupervised.append((obs, is_supersede_attempt_eligible(task, obs)))
        elif obs.state == "unknown":
            unknown.append(obs)

    hints: list[HintAction] = []
    if unsupervised:
        hints = [
            supersede_attempt_hint(obs.task_id, obs.attempt_id, obs.reason)
            for obs, eligible in unsupervised
            if eligible and obs.attempt_id is not None
        ]
        detail = ", ".join(f"{obs.task_id}:{obs.attempt_id or '?'}" for obs, _ in unsupervised[:6])
        if len(unsupervised) > 6:
            detail += f" (+{len(unsupervised) - 6} more)"
        log.add(
            "unsupervised_running_attempt",
            "warn",
            f"{len(unsupervised)} unsupervised active claim(s) detected.",
            detail=detail,
            reason=unsupervised[0][0].reason,
            fix_hint=hints[0].command if hints else None,
        )

    if unknown or unreadable_tasks or degraded_cov:
        parts: list[str] = []
        if unknown:
            parts.append(f"{len(unknown)} unknown claim(s)")
        if unreadable_tasks:
            parts.append(f"{len(unreadable_tasks)} unreadable/missing task(s)")
        if degraded_cov:
            parts.append(f"dashboard coverage {summary.coverage.state.value}")
        detail_ids = [f"{obs.task_id}:{obs.attempt_id or '?'}" for obs in unknown[:6]]
        detail_ids.extend(unreadable_tasks[: max(0, 6 - len(detail_ids))])
        reason = (
            unknown[0].reason
            if unknown and unknown[0].reason is not None
            else (
                ReasonRef("query", "task_unreadable")
                if unreadable_tasks
                else (summary.coverage.reason or ReasonRef("query", "claim_ownership_incomplete"))
            )
        )
        log.add(
            "claim_ownership",
            "warn",
            f"Ownership evidence incomplete: {', '.join(parts)}.",
            detail=", ".join(detail_ids) if detail_ids else None,
            reason=reason,
        )
        if not degraded_cov:
            log.unverified(reason)
        return tuple(hints)

    if not unsupervised:
        msg = (
            f"All {assessed} sampled holder-bound claim(s) match current registrations."
            if assessed
            else "No active holder-bound claims to verify."
        )
        log.add("claim_ownership", "pass", msg)
    return tuple(hints)


def inspect_project_doctor(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    runtime_root: Path | None = None,
    allow_volatile_for_test: bool = False,
) -> ProjectDoctorView:
    """Inspect a Format-7 shared project root strictly read-only."""

    def _run() -> ProjectDoctorView:
        log = _DoctorLog(facade)
        layout = facade.project_layout(shared_root)
        fmt, status, msg = _inspect_schema(facade, layout)
        if status != "no_active_upgrade":
            reason, verdict = _schema_error_reason(status)
            log.add(
                "schema", "fail", msg, reason=reason, fix_hint=_OFFLINE_HINT if status == "unsupported_format" else None
            )
            log.unverified(reason, corrupt=(verdict is ProofVerdict.CORRUPT))
        else:
            log.add("schema", "pass", msg)

        missing: list[str] = []
        if status != "unsupported_format":
            missing = [
                str(p.relative_to(layout.shared_root))
                for p in layout.precreated_lock_files()
                if probe_lock_held(p) == "missing"
            ]
            if missing:
                warn_msg = f"Missing {len(missing)} pre-created lock file(s)."
                log.add("precreated_locks", "fail", warn_msg, detail=", ".join(missing[:10]), reason=_LOCK_MISSING)
                log.unverified(_LOCK_MISSING)
                log.warnings.append(warn_msg)
            else:
                log.add("precreated_locks", "pass", "All pre-created shared lock files present.")

        pid_str = (
            _check_project_internals(log, layout, facade.project_reader(layout.shared_root))
            if (status == "no_active_upgrade" and not missing)
            else None
        )
        ownership_hints: tuple[HintAction, ...] = (
            _check_active_claim_ownership(log, facade, layout, facade.project_reader(layout.shared_root))
            if (status == "no_active_upgrade" and not missing)
            else ()
        )
        effective_rt = runtime_root if runtime_root is not None else facade.runtime_root
        if effective_rt is not None and pid_str is not None:
            try:
                paths = facade.machine_paths(effective_rt, allow_volatile_for_test=allow_volatile_for_test)
            except _GUARD_ERRORS:
                raise
            except (ValidationError, *_READ_ERRORS) as exc:
                log.add("local_binding", "warn", f"Local binding check failed: {exc}")
            else:
                _check_local_binding(log, paths, layout, pid_str)

        cov = log.coverage()
        healthy = all(c.status != "fail" for c in log.checks) and cov.state is CoverageState.VERIFIED
        meta = ObservationMeta(
            project_id=pid_str, shared_root=str(layout.shared_root), coverage=cov, warnings=tuple(log.warnings)
        )
        return ProjectDoctorView(
            str(layout.shared_root),
            pid_str,
            fmt,
            healthy=healthy,
            checks=tuple(log.checks),
            coverage=cov,
            reason=cov.reason,
            warnings=tuple(log.warnings),
            meta=meta,
            hints=ownership_hints,
        )

    return facade.run_read_only(_run)


def _resolve_verify_budget(max_work_items: int | None, budget: WorkBudget | None) -> WorkBudget | None:
    if max_work_items is not None and budget is not None:
        raise ValidationError(
            "conflicting_budget_args",
            "Specify either max_work_items or budget, not both.",
        )
    if budget is not None:
        return budget
    if max_work_items is None:
        return None
    require_strict_int(max_work_items, "max_work_items")
    if max_work_items < 1:
        raise ValidationError("invalid_max_work_items", "max_work_items must be >= 1.")
    return WorkBudget(
        WorkBudgetPolicy(
            items_limit=max_work_items,
            operations_limit=max_work_items,
            initial_batch_size=min(4, max_work_items),
            soft_deadline_ms=5_000,
        ),
        clock_ns=time.monotonic_ns,
    )


def verify_integrity(
    facade: QueryFacade,
    *,
    shared_root: Path | None = None,
    include_projections: bool = True,
    max_work_items: int | None = None,
    budget: WorkBudget | None = None,
) -> IntegrityVerifyView:
    """Run ``ProjectAuditEngine.verify_shared_integrity`` strictly read-only."""
    effective_budget = _resolve_verify_budget(max_work_items, budget)

    def _run() -> IntegrityVerifyView:
        layout = facade.project_layout(shared_root)
        report = ProjectAuditEngine().verify_shared_integrity(
            layout,
            reader=facade.project_reader(layout.shared_root),
            durable=facade.store,
            locks=ProjectLockManager(layout, hierarchy=facade.locks),
            include_projections=include_projections,
            budget=effective_budget,
        )
        findings = tuple(
            {
                "phase": f.phase,
                "severity": f.severity,
                "code": f.code,
                "message": f.message,
                "target_id": f.target_id,
                "reason": f.reason.qualified if f.reason else None,
            }
            for f in report.findings
        )
        failed = {f.phase for f in report.findings if f.severity in ("error", "critical")}
        checks = tuple(
            DoctorCheckItem(p, "fail" if p in failed else "pass", f"Phase {p} completed.")
            for p in report.phases_completed
        )
        expected_phases = len(FULL_AUDIT_PHASE_ORDER) - (0 if include_projections else 1)
        warnings_list: list[str] = []
        if not include_projections:
            warnings_list.append("Projection phases were skipped (include_projections=False); coverage is partial.")
        if report.incomplete and len(report.phases_completed) < expected_phases:
            warnings_list.append("Integrity verification truncated by budget; coverage is partial.")
        warnings = tuple(warnings_list)
        return IntegrityVerifyView(
            str(layout.shared_root),
            report.healthy,
            checks,
            findings,
            coverage=report.coverage,
            reason=report.coverage.reason,
            warnings=warnings,
        )

    return facade.run_read_only(_run)


def inspect_binding(
    facade: QueryFacade,
    *,
    project_id: ProjectId | str | None = None,
    shared_root: Path | None = None,
    runtime_root: Path | None = None,
    allow_volatile_for_test: bool = False,
) -> BindingInspectView:
    """Compare local registry binding state against shared identity and registration."""

    def _run() -> BindingInspectView:
        paths = facade.machine_paths(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
        target_pid = (
            project_id.value if isinstance(project_id, ProjectId) else (project_id if type(project_id) is str else None)
        )
        target_root = os.fspath(shared_root) if shared_root is not None else None
        try:
            bindings = ProjectRegistry(paths).load_uncached().bindings
        except _GUARD_ERRORS:
            raise
        except (RegistryError, *_READ_ERRORS) as exc:
            reason = ReasonRef("machine", "registry_corrupt")
            cov = facade.unverified_coverage(reason, verdict=ProofVerdict.CORRUPT)
            return BindingInspectView(
                str(paths.root),
                target_pid,
                target_root,
                coverage=cov,
                reason=reason,
                warnings=(f"registry_unreadable: {exc}",),
            )

        binding = next(
            (
                b
                for b in bindings
                if (target_pid is not None and b.project_id.value == target_pid)
                or (target_pid is None and target_root is not None and b.shared_root == target_root)
            ),
            None,
        )
        resolved_root = target_root or (binding.shared_root if binding is not None else None)
        resolved_pid = target_pid or (binding.project_id.value if binding is not None else None)
        canonical_root = shared_state = consistent = None
        envelopes: list[CoverageEnvelope] = []
        warnings: list[str] = []
        if resolved_root is not None:
            try:
                shared_pid, canonical_root, shared_state, consistent = _read_shared_binding(
                    facade, resolved_root, binding
                )
                resolved_pid = resolved_pid or shared_pid
            except _GUARD_ERRORS:
                raise
            except Exception as exc:
                warnings.append(f"shared_binding_unreadable: {exc}")
                envelopes.append(facade.unverified_coverage(_typed_error_reason(exc)))
        if binding is None:
            envelopes.append(facade.unverified_coverage(ReasonRef("machine", "binding_not_found")))
        local_dict = binding.to_dict() if binding is not None else None
        if binding is not None and local_dict is not None:
            _cfg_warnings: list[str] = []
            _, cfg, _, _ = _read_lifecycle_and_identity(paths, _cfg_warnings)
            configured_name = cfg.machine_name.value if cfg is not None else None
            mismatch = _assess_binding_name_mismatch(binding, configured_name)
            if mismatch is not None:
                local_dict["status"] = "name_mismatch"
                local_dict["name_mismatch"] = mismatch
                opts = mismatch["repair_options"]
                warnings.append(
                    f"name_mismatch: binding={mismatch['binding_machine_name']} "
                    f"configured={mismatch['configured_machine_name']} (repair: {opts[0]} or {opts[1]})"
                )
        cov = _merge_coverages(facade, envelopes)
        return BindingInspectView(
            str(paths.root),
            resolved_pid,
            resolved_root,
            canonical_root,
            binding.binding_generation.value if binding else None,
            binding.enabled if binding else None,
            local_dict,
            shared_state,
            consistent,
            coverage=cov,
            reason=cov.reason,
            warnings=tuple(warnings),
        )

    return facade.run_read_only(_run)


def inspect_operation(
    facade: QueryFacade, operation_id: OperationId | str, *, shared_root: Path | None = None
) -> OperationInspectView:
    """Inspect a submission manifest or obligation item strictly read-only."""
    op_id = operation_id if type(operation_id) is OperationId else OperationId(operation_id)

    def _run() -> OperationInspectView:
        layout = facade.project_layout(shared_root)
        lock_mgr = ProjectLockManager(layout, hierarchy=facade.locks)
        # Hold schema (10) -> obligations (70) in rank order through all reads (zero TOCTOU).
        with facade.shared_lock_readonly(lock_mgr.schema_key(), blocking=False) as sch_acq:
            if not sch_acq.acquired:
                cov = facade.coverage_for_lock_failure(sch_acq) or facade.unverified_coverage(_INDEX_UNAVAIL)
                return OperationInspectView(
                    op_id.value,
                    None,
                    "unavailable",
                    None,
                    None,
                    coverage=cov,
                    reason=cov.reason,
                    warnings=(f"schema_lock:{sch_acq.reason}",),
                )
            _, status, msg = _inspect_schema(facade, layout)
            if status != "no_active_upgrade":
                reason, verdict = _schema_error_reason(status)
                return OperationInspectView(
                    op_id.value,
                    None,
                    "unavailable",
                    None,
                    None,
                    coverage=facade.unverified_coverage(reason, verdict=verdict),
                    reason=reason,
                    warnings=(msg,),
                )
            with facade.shared_lock_readonly(lock_mgr.obligations_key(), blocking=False) as ob_acq:
                if not ob_acq.acquired:
                    cov = facade.coverage_for_lock_failure(ob_acq) or facade.unverified_coverage(_INDEX_UNAVAIL)
                    return OperationInspectView(
                        op_id.value,
                        None,
                        "unavailable",
                        None,
                        None,
                        coverage=cov,
                        reason=cov.reason,
                        warnings=(f"obligations_lock:{ob_acq.reason}",),
                    )
                reader = facade.project_reader(layout.shared_root)
                try:
                    for kind, getter in (
                        ("submission", reader.read_submission_manifest),
                        ("obligation", reader.read_obligation_item),
                    ):
                        obj = getter(op_id, ensure_durable=False)
                        if obj is not None:
                            phase = obj.state if kind == "submission" else obj.phase
                            return OperationInspectView(
                                op_id.value,
                                kind,
                                obj.state,
                                phase,
                                _op_detail(kind, obj),
                                coverage=facade.verified_coverage(),
                            )
                    return OperationInspectView(
                        op_id.value, None, "not_found", None, None, coverage=facade.verified_coverage()
                    )
                except _GUARD_ERRORS:
                    raise
                except Exception as exc:
                    reason = _typed_error_reason(exc)
                    return OperationInspectView(
                        op_id.value,
                        None,
                        "unavailable",
                        None,
                        None,
                        coverage=facade.unverified_coverage(reason),
                        reason=reason,
                        warnings=(str(exc),),
                    )

    return facade.run_read_only(_run)


def inspect_ready_index(facade: QueryFacade, *, shared_root: Path | None = None) -> ReadyIndexInspectView:
    """Inspect ready-index catalog and owner scopes strictly read-only."""

    def _run() -> ReadyIndexInspectView:
        layout = facade.project_layout(shared_root)
        _, status, msg = _inspect_schema(facade, layout)
        if status != "no_active_upgrade":
            reason, verdict = _schema_error_reason(status)
            return ReadyIndexInspectView(
                str(layout.shared_root),
                coverage=facade.unverified_coverage(reason, verdict=verdict),
                reason=reason,
                warnings=(msg,),
            )
        reader = facade.project_reader(layout.shared_root)
        ridx = ReadyIndex(
            layout, storage=facade.store, locks=ProjectLockManager(layout, hierarchy=facade.locks), reader=reader
        )
        warnings: list[str] = []
        envelopes: list[CoverageEnvelope] = []
        owners: list[dict[str, Any]] = []
        dirty: list[str] = []
        catalog_present = False
        try:
            catalog = reader.read_scope_catalog(ensure_durable=False)
            catalog_present = True
            if not catalog.pending_empty:
                dirty.append("ready:catalog")
                envelopes.append(facade.incomplete_coverage(ProjectionReasonCode.PENDING_WRITES.to_ref()))
        except _GUARD_ERRORS:
            raise
        except Exception as exc:
            warnings.append(f"catalog_unreadable: {exc}")
            envelopes.append(facade.unverified_coverage(_typed_error_reason(exc)))

        for sk in discover_owner_scopes(layout, reader=None):
            try:
                h = ridx.check_health_readonly(sk)
            except _GUARD_ERRORS:
                raise
            except Exception as exc:
                warnings.append(f"{sk.value}: {exc}")
                dirty.append(sk.value)
                envelopes.append(facade.unverified_coverage(_typed_error_reason(exc), dirty_scope_ids=(sk,)))
                continue
            owners.append(
                {
                    "scope_key": h.scope_key.value,
                    "healthy": h.healthy,
                    "bucket_count": h.bucket_count,
                    "entry_count": h.entry_count,
                    "coverage_state": h.coverage.state.value,
                }
            )
            envelopes.append(h.coverage)
            if not h.healthy or h.coverage.state is not CoverageState.VERIFIED:
                dirty.append(sk.value)

        cov = _merge_coverages(facade, envelopes)
        return ReadyIndexInspectView(
            str(layout.shared_root),
            len(owners),
            tuple(owners),
            tuple(sorted(set(dirty))),
            catalog_present,
            coverage=cov,
            reason=cov.reason,
            warnings=tuple(warnings),
        )

    return facade.run_read_only(_run)


def _validate_evidence_payload(
    payload: Mapping[str, Any],
    filename: str,
    expected_kind: str,
    expected_keys: frozenset[str],
    *,
    nested_claimant: bool,
    project_id: str,
    attempt_id: str,
) -> str | None:
    keys = set(payload)
    if keys != expected_keys:
        return (
            f"{filename}: invalid keys (missing={sorted(expected_keys - keys)}, unknown={sorted(keys - expected_keys)})"
        )
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != _EVIDENCE_SCHEMA_VERSION:
        return f"{filename}: unsupported schema_version {payload.get('schema_version')!r}"
    if type(payload.get("kind")) is not str or payload["kind"] != expected_kind:
        return f"{filename}: unexpected kind {payload.get('kind')!r}"

    try:
        expected_att = AttemptId.parse(attempt_id)
        if nested_claimant:
            claimant = LaunchClaimant.from_mapping(payload["claimant"], field_name="claimant")
            if claimant.project_id.value != project_id or claimant.attempt_id != expected_att:
                return f"{filename}: claimant identity mismatch"
            tid = TaskId(payload["task_id"])
            att_num = require_strict_int(payload["attempt_number"], "attempt_number", min_value=1)
            if claimant.attempt_id.task_id != tid or claimant.attempt_id.attempt_number != att_num:
                return f"{filename}: claimant attempt mismatch"
            parse_utc_strict(payload["created_at"])
        else:
            if ProjectId(payload["project_id"]).value != project_id:
                return f"{filename}: project_id mismatch"
            tid = TaskId(payload["task_id"])
            att = AttemptId.parse(payload["attempt_id"])
            if att != expected_att or att.task_id != tid:
                return f"{filename}: attempt_id mismatch"
            AcquisitionId(payload["acquisition_id"])
            FencingToken(payload["fencing_token"])
            LaunchId(payload["launch_id"])
            if expected_kind == "launch_aborted":
                raw_status = payload["status"]
                if type(raw_status) is not str or raw_status not in _VALID_ABORT_STATUSES:
                    return f"{filename}: invalid launch_aborted status {raw_status!r}"
                if payload["runner_nonce"] is not None:
                    Nonce(payload["runner_nonce"])
                if type(payload["cause"]) is not str or not payload["cause"]:
                    return f"{filename}: invalid cause"
                if payload["revocation_proof"] is not None and not isinstance(payload["revocation_proof"], Mapping):
                    return f"{filename}: invalid revocation_proof"
                if payload["sealed_by_instance_id"] is not None:
                    InstanceId(payload["sealed_by_instance_id"])
                parse_utc_strict(payload["created_at"])
            else:
                Nonce(payload["runner_nonce"])
                att_num = require_strict_int(payload["attempt_number"], "attempt_number", min_value=1)
                if att.attempt_number != att_num:
                    return f"{filename}: attempt_number mismatch"
                ProcessIdentity.from_mapping(payload["process_identity"], field_name="process_identity")
                if expected_kind == "exit":
                    require_strict_int(payload["observed_exit_code"], "observed_exit_code")
                    if payload["signal"] is not None:
                        require_strict_int(payload["signal"], "signal", min_value=0)
                    parse_utc_strict(payload["observed_at"])
                else:
                    MachineName(payload["machine_name"])
                    parse_utc_strict(payload["process_created_at"])
                    parse_utc_strict(payload["created_at"])

        if expected_kind in ("intent", "registration"):
            is_cpu_only = require_strict_bool(payload["is_cpu_only"], "is_cpu_only")
            raw_gpus = payload["assigned_gpus"]
            if type(raw_gpus) is not list:
                return f"{filename}: invalid assigned_gpus"
            canon_gpus = canonical_gpu_ids(raw_gpus, allow_empty=True)
            if tuple(raw_gpus) != canon_gpus:
                return f"{filename}: assigned_gpus must be strictly ascending unique nonnegative ints"
            if is_cpu_only and canon_gpus:
                return f"{filename}: CPU-only record must have empty assigned_gpus"
            if not is_cpu_only and not canon_gpus:
                return f"{filename}: GPU record must include at least one GPU"
            cmd = payload["command"]
            workdir = payload["working_directory"]
            if (
                type(cmd) is not list
                or not cmd
                or any(type(c) is not str or "\x00" in c for c in cmd)
                or not cmd[0]
                or type(workdir) is not str
                or not workdir
                or "\x00" in workdir
            ):
                return f"{filename}: invalid command or working_directory"
            if expected_kind == "intent":
                proof = payload["consume_winner_proof"]
                if not isinstance(proof, Mapping) or set(proof) != _WINNER_PROOF_KEYS:
                    return f"{filename}: invalid consume_winner_proof keys"
                for pk in ("cell_incarnation", "tx_id", "commit_nonce"):
                    if type(proof[pk]) is not str or not proof[pk]:
                        return f"{filename}: invalid consume_winner_proof.{pk}"
                require_strict_int(proof["rev"], "consume_winner_proof.rev", min_value=0)
    except (ValidationError, TypeError, ValueError) as exc:
        return f"{filename}: {exc}"
    return None


def _read_single_evidence_file(
    dir_fd: int,
    filename: str,
    expected_kind: str,
    expected_keys: frozenset[str],
    *,
    nested_claimant: bool,
    project_id: str,
    attempt_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = read_json_limited_at(dir_fd, filename, max_bytes=_EVIDENCE_MAX_BYTES, record_type=expected_kind)
    except _GUARD_ERRORS:
        raise
    except FileNotFoundError:
        return None, None
    except _READ_ERRORS as exc:
        return None, f"{filename}: {exc}"
    if not isinstance(payload, Mapping):
        return None, f"{filename}: not a JSON object"
    err = _validate_evidence_payload(
        payload,
        filename,
        expected_kind,
        expected_keys,
        nested_claimant=nested_claimant,
        project_id=project_id,
        attempt_id=attempt_id,
    )
    return (None, err) if err is not None else (dict(payload), None)


def _scan_responsibility_state(
    paths: MachinePaths, project_id: str, attempt_id: str, warnings: list[str]
) -> tuple[str | None, bool]:
    try:
        census = CapacityLedger(paths).read_census(blocking=False, require_lock=True)
    except _GUARD_ERRORS:
        raise
    except (ResponsibilityTransitionError, *_READ_ERRORS) as exc:
        warnings.append(f"responsibilities_unreadable: {exc}")
        return None, True
    if not hasattr(census, "records"):
        warnings.append(
            "missing_local_admission_lock"
            if census.lock_name == "local_admission_missing"
            else "local_admission_lock_contended"
        )
        return None, True
    uncertain = bool(
        census.summary.capacity_uncertain or census.summary.corrupt_files or census.summary.backpressure_active
    )
    for rec in census.records:
        if (
            rec.identity.project_id.value == project_id
            and rec.identity.attempt_id
            and rec.identity.attempt_id.value == attempt_id
        ):
            return rec.state.value, uncertain
    return None, uncertain


def inspect_prelaunch_evidence(
    facade: QueryFacade,
    *,
    project_id: ProjectId | str,
    attempt_id: AttemptId | str,
    runtime_root: Path | None = None,
    allow_volatile_for_test: bool = False,
) -> PrelaunchObservationView:
    """Inspect Protocol IV prelaunch evidence under ``<runtime_root>/evidence/<project>/<attempt>/``."""
    pid = project_id if type(project_id) is ProjectId else ProjectId(project_id)
    aid = attempt_id if type(attempt_id) is AttemptId else AttemptId.parse(attempt_id)

    def _run() -> PrelaunchObservationView:
        paths = facade.machine_paths(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
        warnings: list[str] = []
        evidence: dict[str, Any] = {}
        corrupt_errors: list[str] = []
        try:
            with open_directory_nofollow(paths.attempt_evidence_dir(pid, aid)) as dir_fd:
                for key, filename, nested, req_keys in _EVIDENCE_SPECS:
                    rec, err = _read_single_evidence_file(
                        dir_fd,
                        filename,
                        key,
                        req_keys,
                        nested_claimant=nested,
                        project_id=pid.value,
                        attempt_id=aid.value,
                    )
                    if err is not None:
                        corrupt_errors.append(err)
                    elif rec is not None:
                        evidence[key] = rec
        except _GUARD_ERRORS:
            raise
        except (FileNotFoundError, NotADirectoryError):
            pass
        except _READ_ERRORS as exc:
            corrupt_errors.append(f"evidence_dir: {exc}")

        resp_state, resp_uncertain = _scan_responsibility_state(paths, pid.value, aid.value, warnings)
        intent_pending = "intent_pending" in evidence
        launch_aborted = evidence.get("launch_aborted")
        aborted_status = str(launch_aborted["status"]) if isinstance(launch_aborted, Mapping) else None
        contradictory = aborted_status is not None and any(k in evidence for k in ("intent", "registration", "exit"))
        if corrupt_errors:
            warnings.extend(corrupt_errors)
            cov, status = (
                facade.unverified_coverage(ReasonRef("machine", "evidence_corrupt"), verdict=ProofVerdict.CORRUPT),
                "corrupt",
            )
        elif contradictory:
            warnings.append("contradictory_evidence: launch_aborted coexists with intent/registration/exit")
            cov, status = (
                facade.unverified_coverage(ReasonRef("machine", "evidence_inconsistent"), verdict=ProofVerdict.CORRUPT),
                "inconsistent",
            )
        else:
            cov = (
                facade.unverified_coverage(ReasonRef("machine", "capacity_uncertain"))
                if resp_uncertain
                else facade.verified_coverage()
            )
            status = (
                "LAUNCH_UNVERIFIABLE"
                if resp_state == "LAUNCH_UNVERIFIABLE"
                else f"aborted:{aborted_status}"
                if aborted_status is not None
                else next(
                    (
                        lbl
                        for k, lbl in (
                            ("exit", "exited"),
                            ("registration", "registered"),
                            ("intent", "launch_intent"),
                            ("intent_pending", "intent_pending"),
                        )
                        if k in evidence
                    ),
                    "none",
                )
            )
        return PrelaunchObservationView(
            pid.value,
            aid.value,
            status,
            intent_pending,
            aborted_status,
            resp_state,
            evidence or None,
            coverage=cov,
            reason=cov.reason,
            warnings=tuple(warnings),
        )

    return facade.run_read_only(_run)


__all__ = (
    "inspect_binding",
    "inspect_machine_doctor",
    "inspect_operation",
    "inspect_prelaunch_evidence",
    "inspect_project_doctor",
    "inspect_ready_index",
    "inspect_upgrade_status",
    "verify_integrity",
)
