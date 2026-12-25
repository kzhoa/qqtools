"""Retired-generation project recovery state machine for ``qexp.machine``."""

from __future__ import annotations

import posixpath
import types
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal, Self, TypeVar, Union, get_args, get_origin, get_type_hints

from .. import kernel, storage
from . import capacity, errors, paths, registry

RECOVERY_OP_MAX_BYTES: Final[int] = 16_384
RECOVERY_RECEIPT_MAX_BYTES: Final[int] = 8_192
RecoveryPhase = Literal["prepared", "awaiting_precheck", "awaiting_confirmation", "confirmed", "aborted"]
_KSTR = (kernel.ProjectId, kernel.MachineName, kernel.OperationId, kernel.Incarnation, kernel.Digest)
_M = TypeVar("_M", bound="_JsonRecordMixin")


def _now() -> str:
    return kernel.format_utc_seconds(datetime.now(timezone.utc))


def _cas_err(msg: str) -> errors.MachineError:
    rc = errors.MachineReasonCode.CAS_CONFLICT
    return errors.MachineError(rc.value, msg, reason=rc.to_reason_ref())


def _check_types(*pairs: tuple[object, type[Any], str]) -> None:
    for val, typ, label in pairs:
        if type(val) is not typ:
            raise errors.MachineError("invalid_recovery_field", f"{label} must be {typ.__name__}.")


def _check_root(val: object, label: str) -> str:
    rc = errors.MachineReasonCode.UNCANONICAL_SHARED_ROOT
    bad = type(val) is not str or not val.startswith("/") or val.startswith("//") or val == "/"
    if bad or "\x00" in val or len(val.encode("utf-8")) > 4_096 or posixpath.normpath(val) != val:  # type: ignore[operator]
        raise errors.MachineError(
            rc.value, f"{label} must be a normalized absolute path: {val!r}.", reason=rc.to_reason_ref()
        )
    return val  # type: ignore[return-value]


def _jval(val: object) -> object:
    if val is None or type(val) in (str, int, bool):
        return val
    if type(val) is kernel.ReasonRef:
        return {"namespace": val.namespace, "code": val.code}
    if isinstance(val, tuple):
        return [_jval(i) for i in val]
    return val.to_dict() if hasattr(val, "to_dict") else val.value  # type: ignore[attr-defined]


def _coerce(ann: Any, raw: object, key: str, label: str, *, from_json: bool) -> Any:
    target, optional = ann, False
    if get_origin(ann) in (Union, types.UnionType):
        args = get_args(ann)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1 and len(args) == 2:
            target, optional = non_none[0], True
    if raw is None:
        if optional:
            return None
        raise errors.MachineError("invalid_recovery_field", f"{label} must not be None.")
    origin = get_origin(target)
    try:
        if origin is Literal:
            choices = get_args(target)
            is_ver = key == "schema_version"
            val = kernel.require_strict_int(raw, label, min_value=1) if (from_json and is_ver) else raw
            if any(type(val) is type(c) and val == c for c in choices):
                return val
            raise errors.MachineError(
                "invalid_recovery_schema_version" if is_ver else "invalid_recovery_phase",
                f"{label} must be one of {choices!r}.",
            )
        if origin is tuple:
            if not from_json:
                if type(raw) is tuple and all(type(x) is kernel.ReasonRef for x in raw):
                    return raw
                raise errors.MachineError("invalid_recovery_field", f"{label} must be tuple[ReasonRef, ...].")
            if not isinstance(raw, list):
                raise errors.MachineError("invalid_recovery_field", f"{label} must be a list.")
            keys = frozenset({"namespace", "code"})
            return tuple(
                kernel.ReasonRef(**storage.require_mapping_exact_keys(e, keys, record_type=label)) for e in raw
            )
        if from_json:
            if target is bool:
                return kernel.require_strict_bool(raw, label)
            if target is kernel.Revision:
                return kernel.Revision(kernel.require_strict_int(raw, label, min_value=0))
            if target in _KSTR:
                return target(raw)
            if hasattr(target, "from_dict"):
                return target.from_dict(raw)
        elif type(raw) is not target:
            raise errors.MachineError("invalid_recovery_field", f"{label} must be {target.__name__}.")
    except (storage.StrictJsonError, kernel.ValidationError) as exc:
        code = "invalid_recovery_schema_version" if key == "schema_version" else "invalid_recovery_field"
        raise errors.MachineError(code, str(exc)) from exc
    if key.endswith("_at") and (type(raw) is not str or not kernel.is_valid_utc_timestamp(raw)):
        raise errors.MachineError("invalid_recovery_timestamp", f"{label} must be strict ISO-8601 UTC.")
    return _check_root(raw, label) if key == "shared_root" else raw


def _check_fields(obj: Any, name: str) -> None:
    hints = get_type_hints(type(obj))
    for item in fields(obj):
        _coerce(hints[item.name], getattr(obj, item.name), item.name, f"{name}.{item.name}", from_json=False)


class _JsonRecordMixin:
    __slots__ = ()

    def to_dict(self) -> dict[str, object]:
        return {item.name: _jval(getattr(self, item.name)) for item in fields(self)}  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: object) -> Self:
        hints, name = get_type_hints(cls), cls.__name__
        try:
            mapping = storage.require_mapping_exact_keys(data, frozenset(f.name for f in fields(cls)), record_type=name)  # type: ignore[arg-type]
        except storage.StrictJsonError as exc:
            raise errors.MachineError("invalid_recovery_record", str(exc)) from exc
        return cls(**{k: _coerce(hints[k], mapping[k], k, f"{name}.{k}", from_json=True) for k in hints})


def _digest(rev: kernel.Revision, b: registry.ProjectBinding, proof: SharedRetirementEvidence) -> kernel.Digest:
    body = {"existing_binding": b.to_dict(), "registry_revision": rev.value, "shared_proof": proof.to_dict()}
    return kernel.Digest(storage.canonical_json_digest(body))


@dataclass(frozen=True, slots=True)
class SharedRetirementEvidence(_JsonRecordMixin):
    """Caller-supplied shared-side retirement proof (zero ``.qexp`` I/O inside ``machine/``)."""

    project_id: kernel.ProjectId
    machine_name: kernel.MachineName
    retired_generation: kernel.Incarnation
    successor_generation: kernel.Incarnation
    retirement_proof_digest: kernel.Digest
    retired_at: str
    shared_root: str | None = None

    def __post_init__(self) -> None:
        _check_fields(self, "shared_proof")
        if self.retired_generation == self.successor_generation:
            raise errors.MachineError("invalid_recovery_generations", "successor_generation must differ from retired.")


@dataclass(frozen=True, slots=True)
class SharedPrecheckOutcome(_JsonRecordMixin):
    """Caller-supplied shared-side successor registration precheck result."""

    operation_id: kernel.OperationId
    project_id: kernel.ProjectId
    successor_generation: kernel.Incarnation
    passed: bool
    precheck_digest: kernel.Digest
    checked_at: str
    failure_reasons: tuple[kernel.ReasonRef, ...] = ()

    def __post_init__(self) -> None:
        _check_fields(self, "precheck")
        if self.passed and self.failure_reasons:
            raise errors.MachineError("invalid_precheck_outcome", "Passing precheck must not carry failure_reasons.")


@dataclass(frozen=True, slots=True)
class RecoveryPreview:
    """Read-only preview snapshot and canonical digest required before ``prepare()``."""

    project_id: kernel.ProjectId
    existing_binding: registry.ProjectBinding
    shared_proof: SharedRetirementEvidence
    blockers: tuple[kernel.ReasonRef, ...]
    can_prepare: bool
    expected_digest: kernel.Digest

    def __post_init__(self) -> None:
        _check_fields(self, "preview")
        if self.existing_binding.project_id != self.project_id or self.shared_proof.project_id != self.project_id:
            raise errors.MachineError("project_id_mismatch", "RecoveryPreview records must match project_id.")
        if self.can_prepare != (len(self.blockers) == 0):
            raise errors.MachineError("invalid_recovery_preview", "can_prepare must equal (len(blockers) == 0).")


@dataclass(frozen=True, slots=True)
class RecoveryOperation(_JsonRecordMixin):
    """Persisted recovery state at ``project-recovery/ops/<operation_id>.json``."""

    schema_version: Literal[2]
    operation_id: kernel.OperationId
    project_id: kernel.ProjectId
    shared_root: str
    machine_name: kernel.MachineName
    previous_generation: kernel.Incarnation
    successor_generation: kernel.Incarnation
    expected_digest: kernel.Digest
    phase: RecoveryPhase
    registry_revision: kernel.Revision
    shared_proof: SharedRetirementEvidence
    created_at: str
    updated_at: str
    precheck_outcome: SharedPrecheckOutcome | None = None
    confirmed_at: str | None = None
    confirmed_registry_revision: kernel.Revision | None = None
    receipt_digest: kernel.Digest | None = None

    def __post_init__(self) -> None:
        _check_fields(self, "operation")
        proof, outcome = self.shared_proof, self.precheck_outcome
        proof_ids = (proof.project_id, proof.machine_name, proof.retired_generation, proof.successor_generation)
        op_ids = (self.project_id, self.machine_name, self.previous_generation, self.successor_generation)
        if proof_ids != op_ids or (proof.shared_root is not None and proof.shared_root != self.shared_root):
            raise errors.MachineError("invalid_recovery_operation", "Operation fields disagree with shared_proof.")
        if outcome is not None and (outcome.operation_id, outcome.project_id, outcome.successor_generation) != (
            self.operation_id,
            self.project_id,
            self.successor_generation,
        ):
            raise errors.MachineError("invalid_recovery_operation", "precheck_outcome disagrees with operation.")
        if self.phase in {"awaiting_confirmation", "confirmed"} and (outcome is None or not outcome.passed):
            raise errors.MachineError("invalid_recovery_operation", f"Phase {self.phase!r} requires passing precheck.")
        intent = (
            self.confirmed_at is not None,
            self.confirmed_registry_revision is not None,
            self.receipt_digest is not None,
        )
        valid_intent = (
            intent == (True, True, True)
            if self.phase == "confirmed"
            else (
                intent in {(False, False, False), (True, True, True)}
                if self.phase == "awaiting_confirmation"
                else intent == (False, False, False)
            )
        )
        if not valid_intent:
            raise errors.MachineError("invalid_recovery_operation", f"Confirmation fields invalid for {self.phase!r}.")
        if intent == (True, True, True):
            assert self.confirmed_registry_revision is not None and self.confirmed_at is not None
            built = _build_receipt(self, rev=self.confirmed_registry_revision, confirmed_at=self.confirmed_at)
            if built.receipt_digest != self.receipt_digest:
                raise errors.MachineError("invalid_recovery_operation", "Operation receipt_digest mismatch.")


@dataclass(frozen=True, slots=True)
class RecoveryReceipt(_JsonRecordMixin):
    """Immutable confirmation receipt at ``project-recovery/receipts/<operation_id>.json``."""

    schema_version: Literal[2]
    operation_id: kernel.OperationId
    project_id: kernel.ProjectId
    shared_root: str
    machine_name: kernel.MachineName
    previous_generation: kernel.Incarnation
    successor_generation: kernel.Incarnation
    expected_digest: kernel.Digest
    retirement_proof_digest: kernel.Digest
    precheck_digest: kernel.Digest
    registry_revision: kernel.Revision
    confirmed_at: str
    receipt_digest: kernel.Digest

    def __post_init__(self) -> None:
        _check_fields(self, "receipt")
        if self.previous_generation == self.successor_generation:
            raise errors.MachineError("invalid_recovery_receipt", "successor_generation must differ from previous.")
        body = {k: v for k, v in self.to_dict().items() if k != "receipt_digest"}
        if self.receipt_digest != kernel.Digest(storage.canonical_json_digest(body)):
            raise errors.MachineError("recovery_receipt_corrupt", "RecoveryReceipt.receipt_digest mismatch.")


def _require_binding(snap: registry.RegistrySnapshot, project_id: kernel.ProjectId) -> registry.ProjectBinding:
    found = next((b for b in snap.bindings if b.project_id == project_id), None)
    if found is None:
        raise errors.RegistryError("project_not_found", f"Project binding not found: {project_id.value!r}.")
    return found


def _collect_blockers(
    snap: registry.RegistrySnapshot,
    binding: registry.ProjectBinding,
    proof: SharedRetirementEvidence,
    ledger_blockers: tuple[kernel.ReasonRef, ...],
    extras: tuple[kernel.ReasonRef, ...] = (),
    *,
    check_fence: bool,
) -> tuple[kernel.ReasonRef, ...]:
    dup = proof.shared_root is not None and any(
        b.project_id != binding.project_id and b.shared_root == proof.shared_root for b in snap.bindings
    )
    unconf = binding.recovery_operation_id is not None and binding.recovery_confirmed_at is None
    fenced = check_fence and (binding.project_id in snap.active_recoveries or unconf)
    checks = (
        (
            binding.binding_generation != proof.retired_generation,
            kernel.ReasonRef("machine", "retired_generation_mismatch"),
        ),
        (binding.machine_name != proof.machine_name, errors.MachineReasonCode.NAME_MISMATCH.to_reason_ref()),
        (dup, kernel.ReasonRef("machine", "duplicate_shared_root")),
        (fenced, errors.MachineReasonCode.RECOVERY_ACTIVE.to_reason_ref()),
    )
    return (*(ref for hit, ref in checks if hit), *ledger_blockers, *extras)


def _shared_receipt_fields() -> tuple[str, ...]:
    op_names = {item.name for item in fields(RecoveryOperation)} - {"registry_revision", "receipt_digest"}
    return tuple(item.name for item in fields(RecoveryReceipt) if item.name in op_names)


def _build_receipt(op: RecoveryOperation, *, rev: kernel.Revision, confirmed_at: str) -> RecoveryReceipt:
    if op.precheck_outcome is None or not op.precheck_outcome.passed:
        raise errors.MachineError("recovery_precheck_required", "Passing precheck required before issuing receipt.")
    common: dict[str, Any] = {name: getattr(op, name) for name in _shared_receipt_fields()} | {
        "retirement_proof_digest": op.shared_proof.retirement_proof_digest,
        "precheck_digest": op.precheck_outcome.precheck_digest,
        "registry_revision": rev,
        "confirmed_at": confirmed_at,
    }
    digest = kernel.Digest(storage.canonical_json_digest({k: _jval(v) for k, v in common.items()}))
    return RecoveryReceipt(**common, receipt_digest=digest)


def _receipt_matches_op(receipt: RecoveryReceipt, op: RecoveryOperation) -> bool:
    if op.precheck_outcome is None or not op.precheck_outcome.passed:
        return False
    base_ok = (
        all(getattr(receipt, k) == getattr(op, k) for k in _shared_receipt_fields())
        and receipt.retirement_proof_digest == op.shared_proof.retirement_proof_digest
        and receipt.precheck_digest == op.precheck_outcome.precheck_digest
    )
    if not base_ok:
        return False
    if op.confirmed_at is not None:
        return (receipt.confirmed_at, receipt.registry_revision, receipt.receipt_digest) == (
            op.confirmed_at,
            op.confirmed_registry_revision,
            op.receipt_digest,
        )
    return True


def _binding_fenced_for(
    b: registry.ProjectBinding, op: RecoveryOperation, gen: kernel.Incarnation, *, check_target: bool
) -> bool:
    if (
        b.binding_generation,
        b.enabled,
        b.recovery_operation_id,
        b.recovery_previous_generation,
        b.recovery_confirmed_at,
    ) != (
        gen,
        False,
        op.operation_id,
        op.previous_generation,
        None,
    ):
        return False
    return not check_target or (b.shared_root, b.machine_name) == (op.shared_root, op.machine_name)


def _raise_if_blocked(pid: kernel.ProjectId, action: str, blockers: tuple[kernel.ReasonRef, ...]) -> None:
    if blockers:
        labels = tuple(r.qualified for r in blockers)
        msg = f"Cannot {action} recovery for {pid.value!r}: {', '.join(labels)}."
        raise errors.MachineError("recovery_blocked", msg, reason=blockers[0], details={"blockers": labels})


class RecoveryStore:
    """Explicit retired-generation rebind state machine under ``INVENTORY(25) -> REGISTRY(30) -> LOCAL_ADMISSION(40, NB)``."""

    def __init__(self, mp: paths.MachinePaths, reg: registry.ProjectRegistry, ledger: capacity.CapacityLedger) -> None:
        _check_types((mp, paths.MachinePaths, "mp"), (reg, registry.ProjectRegistry, "reg"))
        _check_types((ledger, capacity.CapacityLedger, "ledger"))
        if mp.root != reg.paths.root or mp.root != ledger.paths.root:
            raise errors.MachineError("recovery_runtime_root_mismatch", "Paths, registry, and ledger roots must match.")
        self._paths, self._registry, self._ledger, self._locks = mp, reg, ledger, storage.LockHierarchy()

    @contextmanager
    def _hold_locks(self) -> Iterator[bool]:
        ik = storage.LockKey(
            "local", int(registry.LocalRegistryLockRank.INVENTORY), self._paths.root / "projects-inventory.lock"
        )
        rk = storage.LockKey("local", int(registry.LocalRegistryLockRank.REGISTRY), self._paths.registry_lock)
        ak = storage.LockKey(
            "local", int(capacity.LocalAdmissionLockRank.LOCAL_ADMISSION), self._paths.local_admission_lock
        )
        with (
            self._locks.exclusive(ik, blocking=True, create=True),
            self._locks.exclusive(rk, blocking=True, create=True),
            self._locks.exclusive(ak, blocking=False, create=True) as acq,
        ):
            yield acq.acquired

    def _path(self, subdir: str, op_id: kernel.OperationId) -> Path:
        return self._paths.project_recovery_dir / subdir / f"{op_id.value}.json"

    def _read(self, subdir: str, limit: int, rtype: str, cls: type[_M], op_id: kernel.OperationId) -> _M | None:
        try:
            raw = storage.read_json_limited(self._path(subdir, op_id), max_bytes=limit, record_type=rtype)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (storage.StorageError, OSError) as exc:
            raise errors.MachineError(f"{rtype}_corrupt", f"Failed to read {rtype}: {exc}") from exc
        model = cls.from_dict(raw)
        if getattr(model, "operation_id") != op_id:
            raise errors.MachineError(f"{rtype}_corrupt", f"{rtype} filename disagrees with operation_id.")
        return model

    def _save_op(self, op: RecoveryOperation, *, create: bool) -> None:
        target = self._path("ops", op.operation_id)
        storage.ensure_directory(target.parent, mode=0o755)
        try:
            fn = storage.create_if_absent_json if create else storage.atomic_replace_json
            fn(target, op.to_dict(), max_bytes=RECOVERY_OP_MAX_BYTES, mode=0o644)
        except storage.AlreadyExistsError as exc:
            raise errors.MachineError("recovery_operation_exists", "Recovery operation already exists.") from exc
        storage.fsync_directory(target.parent)

    def _ensure_durable(
        self, target: Path, max_bytes: int, err_code: str, *, expected_sha256: str | None = None
    ) -> None:
        try:
            storage.ensure_file_and_parent_durable(target, expected_sha256=expected_sha256, max_bytes=max_bytes)
        except (storage.CellDurabilityError, OSError) as exc:
            raise errors.MachineError(err_code, f"Durability check failed for {target.name}: {exc}") from exc

    def _ensure_registry_durable(self) -> None:
        self._ensure_durable(
            self._paths.projects_registry_file, registry.REGISTRY_MAX_BYTES, "recovery_registry_durability_error"
        )

    def _ensure_op_durable(self, op_id: kernel.OperationId) -> None:
        self._ensure_durable(self._path("ops", op_id), RECOVERY_OP_MAX_BYTES, "recovery_operation_durability_error")

    def _save_receipt(self, receipt: RecoveryReceipt) -> None:
        target = self._path("receipts", receipt.operation_id)
        storage.ensure_directory(target.parent, mode=0o755)
        expected_sha = storage.sha256_bytes(storage.canonical_json_bytes(receipt.to_dict()))
        try:
            storage.create_if_absent_json(target, receipt.to_dict(), max_bytes=RECOVERY_RECEIPT_MAX_BYTES, mode=0o644)
        except storage.AlreadyExistsError as exc:
            existing = self.read_receipt(receipt.operation_id)
            if existing is None or existing != receipt:
                raise errors.MachineError("recovery_receipt_conflict", "Existing immutable receipt conflicts.") from exc
            self._ensure_durable(
                target, RECOVERY_RECEIPT_MAX_BYTES, "recovery_receipt_durability_error", expected_sha256=expected_sha
            )
            return
        storage.fsync_directory(target.parent)

    def _assert_active(
        self, snap: registry.RegistrySnapshot, b: registry.ProjectBinding, op: RecoveryOperation, phase: RecoveryPhase
    ) -> None:
        gen = op.previous_generation if phase == "prepared" else op.successor_generation
        if (op.phase, snap.active_recoveries.get(b.project_id)) != (
            phase,
            registry.ActiveRecoveryFence(op.operation_id, phase),
        ):
            raise _cas_err(f"Expected recovery phase and fence {phase!r}, got {op.phase!r}.")
        if not _binding_fenced_for(b, op, gen, check_target=(phase != "prepared")):
            raise _cas_err(f"Binding state does not match recovery phase {phase!r}.")

    def _reconcile_ahead(
        self, snap: registry.RegistrySnapshot, b: registry.ProjectBinding, op: RecoveryOperation
    ) -> RecoveryOperation:
        fence = snap.active_recoveries.get(b.project_id)
        if fence is None or fence.operation_id != op.operation_id:
            return op
        if op.phase == "prepared" and fence.phase == "awaiting_precheck":
            if _binding_fenced_for(b, op, op.successor_generation, check_target=True):
                self._ensure_registry_durable()
                self._registry.mirror_recovery_binding_to_inventory_locked(
                    project_id=b.project_id,
                    new_shared_root=b.shared_root,
                    new_enabled=b.enabled,
                    registry_revision=snap.revision.value,
                )
                op = replace(op, phase="awaiting_precheck", registry_revision=snap.revision, updated_at=_now())
                self._save_op(op, create=False)
        if op.phase == "awaiting_precheck" and fence.phase == "awaiting_confirmation":
            if (
                op.precheck_outcome is not None
                and op.precheck_outcome.passed
                and _binding_fenced_for(b, op, op.successor_generation, check_target=True)
            ):
                self._ensure_registry_durable()
                self._registry.mirror_recovery_binding_to_inventory_locked(
                    project_id=b.project_id,
                    new_shared_root=b.shared_root,
                    new_enabled=b.enabled,
                    registry_revision=snap.revision.value,
                )
                self._ensure_op_durable(op.operation_id)
                op = replace(op, phase="awaiting_confirmation", registry_revision=snap.revision, updated_at=_now())
                self._save_op(op, create=False)
        return op

    def _load(
        self, pid: kernel.ProjectId, op_id: kernel.OperationId, phase: RecoveryPhase | None = None
    ) -> tuple[registry.RegistrySnapshot, registry.ProjectBinding, RecoveryOperation]:
        snap = self._registry.load_uncached()
        binding = _require_binding(snap, pid)
        op = self.read_operation(op_id)
        if op is None or op.project_id != pid:
            code = "recovery_operation_not_found" if op is None else "project_id_mismatch"
            raise errors.MachineError(code, f"Recovery operation missing or mismatched: {op_id.value!r}.")
        op = self._reconcile_ahead(snap, binding, op)
        if phase is not None:
            self._assert_active(snap, binding, op, phase)
        return snap, binding, op

    def _commit(
        self,
        snap: registry.RegistrySnapshot,
        old: registry.ProjectBinding,
        new: registry.ProjectBinding,
        op_id: kernel.OperationId,
        phase: RecoveryPhase | None,
        vroot: registry.VerifiedCanonicalSharedRoot | None = None,
        *,
        confirmed_recovery: registry.ConfirmedRecoveryRecord | None = None,
    ) -> registry.RegistrySnapshot:
        fence = None if phase is None else registry.ActiveRecoveryFence(op_id, phase)
        nxt = self._registry.commit_recovery_transition_locked(
            operation_id=op_id,
            project_id=old.project_id,
            expected_revision=kernel.ExpectedRevision(snap.revision),
            expected_old=old,
            next_binding=new,
            next_fence=fence,
            verified_shared_root=vroot,
            confirmed_recovery=confirmed_recovery,
        )
        if new.shared_root != old.shared_root or new.enabled is not old.enabled:
            self._registry.mirror_recovery_binding_to_inventory_locked(
                project_id=old.project_id,
                new_shared_root=new.shared_root,
                new_enabled=new.enabled,
                registry_revision=nxt.revision.value,
            )
        return nxt

    def _verify_cross_root(self, pid: kernel.ProjectId, dst: str | None) -> registry.VerifiedCanonicalSharedRoot | None:
        pre = next((b for b in self._registry.load_uncached().bindings if b.project_id == pid), None)
        return registry.verify_canonical_shared_root(dst) if (dst and pre and dst != pre.shared_root) else None

    def read_operation(self, operation_id: kernel.OperationId) -> RecoveryOperation | None:
        """Read ``project-recovery/ops/<operation_id>.json`` without writes or locks."""
        _check_types((operation_id, kernel.OperationId, "operation_id"))
        return self._read("ops", RECOVERY_OP_MAX_BYTES, "recovery_operation", RecoveryOperation, operation_id)

    def read_receipt(self, operation_id: kernel.OperationId) -> RecoveryReceipt | None:
        """Read ``project-recovery/receipts/<operation_id>.json`` without writes or locks."""
        _check_types((operation_id, kernel.OperationId, "operation_id"))
        return self._read("receipts", RECOVERY_RECEIPT_MAX_BYTES, "recovery_receipt", RecoveryReceipt, operation_id)

    def read_stage(self, binding: registry.ProjectBinding) -> str | None:
        """Return the current recovery stage for ``binding`` without writes or locks."""
        _check_types((binding, registry.ProjectBinding, "binding"))
        snap = self._registry.load_uncached()
        if (fence := snap.active_recoveries.get(binding.project_id)) is not None:
            return fence.phase
        live = next((b for b in snap.bindings if b.project_id == binding.project_id), binding)
        if live.recovery_operation_id is None or live.recovery_confirmed_at is not None:
            return "confirmed" if live.recovery_confirmed_at is not None else None
        op = self.read_operation(live.recovery_operation_id)
        return op.phase if op is not None and op.project_id == binding.project_id else None

    def preview(self, project_id: kernel.ProjectId, shared_proof: SharedRetirementEvidence) -> RecoveryPreview:
        """Build a read-only recovery preview and canonical ``expected_digest``."""
        _check_types((project_id, kernel.ProjectId, "project_id"), (shared_proof, SharedRetirementEvidence, "proof"))
        if shared_proof.project_id != project_id:
            raise errors.MachineError("project_id_mismatch", "shared_proof.project_id must match project_id.")
        snap = self._registry.load_uncached()
        binding = _require_binding(snap, project_id)
        lb = self._ledger.binding_blockers(project_id, read_only=True)
        blockers = _collect_blockers(snap, binding, shared_proof, lb, check_fence=True)
        return RecoveryPreview(
            project_id, binding, shared_proof, blockers, not blockers, _digest(snap.revision, binding, shared_proof)
        )

    def prepare(
        self,
        project_id: kernel.ProjectId,
        *,
        operation_id: kernel.OperationId,
        expected_digest: kernel.Digest,
        shared_proof: SharedRetirementEvidence,
        extra_blockers: Sequence[kernel.ReasonRef] = (),
    ) -> RecoveryOperation | errors.BusyLockYield:
        """Persist ``prepared`` op state and install the in-registry recovery fence (idempotent replay)."""
        _check_types(
            (project_id, kernel.ProjectId, "project_id"),
            (operation_id, kernel.OperationId, "operation_id"),
            (expected_digest, kernel.Digest, "expected_digest"),
            (shared_proof, SharedRetirementEvidence, "shared_proof"),
            *((r, kernel.ReasonRef, "extra_blockers[]") for r in extra_blockers),
        )
        if shared_proof.project_id != project_id:
            raise errors.MachineError("project_id_mismatch", "shared_proof.project_id must match project_id.")
        self._verify_cross_root(project_id, shared_proof.shared_root)
        with self._hold_locks() as acquired:
            if not acquired:
                return errors.BusyLockYield(lock_name="local_admission")
            snap = self._registry.load_uncached()
            binding = _require_binding(snap, project_id)
            existing = self.read_operation(operation_id)
            fence = snap.active_recoveries.get(project_id)
            if existing is not None:
                same_evidence = (
                    existing.phase == "prepared"
                    and existing.project_id == project_id
                    and existing.expected_digest == expected_digest
                    and existing.shared_proof == shared_proof
                )
                if not same_evidence:
                    raise errors.MachineError(
                        "recovery_operation_exists", f"Operation conflicts with existing: {operation_id.value!r}."
                    )
                self._ensure_op_durable(operation_id)
                self._ensure_registry_durable()
                if fence == registry.ActiveRecoveryFence(operation_id, "prepared") and _binding_fenced_for(
                    binding, existing, existing.previous_generation, check_target=False
                ):
                    self._registry.mirror_recovery_binding_to_inventory_locked(
                        project_id=binding.project_id,
                        new_shared_root=binding.shared_root,
                        new_enabled=binding.enabled,
                        registry_revision=snap.revision.value,
                    )
                    return existing
                op = existing
            else:
                op = None
            if existing is None and (
                operation_id in snap.confirmed_recoveries or self.read_receipt(operation_id) is not None
            ):
                raise errors.MachineError(
                    "recovery_operation_exists", f"Operation already confirmed: {operation_id.value!r}."
                )
            unconf = binding.recovery_operation_id is not None and binding.recovery_confirmed_at is None
            if fence is not None or unconf:
                rc = errors.MachineReasonCode.RECOVERY_ACTIVE
                raise errors.RecoveryMutationBlocked(rc.value, "Recovery active.", reason=rc.to_reason_ref())
            if _digest(snap.revision, binding, shared_proof) != expected_digest:
                raise _cas_err("Recovery preview expected_digest does not match current registry state.")
            blockers = _collect_blockers(
                snap,
                binding,
                shared_proof,
                self._ledger.binding_blockers_locked(project_id),
                tuple(extra_blockers),
                check_fence=False,
            )
            _raise_if_blocked(project_id, "prepare", blockers)
            if op is None:
                now, root = _now(), shared_proof.shared_root or binding.shared_root
                op = RecoveryOperation(
                    2,
                    operation_id,
                    project_id,
                    root,
                    binding.machine_name,
                    binding.binding_generation,
                    shared_proof.successor_generation,
                    expected_digest,
                    "prepared",
                    snap.revision.next(),
                    shared_proof,
                    now,
                    now,
                )
                self._save_op(op, create=True)
            fenced = replace(
                binding,
                enabled=False,
                recovery_operation_id=operation_id,
                recovery_previous_generation=binding.binding_generation,
                recovery_confirmed_at=None,
            )
            self._commit(snap, binding, fenced, operation_id, "prepared")
            return op

    def install_disabled_successor(
        self, project_id: kernel.ProjectId, operation_id: kernel.OperationId
    ) -> RecoveryOperation | errors.BusyLockYield:
        """Advance ``prepared -> awaiting_precheck`` by installing the disabled successor binding."""
        _check_types((project_id, kernel.ProjectId, "project_id"), (operation_id, kernel.OperationId, "operation_id"))
        pre_op = self.read_operation(operation_id)
        vroot = self._verify_cross_root(project_id, None if pre_op is None else pre_op.shared_root)
        with self._hold_locks() as acquired:
            if not acquired:
                return errors.BusyLockYield(lock_name="local_admission")
            snap, binding, op = self._load(project_id, operation_id)
            if op.phase == "awaiting_precheck":
                self._assert_active(snap, binding, op, "awaiting_precheck")
                self._ensure_registry_durable()
                self._ensure_op_durable(operation_id)
                self._registry.mirror_recovery_binding_to_inventory_locked(
                    project_id=binding.project_id,
                    new_shared_root=binding.shared_root,
                    new_enabled=binding.enabled,
                    registry_revision=snap.revision.value,
                )
                return op
            self._assert_active(snap, binding, op, "prepared")
            if op.shared_root != binding.shared_root and (vroot is None or vroot.path != op.shared_root):
                raise _cas_err("Target shared_root changed concurrently; retry install_disabled_successor.")
            _raise_if_blocked(project_id, "install successor for", self._ledger.binding_blockers_locked(project_id))
            successor = replace(
                binding,
                shared_root=op.shared_root,
                machine_name=op.machine_name,
                enabled=False,
                binding_generation=op.successor_generation,
                recovery_operation_id=operation_id,
                recovery_previous_generation=op.previous_generation,
                recovery_confirmed_at=None,
            )
            nxt = self._commit(snap, binding, successor, operation_id, "awaiting_precheck", vroot)
            updated = replace(op, phase="awaiting_precheck", registry_revision=nxt.revision, updated_at=_now())
            self._save_op(updated, create=False)
            return updated

    def record_precheck_result(
        self, project_id: kernel.ProjectId, operation_id: kernel.OperationId, outcome: SharedPrecheckOutcome
    ) -> RecoveryOperation | errors.BusyLockYield:
        """Persist precheck outcome first, then advance fence to ``awaiting_confirmation`` if passed."""
        _check_types(
            (project_id, kernel.ProjectId, "project_id"),
            (operation_id, kernel.OperationId, "operation_id"),
            (outcome, SharedPrecheckOutcome, "outcome"),
        )
        if outcome.operation_id != operation_id or outcome.project_id != project_id:
            raise errors.MachineError("precheck_identity_mismatch", "SharedPrecheckOutcome does not match operation.")
        with self._hold_locks() as acquired:
            if not acquired:
                return errors.BusyLockYield(lock_name="local_admission")
            snap, binding, op = self._load(project_id, operation_id)
            if op.precheck_outcome is not None and op.precheck_outcome.passed and outcome != op.precheck_outcome:
                raise errors.MachineError("precheck_conflict", "Conflicting outcome after passing precheck.")
            if op.phase == "awaiting_confirmation":
                self._assert_active(snap, binding, op, "awaiting_confirmation")
                self._ensure_registry_durable()
                self._ensure_op_durable(operation_id)
                return op
            self._assert_active(snap, binding, op, "awaiting_precheck")
            if outcome.successor_generation != op.successor_generation:
                raise errors.MachineError("precheck_generation_mismatch", "Precheck successor_generation mismatch.")
            if op.precheck_outcome != outcome:
                op = replace(op, precheck_outcome=outcome, updated_at=_now())
                self._save_op(op, create=False)
            elif outcome.passed:
                self._ensure_op_durable(operation_id)
                self._ensure_registry_durable()
            if not outcome.passed:
                return op
            nxt = self._commit(snap, binding, binding, operation_id, "awaiting_confirmation")
            updated = replace(op, phase="awaiting_confirmation", registry_revision=nxt.revision, updated_at=_now())
            self._save_op(updated, create=False)
            return updated

    def _mark_op_confirmed(self, op: RecoveryOperation, receipt: RecoveryReceipt) -> RecoveryReceipt:
        if op.phase != "confirmed":
            self._save_op(
                replace(
                    op,
                    phase="confirmed",
                    registry_revision=receipt.registry_revision,
                    confirmed_at=receipt.confirmed_at,
                    confirmed_registry_revision=receipt.registry_revision,
                    receipt_digest=receipt.receipt_digest,
                    updated_at=receipt.confirmed_at,
                ),
                create=False,
            )
        self._prune_finalized_confirmed_records()
        return receipt

    def _prune_finalized_confirmed_records(self) -> registry.RegistrySnapshot:
        """Compact ``confirmed_recoveries`` entries whose receipt and confirmed op are both durable."""
        snap = self._registry.load_uncached()
        if not snap.confirmed_recoveries:
            return snap
        prunable: list[kernel.OperationId] = []
        for op_id, rec in snap.confirmed_recoveries.items():
            try:
                existing_receipt = self.read_receipt(op_id)
                existing_op = self.read_operation(op_id)
            except errors.MachineError:
                continue
            if existing_receipt is None or existing_op is None or existing_op.phase != "confirmed":
                continue
            if not _receipt_matches_op(existing_receipt, existing_op):
                continue
            if (
                existing_receipt.operation_id,
                existing_receipt.project_id,
                existing_receipt.successor_generation,
                existing_receipt.confirmed_at,
                existing_receipt.registry_revision,
                existing_receipt.receipt_digest,
            ) != (
                rec.operation_id,
                rec.project_id,
                rec.successor_generation,
                rec.confirmed_at,
                rec.registry_revision,
                rec.receipt_digest,
            ):
                continue
            expected_sha = storage.sha256_bytes(storage.canonical_json_bytes(existing_receipt.to_dict()))
            try:
                self._ensure_durable(
                    self._path("receipts", op_id),
                    RECOVERY_RECEIPT_MAX_BYTES,
                    "recovery_receipt_durability_error",
                    expected_sha256=expected_sha,
                )
                self._ensure_op_durable(op_id)
            except errors.MachineError:
                continue
            prunable.append(op_id)
        if not prunable:
            return snap
        return self._registry.prune_confirmed_recoveries_locked(prunable)

    def confirm_enablement(
        self,
        project_id: kernel.ProjectId,
        operation_id: kernel.OperationId,
        *,
        confirm_generation: kernel.Incarnation,
    ) -> RecoveryReceipt | errors.BusyLockYield:
        """Persist intent, atomically enable+clear fence+record confirmation, write receipt, confirm op."""
        _check_types(
            (project_id, kernel.ProjectId, "project_id"),
            (operation_id, kernel.OperationId, "operation_id"),
            (confirm_generation, kernel.Incarnation, "confirm_generation"),
        )
        with self._hold_locks() as acquired:
            if not acquired:
                return errors.BusyLockYield(lock_name="local_admission")
            snap = self._registry.load_uncached()
            op = self.read_operation(operation_id)
            if op is None or op.project_id != project_id:
                code = "recovery_operation_not_found" if op is None else "project_id_mismatch"
                raise errors.MachineError(code, f"Recovery operation missing or mismatched: {operation_id.value!r}.")
            if confirm_generation != op.successor_generation:
                raise _cas_err("confirm_generation does not match operation successor_generation.")
            awaiting_fence = registry.ActiveRecoveryFence(operation_id, "awaiting_confirmation")
            cur_fence = snap.active_recoveries.get(project_id)
            confirmed_rec = snap.confirmed_recoveries.get(operation_id)

            # Step 0: Receipt-first replay works even after remove_binding, rebind, or a new recovery.
            existing = self.read_receipt(operation_id)
            if existing is not None:
                if cur_fence == awaiting_fence or not _receipt_matches_op(existing, op):
                    raise errors.MachineError("recovery_receipt_conflict", "Receipt conflicts with operation state.")
                if confirmed_rec is not None and (
                    confirmed_rec.operation_id,
                    confirmed_rec.project_id,
                    confirmed_rec.successor_generation,
                    confirmed_rec.confirmed_at,
                    confirmed_rec.registry_revision,
                    confirmed_rec.receipt_digest,
                ) != (
                    existing.operation_id,
                    existing.project_id,
                    existing.successor_generation,
                    existing.confirmed_at,
                    existing.registry_revision,
                    existing.receipt_digest,
                ):
                    raise errors.MachineError("recovery_receipt_conflict", "Receipt conflicts with registry record.")
                expected_sha = storage.sha256_bytes(storage.canonical_json_bytes(existing.to_dict()))
                self._ensure_durable(
                    self._path("receipts", operation_id),
                    RECOVERY_RECEIPT_MAX_BYTES,
                    "recovery_receipt_durability_error",
                    expected_sha256=expected_sha,
                )
                self._ensure_registry_durable()
                return self._mark_op_confirmed(op, existing)

            # Step 1: Registry-confirmed replay (Crash 4B) works across disable, remove, rebind, or new recovery.
            if confirmed_rec is not None:
                self._ensure_registry_durable()
                self._ensure_op_durable(operation_id)
                intent_matches = op.confirmed_at is None or (
                    confirmed_rec.confirmed_at,
                    confirmed_rec.registry_revision,
                    confirmed_rec.receipt_digest,
                ) == (op.confirmed_at, op.confirmed_registry_revision, op.receipt_digest)
                if (
                    cur_fence == awaiting_fence
                    or confirmed_rec.project_id != project_id
                    or confirmed_rec.successor_generation != op.successor_generation
                    or op.precheck_outcome is None
                    or not op.precheck_outcome.passed
                    or not intent_matches
                ):
                    raise errors.MachineError("recovery_receipt_conflict", "Confirmed record conflicts with op intent.")
                receipt = _build_receipt(
                    op, rev=confirmed_rec.registry_revision, confirmed_at=confirmed_rec.confirmed_at
                )
                if receipt.receipt_digest != confirmed_rec.receipt_digest:
                    raise errors.MachineError("recovery_receipt_conflict", "Rebuilt receipt digest mismatch.")
                live_binding = next((b for b in snap.bindings if b.project_id == project_id), None)
                if (
                    live_binding is not None
                    and live_binding.recovery_operation_id == operation_id
                    and live_binding.binding_generation == op.successor_generation
                    and live_binding.enabled
                ):
                    self._registry.mirror_recovery_binding_to_inventory_locked(
                        project_id=project_id,
                        new_shared_root=live_binding.shared_root,
                        new_enabled=True,
                        registry_revision=snap.revision.value,
                    )
                self._save_receipt(receipt)
                return self._mark_op_confirmed(op, receipt)

            # Step 2: Normal fresh confirmation — compact finalized records if any, then single atomic commit.
            if snap.confirmed_recoveries:
                snap = self._prune_finalized_confirmed_records()
            binding = _require_binding(snap, project_id)
            op = self._reconcile_ahead(snap, binding, op)
            self._assert_active(snap, binding, op, "awaiting_confirmation")
            if op.precheck_outcome is None or not op.precheck_outcome.passed:
                raise errors.MachineError("recovery_precheck_required", "Passing precheck required before confirm.")
            _raise_if_blocked(project_id, "confirm", self._ledger.binding_blockers_locked(project_id))

            target_rev = snap.revision.next()
            confirmed_at = op.confirmed_at if op.confirmed_at is not None else _now()
            if op.confirmed_registry_revision != target_rev:
                intent = _build_receipt(op, rev=target_rev, confirmed_at=confirmed_at)
                op = replace(
                    op,
                    confirmed_at=confirmed_at,
                    confirmed_registry_revision=target_rev,
                    receipt_digest=intent.receipt_digest,
                    updated_at=confirmed_at,
                )
                self._save_op(op, create=False)
            else:
                self._ensure_op_durable(operation_id)
            assert (
                op.confirmed_registry_revision is not None
                and op.confirmed_at is not None
                and op.receipt_digest is not None
            )
            receipt = _build_receipt(op, rev=op.confirmed_registry_revision, confirmed_at=op.confirmed_at)
            enabled_binding = replace(binding, enabled=True, recovery_confirmed_at=op.confirmed_at)
            confirmed_record = registry.ConfirmedRecoveryRecord(
                operation_id=operation_id,
                project_id=project_id,
                successor_generation=op.successor_generation,
                confirmed_at=op.confirmed_at,
                registry_revision=op.confirmed_registry_revision,
                receipt_digest=op.receipt_digest,
            )
            nxt = self._commit(snap, binding, enabled_binding, operation_id, None, confirmed_recovery=confirmed_record)
            if nxt.revision != op.confirmed_registry_revision:
                raise _cas_err("Registry revision drifted from persisted confirmation intent.")
            self._save_receipt(receipt)
            return self._mark_op_confirmed(op, receipt)


__all__ = (
    "RECOVERY_OP_MAX_BYTES",
    "RECOVERY_RECEIPT_MAX_BYTES",
    "RecoveryOperation",
    "RecoveryPhase",
    "RecoveryPreview",
    "RecoveryReceipt",
    "RecoveryStore",
    "SharedPrecheckOutcome",
    "SharedRetirementEvidence",
)
