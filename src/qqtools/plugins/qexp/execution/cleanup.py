"""Self-contained cleanup receipts, sliced evidence deletion, and absence attestation.

Acquires ``LAUNCH_GATE(50) -> ATTEMPT_CONTROL(60)`` after rejecting local rank ``40``.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias

from .. import kernel as _k
from .. import machine as _m
from ..storage import codec, errors, store
from ..storage import locks as st_locks
from . import evidence, process_probe, proofs
from . import ports as _p
from .errors import EXECUTION_REASON_NAMESPACE, EvidenceCorruptError, ExecutionError
from .launch_gate import launch_gate_lock_key
from .termination import attempt_control_lock_key

MAX_CLEANUP_FILES_PER_SLICE: Final[int] = 8
EvidenceDeleteStatus: TypeAlias = Literal[
    "deleted", "in_progress", "already_absent", "deferred_lock_busy", "blocked_writer_active", "blocked_corrupt"
]
_FORBIDDEN_RANK: Final[int] = 40
_IMMUTABLE = (
    "exit.json",
    evidence.LAUNCH_SPAWN_FAILED_FILENAME,
    "registration.json",
    "intent.json",
    "launch_aborted.json",
    "intent_pending.json",
)
_UNSTARTED_PROOFS = frozenset({"unconsumed_closed", "task_cleaned_tombstone", "proven_no_effect"})
_PROGRESS_NAME = evidence.PROGRESS_MAILBOX_FILENAME
_PROGRESS_ADV_RE = re.compile(rf"^\.{re.escape(_PROGRESS_NAME)}\.(?:[0-9a-f]{{12}}|[0-9a-f]{{32}})\.tmp\Z")
_TERM_ENTRY_RE = re.compile(r"^(?:term-[0-9a-f]{48}\.json|\.term-[0-9a-f]{48}\.json\.[0-9a-f]{32}\.tmp)\Z")
_WrapperProbe: TypeAlias = Callable[[_k.LaunchClaimant], process_probe.ProcessProbeResult]
_PgidProbe: TypeAlias = Callable[[_k.ProcessIdentity], process_probe.ProcessProbeResult]
_ScopeFn: TypeAlias = Callable[[], tuple[_k.HostId, _k.BootId]]
_FileRef: TypeAlias = tuple[Path, int, int]
_AttestOut: TypeAlias = _p.LocalAbsenceAttestation | _p.CleanupDeferredLockBusy | _p.BlockedOrphanEvidence
_S = _m.LocalResponsibilityState


@dataclass(frozen=True, slots=True)
class EvidenceDeleteOutcome:
    """Result of one bounded evidence-deletion slice."""

    status: EvidenceDeleteStatus
    deleted_files: int
    remaining_files: int
    dir_removed: bool
    reason: _k.ReasonRef | None = None


_ScanTuple: TypeAlias = tuple[
    _FileRef, _FileRef | None, frozenset[str], tuple[_FileRef, ...], tuple[_FileRef, ...], tuple[_FileRef, ...]
]


def _reason(code: str) -> _k.ReasonRef:
    return _k.ReasonRef(EXECUTION_REASON_NAMESPACE, code)


def _req(value: object, expected: type[Any], name: str) -> Any:
    if type(value) is not expected:
        raise _k.ValidationError("type_mismatch", f"{name} must be {expected.__name__}.")
    return value


def _req_path(root: Path) -> Path:
    if not isinstance(root, Path):
        raise _k.ValidationError("invalid_machine_root", "machine_root must be Path.")
    return root


def _digest_id(prefix: str, payload: dict[str, Any], length: int = 32) -> str:
    return f"{prefix}-{codec.canonical_json_digest(payload)[:length]}"


def _tx_detail(out: _p.TransitionSubmitOutcome, pending: str, rej_prefix: str, conflict: str) -> str:
    if isinstance(out, _p.TransitionSubmitted):
        return pending
    return f"{rej_prefix}:{out.reason.code}" if isinstance(out, _p.TransitionRejectedImmediate) else conflict


def _corrupt_reason(exc: BaseException) -> _k.ReasonRef:
    if isinstance(exc, errors.SymlinkRejectedError):
        return _reason("evidence_symlink_rejected")
    if isinstance(exc, errors.InvalidFileTypeError):
        return _reason("evidence_invalid_file_type")
    return exc.reason if isinstance(exc, EvidenceCorruptError) and exc.reason else _reason("evidence_dir_unreadable")


@contextmanager
def _evidence_locks(
    locks: st_locks.LockHierarchy, root: Path, proj: _k.ProjectId, aid: _k.AttemptId, blocking: bool
) -> Iterator[str | None]:
    if any(k.domain == "local" and k.rank == _FORBIDDEN_RANK for k, _ in locks.held_locks()):
        raise errors.LockOrderViolationError("bidirectional_lock_forbidden: local rank 40 -> {50, 60} is forbidden")
    with locks.exclusive(launch_gate_lock_key(root, proj, aid), blocking=blocking, create=True) as gate:
        if not gate.acquired:
            yield "launch_gate"
            return
        with locks.exclusive(attempt_control_lock_key(root, proj, aid), blocking=blocking, create=True) as ctrl:
            yield None if ctrl.acquired else "attempt_control"


def _is_progress_name(name: str) -> bool:
    p = f"{_PROGRESS_NAME}."
    return (
        name == _PROGRESS_NAME
        or bool(_PROGRESS_ADV_RE.match(name))
        or (name.startswith(p) and name.endswith(".tmp") and len(name) > len(p) + 4)
    )


def _rmdir_same_inode(ref: _FileRef, parent: Path, storage: store.DurableStore) -> bool:
    target, dev, ino = ref
    store.check_io_boundary(target)
    store.assert_writable(target)
    store.check_mutation_fence(target)
    try:
        with store.open_directory_nofollow(target) as fd:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != (dev, ino):
                return False
        os.rmdir(target)
    except OSError:
        return False
    storage.fsync_directory(parent)
    return True


def _scan_dir(root: Path, proj: _k.ProjectId, aid: _k.AttemptId) -> _ScanTuple | None | _k.ReasonRef:
    a_dir = evidence.attempt_evidence_dir(root, proj, aid)
    present: set[str] = set()
    progress: list[tuple[str, _FileRef]] = []
    immutable: dict[str, _FileRef] = {}
    term_ref: _FileRef | None = None
    term_files: list[tuple[str, _FileRef]] = []
    try:
        with store.open_directory_nofollow(a_dir) as fd, os.scandir(fd) as entries:
            a_stat = os.fstat(fd)
            for entry in entries:
                name, st = entry.name, entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    return _reason("evidence_symlink_rejected")
                if name == "termination":
                    if not stat.S_ISDIR(st.st_mode):
                        return _reason("evidence_invalid_file_type")
                    t_dir = evidence.termination_dir(root, proj, aid)
                    with store.open_directory_nofollow(t_dir) as t_fd, os.scandir(t_fd) as t_entries:
                        t_stat = os.fstat(t_fd)
                        for te in t_entries:
                            tst = te.stat(follow_symlinks=False)
                            if stat.S_ISLNK(tst.st_mode):
                                return _reason("evidence_symlink_rejected")
                            if not stat.S_ISREG(tst.st_mode) or not _TERM_ENTRY_RE.match(te.name):
                                return _reason("evidence_unexpected_entry")
                            term_files.append((te.name, (t_dir / te.name, tst.st_dev, tst.st_ino)))
                    term_ref = (t_dir, t_stat.st_dev, t_stat.st_ino)
                    present.add(name)
                elif not stat.S_ISREG(st.st_mode):
                    return _reason("evidence_invalid_file_type")
                elif name in _IMMUTABLE:
                    immutable[name] = (a_dir / name, st.st_dev, st.st_ino)
                    present.add(name)
                elif _is_progress_name(name):
                    progress.append((name, (a_dir / name, st.st_dev, st.st_ino)))
                    present.add(name)
                else:
                    return _reason("evidence_unexpected_entry")
    except FileNotFoundError:
        return None
    except (errors.SymlinkRejectedError, errors.InvalidFileTypeError, OSError) as exc:
        return _corrupt_reason(exc)
    t_tup = tuple(p[1] for p in sorted(term_files, key=lambda pair: pair[0]))
    p_tup = tuple(p[1] for p in sorted(progress, key=lambda pair: (pair[0] != _PROGRESS_NAME, pair[0])))
    imm = tuple(immutable[n] for n in _IMMUTABLE if n in immutable)
    return ((a_dir, a_stat.st_dev, a_stat.st_ino), term_ref, frozenset(present), t_tup, p_tup, imm)


def _check_quiescent(
    root: Path,
    proj: _k.ProjectId,
    aid: _k.AttemptId,
    wrapper_fn: _WrapperProbe,
    pgid_fn: _PgidProbe,
    *,
    present: frozenset[str] | None = None,
    record: _m.LocalResponsibilityRecord | None = None,
    require_sealed: bool = False,
) -> tuple[Literal["quiescent", "writer_active", "corrupt"], _k.ReasonRef | None]:
    if present is None:
        scan = _scan_dir(root, proj, aid)
        if isinstance(scan, _k.ReasonRef):
            return "corrupt", scan
        present = frozenset() if scan is None else scan[2]
    try:
        pending = evidence.read_intent_pending(root, proj, aid) if "intent_pending.json" in present else None
        aborted = evidence.read_launch_aborted(root, proj, aid) if "launch_aborted.json" in present else None
        intent = evidence.read_launch_intent(root, proj, aid) if "intent.json" in present else None
        reg = evidence.read_registration(root, proj, aid) if "registration.json" in present else None
        exit_rec = evidence.read_exit(root, proj, aid) if "exit.json" in present else None
        if evidence.LAUNCH_SPAWN_FAILED_FILENAME in present:
            evidence.read_launch_spawn_failed(root, proj, aid)
    except (EvidenceCorruptError, OSError) as exc:
        return "corrupt", _corrupt_reason(exc)
    rex = None if record is None else record.execution
    claimant = pending.claimant if pending else (intent.claimant if intent else (rex and rex.launch_claimant))

    def _probe(res: object, fallback: str) -> _k.ReasonRef | None:
        if type(res) is not process_probe.ProcessProbeResult:
            return _reason("probe_result_invalid")
        return None if res.verdict is process_probe.ProbeVerdict.ABSENT else (res.reason or _reason(fallback))

    if claimant is not None and (err := _probe(wrapper_fn(claimant), "wrapper_writer_active")):
        return "writer_active", err
    pi = reg.process_identity if reg else (exit_rec.process_identity if exit_rec else (rex and rex.process_identity))
    if pi is not None:
        if err := _probe(pgid_fn(pi), "pgid_writer_active"):
            return "writer_active", err
        if wrapper_fn is process_probe.probe_claimant_process and pi.wrapper_pid and pi.wrapper_start_ticks is not None:
            w_res = process_probe.probe_wrapper_process(
                host_id=pi.host_id,
                boot_id=pi.boot_id,
                pid_ns=pi.pid_ns,
                pid=pi.wrapper_pid,
                start_ticks=pi.wrapper_start_ticks,
            )
            if err := _probe(w_res, "wrapper_writer_active"):
                return "writer_active", err
    pk = None if record is None else record.settlement.shared_proof_kind
    if require_sealed and pending is not None and not (aborted or intent or reg or pk in _UNSTARTED_PROOFS):
        return "writer_active", _reason("launch_gate_not_sealed_or_consumed")
    return "quiescent", None


def build_cleanup_receipt(
    record: _m.LocalResponsibilityRecord,
    *,
    receipt_id: str,
    issued_at: str,
    issued_by_principal: _m.CleanupPrincipalLiteral,
    writers_quiescent_proof: _m.WritersQuiescentProof,
    operation_id: _k.OperationId | None = None,
    machine_root: Path | None = None,
    probe_wrapper_fn: _WrapperProbe = process_probe.probe_claimant_process,
    probe_pgid_fn: _PgidProbe = process_probe.probe_process_group,
) -> _m.CleanupReceipt:
    """Build a validated ``schema_version=2`` ``CleanupReceipt`` for a settled responsibility."""
    _req(record, _m.LocalResponsibilityRecord, "record")
    _req(writers_quiescent_proof, _m.WritersQuiescentProof, "writers_quiescent_proof")
    if record.state is not _S.SHARED_SETTLED or record.capacity_held:
        raise ExecutionError("cleanup_receipt_invalid_state", f"Expected SHARED_SETTLED, got {record.state.value}.")
    if not writers_quiescent_proof.is_quiescent:
        raise ExecutionError("writers_not_quiescent", "writers_quiescent_proof.is_quiescent must be True.")
    i, s = record.identity, record.settlement
    if machine_root is not None and i.attempt_id is not None:
        status, reason = _check_quiescent(
            _req_path(machine_root),
            i.project_id,
            i.attempt_id,
            probe_wrapper_fn,
            probe_pgid_fn,
            record=record,
            require_sealed=True,
        )
        if status != "quiescent":
            raise ExecutionError(status, f"writer quiescence check failed: {status}", reason=reason)
    rel = record.execution.local_exited_at
    if rel is None or s.shared_proof_kind is None or s.shared_proof_ref is None or s.shared_proof_digest is None:
        raise ExecutionError("cleanup_receipt_incomplete_settlement", "settlement proof fields are incomplete.")
    receipt = _m.CleanupReceipt(
        schema_version=2,
        receipt_id=receipt_id,
        issued_at=issued_at,
        issued_by_principal=issued_by_principal,
        runtime_id=i.runtime_id,
        project_id=i.project_id,
        binding_generation=i.binding_generation,
        acquisition_id=record.acquisition_id,
        task_id=i.task_id,
        attempt_id=i.attempt_id,
        attempt_number=i.attempt_number,
        fencing_token=i.fencing_token,
        operation_id=operation_id,
        shared_proof_kind=s.shared_proof_kind,
        shared_proof_ref=s.shared_proof_ref,
        shared_proof_digest=s.shared_proof_digest,
        capacity_released_at=rel,
        writers_quiescent_proof=writers_quiescent_proof,
    )
    check = proofs.verify_cleanup_receipt_proof(record, receipt)
    if check.verdict is proofs.ProofCheckVerdict.INVALID:
        raise ExecutionError("cleanup_receipt_invalid", "CleanupReceipt failed verification.", reason=check.reason)
    return receipt


def delete_attempt_evidence_slice(
    machine_root: Path,
    project_id: _k.ProjectId,
    attempt_id: _k.AttemptId,
    *,
    locks: st_locks.LockHierarchy,
    storage: store.DurableStore,
    max_files: int = MAX_CLEANUP_FILES_PER_SLICE,
    blocking: bool = False,
    probe_wrapper_fn: _WrapperProbe = process_probe.probe_claimant_process,
    probe_pgid_fn: _PgidProbe = process_probe.probe_process_group,
) -> EvidenceDeleteOutcome:
    """Delete up to ``max_files`` evidence files under ``LAUNCH_GATE(50) -> ATTEMPT_CONTROL(60)``."""
    root = _req_path(machine_root)
    _req(project_id, _k.ProjectId, "project_id")
    _req(attempt_id, _k.AttemptId, "attempt_id")
    limit = _k.require_strict_int(max_files, "max_files", min_value=1)
    is_blocking = _k.require_strict_bool(blocking, "blocking")
    with _evidence_locks(locks, root, project_id, attempt_id, is_blocking) as busy:
        if busy is not None:
            return EvidenceDeleteOutcome("deferred_lock_busy", 0, 0, False, _reason(f"{busy}_lock_busy"))
        scan = _scan_dir(root, project_id, attempt_id)
        if scan is None:
            return EvidenceDeleteOutcome("already_absent", 0, 0, False)
        if isinstance(scan, _k.ReasonRef):
            return EvidenceDeleteOutcome("blocked_corrupt", 0, 0, False, scan)
        dir_ref, term_ref, present, term_files, progress_files, immutable_files = scan
        targets = (*term_files, *progress_files, *immutable_files)
        status, reason = _check_quiescent(
            root, project_id, attempt_id, probe_wrapper_fn, probe_pgid_fn, present=present
        )
        if status != "quiescent":
            kind: EvidenceDeleteStatus = "blocked_corrupt" if status == "corrupt" else "blocked_writer_active"
            return EvidenceDeleteOutcome(kind, 0, len(targets), False, reason)

        def _corrupt(code: str, rem: int) -> EvidenceDeleteOutcome:
            return EvidenceDeleteOutcome("blocked_corrupt", deleted, rem, False, _reason(code))

        deleted = term_deleted = 0
        term_paths = {ref[0] for ref in term_files}
        for path, dev, ino in targets[:limit]:
            if not storage.unlink_if_same_inode(path, dev, ino, sync_parent=False):
                return _corrupt("evidence_inode_changed", len(targets) - deleted)
            deleted += 1
            term_deleted += int(path in term_paths)
        remaining, synced = len(targets) - deleted, False
        if term_ref is not None:
            if len(term_files) == term_deleted:
                if not _rmdir_same_inode(term_ref, dir_ref[0], storage):
                    return _corrupt("termination_dir_remove_failed", remaining)
                synced = True
            elif term_deleted > 0:
                storage.fsync_directory(term_ref[0])
        if remaining > 0:
            if not synced:
                storage.fsync_directory(dir_ref[0])
            return EvidenceDeleteOutcome("in_progress", deleted, remaining, False)
        if not _rmdir_same_inode(dir_ref, dir_ref[0].parent, storage):
            return _corrupt("attempt_dir_remove_failed", 0)
        return EvidenceDeleteOutcome("deleted", deleted, 0, True)


def verify_attempt_evidence_absent_and_attest(
    machine_root: Path,
    *,
    runtime_id: _k.RuntimeId,
    binding_generation: _k.Incarnation,
    project_id: _k.ProjectId,
    task_id: _k.TaskId,
    expected_attempt_ids: Sequence[_k.AttemptId],
    cold_census_complete: bool,
    receipt_id: str,
    locks: st_locks.LockHierarchy,
    storage: store.DurableStore,
    blocking: bool = False,
) -> _AttestOut:
    """Verify every expected attempt evidence dir is absent and emit a digested attestation."""
    del storage
    root = _req_path(machine_root)
    if type(receipt_id) is not str or not 1 <= len(receipt_id) <= 128 or "\x00" in receipt_id:
        raise _k.ValidationError("invalid_receipt_id", "receipt_id must be 1..128 non-NUL chars.")
    census_ok = _k.require_strict_bool(cold_census_complete, "cold_census_complete")
    is_blocking = _k.require_strict_bool(blocking, "blocking")
    if isinstance(expected_attempt_ids, (str, bytes)) or not isinstance(expected_attempt_ids, Sequence):
        raise _k.ValidationError("type_mismatch", "expected_attempt_ids must be a sequence of AttemptId.")
    unique = {_req(aid, _k.AttemptId, "expected_attempt_ids[]").value: aid for aid in expected_attempt_ids}
    if any(aid.task_id != task_id for aid in unique.values()):
        raise _k.ValidationError("attempt_task_mismatch", f"expected_attempt_ids must belong to {task_id.value}.")
    sorted_aids = tuple(unique[k] for k in sorted(unique))
    if not census_ok:
        return _p.BlockedOrphanEvidence(sorted_aids, _reason("cold_census_incomplete"))
    for aid in sorted_aids:
        with _evidence_locks(locks, root, project_id, aid, is_blocking) as busy:
            if busy is not None:
                return _p.CleanupDeferredLockBusy(busy, _reason(f"{busy}_lock_busy"))
            try:
                with store.open_directory_nofollow(evidence.attempt_evidence_dir(root, project_id, aid)):
                    return _p.BlockedOrphanEvidence((aid,), _reason("orphan_evidence_present"))
            except FileNotFoundError:
                continue
            except (errors.SymlinkRejectedError, errors.InvalidFileTypeError, OSError) as exc:
                return _p.BlockedOrphanEvidence((aid,), _corrupt_reason(exc))
    digest = _p.compute_absence_attestation_digest(
        runtime_id=runtime_id,
        binding_generation=binding_generation,
        project_id=project_id,
        task_id=task_id,
        verified_attempt_ids=sorted_aids,
        cold_census_verified=True,
    )
    return _p.LocalAbsenceAttestation(
        "verified_no_local_residue", receipt_id, digest, runtime_id, binding_generation, sorted_aids, True
    )


class EvidenceCleanupCoordinator:
    """Crash-replayable coordinator for routine and ``#11 task_cleanup`` evidence cleanup."""

    def __init__(
        self,
        *,
        machine_root: Path,
        locks: st_locks.LockHierarchy,
        storage: store.DurableStore,
        responsibilities: _p.ResponsibilitySink,
        probe_wrapper_fn: _WrapperProbe = process_probe.probe_claimant_process,
        probe_pgid_fn: _PgidProbe = process_probe.probe_process_group,
        scope_fn: _ScopeFn | None = None,
    ) -> None:
        self._root, self._locks, self._storage, self._sinks = _req_path(machine_root), locks, storage, responsibilities
        self._wrap_fn, self._pgid_fn = probe_wrapper_fn, probe_pgid_fn
        self._scope_fn: _ScopeFn = scope_fn or (lambda: process_probe.current_process_identity_parts()[:2])

    def _submit(
        self,
        rec: _m.LocalResponsibilityRecord,
        tx: _m.ResponsibilityTransition,
        kind: str,
        caps: _k.PrincipalCapabilities,
        submit_op: _k.OperationId | None,
    ) -> _p.TransitionSubmitOutcome:
        op_id = submit_op or _k.OperationId(
            _digest_id(f"cleanup-{kind}", {"acq": rec.acquisition_id.value, "rev": rec.rev}, 24)
        )
        return self._sinks.submit_transition(
            rec.acquisition_id, _k.ExpectedRevision(_k.Revision(rec.rev)), tx, capabilities=caps, op_id=op_id
        )

    def _issue(
        self,
        rec: _m.LocalResponsibilityRecord,
        caps: _k.PrincipalCapabilities,
        principal: _m.CleanupPrincipalLiteral,
        now_utc: str,
        rcpt_id: str | None,
        op_id: _k.OperationId | None,
        blocking: bool,
        submit_op: _k.OperationId | None,
    ) -> _p.LocalCleanupStepOutcome:
        aid = rec.identity.attempt_id
        if aid is not None:
            with _evidence_locks(self._locks, self._root, rec.identity.project_id, aid, blocking) as busy:
                if busy is not None:
                    return _p.CleanupDeferredLockBusy(busy, _reason(f"{busy}_lock_busy"))
                proj = rec.identity.project_id
                status, reason = _check_quiescent(
                    self._root, proj, aid, self._wrap_fn, self._pgid_fn, record=rec, require_sealed=True
                )
            if status != "quiescent":
                err = reason or _reason("evidence_corrupt" if status == "corrupt" else "writer_active")
                cls = _p.BlockedOrphanEvidence if status == "corrupt" else _p.BlockedWriterActive
                return cls((aid,), err)
        meta = {
            "acq": rec.acquisition_id.value,
            "proj": rec.identity.project_id.value,
            "aid": None if aid is None else aid.value,
            "op": None if op_id is None else op_id.value,
        }
        host_id, boot_id = self._scope_fn()
        proof = _m.WritersQuiescentProof(
            host_id=host_id,
            boot_id=boot_id,
            pgid_absent_verified=True,
            wrapper_absent_verified=True,
            launch_gate_sealed_or_consumed=True,
            verified_at=now_utc,
        )
        receipt = build_cleanup_receipt(
            rec,
            receipt_id=rcpt_id or _digest_id("rcpt", meta),
            issued_at=now_utc,
            issued_by_principal=principal,
            writers_quiescent_proof=proof,
            operation_id=op_id,
        )
        out = self._submit(rec, _m.IssueCleanupReceipt(receipt), "issue", caps, submit_op)
        if isinstance(out, _p.TransitionAppliedImmediate) and isinstance(out.outcome, _m.TransitionApplied):
            return _p.CleanupPendingProgress("cleanup_receipt_issued", (rec.acquisition_id,))
        return _p.CleanupPendingProgress(
            _tx_detail(out, "issue_cleanup_receipt_pending", "issue_rejected", "issue_cleanup_receipt_conflict"),
            (rec.acquisition_id,),
        )

    def _verify_and_delete(
        self, rec: _m.LocalResponsibilityRecord, op_id: _k.OperationId | None, max_files: int, blocking: bool
    ) -> _m.CleanupReceipt | _p.LocalCleanupStepOutcome:
        rcpt, aids = rec.cleanup_receipt, () if rec.identity.attempt_id is None else (rec.identity.attempt_id,)
        check = proofs.verify_cleanup_receipt_proof(rec, rcpt)
        if rcpt is None or check.verdict is not proofs.ProofCheckVerdict.CONVERGED:
            return _p.BlockedOrphanEvidence(aids, check.reason or _reason("cleanup_receipt_invalid"))
        if rcpt.operation_id is not None and op_id is not None and rcpt.operation_id != op_id:
            return _p.BlockedOrphanEvidence(aids, _reason("cleanup_receipt_operation_mismatch"))
        if not aids:
            return rcpt
        res = delete_attempt_evidence_slice(
            self._root,
            rec.identity.project_id,
            aids[0],
            locks=self._locks,
            storage=self._storage,
            max_files=max_files,
            blocking=blocking,
            probe_wrapper_fn=self._wrap_fn,
            probe_pgid_fn=self._pgid_fn,
        )
        if res.status == "deferred_lock_busy":
            return _p.CleanupDeferredLockBusy("evidence_locks", res.reason)
        if res.status == "blocked_writer_active":
            return _p.BlockedWriterActive(aids, res.reason or _reason("writer_active"))
        if res.status == "blocked_corrupt":
            return _p.BlockedOrphanEvidence(aids, res.reason or _reason("evidence_corrupt"))
        if res.status == "in_progress":
            return _p.CleanupPendingProgress(
                f"evidence_delete_in_progress:{res.remaining_files}", (rec.acquisition_id,)
            )
        return rcpt

    def _retire(
        self,
        rec: _m.LocalResponsibilityRecord,
        rcpt: _m.CleanupReceipt,
        caps: _k.PrincipalCapabilities,
        submit_op: _k.OperationId | None,
    ) -> _p.CleanupPendingProgress:
        out = self._submit(rec, _m.RetireResponsibility(rcpt.receipt_id, rcpt.digest()), "retire", caps, submit_op)
        if isinstance(out, _p.TransitionAppliedImmediate) and isinstance(
            out.outcome, (_m.RecordUnlinked, _m.TransitionNotFound)
        ):
            return _p.CleanupPendingProgress("retired", ())
        return _p.CleanupPendingProgress(
            _tx_detail(out, "retire_pending", "retire_rejected", "retire_cas_conflict"), (rec.acquisition_id,)
        )

    def advance_responsibility_cleanup(
        self,
        record: _m.LocalResponsibilityRecord,
        *,
        capabilities: _k.PrincipalCapabilities,
        principal: _m.CleanupPrincipalLiteral,
        now_utc: str,
        receipt_id: str | None = None,
        operation_id: _k.OperationId | None = None,
        cleanup_revision: _k.Revision | None = None,
        shared_ack_committed: bool = False,
        max_files: int = MAX_CLEANUP_FILES_PER_SLICE,
        blocking: bool = False,
        submit_op_id: _k.OperationId | None = None,
    ) -> _p.LocalCleanupStepOutcome:
        """Advance one responsibility through C1-C4 cleanup without holding Rank 50/60."""
        _req(record, _m.LocalResponsibilityRecord, "record")
        _k.parse_utc_strict(now_utc)
        _k.require_strict_bool(shared_ack_committed, "shared_ack_committed")
        if record.state is _S.SHARED_SETTLED:
            return self._issue(
                record, capabilities, principal, now_utc, receipt_id, operation_id, blocking, submit_op_id
            )
        if record.state is not _S.CLEANUP_RECEIPT_ISSUED:
            return _p.CleanupPendingProgress(f"awaiting_shared_settled:{record.state.value}", (record.acquisition_id,))
        res = self._verify_and_delete(record, operation_id, max_files, blocking)
        if not isinstance(res, _m.CleanupReceipt):
            return res
        eff_op = operation_id if operation_id is not None else res.operation_id
        if eff_op is not None and not shared_ack_committed:
            if cleanup_revision is None:
                raise ExecutionError("missing_cleanup_revision", "cleanup_revision is required before retiring.")
            aids = () if record.identity.attempt_id is None else (record.identity.attempt_id,)
            return _p.CleanupReadyForAck(
                _p.LocalCleanupAckEvidence(
                    obligation_id=eff_op,
                    task_id=record.identity.task_id,
                    cleanup_revision=cleanup_revision,
                    machine_name=record.identity.machine_name,
                    proof_kind="cleanup_receipt",
                    receipt_id=res.receipt_id,
                    receipt_digest=res.digest(),
                    cleaned_acquisition_ids=(record.acquisition_id,),
                    verified_attempt_ids=aids,
                    completed_at=now_utc,
                )
            )
        return self._retire(record, res, capabilities, submit_op_id)

    def advance_local_cleanup_intent(
        self,
        project_id: _k.ProjectId,
        intent: _p.LocalCleanupIntent,
        *,
        runtime_id: _k.RuntimeId,
        binding_generation: _k.Incarnation,
        capabilities: _k.PrincipalCapabilities,
        principal: _m.CleanupPrincipalLiteral,
        now_utc: str,
        cold_census_complete: bool,
        shared_ack_committed: bool = False,
        max_files: int = MAX_CLEANUP_FILES_PER_SLICE,
        blocking: bool = False,
        receipt_id: str | None = None,
        submit_op_id: _k.OperationId | None = None,
    ) -> _p.LocalCleanupStepOutcome:
        """Advance an obligation-triggered ``task_cleanup`` intent (Ack-before-Retire)."""
        _req(project_id, _k.ProjectId, "project_id")
        _req(intent, _p.LocalCleanupIntent, "intent")
        _k.parse_utc_strict(now_utc)
        _k.require_strict_bool(shared_ack_committed, "shared_ack_committed")
        abs_id = receipt_id or _digest_id(
            "abs", {"proj": project_id.value, "task": intent.task_id.value, "op": intent.obligation_id.value}
        )
        raw_it = self._sinks.iter_responsibilities()
        if isinstance(raw_it, _m.BusyLockYield):
            return _p.CleanupDeferredLockBusy(raw_it.lock_name, _reason(f"{raw_it.lock_name}_lock_busy"))
        matching = sorted(
            (r for r in raw_it if (r.identity.project_id, r.identity.task_id) == (project_id, intent.task_id)),
            key=lambda r: r.acquisition_id.value,
        )

        def _attest(aids: Sequence[_k.AttemptId]) -> _AttestOut:
            return verify_attempt_evidence_absent_and_attest(
                self._root,
                runtime_id=runtime_id,
                binding_generation=binding_generation,
                project_id=project_id,
                task_id=intent.task_id,
                expected_attempt_ids=aids,
                cold_census_complete=cold_census_complete,
                receipt_id=abs_id,
                locks=self._locks,
                storage=self._storage,
                blocking=blocking,
            )

        if not matching:
            att = _attest(intent.expected_attempt_ids)
            if not isinstance(att, _p.LocalAbsenceAttestation):
                return att
            ack = att.to_ack_evidence(
                obligation_id=intent.obligation_id,
                project_id=project_id,
                task_id=intent.task_id,
                cleanup_revision=intent.cleanup_revision,
                machine_name=intent.required_local_machine,
                completed_at=now_utc,
            )
            return _p.CleanupReadyForAck(ack)
        all_acqs = tuple(r.acquisition_id for r in matching)
        pending_rec = next((r for r in matching if r.state is not _S.CLEANUP_RECEIPT_ISSUED), None)
        if shared_ack_committed or pending_rec is not None:
            rem: list[_k.AcquisitionId] = []
            for rec in matching if shared_ack_committed else (pending_rec,):
                assert rec is not None
                if rec.state is _S.SHARED_SETTLED:
                    step = self._issue(
                        rec, capabilities, principal, now_utc, receipt_id, intent.obligation_id, blocking, submit_op_id
                    )
                elif rec.state is not _S.CLEANUP_RECEIPT_ISSUED:
                    step = _p.CleanupPendingProgress(
                        f"awaiting_shared_settled:{rec.state.value}", (rec.acquisition_id,)
                    )
                else:
                    res = self._verify_and_delete(rec, intent.obligation_id, max_files, blocking)
                    step = (
                        self._retire(rec, res, capabilities, submit_op_id)
                        if isinstance(res, _m.CleanupReceipt)
                        else res
                    )
                if not isinstance(step, _p.CleanupPendingProgress):
                    return step
                if not shared_ack_committed:
                    return _p.CleanupPendingProgress(step.detail, all_acqs)
                rem.extend(step.remaining_acquisition_ids)
            return _p.CleanupPendingProgress("retired" if not rem else "cleanup_in_progress", tuple(rem))
        covered = {r.identity.attempt_id for r in matching if r.identity.attempt_id is not None}
        uncovered = tuple(sorted({a for a in intent.expected_attempt_ids if a not in covered}, key=lambda a: a.value))
        if uncovered and not isinstance(checked := _attest(uncovered), _p.LocalAbsenceAttestation):
            return checked
        receipts: list[_m.CleanupReceipt] = []
        for rec in matching:
            res = self._verify_and_delete(rec, intent.obligation_id, max_files, blocking)
            if not isinstance(res, _m.CleanupReceipt):
                return (
                    _p.CleanupPendingProgress(res.detail, all_acqs)
                    if isinstance(res, _p.CleanupPendingProgress)
                    else res
                )
            receipts.append(res)
        aids = tuple(sorted({*intent.expected_attempt_ids, *covered}, key=lambda a: a.value))
        return _p.CleanupReadyForAck(
            _p.LocalCleanupAckEvidence(
                obligation_id=intent.obligation_id,
                task_id=intent.task_id,
                cleanup_revision=intent.cleanup_revision,
                machine_name=intent.required_local_machine,
                proof_kind="cleanup_receipt",
                receipt_id=receipts[0].receipt_id,
                receipt_digest=receipts[0].digest(),
                cleaned_acquisition_ids=all_acqs,
                verified_attempt_ids=aids,
                completed_at=now_utc,
            )
        )


__all__ = (
    "MAX_CLEANUP_FILES_PER_SLICE",
    "EvidenceCleanupCoordinator",
    "EvidenceDeleteOutcome",
    "EvidenceDeleteStatus",
    "build_cleanup_receipt",
    "delete_attempt_evidence_slice",
    "verify_attempt_evidence_absent_and_attest",
)
