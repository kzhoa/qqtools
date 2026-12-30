"""Isolated worker entrypoint wiring ``WorkerRuntime`` to all 12 ``OperationKind`` families.

Enforces pure-``storage`` ``StorageBindingAuthorityGuard`` verification against
``<runtime_root>/projects-registry.json`` (zero ``machine/`` imports), late-bound
``CompositeProjectionSink(ProjectionSinkImpl, NotificationEventSink)`` post-lock
fan-out, handler-wide ``fenced_mutations`` wrapping for mutating calls,
``ObligationRunner(..., local_cleanup_port=None)``, and exit-time
``assert_lock_stack_empty()`` verification.
"""

from __future__ import annotations

import argparse
import os
import posixpath
import socket
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NamedTuple

from .. import isolation as _iso
from .. import kernel as _k
from .. import project as _p
from .. import projections as _pj
from .. import storage as _s
from ..isolation.worker import BindingAuthorityFenced, WorkerMutationFence
from ..projections.ready import inspect as _ready_inspect
from ..projections.runner.scope_compaction import run_background_scope_compaction_step

REGISTRY_FILENAME: Final[str] = "projects-registry.json"
REGISTRY_SCHEMA_VERSION: Final[int] = 2
REGISTRY_MAX_BYTES: Final[int] = 1_048_576
MAX_CONFIRMED_RECOVERIES: Final[int] = 128
_MAX_PATH_BYTES: Final[int] = 4_096
_MAX_PHASE_BYTES: Final[int] = 128
_MAX_CURSOR_BYTES: Final[int] = 4_096
_MAX_OUTBOX_CONTINUATIONS: Final[int] = 64
_ARCHIVE_DIGEST_MAX_BYTES: Final[int] = 65_536

_REGISTRY_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "revision", "bindings", "active_recoveries"}
)
_REGISTRY_OPTIONAL_KEYS: Final[frozenset[str]] = frozenset({"confirmed_recoveries"})
_ACTIVE_RECOVERY_KEYS: Final[frozenset[str]] = frozenset({"operation_id", "phase"})
_CONFIRMED_RECOVERY_KEYS: Final[frozenset[str]] = frozenset(
    {"operation_id", "project_id", "successor_generation", "confirmed_at", "registry_revision", "receipt_digest"}
)
_BINDING_KEYS: Final[frozenset[str]] = frozenset(
    {
        "project_id",
        "shared_root",
        "machine_name",
        "enabled",
        "binding_generation",
        "runtime_id",
        "runtime_root",
        "recovery_operation_id",
        "recovery_previous_generation",
        "recovery_confirmed_at",
    }
)
_TERMINAL_PHASES: Final[frozenset[str]] = frozenset({"succeeded", "failed", "cancelled"})
_SIGNAL_NUMBERS: Final[Mapping[str, int]] = MappingProxyType({"sigterm": 15, "sigkill": 9})
_DEFAULT_READY_SCOPES: Final[tuple[_k.ScopeKey, ...]] = (_k.ScopeKey("ready:catalog"),)
_EMPTY_SUMMARY: Final[Mapping[str, str]] = MappingProxyType({})
_OK_EFFECT_STATUSES: Final[frozenset[str]] = frozenset(
    {"committed", "replayed", "renewed", "authorized", "closed_unconsumed", "acked", "already_acked", "expired"}
)
_REGISTRY_READ_ERRORS: Final[tuple[type[BaseException], ...]] = (
    FileNotFoundError,
    NotADirectoryError,
    _s.SymlinkRejectedError,
    _s.InvalidFileTypeError,
    _s.RecordSizeError,
    _s.StrictJsonError,
    OSError,
)
_RECOVERY_ALLOWED_OPS: Final[frozenset[_iso.OperationKind]] = frozenset(
    {
        _iso.OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
    }
)
_VERIFY_POLICY_OPS: Final[frozenset[_iso.OperationKind]] = frozenset(
    {
        _iso.OperationKind.OBSERVE_CANDIDATES,
        _iso.OperationKind.COMMIT_CLAIM,
        _iso.OperationKind.AUTHORIZE_LAUNCH,
        _iso.OperationKind.ADVANCE_OBLIGATION_STEP,
    }
)
_CURSOR_CODEC: Final[_s.StrictJsonCodec] = _s.StrictJsonCodec(max_depth=8)

BindingState = Literal["enabled", "disabled", "recovering"]


class ResolvedBinding(NamedTuple):
    """Authoritative binding tuple resolved from ``projects-registry.json``."""

    canonical_shared_root: Path
    machine_name: _k.MachineName
    registration_generation: _k.Incarnation
    binding_state: BindingState


def _fenced(message: str) -> BindingAuthorityFenced:
    return BindingAuthorityFenced(message, reason=_iso.IsolationReasonCode.BINDING_AUTHORITY_FENCED.to_ref())


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _json_str(value: object, *, record_type: str) -> str:
    return _s.canonical_json_bytes(value, record_type=record_type).decode("utf-8")


def _lexical_abs_str(path: Path) -> str:
    raw = os.fspath(path)
    joined = raw if posixpath.isabs(raw) else posixpath.join(os.getcwd(), raw)
    normalized = posixpath.normpath(joined)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    return normalized


def _check_canonical_path(value: object, field_name: str) -> str:
    if (
        type(value) is not str
        or not value
        or "\x00" in value
        or len(value.encode("utf-8")) > _MAX_PATH_BYTES
        or not value.startswith("/")
        or "//" in value
        or value == "/"
        or value.endswith("/")
    ):
        raise _fenced(f"{field_name} is not a canonical absolute path: {value!r}.")
    if any(segment in {".", ".."} for segment in value.split("/")[1:]):
        raise _fenced(f"{field_name} must not contain '.' or '..': {value!r}.")
    return value


def _check_exact_keys(
    raw: object,
    required: frozenset[str],
    *,
    optional: frozenset[str] = frozenset(),
    label: str,
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise _fenced(f"{label} must be a JSON object.")
    diff = _s.inspect_mapping_keys(raw, required, optional=optional)
    if diff.non_string_key_types or diff.unknown or diff.missing:
        raise _fenced(f"{label} has invalid schema keys.")
    return raw


def _probe_clock_capability(lease_policy: _k.LeasePolicy) -> _k.ClockCapability:
    providers = tuple(p.value for p in lease_policy.clock_provider_priority)
    results = _s.probe_clock_providers(providers=providers)
    expected_boot_id = _k.BootId(_s.current_process_scope().boot_id)
    return _k.evaluate_probed_clock_capability(
        results,
        policy=lease_policy,
        now_monotonic=time.monotonic(),
        expected_boot_id=expected_boot_id,
    )


def _resolve_claim_clock_authority(
    lease_policy: _k.LeasePolicy,
) -> tuple[_k.AuthorityMode, _k.ClockObservation | None]:
    """Select ``BOUNDED_LEASE`` when policy-qualified clock capability is healthy, else ``HOLDER_BOUND``."""
    cap = _probe_clock_capability(lease_policy)
    mode = _k.select_authority_mode(cap, is_post_launch=False)
    return mode, (cap.observation if mode is _k.AuthorityMode.BOUNDED_LEASE else None)


def _sample_optional_clock_observation(lease_policy: _k.LeasePolicy) -> _k.ClockObservation | None:
    try:
        cap = _probe_clock_capability(lease_policy)
    except (OSError, subprocess.SubprocessError):
        return None
    return cap.observation if cap.status is _k.ClockCapabilityStatus.HEALTHY else None


def _status_effect(status: str) -> _k.EffectStatus:
    if status in _OK_EFFECT_STATUSES:
        return _k.EffectStatus.COMMITTED
    return _k.EffectStatus.UNKNOWN if status == "unknown" else _k.EffectStatus.PROVEN_NO_EFFECT


def _tx_decision(ok: bool, *, reason: _k.ReasonRef | None = None) -> _k.TxDecisionStatus:
    if ok:
        return _k.TxDecisionStatus.COMMITTED
    cleaned = reason == _p.project_reason(_p.ProjectReasonCode.TASK_CLEANED)
    return _k.TxDecisionStatus.TASK_CLEANED if cleaned else _k.TxDecisionStatus.SEALED_REJECTED


def _validate_active_recoveries(raw_recoveries: object) -> set[str]:
    if not isinstance(raw_recoveries, Mapping):
        raise _fenced("projects-registry.json active_recoveries must be a JSON object.")
    recovering_ids: set[str] = set()
    for raw_pid, raw_fence in raw_recoveries.items():
        try:
            pid = _k.ProjectId(raw_pid)
            fence_map = _check_exact_keys(raw_fence, _ACTIVE_RECOVERY_KEYS, label="registry.active_recovery")
            _k.OperationId(fence_map["operation_id"])
            _k.require_bounded_utf8(
                fence_map["phase"],
                "fence.phase",
                max_bytes=_MAX_PHASE_BYTES,
                allow_empty=False,
                reject_control=True,
            )
        except _k.ValidationError as exc:
            raise _fenced(f"invalid active_recoveries entry: {exc.message}") from exc
        recovering_ids.add(pid.value)
    return recovering_ids


def _validate_confirmed_recoveries(raw_confirmed: object) -> None:
    if not isinstance(raw_confirmed, Mapping):
        raise _fenced("projects-registry.json confirmed_recoveries must be a JSON object.")
    if len(raw_confirmed) > MAX_CONFIRMED_RECOVERIES:
        raise _fenced(f"confirmed_recoveries exceeds cap ({len(raw_confirmed)} > {MAX_CONFIRMED_RECOVERIES}).")
    for raw_op_id, raw_rec in raw_confirmed.items():
        try:
            key_op_id = _k.OperationId(raw_op_id)
            rec = _check_exact_keys(raw_rec, _CONFIRMED_RECOVERY_KEYS, label="registry.confirmed_recovery")
            rec_op_id = _k.OperationId(rec["operation_id"])
            if rec_op_id != key_op_id:
                raise _k.ValidationError("confirmed_recovery_mismatch", "operation_id does not match map key.")
            _k.ProjectId(rec["project_id"])
            _k.Incarnation(rec["successor_generation"])
            confirmed_at = rec["confirmed_at"]
            if type(confirmed_at) is not str or not _k.is_valid_utc_timestamp(confirmed_at):
                raise _k.ValidationError("invalid_confirmed_at", "confirmed_at must be a strict UTC timestamp.")
            _k.Revision(_k.require_strict_int(rec["registry_revision"], "registry_revision", min_value=1))
            _k.Digest(rec["receipt_digest"])
        except _k.ValidationError as exc:
            raise _fenced(f"invalid confirmed_recoveries entry: {exc.message}") from exc


# ---------------------------------------------------------------------------
# Pure-storage BindingAuthorityGuard (ZERO machine/ import)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ParsedBinding:
    revision: _k.Revision
    project_id: _k.ProjectId
    canonical_shared_root: str
    machine_name: _k.MachineName
    enabled: bool
    binding_generation: _k.Incarnation
    runtime_id: _k.RuntimeId
    runtime_root: str
    in_recovery: bool


class StorageBindingAuthorityGuard:
    """Pure-``storage`` guard verifying ``<runtime_root>/projects-registry.json``."""

    def __init__(self, runtime_root: Path, *, storage: _s.DurableStore | None = None) -> None:
        self._runtime_root = Path(runtime_root)
        self._expected_runtime_root = _lexical_abs_str(self._runtime_root)
        self._registry_path = self._runtime_root / REGISTRY_FILENAME
        self._storage = _s.DurableStore() if storage is None else storage

    @property
    def registry_path(self) -> Path:
        return self._registry_path

    def _parse_binding_entry(
        self,
        raw_entry: object,
        *,
        seen_project_ids: set[str],
        seen_shared_roots: set[str],
        recovering_ids: set[str],
        revision: _k.Revision,
    ) -> _ParsedBinding:
        entry = _check_exact_keys(raw_entry, _BINDING_KEYS, label="registry.binding")
        shared_root = _check_canonical_path(entry["shared_root"], "binding.shared_root")
        runtime_root = _check_canonical_path(entry["runtime_root"], "binding.runtime_root")
        try:
            project_id = _k.ProjectId(entry["project_id"])
            machine_name = _k.MachineName(entry["machine_name"])
            enabled = _k.require_strict_bool(entry["enabled"], "binding.enabled")
            binding_gen = _k.Incarnation(entry["binding_generation"])
            runtime_id = _k.RuntimeId(entry["runtime_id"])
            raw_rec_op = entry["recovery_operation_id"]
            if raw_rec_op is not None:
                _k.OperationId(raw_rec_op)
            raw_prev_gen = entry["recovery_previous_generation"]
            if raw_prev_gen is not None:
                _k.Incarnation(raw_prev_gen)
            raw_rec_ts = entry["recovery_confirmed_at"]
            if raw_rec_ts is not None and (type(raw_rec_ts) is not str or not _k.is_valid_utc_timestamp(raw_rec_ts)):
                raise _k.ValidationError("invalid_recovery_confirmed_at", "Invalid recovery_confirmed_at timestamp.")
        except _k.ValidationError as exc:
            raise _fenced(f"invalid binding entry: {exc.message}") from exc
        if project_id.value in seen_project_ids:
            raise _fenced(f"duplicate project_id in registry: {project_id.value!r}.")
        if shared_root in seen_shared_roots:
            raise _fenced(f"duplicate shared_root in registry: {shared_root!r}.")
        seen_project_ids.add(project_id.value)
        seen_shared_roots.add(shared_root)
        return _ParsedBinding(
            revision=revision,
            project_id=project_id,
            canonical_shared_root=shared_root,
            machine_name=machine_name,
            enabled=enabled,
            binding_generation=binding_gen,
            runtime_id=runtime_id,
            runtime_root=runtime_root,
            in_recovery=(project_id.value in recovering_ids),
        )

    def _load(self, binding_key: _iso.BindingKey) -> _ParsedBinding:
        try:
            raw = self._storage.read_json_limited(
                self._registry_path,
                max_bytes=REGISTRY_MAX_BYTES,
                record_type="projects_registry",
            )
        except _REGISTRY_READ_ERRORS as exc:
            raise _fenced(f"projects-registry.json unreadable: {exc}") from exc

        doc = _check_exact_keys(raw, _REGISTRY_REQUIRED_KEYS, optional=_REGISTRY_OPTIONAL_KEYS, label=REGISTRY_FILENAME)
        try:
            schema_version = _k.require_strict_int(doc["schema_version"], "schema_version", min_value=1)
            revision_int = _k.require_strict_int(doc["revision"], "revision", min_value=0)
        except _k.ValidationError as exc:
            raise _fenced(f"invalid registry header: {exc.message}") from exc
        if schema_version != REGISTRY_SCHEMA_VERSION:
            raise _fenced(f"registry schema_version mismatch: {schema_version} != {REGISTRY_SCHEMA_VERSION}.")

        raw_bindings = doc["bindings"]
        if not isinstance(raw_bindings, list):
            raise _fenced("projects-registry.json bindings must be a list.")
        recovering_ids = _validate_active_recoveries(doc["active_recoveries"])
        if "confirmed_recoveries" in doc:
            _validate_confirmed_recoveries(doc["confirmed_recoveries"])

        revision = _k.Revision(revision_int)
        seen_project_ids: set[str] = set()
        seen_shared_roots: set[str] = set()
        matched: _ParsedBinding | None = None
        target_pid = binding_key.project_id.value
        for raw_entry in raw_bindings:
            parsed = self._parse_binding_entry(
                raw_entry,
                seen_project_ids=seen_project_ids,
                seen_shared_roots=seen_shared_roots,
                recovering_ids=recovering_ids,
                revision=revision,
            )
            if parsed.project_id.value == target_pid:
                matched = parsed
        if matched is None:
            raise _fenced(f"binding for {target_pid!r} missing or retired.")
        if matched.runtime_root != self._expected_runtime_root:
            raise _fenced(
                f"binding runtime_root mismatch: file={matched.runtime_root!r}, worker={self._expected_runtime_root!r}."
            )
        if matched.runtime_id != binding_key.runtime_id or matched.binding_generation != binding_key.binding_gen:
            raise _fenced(f"binding identity mismatch for {target_pid!r}.")
        return matched

    def resolve_binding(self, binding_key: _iso.BindingKey) -> ResolvedBinding:
        """Return ``(canonical_shared_root, machine_name, registration_generation, binding_state)``."""
        entry = self._load(binding_key)
        state: BindingState = "recovering" if entry.in_recovery else ("enabled" if entry.enabled else "disabled")
        return ResolvedBinding(
            canonical_shared_root=Path(entry.canonical_shared_root),
            machine_name=entry.machine_name,
            registration_generation=entry.binding_generation,
            binding_state=state,
        )

    def verify_before_write(self, envelope: _iso.RequestEnvelope[Any]) -> None:
        """Raise ``BindingAuthorityFenced`` if registry state forbids ``envelope``."""
        if envelope.runtime_id != envelope.binding_key.runtime_id:
            raise _fenced("envelope runtime_id does not match binding_key.runtime_id.")
        entry = self._load(envelope.binding_key)
        if entry.canonical_shared_root != envelope.canonical_shared_root:
            raise _fenced("shared_root mismatch against projects-registry.json.")
        if entry.revision.value < envelope.registry_revision.value:
            raise _fenced("registry revision regressed.")

        op = envelope.operation_kind
        payload = envelope.payload
        ob_kind = getattr(payload, "obligation_kind", None)
        recovery_allowed = op in _RECOVERY_ALLOWED_OPS or (
            op is _iso.OperationKind.ADVANCE_OBLIGATION_STEP and ob_kind == "recovery_rebind_convergence"
        )
        if entry.in_recovery and not recovery_allowed:
            raise _fenced(f"project {entry.project_id.value!r} has an active recovery fence.")
        if _iso.OPERATION_CONTRACTS[op].binding_policy is _iso.BindingPolicy.ENABLED_ONLY and not entry.enabled:
            raise _fenced(f"{op.value} requires an enabled binding.")
        if (
            op is _iso.OperationKind.OBSERVE_SCOPE_STATE
            and getattr(payload, "require_enabled_binding", False)
            and not entry.enabled
        ):
            raise _fenced("ObserveScopeState require_enabled_binding=True rejected disabled binding.")
        from ..isolation.contracts import is_drain_allowed_obligation

        if (
            op is _iso.OperationKind.ADVANCE_OBLIGATION_STEP
            and not entry.enabled
            and not is_drain_allowed_obligation(payload)
        ):
            raise _fenced(f"disabled binding forbids non-drain obligation_kind={ob_kind!r}.")


# ---------------------------------------------------------------------------
# Late-bound CompositeProjectionSink & Call Context
# ---------------------------------------------------------------------------


class _ForwardingSink:
    __slots__ = ("_delegate",)

    def __init__(self) -> None:
        self._delegate: Any = None

    def attach(self, delegate: Any) -> None:
        self._delegate = delegate

    def on_committed_events(self, events: tuple[Any, ...]) -> None:
        if self._delegate is not None:
            self._delegate.on_committed_events(events)


@dataclass(frozen=True, slots=True)
class _CallCtx:
    binding_key: _iso.BindingKey
    machine_name: _k.MachineName
    registration_generation: _k.Incarnation
    binding_state: BindingState
    actor: _k.VerifiedActor
    mutation_fence: _s.MutationFence
    durable: _s.DurableStore
    store: _p.ProjectStore
    runtime_root: Path | None = None
    outbox_continuations: dict[str, tuple[tuple[Any, ...], Any, Any]] | None = None


_TypedHandler = Callable[[_CallCtx, _iso.RequestEnvelope[Any], _k.WorkBudget], _iso.HandlerResult[Any]]


def _open_ctx(
    runtime_root: Path,
    guard: StorageBindingAuthorityGuard,
    envelope: _iso.RequestEnvelope[Any],
    actor: _k.VerifiedActor,
    fence: WorkerMutationFence,
    *,
    verify_policy: bool,
    outbox_continuations: dict[str, tuple[tuple[Any, ...], Any, Any]] | None = None,
) -> _CallCtx:
    resolved = guard.resolve_binding(envelope.binding_key)
    if os.fspath(resolved.canonical_shared_root) != envelope.canonical_shared_root:
        raise _fenced("envelope canonical_shared_root does not match registry binding.")
    payload_machine = getattr(envelope.payload, "machine_name", None)
    if type(payload_machine) is _k.MachineName and payload_machine != resolved.machine_name:
        raise _fenced("payload machine_name does not match registry binding.")
    if verify_policy:
        guard.verify_before_write(envelope)
    effective_actor = _k.VerifiedActor.for_principal(
        actor.principal,
        machine_name=resolved.machine_name,
        delegator=actor.delegator,
        capabilities=actor.capabilities,
        runtime_id=actor.runtime_id,
        executor_epoch=actor.executor_epoch,
        registration_generation=resolved.registration_generation,
    )
    from ..app.notifications.delivery import CompositeProjectionSink, NotificationEventSink

    durable = _s.DurableStore()
    forwarder = _ForwardingSink()
    store = _p.ProjectStore(
        resolved.canonical_shared_root,
        storage=durable,
        projection_sink=forwarder,
    )
    primary = _pj.ProjectionSinkImpl(store, default_actor=effective_actor, storage=durable, locks=store.locks)
    obs_store = _pj.ObservationQueryStore(
        primary.observation_index,
        reader=store.reader,
        storage=durable,
        locks=store.locks,
    )
    secondary = NotificationEventSink(
        resolved.canonical_shared_root,
        runtime_root,
        project_id=envelope.binding_key.project_id.value,
        delivery_fence=fence.before_write,
        truth_reader=store.reader,
        query_store=obs_store,
        machine_name=resolved.machine_name.value,
    )
    forwarder.attach(CompositeProjectionSink(primary, secondary))
    return _CallCtx(
        binding_key=envelope.binding_key,
        machine_name=resolved.machine_name,
        registration_generation=resolved.registration_generation,
        binding_state=resolved.binding_state,
        actor=effective_actor,
        mutation_fence=fence.mutation_fence(resolved.canonical_shared_root),
        durable=durable,
        store=store,
        runtime_root=runtime_root,
        outbox_continuations=outbox_continuations,
    )


def _compute_machine_group_gpu_usage(ctx: _CallCtx) -> tuple[dict[_k.GroupName, int], bool]:
    """Compute active GPU usage per group on ``ctx.machine_name`` from the observation index."""
    usage: dict[_k.GroupName, int] = {}
    try:
        obs_index = _pj.ObservationIndex(
            ctx.store.layout,
            project_id=ctx.binding_key.project_id,
            storage=ctx.durable,
            locks=ctx.store.locks,
            reader=ctx.store.reader,
        )
        obs_store = _pj.ObservationQueryStore(
            obs_index,
            reader=ctx.store.reader,
            storage=ctx.durable,
            locks=ctx.store.locks,
        )
        target_machine = ctx.machine_name.value
        cursor: str | None = None
        seen_cursors: set[str] = set()
        proof = None
        while True:
            page = obs_store.list_tasks(phase="running", page_size=512, cursor=cursor)
            if page.coverage.state is not _pj.CoverageState.VERIFIED or (cursor and proof != page.proof_digest):
                return ({}, False)
            proof = page.proof_digest
            for row in page.items:
                if row.claim_machine != target_machine or not row.group_name:
                    continue
                gpus = row.requested_gpus if type(row.requested_gpus) is int and row.requested_gpus > 0 else 0
                if gpus > 0:
                    gname = _k.GroupName(row.group_name)
                    usage[gname] = usage.get(gname, 0) + gpus
            if not page.has_more:
                return (usage, True)
            if not page.next_cursor or page.next_cursor in seen_cursors:
                return ({}, False)
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor
    except (_s.StorageError, OSError, _k.ValidationError):
        return ({}, False)


_GATHER_PEER_SCAN_LIMIT: Final[int] = 16
_GATHER_PEER_SCAN_ITERS: dict[tuple[str, str, str], tuple[Path, os.ScandirIterator[str]]] = {}
_GATHER_PEER_SCAN_ITERS_MAX: Final[int] = 256


def _close_peer_gather_scan_iters() -> None:
    """Close and clear all cached peer Gather ``os.scandir`` iterators."""
    for _dir_path, it in list(_GATHER_PEER_SCAN_ITERS.values()):
        try:
            it.close()
        except OSError:
            pass
    _GATHER_PEER_SCAN_ITERS.clear()


def _build_machine_view(ctx: _CallCtx) -> _k.MachineView | None:
    return _build_machine_view_for_machine(ctx, ctx.machine_name, registration_generation=ctx.registration_generation)


def _build_machine_view_for_machine(
    ctx: _CallCtx,
    machine_name: _k.MachineName,
    *,
    registration_generation: _k.Generation | None = None,
) -> _k.MachineView | None:
    snap = ctx.store.reader.read_machine_state(machine_name, "summary")
    decoded = _p.decode_machine_summary_details(machine_name, snap) if isinstance(snap, Mapping) else None
    if decoded is None:
        return None
    if machine_name == ctx.machine_name:
        group_gpu_usage, group_usage_known = (
            _compute_machine_group_gpu_usage(ctx) if decoded.has_reserved else ({}, True)
        )
        snap_gen = registration_generation if registration_generation is not None else ctx.registration_generation
    else:
        group_gpu_usage, group_usage_known = {}, True
        snap_gen = registration_generation
        if snap_gen is None:
            try:
                reg = ctx.store.reader.read_machine_registration(machine_name, ensure_durable=False)
                snap_gen = None if reg is None else reg.registration_generation
            except (_k.FailClosedError, _s.StorageError, OSError):
                snap_gen = None
    return replace(
        decoded.machine_view,
        group_gpu_usage=group_gpu_usage,
        group_usage_known=group_usage_known,
        snapshot_generation=snap_gen,
    )


def _make_queue_engine(ctx: _CallCtx) -> _pj.QueueEngine:
    ready_index = _pj.ReadyIndex(
        ctx.store.layout,
        storage=ctx.durable,
        locks=ctx.store.locks,
        project_store=ctx.store,
    )
    return _pj.QueueEngine(ready_index, reader=ctx.store.reader, storage=ctx.durable, locks=ctx.store.locks)


def _encode_candidates_cursor(continuation: Mapping[str, Any] | None) -> str | None:
    if continuation is None:
        return None
    try:
        raw_bytes = _s.canonical_json_bytes(continuation, max_bytes=_MAX_CURSOR_BYTES, record_type="candidates_cursor")
        return raw_bytes.decode("utf-8")
    except (_s.RecordSizeError, _s.StrictJsonError) as exc:
        raise _k.ValidationError("invalid_continuation_cursor", f"Invalid continuation_cursor: {exc}") from exc


def _decode_candidates_cursor(raw_cursor: str | None) -> Mapping[str, Any] | None:
    if raw_cursor is None:
        return None
    try:
        encoded = raw_cursor.encode("utf-8", errors="strict")
        return _CURSOR_CODEC.decode_object(encoded, max_bytes=_MAX_CURSOR_BYTES, record_type="candidates_cursor")
    except (UnicodeEncodeError, _s.RecordSizeError, _s.StrictJsonError) as exc:
        raise _k.ValidationError("invalid_continuation_cursor", f"Invalid continuation_cursor: {exc}") from exc


def _serialize_release_due(ctx: _CallCtx, rel: _p.ReleaseDueRecord) -> str:
    body = {
        "project_id": ctx.binding_key.project_id.value,
        "task_id": rel.attempt_id.task_id.value,
        "attempt_id": rel.attempt_id.value,
        "acquisition_id": rel.acquisition_id.value,
        "fencing_token": rel.fencing_token.value,
        "effect_id": rel.effect_id,
        "reason": rel.reason,
        "source_tx_id": rel.source_tx_id.value,
        "source_rev": rel.source_rev,
        "payload_digest": rel.payload_digest.value,
        "acked": False,
    }
    return _json_str(body, record_type="release_due")


def _read_settled_digest(ctx: _CallCtx, rel_ref: str) -> str | None:
    if not rel_ref or rel_ref.startswith("/") or ".." in rel_ref.split("/"):
        return None
    target = ctx.store.layout.shared_root / rel_ref
    try:
        raw = ctx.durable.read_bytes_limited(target, max_bytes=_ARCHIVE_DIGEST_MAX_BYTES, record_type="attempt_archive")
    except (_s.SymlinkRejectedError, _s.InvalidFileTypeError, _s.RecordSizeError, OSError):
        return None
    return _s.sha256_bytes(raw)


def _match_release_due(
    releases: tuple[_p.ReleaseDueRecord, ...],
    *,
    requested_attempt_id: _k.AttemptId | None,
    active_attempt_id: _k.AttemptId | None,
) -> _p.ReleaseDueRecord | None:
    target_attempt = requested_attempt_id if requested_attempt_id is not None else active_attempt_id
    if target_attempt is not None:
        return next((rel for rel in releases if rel.attempt_id == target_attempt), None)
    return releases[0] if len(releases) == 1 else None


def _attempt_summary_entries(ctx: _CallCtx, payload: _iso.ObserveScopeStateRequestPayload) -> dict[str, str]:
    now_iso = _k.format_utc_seconds(_utc_now())
    task_id = payload.task_id
    if task_id is None:
        return {"task_missing": "true", "attempt_missing": "true", "observed_at": now_iso}
    tombstone = ctx.store.reader.read_task_tombstone(task_id, ensure_durable=True)
    if tombstone is not None:
        return {
            "task_id": task_id.value,
            "task_tombstone": "true",
            "shared_settled": "true",
            "shared_proof_kind": "task_cleaned_tombstone",
            "shared_proof_ref": f"tombstones/{task_id.value}.json",
            "shared_proof_digest": _s.canonical_json_digest(tombstone.to_dict()),
            "observed_at": now_iso,
        }
    task = ctx.store.reader.read_task(task_id, ensure_durable=True)
    if task is None:
        return {"task_id": task_id.value, "task_missing": "true", "attempt_missing": "true", "observed_at": now_iso}

    cell_store = _p.TaskCellStore(ctx.store.layout, storage=ctx.durable, locks=ctx.store.locks)
    entries: dict[str, str] = {
        "task_id": task.task_id.value,
        "task_phase": task.phase,
        "project_id": ctx.binding_key.project_id.value,
        "shared_settled": str(task.phase in _k.TERMINAL_TASK_PHASES).lower(),
        "terminate_running": str(bool(task.control.terminate_running)).lower(),
        "observed_at": now_iso,
    }
    if task.rev is not None:
        entries["task_rev"] = str(task.rev.value)
    entries["next_attempt_number"] = str(task.next_attempt_number)
    claim, attempt = task.active_claim, task.current_attempt
    matched_active = (
        claim is not None
        and attempt is not None
        and (payload.attempt_id is None or attempt.attempt_id == payload.attempt_id)
    )
    attempt_matches_terminal = task.phase in _k.TERMINAL_TASK_PHASES and (
        payload.attempt_id is None
        or (attempt is not None and attempt.attempt_id == payload.attempt_id)
        or (
            attempt is None
            and (
                task.last_archive_ref is None
                or task.last_archive_ref.attempt_ref.startswith(
                    f"attempts/{task_id.value}/{payload.attempt_id.attempt_number}."
                )
            )
        )
    )
    if matched_active and claim is not None and attempt is not None:
        entries["attempt_id"] = attempt.attempt_id.value
        entries["attempt_status"] = attempt.phase
        entries["authority_mode"] = claim.authority_mode.value
        entries["launch_consumed"] = str(attempt.launch_consumed).lower()
        if attempt.launch_id is not None:
            entries["launch_id"] = attempt.launch_id.value
        entries["runtime_id"] = claim.runtime_id.value
        entries["binding_gen"] = claim.registration_generation.value
        entries["acquisition_id"] = claim.acquisition_id.value
        if attempt.launch_handoff_timeout_seconds is not None:
            entries["launch_handoff_timeout_seconds"] = str(attempt.launch_handoff_timeout_seconds)
        lease = ctx.store.reader.read_task_lease(task_id, claim.fencing_token, ensure_durable=True)
        lease_valid = (
            lease is not None
            and lease.task_id == task_id
            and lease.attempt_id == attempt.attempt_id
            and lease.fencing_token == claim.fencing_token
            and lease.machine_name == claim.machine_name
        )
        if lease_valid and lease is not None:
            lease_policy = ctx.store.reader.read_lease_policy()
            renew_dt = _k.parse_utc_strict(lease.renewed_at) + timedelta(seconds=lease_policy.renew_interval_seconds)
            exp_dt = _k.parse_utc_strict(lease.lease_expires_at)
            entries["lease_expires_at"] = lease.lease_expires_at
            entries["lease_renew_at"] = _k.format_utc_seconds(min(renew_dt, exp_dt))
            if claim.authority_mode is _k.AuthorityMode.BOUNDED_LEASE:
                now_dt = _k.parse_utc_strict(now_iso)
                is_cur = _k.is_bounded_lease_current(exp_dt, lease.clock_error_bound_seconds, now_utc=now_dt)
                entries["lease_expired"] = str(not is_cur).lower()
        elif claim.initial_lease_expires_at is not None:
            entries["lease_expires_at"] = claim.initial_lease_expires_at
            if claim.authority_mode is _k.AuthorityMode.BOUNDED_LEASE:
                now_dt = _k.parse_utc_strict(now_iso)
                entries["lease_expired"] = str(now_dt >= _k.parse_utc_strict(claim.initial_lease_expires_at)).lower()
        if attempt.launch_claimant is not None:
            # Omit flat string fencing_token so DispatchCoordinator._extract_claim_fencing
            # does not reject int-vs-str against winner_claimant.fencing_token.
            entries["winner_claimant"] = _json_str(
                attempt.launch_claimant.to_mapping(),
                record_type="winner_claimant",
            )
        else:
            entries["fencing_token"] = str(claim.fencing_token.value)
    elif payload.attempt_id is not None:
        detached = cell_store.iter_detached_live_attempts(task_id, snapshot=task, ensure_durable=True)
        det = next((item for item in detached if item.attempt_id == payload.attempt_id), None)
        entries["attempt_id"] = payload.attempt_id.value
        if det is not None:
            entries["superseded"] = "true"
            entries["supersede_tx_id"] = det.superseded_tx_id.value
            entries["acquisition_id"] = det.acquisition_id.value
            entries["fencing_token"] = str(det.fencing_token.value)
            if det.settled_ref is not None:
                entries["shared_settled"] = "true"
                entries["shared_outcome"] = "historical_terminal"
                entries["shared_proof_kind"] = "historical_terminal"
                entries["shared_proof_ref"] = det.settled_ref
                settled_dig = _read_settled_digest(ctx, det.settled_ref)
                if settled_dig is not None:
                    entries["shared_proof_digest"] = settled_dig
            else:
                entries["shared_settled"] = "false"
        else:
            term_rec = ctx.store.reader.find_terminal_decision_for_attempt(
                task.task_id, payload.attempt_id, snapshot=task, ensure_durable=True
            )
            if term_rec is not None:
                is_unconsumed = term_rec.op_kind in ("close_unconsumed", "expire_prelaunch") or (
                    term_rec.op_kind == "supersede" and term_rec.summary.get("launch_was_unconsumed") is True
                )
                entries["shared_settled"] = "true"
                entries["shared_outcome"] = str(
                    term_rec.summary.get(
                        "terminal_phase",
                        term_rec.summary.get("phase", term_rec.summary.get("target_phase", "historical_terminal")),
                    )
                )
                entries["shared_proof_kind"] = "unconsumed_closed" if is_unconsumed else "terminal_attempt"
                if is_unconsumed:
                    entries["launch_consumed"] = "false"
                raw_token = term_rec.summary.get("fencing_token")
                if type(raw_token) is int:
                    entries["fencing_token"] = str(raw_token)
                raw_ref = term_rec.summary.get("final_archive_ref") or term_rec.summary.get("archive_attempt_ref")
                if type(raw_ref) is str:
                    entries["shared_proof_ref"] = raw_ref
                    raw_dig = term_rec.summary.get("archive_digest")
                    if type(raw_dig) is str:
                        entries["shared_proof_digest"] = raw_dig
                    else:
                        settled_dig = _read_settled_digest(ctx, raw_ref)
                        if settled_dig is not None:
                            entries["shared_proof_digest"] = settled_dig
                elif task.last_archive_ref is not None and task.last_archive_ref.attempt_ref.startswith(
                    f"attempts/{task_id.value}/{payload.attempt_id.attempt_number}."
                ):
                    entries["shared_proof_ref"] = task.last_archive_ref.attempt_ref
                    entries["shared_proof_digest"] = task.last_archive_ref.digest.value
            elif attempt_matches_terminal:
                entries["shared_outcome"] = task.phase
            else:
                entries["attempt_missing"] = "true"

    if attempt_matches_terminal and "shared_proof_kind" not in entries and "superseded" not in entries:
        entries["shared_settled"] = "true"
        entries["shared_outcome"] = task.phase
        entries["shared_proof_kind"] = "terminal_attempt"
        if task.last_archive_ref is not None:
            entries["shared_proof_ref"] = task.last_archive_ref.attempt_ref
            entries["shared_proof_digest"] = task.last_archive_ref.digest.value
        else:
            rev_num = 0 if task.rev is None else task.rev.value
            entries["shared_proof_ref"] = f"tasks/{task_id.value}/v{rev_num}.json"
            entries["shared_proof_digest"] = _s.canonical_json_digest(task.to_payload())

    releases = cell_store.iter_pending_releases(task_id, snapshot=task, ensure_durable=True)
    matched_release = _match_release_due(
        releases,
        requested_attempt_id=payload.attempt_id,
        active_attempt_id=None if attempt is None else attempt.attempt_id,
    )
    if matched_release is not None:
        entries["release_due"] = _serialize_release_due(ctx, matched_release)
        if not matched_active and "shared_proof_kind" not in entries and "superseded" not in entries:
            entries["shared_settled"] = "true"
            entries["shared_outcome"] = matched_release.reason
            entries["shared_proof_kind"] = "unconsumed_closed"
            entries["shared_proof_ref"] = f"tasks/{task_id.value}/releases/{matched_release.effect_id}"
            entries["shared_proof_digest"] = _s.canonical_json_digest(matched_release.to_dict())
            entries.pop("attempt_missing", None)
    return entries


def _convert_cleanup_acks(
    ctx: _CallCtx,
    payload: _iso.AdvanceObligationStepRequestPayload,
    record: _p.ObligationRecord | None,
) -> tuple[_pj.LocalCleanupAckEvidence, ...]:
    if not payload.completed_local_cleanup_acks:
        return ()
    if payload.obligation_id is None or record is None:
        raise _k.ValidationError("cleanup_ack_obligation_not_found", "acks require an existing obligation_id.")
    task_id = _k.TaskId(record.payload["task_id"])
    raw_rev = record.payload.get("cleanup_revision", record.payload.get("final_task_rev", 0))
    cleanup_rev = _k.Revision(_k.require_strict_int(raw_rev, "cleanup_revision", min_value=0))
    expected_map = record.payload.get("expected_attempt_ids_by_machine", {})
    raw_expected = expected_map.get(ctx.machine_name.value, ()) if isinstance(expected_map, Mapping) else ()
    expected_attempts = tuple(_k.AttemptId.parse(str(item)) for item in raw_expected)
    converted: list[_pj.LocalCleanupAckEvidence] = []
    for wire_ack in payload.completed_local_cleanup_acks:
        if not isinstance(wire_ack, _iso.LocalCleanupAckEvidence):
            raise _k.ValidationError("invalid_cleanup_ack_evidence", "Expected wire LocalCleanupAckEvidence.")
        converted.append(
            _pj.LocalCleanupAckEvidence.from_wire_fields(
                obligation_id=payload.obligation_id,
                task_id=task_id,
                cleanup_revision=cleanup_rev,
                machine_name=ctx.machine_name,
                proof_kind=wire_ack.proof_kind,
                receipt_id=wire_ack.receipt_id,
                receipt_digest=wire_ack.receipt_digest,
                cleaned_acquisition_ids=wire_ack.cleaned_acquisition_ids,
                verified_attempt_ids=wire_ack.verified_attempt_ids,
                completed_at=wire_ack.completed_at,
                expected_attempt_ids=expected_attempts,
            )
        )
    return tuple(converted)


def _tombstone_ack_settled(
    entry: object,
    *,
    proof_kind: str,
    receipt_id: str,
    receipt_digest: str,
    verified_attempt_ids: tuple[str, ...],
) -> bool:
    from ..project.cleanup import is_valid_waiver_acknowledgement

    if not isinstance(entry, Mapping):
        return False
    if is_valid_waiver_acknowledgement(entry):
        return True
    if entry.get("waived") is True:
        return False
    got_attempts = entry.get("verified_attempt_ids")
    if not isinstance(got_attempts, (list, tuple)):
        return False
    return (
        entry.get("proof_kind"),
        entry.get("receipt_id"),
        entry.get("receipt_digest"),
        tuple(sorted(str(item) for item in got_attempts)),
    ) == (proof_kind, receipt_id, receipt_digest, verified_attempt_ids)


def _cleanup_task_hint(raw: str | None) -> _k.TaskId | None:
    if not raw:
        return None
    try:
        doc = _s.decode_strict_json(raw.encode("utf-8"), max_bytes=4096, record_type="cleanup_continuation")
        if isinstance(doc, Mapping) and doc.get("cleanup_task_id"):
            return _k.TaskId(doc["cleanup_task_id"])
    except (_s.StrictJsonError, UnicodeError, ValueError, _k.ValidationError):
        pass
    return None


def _wire_acks_settled_by_tombstone(
    ctx: _CallCtx,
    obligation_id: _k.OperationId,
    wire_acks: tuple[_iso.LocalCleanupAckEvidence, ...],
    *,
    budget: _k.WorkBudget,
    generation: _k.Generation | None,
    outbox_continuation: str | None = None,
) -> tuple[Literal["settled", "budget_exhausted", "not_found"], str | None]:
    ids = {aid.task_id for ack in wire_acks for aid in ack.verified_attempt_ids}
    if not wire_acks or len(ids) > 1:
        return "not_found", None
    task_id = next(iter(ids), None) or _cleanup_task_hint(outbox_continuation)
    if task_id is None:
        # Retirement is durable before item GC. The archive locates the task, never proves settlement.
        res = budget.reserve(max_operations=1)
        if res is None:
            return "budget_exhausted", outbox_continuation
        with res:
            archive = ctx.store.reader.read_retired_obligation(obligation_id, generation=generation or 1)
            res.commit(actual_operations=1)
        budget.consume_item()
        if archive is None or archive.get("obligation_kind") != "task_cleanup" or archive.get("state") != "COMPLETED":
            return "not_found", None
        task_id = _k.TaskId(archive["target_id"])
    res = budget.reserve(max_operations=1)
    if res is None:
        return "budget_exhausted", _s.canonical_json_bytes({"cleanup_task_id": task_id.value}).decode("utf-8")
    try:
        tombstone = ctx.store.reader.read_task_tombstone(task_id, ensure_durable=True)
    finally:
        budget.commit(res, actual_operations=1)
    budget.consume_item()
    if tombstone is None or tombstone.cleanup_obligation_id != obligation_id:
        return "not_found", None
    entry = tombstone.acknowledgements.get(ctx.machine_name.value)
    if all(
        _tombstone_ack_settled(
            entry,
            proof_kind=wire_ack.proof_kind,
            receipt_id=wire_ack.receipt_id,
            receipt_digest=wire_ack.receipt_digest.value,
            verified_attempt_ids=tuple(sorted(item.value for item in wire_ack.verified_attempt_ids)),
        )
        for wire_ack in wire_acks
    ):
        return "settled", None
    return "not_found", None


def _acks_durably_persisted(
    ctx: _CallCtx,
    obligation_id: _k.OperationId,
    acks: tuple[_pj.LocalCleanupAckEvidence, ...],
    *,
    expected_generation: _k.Generation | None = None,
) -> bool:
    from ..project.cleanup import is_valid_waiver_acknowledgement
    from ..project.obligations import TERMINAL_OBLIGATION_STATES

    latest = ctx.store.reader.read_obligation_item(obligation_id, ensure_durable=True)
    if latest is None:
        # If the cleanup obligation was already GC'd after completion, verify matching tombstone settlement.
        for ack in acks:
            tombstone = ctx.store.reader.read_task_tombstone(ack.task_id, ensure_durable=True)
            if (
                tombstone is None
                or tombstone.cleanup_obligation_id != obligation_id
                or tombstone.final_task_rev != ack.cleanup_revision
                or not _tombstone_ack_settled(
                    tombstone.acknowledgements.get(ack.machine_name.value),
                    proof_kind=ack.proof_kind,
                    receipt_id=ack.receipt_id,
                    receipt_digest=ack.receipt_digest.value,
                    verified_attempt_ids=tuple(sorted(item.value for item in ack.verified_attempt_ids)),
                )
            ):
                return False
        return True
    if expected_generation is not None and latest.generation != expected_generation:
        return False
    if latest.obligation_kind != "task_cleanup":
        return False
    # Align with CleanupService.record_cleanup_ack: reject INTERVENTION/SUPERSEDED/CANCELLED terminal states.
    if latest.state in TERMINAL_OBLIGATION_STATES and latest.state != "COMPLETED":
        return False
    stored_rev = latest.payload.get("cleanup_revision", latest.payload.get("final_task_rev", 0))
    stored_acks = latest.payload.get("acknowledgements", {})
    if not isinstance(stored_acks, Mapping):
        return False
    for ack in acks:
        if latest.target_id != ack.task_id.value:
            return False
        if type(stored_rev) is not int or stored_rev != ack.cleanup_revision.value:
            return False
        entry = stored_acks.get(ack.machine_name.value)
        if not isinstance(entry, Mapping):
            return False
        if is_valid_waiver_acknowledgement(entry):
            continue
        if entry.get("waived") is True:
            return False
        got_attempts = entry.get("verified_attempt_ids")
        if not isinstance(got_attempts, (list, tuple)):
            return False
        want_sig = (
            ack.machine_name.value,
            ack.proof_kind,
            ack.receipt_id,
            ack.receipt_digest.value,
            tuple(sorted(attempt.value for attempt in ack.verified_attempt_ids)),
        )
        got_sig = (
            ack.machine_name.value,
            entry.get("proof_kind"),
            entry.get("receipt_id"),
            entry.get("receipt_digest"),
            tuple(sorted(str(item) for item in got_attempts)),
        )
        if got_sig != want_sig:
            return False
        if "cleaned_acquisition_ids" in entry:
            got_acqs = entry.get("cleaned_acquisition_ids")
            if not isinstance(got_acqs, (list, tuple)):
                return False
            if tuple(sorted(str(item) for item in got_acqs)) != tuple(
                sorted(acq.value for acq in ack.cleaned_acquisition_ids)
            ):
                return False
    return True


# ---------------------------------------------------------------------------
# 12 Orthogonal OperationKind Handlers
# ---------------------------------------------------------------------------


def _handle_registration(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.ValidateAndRenewRegistrationRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.ValidateAndRenewRegistrationResponsePayload]:
    payload = envelope.payload
    reg_gen = payload.expected_registration_gen or ctx.registration_generation
    if payload.action == "renew" and payload.expected_revision is not None:
        current = ctx.store.reader.read_machine_registration(payload.machine_name)
        if current is not None and current.rev.value != payload.expected_revision.value:
            reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=reason,
                payload=_iso.ValidateAndRenewRegistrationResponsePayload(
                    action=payload.action,
                    machine_name=payload.machine_name,
                    registration_gen=current.registration_generation,
                    registration_revision=current.rev,
                    eligible=False,
                    lease_expires_at=current.lease_expires_at,
                    reason=reason,
                ),
            )
    lease_ttl = float(ctx.store.reader.read_lease_policy().ttl_seconds) if payload.action == "renew" else None
    exp_rev = (
        None
        if (payload.action != "renew" or payload.expected_revision is None)
        else _k.ExpectedRevision(payload.expected_revision)
    )
    renew_req = _p.RegistrationRenewRequest(
        machine_name=payload.machine_name,
        runtime_id=envelope.runtime_id,
        registration_generation=reg_gen,
        validate_only=(payload.action == "validate"),
        lease_ttl_seconds=lease_ttl,
        expected_revision=exp_rev,
    )
    try:
        outcome = ctx.store.validate_and_renew_registration(
            renew_req,
            budget=_budget,
            actor=ctx.actor,
            fence=ctx.mutation_fence,
        )
    except _k.ConflictError as exc:
        if exc.code != "registration_cas_lost":
            raise
        reason = exc.reason or _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
        current = ctx.store.reader.read_machine_registration(payload.machine_name)
        return _iso.HandlerResult(
            effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
            reason=reason,
            payload=_iso.ValidateAndRenewRegistrationResponsePayload(
                action=payload.action,
                machine_name=payload.machine_name,
                registration_gen=reg_gen if current is None else current.registration_generation,
                registration_revision=_k.Revision(0) if current is None else current.rev,
                eligible=False,
                lease_expires_at=None if current is None else current.lease_expires_at,
                reason=reason,
            ),
        )
    record = outcome.record
    effect = (
        _k.EffectStatus.COMMITTED
        if (payload.action == "renew" and outcome.status == "renewed")
        else _k.EffectStatus.PROVEN_NO_EFFECT
    )
    return _iso.HandlerResult(
        effect_status=effect,
        reason=outcome.reason,
        payload=_iso.ValidateAndRenewRegistrationResponsePayload(
            action=payload.action,
            machine_name=payload.machine_name,
            registration_gen=reg_gen if record is None else record.registration_generation,
            registration_revision=_k.Revision(0) if record is None else record.rev,
            eligible=(outcome.status in ("valid", "renewed")),
            lease_expires_at=None if record is None else record.lease_expires_at,
            reason=outcome.reason,
        ),
    )


def _handle_machine_snapshot(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.PublishMachineSnapshotRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.PublishMachineSnapshotResponsePayload]:
    payload = envelope.payload
    snapshot_body = {
        "instance_id": payload.instance_id.value,
        "snapshot_seq": payload.snapshot_seq.value,
        "stop_snapshot": payload.stop_snapshot,
        "observed_at": payload.observed_at,
        "updated_at": payload.observed_at,
        "usable_gpu_count": payload.usable_gpu_count,
        "usable_gpus": payload.usable_gpu_count,
        "free_gpu_count": payload.free_gpu_count,
        "usable_cpu_count": payload.usable_cpu_count,
        "free_cpu_count": payload.free_cpu_count,
        "free_cpus": payload.free_cpu_count,
        "drain_active": payload.drain_active,
        "visible_gpus": list(payload.visible_gpu_ids),
        "visible_gpu_ids": list(payload.visible_gpu_ids),
        "reserved_gpu_ids": list(payload.reserved_gpu_ids),
        "free_gpu_ids": list(payload.free_gpu_ids),
        "draining_gpu_ids": list(payload.draining_gpu_ids),
        "external_busy_gpu_ids": list(payload.external_busy_gpu_ids),
        "external_vram_policy": payload.external_vram_policy,
        "gpu_policy_revision": (None if payload.gpu_policy_revision is None else payload.gpu_policy_revision.value),
        "gpu_policy_source": payload.gpu_policy_source,
        "gpu_discovery_status": payload.gpu_discovery_status,
    }
    outcome = ctx.store.publish_machine_snapshot(
        _p.MachineSnapshotRequest(
            machine_name=payload.machine_name,
            runtime_id=envelope.runtime_id,
            registration_generation=ctx.registration_generation,
            section="summary",
            payload=snapshot_body,
            updated_at=payload.observed_at,
        ),
        actor=ctx.actor,
        fence=ctx.mutation_fence,
    )
    if not outcome.published:
        return _iso.HandlerResult(effect_status=_k.EffectStatus.PROVEN_NO_EFFECT, reason=outcome.reason)
    return _iso.HandlerResult(
        effect_status=_k.EffectStatus.COMMITTED,
        payload=_iso.PublishMachineSnapshotResponsePayload(
            machine_name=payload.machine_name,
            accepted_snapshot_seq=payload.snapshot_seq,
            superseded=False,
            published_at=payload.observed_at,
        ),
    )


def _read_outbox_revision_bounded(ctx: _CallCtx) -> int | None:
    """Single bounded non-durable read of the obligation outbox revision header."""
    try:
        layout = getattr(ctx.store, "layout", None)
        if layout is not None:
            pending_sync = layout.obligation_outbox_dir / _p.OBLIGATION_PENDING_SYNC_FILENAME
            if pending_sync.exists():
                return None
        return ctx.store.reader.read_obligation_outbox(ensure_durable=False).rev.value
    except (_k.FailClosedError, _s.StorageError, OSError):
        return None


def _is_peer_machine_inactive(ctx: _CallCtx, machine_name: _k.MachineName) -> bool:
    if machine_name == ctx.machine_name:
        return False
    try:
        reg = ctx.store.reader.read_machine_registration(machine_name, ensure_durable=False)
    except (AttributeError, _k.FailClosedError, _s.StorageError, OSError):
        return False
    return reg is not None and reg.status in {"retired", "superseded"}


def _iter_peer_gather_machines_bounded(
    ctx: _CallCtx,
    *,
    purpose: str = "discover",
    limit: int = _GATHER_PEER_SCAN_LIMIT,
) -> Iterator[_k.MachineName]:
    """Lazily yield peer machine names using a resumable ``os.scandir`` iterator.

    Advances at most ``limit`` raw directory entries per call (strict O(limit) per turn)
    so an early caller return pauses the iterator at that peer rather than discarding the
    remainder of the batch. Evicts only the single oldest cached iterator at capacity.
    """
    layout = getattr(ctx.store, "layout", None)
    gathers_dir = None if layout is None else getattr(layout, "gathers_dir", None)
    if gathers_dir is None or limit <= 0:
        return
    binding_key = getattr(ctx, "binding_key", None)
    proj_key = "" if binding_key is None else binding_key.project_id.value
    cursor_key = (proj_key, ctx.machine_name.value, purpose)

    def _drop_iter(key: tuple[str, str, str]) -> None:
        old = _GATHER_PEER_SCAN_ITERS.pop(key, None)
        if old is not None:
            try:
                old[1].close()
            except OSError:
                pass

    cached = _GATHER_PEER_SCAN_ITERS.get(cursor_key)
    if cached is not None and cached[0] != gathers_dir:
        _drop_iter(cursor_key)
        cached = None
    if cached is None:
        try:
            if gathers_dir.is_symlink() or not gathers_dir.is_dir():
                return
            if len(_GATHER_PEER_SCAN_ITERS) >= _GATHER_PEER_SCAN_ITERS_MAX:
                _drop_iter(next(iter(_GATHER_PEER_SCAN_ITERS)))
            it = os.scandir(gathers_dir)
        except OSError:
            return
        cached = (gathers_dir, it)
        _GATHER_PEER_SCAN_ITERS[cursor_key] = cached
    else:
        it = cached[1]
        # Refresh insertion order for LRU eviction.
        _GATHER_PEER_SCAN_ITERS[cursor_key] = _GATHER_PEER_SCAN_ITERS.pop(cursor_key)

    exhausted = False
    try:
        for _ in range(limit):
            entry = next(it, None)
            if entry is None:
                exhausted = True
                break
            name = entry.name
            if name == ctx.machine_name.value:
                continue
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                continue
            try:
                yield _k.MachineName(name)
            except _k.ValidationError:
                continue
    except OSError:
        _drop_iter(cursor_key)
        return
    if exhausted:
        _drop_iter(cursor_key)


def _discover_gather_maintenance_for_machine(
    ctx: _CallCtx,
    machine_name: _k.MachineName,
    machine_view: _k.MachineView | None,
) -> _k.TaskId | None:
    try:
        slot = ctx.store.reader.read_gather_slot(machine_name, ensure_durable=False)
    except (_k.FailClosedError, _s.StorageError, OSError):
        return None
    if slot is None or slot.phase == "IDLE":
        return None
    if slot.phase == "ARMING":
        ref = slot.arming_new_target
        return None if ref is None else ref.task_id
    if slot.phase == "ACTIVE":
        ref = slot.active_target
        if ref is None:
            return None
        try:
            reg = ctx.store.reader.read_machine_registration(machine_name, ensure_durable=False)
        except (AttributeError, _k.FailClosedError, _s.StorageError, OSError):
            reg = None
        if reg is not None:
            if machine_name != ctx.machine_name and reg.status in {"retired", "superseded"}:
                return ref.task_id
            if slot.registration_generation is not None and reg.registration_generation != slot.registration_generation:
                return ref.task_id
        effective_view = (
            machine_view if machine_name == ctx.machine_name else _build_machine_view_for_machine(ctx, machine_name)
        )
        if effective_view is None:
            return None
        try:
            decision = _ready_inspect.eval_gather_slot(
                slot,
                machine_name,
                effective_view,
                getattr(effective_view, "group_gpu_usage", {}),
                ctx.store.reader,
            )
        except (_k.FailClosedError, _s.StorageError, OSError):
            return None
        if decision is not None and decision.state is _k.GatherPolicyState.PERMANENTLY_INFEASIBLE:
            return ref.task_id
    return None


def _discover_gather_maintenance_task_id(
    ctx: _CallCtx,
    machine_view: _k.MachineView | None,
) -> _k.TaskId | None:
    """Bounded read-only discovery of interrupted ARMING or infeasible ACTIVE Gather slots.

    Checks ``ctx.machine_name`` first, then scans a bounded rotating slice of peer Gather
    slot directories using each peer's own MachineView and registration status (G-18).
    """
    local_hit = _discover_gather_maintenance_for_machine(ctx, ctx.machine_name, machine_view)
    if local_hit is not None:
        return local_hit
    for peer_machine in _iter_peer_gather_machines_bounded(ctx):
        hit = _discover_gather_maintenance_for_machine(ctx, peer_machine, None)
        if hit is not None:
            return hit
    return None


def _handle_observe_scope(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.ObserveScopeStateRequestPayload],
    budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.ObserveScopeStateResponsePayload]:
    payload = envelope.payload
    kind = payload.scope_kind
    no_eff = _k.EffectStatus.PROVEN_NO_EFFECT
    if kind == "attempt":
        if payload.task_id is None and len(payload.scope_keys) == 1 and payload.scope_keys[0].startswith("group:"):
            raw_group = payload.scope_keys[0][6:]
            try:
                group_name = _k.GroupName(raw_group)
            except _k.ValidationError:
                return _iso.HandlerResult(
                    effect_status=no_eff,
                    reason=None,
                    payload=_iso.ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=_k.ProofVerdict.UNVERIFIED,
                        summary_entries={"group_name": raw_group, "coverage_state": "unverified"},
                    ),
                )
            if payload.continuation_cursor is not None and payload.expected_vector_digest is None:
                return _iso.HandlerResult(
                    effect_status=no_eff,
                    reason=None,
                    payload=_iso.ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=_k.ProofVerdict.UNVERIFIED,
                        summary_entries={"group_name": group_name.value, "coverage_state": "unverified"},
                    ),
                )
            obs_index = _pj.ObservationIndex(
                ctx.store.layout,
                project_id=ctx.binding_key.project_id,
                storage=ctx.durable,
                locks=ctx.store.locks,
                reader=ctx.store.reader,
            )
            obs_store = _pj.ObservationQueryStore(
                obs_index,
                reader=ctx.store.reader,
                storage=ctx.durable,
                locks=ctx.store.locks,
            )
            effective_max_entries = min(payload.max_entries or 500, 512)
            page = obs_store.list_group_members(
                group=group_name.value,
                page_size=effective_max_entries,
                cursor=payload.continuation_cursor,
                expected_vector_digest=payload.expected_vector_digest,
                allow_short_page=True,
                budget=budget,
            )
            if page.coverage.state is not _pj.CoverageState.VERIFIED:
                return _iso.HandlerResult(
                    effect_status=no_eff,
                    reason=page.coverage.reason,
                    payload=_iso.ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=page.coverage.verdict,
                        more=(page.coverage.state is _pj.CoverageState.INCOMPLETE),
                        task_states=(),
                        summary_entries={"group_name": group_name.value, "coverage_state": page.coverage.state.value},
                    ),
                )
            if (
                page.proof_digest is None
                or (
                    page.has_more
                    and (not page.next_cursor or page.next_cursor == payload.continuation_cursor or not page.items)
                )
                or (not page.has_more and page.next_cursor is not None)
            ):
                return _iso.HandlerResult(
                    effect_status=no_eff,
                    reason=None,
                    payload=_iso.ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=_k.ProofVerdict.UNVERIFIED,
                        task_states=(),
                        summary_entries={"group_name": group_name.value, "coverage_state": "unverified"},
                    ),
                )
            return _iso.HandlerResult(
                effect_status=no_eff,
                reason=None,
                payload=_iso.ObserveScopeStateResponsePayload(
                    scope_kind="attempt",
                    verdict=_k.ProofVerdict.VERIFIED,
                    scope_vector_digest=page.proof_digest,
                    continuation_cursor=page.next_cursor,
                    more=page.has_more,
                    task_states=tuple(_iso.ObservedTaskState(_k.TaskId(r.task_id), r.phase) for r in page.items),  # type: ignore[arg-type]
                    summary_entries={"group_name": group_name.value, "coverage_state": "verified"},
                ),
            )
        return _iso.HandlerResult(
            effect_status=no_eff,
            payload=_iso.ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=_k.ProofVerdict.VERIFIED,
                summary_entries=_attempt_summary_entries(ctx, payload),
            ),
        )
    if kind == "scope_fence":
        continuation = _decode_candidates_cursor(payload.continuation_cursor)
        scope_keys = (
            tuple(_k.ScopeKey(raw) for raw in payload.scope_keys) if payload.scope_keys else _DEFAULT_READY_SCOPES
        )
        verifier = _pj.CoverageVerifier(
            ctx.store.layout,
            project_id=ctx.binding_key.project_id,
            reader=ctx.store.reader,
            storage=ctx.durable,
            locks=ctx.store.locks.hierarchy,
        )
        _status, vector, _dirty = verifier.capture_vector("ready", scope_keys, include_catalog=True)
        if vector is None:
            return _iso.HandlerResult(
                effect_status=no_eff,
                payload=_iso.ObserveScopeStateResponsePayload(
                    scope_kind="scope_fence",
                    verdict=_k.ProofVerdict.UNVERIFIED,
                    summary_entries=_EMPTY_SUMMARY,
                ),
            )
        final = verifier.finalize_proof(vector)
        entries = vector.all_entries()
        catalog_digest = (
            final.proof.proof_digest
            if final.proof is not None
            else _k.Digest(_s.canonical_json_digest({entry.scope_key.value: entry.rev for entry in entries}))
        )
        digest = catalog_digest
        verdict = final.verdict
        next_cursor: str | None = None
        more = False
        has_demand: bool | None = None
        quiescent: bool | None = None
        machine_view = _build_machine_view(ctx) if final.verdict is _k.ProofVerdict.VERIFIED else None
        if machine_view is not None:
            probe = _make_queue_engine(ctx).probe_quiescence(
                machine_view,
                mode="normal",
                continuation=continuation,
                max_task_hydrations=budget.policy.items_limit,
                max_page_reads=budget.policy.operations_limit,
                budget=budget,
            )
            next_cont = getattr(probe, "next_continuation", None)
            if next_cont is not None:
                verdict = _k.ProofVerdict.INCOMPLETE
                next_cursor = _encode_candidates_cursor(next_cont)
                more = True
            elif probe.coverage is not None and probe.coverage.state is _pj.CoverageState.VERIFIED:
                has_demand = probe.has_primary_demand
                quiescent = probe.quiescent
                if probe.coverage_proof is not None:
                    digest = probe.coverage_proof.proof_digest
        gather_maint_task_id = _discover_gather_maintenance_task_id(ctx, machine_view)
        if (
            continuation is not None
            and payload.expected_vector_digest is not None
            and catalog_digest != payload.expected_vector_digest
        ):
            return _iso.HandlerResult(
                effect_status=no_eff,
                reason=_k.ReasonRef("ready", "stale_scope_vector"),
                payload=_iso.ObserveScopeStateResponsePayload(
                    scope_kind="scope_fence",
                    verdict=_k.ProofVerdict.UNVERIFIED,
                    scope_vector_digest=None,
                    has_demand=None,
                    quiescent=None,
                    continuation_cursor=None,
                    more=False,
                    summary_entries={entry.scope_key.value: str(entry.rev) for entry in entries},
                    outbox_revision=_read_outbox_revision_bounded(ctx),
                    gather_maintenance_task_id=gather_maint_task_id,
                ),
            )
        return _iso.HandlerResult(
            effect_status=no_eff,
            reason=final.envelope.reason,
            payload=_iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=verdict,
                scope_vector_digest=digest,
                has_demand=has_demand,
                quiescent=quiescent,
                continuation_cursor=next_cursor,
                more=more,
                summary_entries={entry.scope_key.value: str(entry.rev) for entry in entries},
                outbox_revision=_read_outbox_revision_bounded(ctx),
                gather_maintenance_task_id=gather_maint_task_id,
            ),
        )
    if kind == "drain_status":
        tail = ctx.store.confirm_outbox_tail(
            now_utc=_utc_now(),
            checked_slot=None,
            local_machine_name=ctx.machine_name,
        )
        clear = (not tail.more) and (not tail.idle_blocking)
        return _iso.HandlerResult(
            effect_status=no_eff,
            reason=tail.reason,
            payload=_iso.ObserveScopeStateResponsePayload(
                scope_kind="drain_status",
                verdict=_k.ProofVerdict.VERIFIED,
                has_demand=(not clear),
                quiescent=clear,
                summary_entries={
                    "more": str(tail.more).lower(),
                    "idle_blocking": str(tail.idle_blocking).lower(),
                    "active_slot_count": str(tail.active_slot_count),
                    "deferred_count": str(tail.deferred_count),
                },
                outbox_revision=tail.outbox_rev.value,
            ),
        )

    continuation = _decode_candidates_cursor(payload.continuation_cursor)
    machine_view = _build_machine_view(ctx)
    gather_maint_task_id = _discover_gather_maintenance_task_id(ctx, machine_view)
    if machine_view is None:
        return _iso.HandlerResult(
            effect_status=no_eff,
            payload=_iso.ObserveScopeStateResponsePayload(
                scope_kind=kind,
                verdict=_k.ProofVerdict.UNVERIFIED,
                outbox_revision=_read_outbox_revision_bounded(ctx),
                gather_maintenance_task_id=gather_maint_task_id,
            ),
        )
    engine = _make_queue_engine(ctx)
    if kind == "primary_demand":
        lane: Literal["gpu", "cpu"] = "cpu" if "cpu" in payload.scope_keys else "gpu"
        free_cap = machine_view.unreserved_cpu_capacity if lane == "cpu" else machine_view.unreserved_gpu_capacity
        demand = engine.probe_primary_demand(
            machine_view,
            free_cap,
            lane,
            continuation=continuation,
            max_task_hydrations=budget.policy.items_limit,
            max_page_reads=budget.policy.operations_limit,
            budget=budget,
        )
        next_cont = getattr(demand, "next_continuation", None)
        if next_cont is not None:
            return _iso.HandlerResult(
                effect_status=no_eff,
                reason=demand.reason,
                payload=_iso.ObserveScopeStateResponsePayload(
                    scope_kind="primary_demand",
                    verdict=_k.ProofVerdict.INCOMPLETE,
                    scope_vector_digest=None if demand.coverage_proof is None else demand.coverage_proof.proof_digest,
                    has_demand=None,
                    quiescent=None,
                    continuation_cursor=_encode_candidates_cursor(next_cont),
                    more=True,
                    min_aggregation_needed=None if demand.witness is None else demand.witness.min_aggregation_needed,
                    outbox_revision=_read_outbox_revision_bounded(ctx),
                    sampled_free_gpu_count=machine_view.unreserved_gpu_capacity,
                    sampled_free_cpu_count=machine_view.unreserved_cpu_capacity,
                    gather_maintenance_task_id=gather_maint_task_id,
                ),
            )
        has_demand = (
            True
            if demand.state is _k.PrimaryDemandState.PRIMARY_DEMAND
            else (False if demand.state is _k.PrimaryDemandState.NO_PRIMARY_DEMAND else None)
        )
        min_agg = None if demand.witness is None else demand.witness.min_aggregation_needed
        return _iso.HandlerResult(
            effect_status=no_eff,
            reason=demand.reason,
            payload=_iso.ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=_k.ProofVerdict.VERIFIED if demand.coverage_proof is not None else _k.ProofVerdict.UNVERIFIED,
                scope_vector_digest=None if demand.coverage_proof is None else demand.coverage_proof.proof_digest,
                has_demand=has_demand,
                quiescent=None,
                min_aggregation_needed=min_agg,
                outbox_revision=_read_outbox_revision_bounded(ctx),
                sampled_free_gpu_count=machine_view.unreserved_gpu_capacity,
                sampled_free_cpu_count=machine_view.unreserved_cpu_capacity,
                gather_maintenance_task_id=gather_maint_task_id,
            ),
        )
    probe = engine.probe_quiescence(
        machine_view,
        mode="normal",
        continuation=continuation,
        max_task_hydrations=budget.policy.items_limit,
        max_page_reads=budget.policy.operations_limit,
        budget=budget,
    )
    next_cont = getattr(probe, "next_continuation", None)
    if next_cont is not None:
        return _iso.HandlerResult(
            effect_status=no_eff,
            reason=probe.reason,
            payload=_iso.ObserveScopeStateResponsePayload(
                scope_kind="quiescence",
                verdict=_k.ProofVerdict.INCOMPLETE,
                scope_vector_digest=None if probe.coverage_proof is None else probe.coverage_proof.proof_digest,
                has_demand=None,
                quiescent=None,
                continuation_cursor=_encode_candidates_cursor(next_cont),
                more=True,
                outbox_revision=_read_outbox_revision_bounded(ctx),
                sampled_free_gpu_count=machine_view.unreserved_gpu_capacity,
                sampled_free_cpu_count=machine_view.unreserved_cpu_capacity,
                gather_maintenance_task_id=gather_maint_task_id,
            ),
        )
    verified = bool(probe.coverage is not None and probe.coverage.state is _pj.CoverageState.VERIFIED)
    return _iso.HandlerResult(
        effect_status=no_eff,
        reason=probe.reason,
        payload=_iso.ObserveScopeStateResponsePayload(
            scope_kind="quiescence",
            verdict=_k.ProofVerdict.VERIFIED if verified else _k.ProofVerdict.UNVERIFIED,
            scope_vector_digest=None if probe.coverage_proof is None else probe.coverage_proof.proof_digest,
            has_demand=probe.has_primary_demand,
            quiescent=probe.quiescent,
            outbox_revision=_read_outbox_revision_bounded(ctx),
            sampled_free_gpu_count=machine_view.unreserved_gpu_capacity,
            sampled_free_cpu_count=machine_view.unreserved_cpu_capacity,
            gather_maintenance_task_id=gather_maint_task_id,
        ),
    )


def _handle_observe_candidates(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.ObserveCandidatesRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.ObserveCandidatesResponsePayload]:
    payload = envelope.payload
    no_eff = _k.EffectStatus.PROVEN_NO_EFFECT
    continuation = _decode_candidates_cursor(payload.continuation_cursor)
    machine_view = _build_machine_view(ctx)
    if machine_view is None:
        return _iso.HandlerResult(
            effect_status=no_eff,
            payload=_iso.ObserveCandidatesResponsePayload(
                round_id=payload.round_id,
                verdict=_k.ProofVerdict.UNVERIFIED,
            ),
        )
    free_cap = machine_view.unreserved_cpu_capacity if payload.lane == "cpu" else machine_view.unreserved_gpu_capacity
    result = _make_queue_engine(ctx).select_next(
        _k.SelectionContext(
            machine_name=ctx.machine_name,
            lane=_k.Lane(payload.lane),
            admission_role=_k.AdmissionRole(payload.admission_role),
            binding_generation=ctx.registration_generation,
            free_capacity=free_cap,
            group_gpu_usage=machine_view.group_gpu_usage,
        ),
        machine_view,
        continuation=continuation,
        max_task_hydrations=min(payload.max_candidates, _budget.policy.items_limit),
        max_page_reads=_budget.policy.operations_limit,
        budget=_budget,
    )
    digest = None if result.coverage_proof is None else result.coverage_proof.proof_digest
    maint_kwargs: dict[str, str | None] = {}
    if result.gather_decision is not None and result.gather_decision.maintenance_hint is not None:
        maint_kwargs = {
            "gather_maintenance_task_id": (
                None if result.gather_decision.target_task_id is None else result.gather_decision.target_task_id.value
            ),
            "gather_maintenance_reason": result.gather_decision.maintenance_hint.qualified,
        }
    if isinstance(result.outcome, _k.Selected):
        cand = result.outcome.candidate
        cand_meta = {
            "task_rev": cand.task_revision.value,
            "lane": cand.lane.value,
            "admission_role": cand.admission_role.value,
            "requested_gpus": cand.requested_gpus,
            "requested_cpus": cand.requested_cpus,
            "group_name": None if cand.group_name is None else cand.group_name.value,
            "gpu_limit_gpus": cand.gpu_limit_gpus,
            "group_worker_set_epoch": (
                None if cand.group_worker_set_epoch is None else cand.group_worker_set_epoch.value
            ),
            "worker_state_epoch": None if cand.worker_state_epoch is None else cand.worker_state_epoch.value,
        }
        return _iso.HandlerResult(
            effect_status=no_eff,
            payload=_iso.ObserveCandidatesResponsePayload(
                round_id=payload.round_id,
                verdict=_k.ProofVerdict.VERIFIED,
                candidate_task_ids=(cand.task_id,),
                scope_vector_digest=digest,
                candidate_entries={cand.task_id.value: _json_str(cand_meta, record_type="candidate_entry")},
                **maint_kwargs,
            ),
        )
    if isinstance(result.outcome, _k.Exhausted):
        return _iso.HandlerResult(
            effect_status=no_eff,
            payload=_iso.ObserveCandidatesResponsePayload(
                round_id=payload.round_id,
                verdict=_k.ProofVerdict.VERIFIED,
                scope_vector_digest=digest,
                **maint_kwargs,
            ),
        )
    if isinstance(result.outcome, _k.NoFreeCapacity):
        return _iso.HandlerResult(
            effect_status=no_eff,
            reason=_k.ReasonRef("scheduler", "no_free_capacity"),
            payload=_iso.ObserveCandidatesResponsePayload(
                round_id=payload.round_id,
                verdict=_k.ProofVerdict.UNVERIFIED,
                scope_vector_digest=digest,
            ),
        )
    if isinstance(result.outcome, _k.BudgetExhausted):
        return _iso.HandlerResult(
            effect_status=no_eff,
            payload=_iso.ObserveCandidatesResponsePayload(
                round_id=payload.round_id,
                verdict=_k.ProofVerdict.INCOMPLETE,
                candidate_task_ids=(),
                continuation_cursor=_encode_candidates_cursor(result.outcome.next_continuation),
                more=True,
                scope_vector_digest=digest,
                **maint_kwargs,
            ),
        )
    return _iso.HandlerResult(
        effect_status=no_eff,
        reason=None if result.coverage is None else result.coverage.reason,
        payload=_iso.ObserveCandidatesResponsePayload(
            round_id=payload.round_id,
            verdict=_k.ProofVerdict.UNVERIFIED,
            scope_vector_digest=digest,
            **maint_kwargs,
        ),
    )


def _handle_commit_claim(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.CommitClaimRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.CommitClaimResponsePayload]:
    payload = envelope.payload
    lease_policy = ctx.store.reader.read_lease_policy()
    authority_mode, clock_observation = _resolve_claim_clock_authority(lease_policy)
    machine_view = _build_machine_view(ctx)
    if machine_view is not None and payload.gpu_ids and set(payload.gpu_ids).issubset(set(machine_view.reserved_gpus)):
        machine_view = replace(
            machine_view,
            provisional_offer_deducted=True,
            provisional_offer_task_id=payload.task_id,
            provisional_offer_gpus=len(payload.gpu_ids),
        )
    candidate_group_gpu_usage = 0
    gather_target_group_name: str | None = payload.gather_target_group_name
    if payload.lane == "gpu":
        if machine_view is not None and machine_view.group_usage_known:
            cand_task = ctx.store.reader.read_task(payload.task_id, ensure_durable=False)
            if cand_task is not None and cand_task.group_name is not None:
                candidate_group_gpu_usage = machine_view.group_gpu_usage.get(cand_task.group_name, 0)
        if gather_target_group_name is None:
            gather_slot = ctx.store.reader.read_gather_slot(payload.machine_name, ensure_durable=False)
            if (
                gather_slot.phase == "ACTIVE"
                and gather_slot.active_target is not None
                and gather_slot.active_target.group_name is not None
            ):
                gather_target_group_name = gather_slot.active_target.group_name.value
    outcome = ctx.store.commit_claim(
        _p.CommitClaimRequest(
            task_id=payload.task_id,
            tx_id=envelope.tx_id,
            machine_name=payload.machine_name,
            acquisition_id=payload.acquisition_id,
            assigned_gpus=payload.gpu_ids,
            assigned_cpus=payload.cpu_count,
            authority_mode=authority_mode,
            clock_observation=clock_observation,
            admitted_as_borrow=payload.admitted_as_borrow,
            machine_view=machine_view,
            group_gpu_usage=candidate_group_gpu_usage,
            group_gpu_limit=None,
            expected_group_worker_set_epoch=payload.expected_group_worker_set_epoch,
            expected_worker_state_epoch=payload.expected_worker_state_epoch,
            gather_target_group_gpu_usage=payload.gather_target_group_gpu_usage,
            gather_target_group_name=gather_target_group_name,
            expected_task_rev=payload.expected_task_rev,
            claim_digest=payload.claim_digest,
        ),
        actor=ctx.actor,
        fence=ctx.mutation_fence,
    )
    effect = _status_effect(outcome.status)
    if effect is _k.EffectStatus.UNKNOWN:
        return _iso.HandlerResult(effect_status=effect, reason=outcome.reason)
    ok = effect is _k.EffectStatus.COMMITTED
    claim = outcome.active_claim
    out_attempt_id = claim.attempt_id if (ok and claim is not None) else None
    out_fencing_token = claim.fencing_token if (ok and claim is not None) else None
    if ok and claim is None and outcome.decision is not None:
        raw_aid = outcome.decision.summary.get("attempt_id")
        raw_tok = outcome.decision.summary.get("fencing_token")
        if type(raw_aid) is str:
            out_attempt_id = _k.AttemptId.parse(raw_aid)
        if type(raw_tok) is int:
            out_fencing_token = _k.FencingToken(raw_tok)
    return _iso.HandlerResult(
        effect_status=effect,
        reason=outcome.reason,
        payload=_iso.CommitClaimResponsePayload(
            task_id=payload.task_id,
            acquisition_id=payload.acquisition_id,
            decision=_tx_decision(ok, reason=outcome.reason),
            attempt_id=out_attempt_id,
            fencing_token=out_fencing_token,
            task_rev=None if (not ok or outcome.task is None) else outcome.task.rev,
            reason=outcome.reason,
        ),
    )


def _handle_authorize_launch(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.AuthorizeLaunchRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.AuthorizeLaunchResponsePayload]:
    payload = envelope.payload
    lease_policy = ctx.store.reader.read_lease_policy()
    outcome = ctx.store.authorize_launch(
        _p.AuthorizeLaunchRequest(
            task_id=payload.task_id,
            tx_id=envelope.tx_id,
            attempt_id=payload.attempt_id,
            fencing_token=payload.fencing_token,
            machine_name=ctx.machine_name,
            acquisition_id=payload.acquisition_id,
            launch_id=payload.launch_id,
            caller_clock=_sample_optional_clock_observation(lease_policy),
            expected_task_rev=payload.expected_task_rev,
        ),
        actor=ctx.actor,
        fence=ctx.mutation_fence,
    )
    effect = _status_effect(outcome.status)
    if effect is _k.EffectStatus.UNKNOWN:
        return _iso.HandlerResult(effect_status=effect, reason=outcome.reason)
    ok = effect is _k.EffectStatus.COMMITTED
    return _iso.HandlerResult(
        effect_status=effect,
        reason=outcome.reason,
        payload=_iso.AuthorizeLaunchResponsePayload(
            task_id=payload.task_id,
            attempt_id=payload.attempt_id,
            launch_id=payload.launch_id,
            decision=_tx_decision(ok),
            task_rev=None if (not ok or outcome.task is None) else outcome.task.rev,
            consume_status=None,
            reason=outcome.reason,
            launch_handoff_timeout_seconds=(
                None
                if (not ok or outcome.task is None or outcome.task.current_attempt is None)
                else outcome.task.current_attempt.launch_handoff_timeout_seconds
            ),
        ),
    )


def _handle_reconcile_tx(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.ReconcileTxRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.ReconcileTxResponsePayload]:
    payload = envelope.payload
    res = ctx.store.resolve_or_seal_tx(
        _p.ReconcileTxRequest(
            task_id=payload.task_id,
            tx_id=payload.original_tx_id,
            subject_kind=payload.subject_kind,
            mode=payload.mode,
            input_digest=payload.input_digest,
            attempt_id=payload.attempt_id,
            acquisition_id=payload.acquisition_id,
        ),
        actor=ctx.actor,
        fence=ctx.mutation_fence,
    )
    out_digest = res.input_digest
    fencing_token: _k.FencingToken | None = None
    if res.decision_record is not None:
        raw_claim_digest = res.decision_record.summary.get("claim_digest")
        if type(raw_claim_digest) is str:
            out_digest = _k.Digest(raw_claim_digest)
        raw_ft = res.decision_record.summary.get("fencing_token")
        if type(raw_ft) is int and not isinstance(raw_ft, bool) and raw_ft > 0:
            fencing_token = _k.FencingToken(raw_ft)
    if (
        fencing_token is None
        and res.subject_kind is _k.TxSubjectKind.COMMIT_CLAIM
        and res.decision is _k.TxDecisionStatus.COMMITTED
        and res.attempt_id is not None
    ):
        att_rec = ctx.store.reader.read_attempt(res.task_id, res.attempt_id)
        if att_rec is not None:
            fencing_token = att_rec.fencing_token
    if out_digest is None:
        out_digest = payload.input_digest
    return _iso.HandlerResult(
        effect_status=res.effect_status,
        reason=res.reason,
        payload=_iso.ReconcileTxResponsePayload(
            subject_kind=res.subject_kind,
            task_id=res.task_id,
            attempt_id=res.attempt_id,
            acquisition_id=res.acquisition_id,
            tx_id=res.tx_id,
            input_digest=out_digest,
            decision=res.decision,
            current_disposition=res.current_disposition,
            reason=res.reason,
            fencing_token=fencing_token,
        ),
    )


def _handle_sync_running(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.SyncRunningAttemptRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.SyncRunningAttemptResponsePayload]:
    payload = envelope.payload
    if payload.sync_kind == "renew_lease":
        task = ctx.store.reader.read_task(payload.task_id, ensure_durable=True)
        claim = None if task is None else task.active_claim
        if claim is None or claim.attempt_id != payload.attempt_id or claim.fencing_token != payload.fencing_token:
            reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=reason,
                payload=_iso.SyncRunningAttemptResponsePayload(
                    sync_kind="renew_lease",
                    task_id=payload.task_id,
                    attempt_id=payload.attempt_id,
                    fencing_token=payload.fencing_token,
                    accepted=False,
                    reason=reason,
                ),
            )
        lease_policy = ctx.store.reader.read_lease_policy()
        renew_out = ctx.store.renew_attempt_lease(
            _p.RenewLeaseRequest(
                task_id=payload.task_id,
                attempt_id=payload.attempt_id,
                fencing_token=payload.fencing_token,
                machine_name=ctx.machine_name,
                acquisition_id=claim.acquisition_id,
                clock_observation=_sample_optional_clock_observation(lease_policy),
                lease_expires_at=payload.lease_expires_at,
            ),
            actor=ctx.actor,
            fence=ctx.mutation_fence,
        )
        effect = _status_effect(renew_out.status)
        return _iso.HandlerResult(
            effect_status=effect,
            reason=renew_out.reason,
            payload=_iso.SyncRunningAttemptResponsePayload(
                sync_kind="renew_lease",
                task_id=payload.task_id,
                attempt_id=payload.attempt_id,
                fencing_token=payload.fencing_token,
                accepted=(effect is _k.EffectStatus.COMMITTED),
                lease_expires_at=None if renew_out.lease is None else renew_out.lease.lease_expires_at,
                task_rev=renew_out.task_rev,
                reason=renew_out.reason,
            ),
        )

    if payload.process_identity is None:
        return _iso.HandlerResult(
            effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
            reason=_p.project_reason(_p.ProjectReasonCode.VALIDATION_FAILED),
        )
    sync_out = ctx.store.sync_running_attempt(
        _p.SyncRunningRequest(
            task_id=payload.task_id,
            attempt_id=payload.attempt_id,
            fencing_token=payload.fencing_token,
            process_identity=payload.process_identity,
            tx_id=envelope.tx_id,
            expected_rev=payload.expected_task_rev,
        ),
        actor=ctx.actor,
        fence=ctx.mutation_fence,
    )
    effect = _status_effect(sync_out.status)
    return _iso.HandlerResult(
        effect_status=effect,
        reason=sync_out.reason,
        payload=_iso.SyncRunningAttemptResponsePayload(
            sync_kind="publish_running",
            task_id=payload.task_id,
            attempt_id=payload.attempt_id,
            fencing_token=payload.fencing_token,
            accepted=(effect is _k.EffectStatus.COMMITTED),
            lease_expires_at=None,
            task_rev=None if sync_out.task is None else sync_out.task.rev,
            reason=sync_out.reason,
        ),
    )


def _handle_termination_signal(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.CommitTerminationSignalRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.CommitTerminationSignalResponsePayload]:
    payload = envelope.payload
    proc_id = payload.process_identity
    if proc_id is None:
        task = ctx.store.reader.read_task(payload.task_id, ensure_durable=True)
        if (
            task is not None
            and task.current_attempt is not None
            and task.current_attempt.attempt_id == payload.attempt_id
        ):
            proc_id = task.current_attempt.process_identity
    if proc_id is None:
        reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
        return _iso.HandlerResult(
            effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
            reason=reason,
            payload=_iso.CommitTerminationSignalResponsePayload(
                task_id=payload.task_id,
                attempt_id=payload.attempt_id,
                decision_id=payload.decision_id,
                decision=_k.TxDecisionStatus.SEALED_REJECTED,
                reason=reason,
            ),
        )
    digest_doc = {
        "decision_id": payload.decision_id.value,
        "signal_kind": payload.signal_kind,
        "task_id": payload.task_id.value,
        "attempt_id": payload.attempt_id.value,
        "fencing_token": payload.fencing_token.value,
        "requested_at": payload.requested_at,
    }
    try:
        outcome = ctx.store.commit_termination_signal(
            _p.CommitTerminationRequest(
                task_id=payload.task_id,
                attempt_id=payload.attempt_id,
                fencing_token=payload.fencing_token,
                decision_id=payload.decision_id.value,
                signal_digest=_k.Digest(_s.canonical_json_digest(digest_doc)),
                process_identity=proc_id,
                tx_id=envelope.tx_id,
                recorded_at=payload.requested_at,
                signal=_SIGNAL_NUMBERS.get(payload.signal_kind),
            ),
            actor=ctx.actor,
            fence=ctx.mutation_fence,
        )
    except _k.ConflictError as exc:
        reason = _k.ReasonRef("project", exc.code)
        return _iso.HandlerResult(
            effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
            reason=reason,
            payload=_iso.CommitTerminationSignalResponsePayload(
                task_id=payload.task_id,
                attempt_id=payload.attempt_id,
                decision_id=payload.decision_id,
                decision=_k.TxDecisionStatus.SEALED_REJECTED,
                reason=reason,
            ),
        )
    effect = _status_effect(outcome.status)
    return _iso.HandlerResult(
        effect_status=effect,
        reason=outcome.reason,
        payload=_iso.CommitTerminationSignalResponsePayload(
            task_id=payload.task_id,
            attempt_id=payload.attempt_id,
            decision_id=payload.decision_id,
            decision=_tx_decision(effect is _k.EffectStatus.COMMITTED),
            task_rev=None if outcome.task is None else outcome.task.rev,
            reason=outcome.reason,
        ),
    )


def _handle_terminal_attempt(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.CommitTerminalAttemptRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.CommitTerminalAttemptResponsePayload]:
    payload = envelope.payload
    mode = payload.mode
    if mode in ("active_terminal", "historical_terminal"):
        phase: Literal["succeeded", "failed", "cancelled"] = (
            payload.terminal_status if payload.terminal_status in _TERMINAL_PHASES else "failed"  # type: ignore[assignment]
        )
        if mode == "active_terminal":
            outcome: Any = ctx.store.commit_terminal(
                _p.CommitTerminalRequest(
                    task_id=payload.task_id,
                    attempt_id=payload.attempt_id,
                    fencing_token=payload.fencing_token,
                    terminal_phase=phase,
                    tx_id=envelope.tx_id,
                    expected_rev=payload.expected_task_rev,
                    completed_at=payload.terminated_at,
                    exit_code=payload.exit_code,
                    signal=payload.signal,
                    termination_result=payload.terminal_status,
                    reason=payload.terminal_status,
                ),
                actor=ctx.actor,
                fence=ctx.mutation_fence,
            )
        else:
            outcome = ctx.store.commit_historical_terminal(
                _p.CommitHistoricalTerminalRequest(
                    task_id=payload.task_id,
                    attempt_id=payload.attempt_id,
                    fencing_token=payload.fencing_token,
                    terminal_phase=phase,
                    tx_id=envelope.tx_id,
                    expected_rev=payload.expected_task_rev,
                    completed_at=payload.terminated_at,
                    exit_code=payload.exit_code,
                    signal=payload.signal,
                    termination_result=payload.terminal_status,
                    reason=payload.terminal_status,
                ),
                actor=ctx.actor,
                fence=ctx.mutation_fence,
            )
    elif mode == "close_unconsumed_launch":
        task = ctx.store.reader.read_task(payload.task_id, ensure_durable=True)
        claim = None if task is None else task.active_claim
        attempt = None if task is None else task.current_attempt
        if claim is None or attempt is None or attempt.launch_id is None:
            reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=reason,
                payload=_iso.CommitTerminalAttemptResponsePayload(
                    mode=mode,
                    task_id=payload.task_id,
                    attempt_id=payload.attempt_id,
                    decision=_k.TxDecisionStatus.SEALED_REJECTED,
                    reason=reason,
                ),
            )
        outcome = ctx.store.close_unconsumed_launch(
            _p.CloseUnconsumedLaunchRequest(
                task_id=payload.task_id,
                tx_id=envelope.tx_id,
                attempt_id=payload.attempt_id,
                fencing_token=payload.fencing_token,
                machine_name=ctx.machine_name,
                acquisition_id=payload.acquisition_id or claim.acquisition_id,
                launch_id=attempt.launch_id,
                updated_at=payload.terminated_at,
            ),
            actor=ctx.actor,
            fence=ctx.mutation_fence,
        )
    elif mode == "ack_release_due":
        task = ctx.store.reader.read_task(payload.task_id, ensure_durable=True)
        cell_store = _p.TaskCellStore(ctx.store.layout, storage=ctx.durable, locks=ctx.store.locks)
        releases = (
            ()
            if task is None
            else cell_store.iter_pending_releases(payload.task_id, snapshot=task, ensure_durable=True)
        )
        matching_release = next(
            (
                rel
                for rel in releases
                if rel.attempt_id == payload.attempt_id
                and rel.fencing_token == payload.fencing_token
                and payload.acquisition_id in (None, rel.acquisition_id)
            ),
            None,
        )
        if matching_release is not None:
            if (
                payload.release_due_effect_id is not None
                and payload.release_due_effect_id != matching_release.effect_id
            ):
                reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
                return _iso.HandlerResult(
                    effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                    reason=reason,
                    payload=_iso.CommitTerminalAttemptResponsePayload(
                        mode=mode,
                        task_id=payload.task_id,
                        attempt_id=payload.attempt_id,
                        decision=_k.TxDecisionStatus.SEALED_REJECTED,
                        release_due_acked=False,
                        reason=reason,
                    ),
                )
            effect_id = matching_release.effect_id
        else:
            supplied = payload.release_due_effect_id
            belongs_to_other = supplied is not None and any(rel.effect_id == supplied for rel in releases)
            if supplied is None or belongs_to_other:
                reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT) if belongs_to_other else None
                return _iso.HandlerResult(
                    effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                    reason=reason,
                    payload=_iso.CommitTerminalAttemptResponsePayload(
                        mode=mode,
                        task_id=payload.task_id,
                        attempt_id=payload.attempt_id,
                        decision=_k.TxDecisionStatus.SEALED_REJECTED,
                        release_due_acked=False,
                        reason=reason,
                    ),
                )
            effect_id = supplied
        outcome = ctx.store.ack_release_due(
            payload.task_id,
            effect_id,
            actor=ctx.actor,
            tx_id=envelope.tx_id,
            updated_at=payload.terminated_at,
            fence=ctx.mutation_fence,
        )
        if outcome.status == "already_acked":
            summary = {} if outcome.decision is None else outcome.decision.summary
            orig_attempt = summary.get("attempt_id")
            orig_token = summary.get("fencing_token")
            orig_acq = summary.get("acquisition_id")
            identity_ok = (
                orig_attempt == payload.attempt_id.value
                and orig_token == payload.fencing_token.value
                and (payload.acquisition_id is None or orig_acq == payload.acquisition_id.value)
            )
            if not identity_ok:
                reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
                return _iso.HandlerResult(
                    effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                    reason=reason,
                    payload=_iso.CommitTerminalAttemptResponsePayload(
                        mode=mode,
                        task_id=payload.task_id,
                        attempt_id=payload.attempt_id,
                        decision=_k.TxDecisionStatus.SEALED_REJECTED,
                        release_due_acked=False,
                        reason=reason,
                    ),
                )
    else:
        lease_policy = ctx.store.reader.read_lease_policy()
        try:
            outcome = ctx.store.expire_prelaunch_claim(
                _p.ExpirePrelaunchRequest(
                    task_id=payload.task_id,
                    attempt_id=payload.attempt_id,
                    fencing_token=payload.fencing_token,
                    tx_id=envelope.tx_id,
                    expected_rev=payload.expected_task_rev,
                    expired_at=payload.terminated_at,
                    reason=payload.terminal_status or "prelaunch_lease_expired",
                ),
                reclaimer_clock=_sample_optional_clock_observation(lease_policy),
                actor=ctx.actor,
                fence=ctx.mutation_fence,
            )
        except _k.ConflictError as exc:
            reason = _k.ReasonRef("project", exc.code)
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=reason,
                payload=_iso.CommitTerminalAttemptResponsePayload(
                    mode=mode,
                    task_id=payload.task_id,
                    attempt_id=payload.attempt_id,
                    decision=_k.TxDecisionStatus.SEALED_REJECTED,
                    reason=reason,
                ),
            )

    effect = _status_effect(outcome.status)
    ok = effect is _k.EffectStatus.COMMITTED
    return _iso.HandlerResult(
        effect_status=effect,
        reason=outcome.reason,
        payload=_iso.CommitTerminalAttemptResponsePayload(
            mode=mode,
            task_id=payload.task_id,
            attempt_id=payload.attempt_id,
            decision=_tx_decision(ok),
            task_rev=None if outcome.task is None else outcome.task.rev,
            release_due_acked=(ok and mode == "ack_release_due"),
            reason=outcome.reason,
        ),
    )


def _slot_matches_task(slot: Any, target_task_id: str) -> bool:
    if slot is None:
        return False
    if slot.phase == "ACTIVE" and slot.active_target is not None:
        return slot.active_target.task_id.value == target_task_id
    if slot.phase == "ARMING":
        return (slot.arming_new_target is not None and slot.arming_new_target.task_id.value == target_task_id) or (
            slot.arming_old_target is not None and slot.arming_old_target.task_id.value == target_task_id
        )
    return False


def _maybe_reconcile_gather_maintenance(
    ctx: _CallCtx,
    budget: _k.WorkBudget,
    *,
    target_task_id: str,
) -> tuple[_k.ReasonRef | None, bool]:
    """Run one bounded, fenced Gather reconciliation step for local or peer slot matching ``target_task_id``.

    Returns ``(reason, budget_exhausted)``.
    """
    target_machine = ctx.machine_name
    slot = ctx.store.reader.read_gather_slot(target_machine, ensure_durable=True)
    if not _slot_matches_task(slot, target_task_id):
        resolved_machine: _k.MachineName | None = None
        try:
            task = ctx.store.reader.read_task(_k.TaskId(target_task_id), ensure_durable=True)
        except (_k.ValidationError, _k.FailClosedError, _s.StorageError, OSError):
            task = None
        if task is not None and task.scheduling.gather is not None:
            resolved_machine = task.scheduling.gather.target_machine
        if resolved_machine is not None and resolved_machine != ctx.machine_name:
            cand_slot = ctx.store.reader.read_gather_slot(resolved_machine, ensure_durable=True)
            if _slot_matches_task(cand_slot, target_task_id):
                target_machine, slot = resolved_machine, cand_slot
        if not _slot_matches_task(slot, target_task_id):
            for peer_machine in _iter_peer_gather_machines_bounded(ctx, purpose="reconcile"):
                cand_slot = ctx.store.reader.read_gather_slot(peer_machine, ensure_durable=True)
                if _slot_matches_task(cand_slot, target_task_id):
                    target_machine, slot = peer_machine, cand_slot
                    break
    if not _slot_matches_task(slot, target_task_id):
        return None, False
    reservation = budget.reserve(max_operations=1, allow_first_overrun=False)
    if reservation is None:
        return None, True
    try:
        machine_view = _build_machine_view_for_machine(ctx, target_machine)
        peer_infeasible = slot.phase == "ACTIVE" and _is_peer_machine_inactive(ctx, target_machine)
        outcome = ctx.store.reconcile_gather_slot(
            target_machine,
            now_utc=_utc_now(),
            expected_gather_generation=_k.Generation(slot.generation),
            actor=ctx.actor,
            fence=ctx.mutation_fence,
            machine_view=machine_view,
            target_structurally_infeasible=peer_infeasible,
        )
    finally:
        reservation.commit(actual_operations=1)
    if outcome.action in {"completed_to_active", "rolled_back_to_idle", "released_to_idle"}:
        budget.consume_item()
        return _k.ReasonRef("projections", f"gather_recovery_{outcome.action}"), False
    return None, False


def _encode_scan_cursor(cursor: _p.obligations.OutboxScanCursor | None) -> dict[str, Any] | None:
    if cursor is None:
        return None
    return {
        "outbox_rev": cursor.outbox_rev.value,
        "cell_incarnation": cursor.cell_incarnation.value,
        "pending_sync_digest": None if cursor.pending_sync_digest is None else cursor.pending_sync_digest.value,
        "next_page_pos": cursor.next_page_pos,
        "page_slot_offset": cursor.page_slot_offset,
        "mode": cursor.mode,
        "inputs_digest": None if cursor.inputs_digest is None else cursor.inputs_digest.value,
        "min_deferred_at": cursor.min_deferred_at,
        "seen_pending": cursor.seen_pending,
        "best_rank": None if cursor.best_rank is None else list(cursor.best_rank),
        "best_slot_id": None if cursor.best_slot_id is None else cursor.best_slot_id.value,
        "best_slot_pos": None if cursor.best_slot_pos is None else list(cursor.best_slot_pos),
        "excluded_ids": list(cursor.excluded_ids),
        "has_due": cursor.has_due,
        "any_idle_blocking": cursor.any_idle_blocking,
        "deferred_count": cursor.deferred_count,
        "checked_matched": cursor.checked_matched,
        "checked_valid": cursor.checked_valid,
        "index_page_ref": cursor.index_page_ref,
        "index_page_digest": None if cursor.index_page_digest is None else cursor.index_page_digest.value,
        "index_entry_offset": cursor.index_entry_offset,
        "index_pages_seen": cursor.index_pages_seen,
        "index_slots_seen": cursor.index_slots_seen,
    }


def _decode_scan_cursor(raw: Any, *, expected_mode: str) -> _p.obligations.OutboxScanCursor | None:
    if not isinstance(raw, Mapping):
        return None
    try:
        outbox_rev = raw["outbox_rev"]
        next_page_pos = raw["next_page_pos"]
        page_slot_offset = raw.get("page_slot_offset", 0)
        mode = raw.get("mode", "")
        deferred_count = raw.get("deferred_count", 0)
        index_entry_offset = raw.get("index_entry_offset", 0)
        index_pages_seen = raw.get("index_pages_seen", 0)
        index_slots_seen = raw.get("index_slots_seen", 0)
        if not all(
            type(v) is int
            for v in (
                outbox_rev,
                next_page_pos,
                page_slot_offset,
                deferred_count,
                index_entry_offset,
                index_pages_seen,
                index_slots_seen,
            )
        ):
            return None
        if mode != expected_mode:
            return None
        bool_vals = {
            name: raw.get(name, default)
            for name, default in (
                ("seen_pending", False),
                ("has_due", False),
                ("any_idle_blocking", False),
                ("checked_matched", False),
                ("checked_valid", True),
            )
        }
        if not all(type(v) is bool for v in bool_vals.values()):
            return None
        idx_ref = raw.get("index_page_ref")
        idx_dig = raw.get("index_page_digest")
        if (idx_ref is None) != (idx_dig is None):
            return None
        if idx_ref is not None and (type(idx_ref) is not str or type(idx_dig) is not str):
            return None
        br = raw.get("best_rank")
        if br is not None:
            if not (
                isinstance(br, list)
                and len(br) == 3
                and type(br[0]) is int
                and type(br[1]) is str
                and type(br[2]) is int
            ):
                return None
            _k.parse_utc_strict(br[1])
            br_t: tuple[int, str, int] | None = (br[0], br[1], br[2])
        else:
            br_t = None
        bsp = raw.get("best_slot_pos")
        if bsp is not None:
            if not (isinstance(bsp, list) and len(bsp) == 2 and type(bsp[0]) is int and type(bsp[1]) is int):
                return None
            bsp_t: tuple[int, int] | None = (bsp[0], bsp[1])
        else:
            bsp_t = None
        excluded_raw = raw.get("excluded_ids", [])
        if not (isinstance(excluded_raw, list) and all(type(x) is str for x in excluded_raw)):
            return None
        return _p.obligations.OutboxScanCursor(
            outbox_rev=_k.Revision(outbox_rev),
            cell_incarnation=_k.Incarnation(raw["cell_incarnation"]),
            pending_sync_digest=(
                None if raw.get("pending_sync_digest") is None else _k.Digest(raw["pending_sync_digest"])
            ),
            next_page_pos=next_page_pos,
            page_slot_offset=page_slot_offset,
            mode=mode,  # type: ignore[arg-type]
            inputs_digest=None if raw.get("inputs_digest") is None else _k.Digest(raw["inputs_digest"]),
            min_deferred_at=raw.get("min_deferred_at"),
            seen_pending=bool_vals["seen_pending"],
            best_rank=br_t,
            best_slot_id=None if raw.get("best_slot_id") is None else _k.OperationId(raw["best_slot_id"]),
            best_slot_pos=bsp_t,
            excluded_ids=tuple(excluded_raw),
            has_due=bool_vals["has_due"],
            any_idle_blocking=bool_vals["any_idle_blocking"],
            deferred_count=deferred_count,
            checked_matched=bool_vals["checked_matched"],
            checked_valid=bool_vals["checked_valid"],
            index_page_ref=idx_ref,
            index_page_digest=None if idx_dig is None else _k.Digest(idx_dig),
            index_entry_offset=index_entry_offset,
            index_pages_seen=index_pages_seen,
            index_slots_seen=index_slots_seen,
        )
    except (KeyError, IndexError, TypeError, ValueError, _k.ValidationError):
        return None


def _encode_outbox_continuation(
    scope_sig: tuple[Any, ...],
    sel_cont: Any,
    tail_cont: Any,
) -> str | None:
    if sel_cont is None and tail_cont is None:
        return None

    def _enc_one(c: Any) -> dict[str, Any] | None:
        if c is None:
            return None
        return {
            "cursor": _encode_scan_cursor(c.cursor),
            "now_utc": (
                _k.format_utc_seconds(c.now_utc) if c.now_utc.microsecond == 0 else f"{c.now_utc:%Y-%m-%dT%H:%M:%S.%f}Z"
            ),
            "deferrals_digest": c.deferrals_digest,
        }

    doc = {"scope_sig": list(scope_sig), "select": _enc_one(sel_cont), "tail": _enc_one(tail_cont)}
    return _s.canonical_json_bytes(doc).decode("utf-8")


def _decode_outbox_continuation(
    raw: str | None,
    expected_scope_sig: tuple[Any, ...],
) -> tuple[Any, Any]:
    if not raw:
        return None, None
    try:
        from ..projections.runner.contracts import OutboxScanContinuation

        doc = _s.decode_strict_json(raw.encode("utf-8"), max_bytes=65_536)
        if not isinstance(doc, Mapping) or doc.get("scope_sig") != list(expected_scope_sig):
            return None, None

        def _dec_one(entry: Any, *, expected_mode: str) -> OutboxScanContinuation | None:
            if not isinstance(entry, Mapping):
                return None
            cur = _decode_scan_cursor(entry.get("cursor"), expected_mode=expected_mode)
            if cur is None:
                return None
            now_raw = entry.get("now_utc")
            def_raw = entry.get("deferrals_digest", "")
            if type(now_raw) is not str or type(def_raw) is not str:
                return None
            return OutboxScanContinuation(
                cursor=cur,
                now_utc=_k.parse_utc_strict(now_raw),
                deferrals_digest=def_raw,
            )

        return _dec_one(doc.get("select"), expected_mode="select"), _dec_one(doc.get("tail"), expected_mode="tail")
    except (KeyError, TypeError, ValueError, _k.ValidationError, _s.StrictJsonError):
        return None, None


def _can_run_background_scope_compaction(
    ctx: _CallCtx,
    payload: _iso.AdvanceObligationStepRequestPayload,
    report: _pj.ObligationStepReport,
    budget: _k.WorkBudget,
    *,
    draining: bool,
    conflict: bool,
) -> bool:
    if (
        draining
        or _k.PrincipalCapabilities.ADVANCE_OBLIGATION not in ctx.actor.capabilities
        or payload.obligation_id is not None
        or conflict
        or report.shared_write_effect is _k.EffectStatus.UNKNOWN
        or report.local_cleanup_intent is not None
        or report.select_continuation is not None
        or report.tail_continuation is not None
    ):
        return False
    tail_proof = getattr(report, "tail_proof", None)
    if tail_proof is None or tail_proof.more or tail_proof.idle_blocking:
        return False
    rem_items, rem_ops = budget.remaining_items_and_operations()
    return rem_items >= 1 and rem_ops >= 4 and not budget.deadline_exceeded()


def _run_worker_scope_compaction(
    ctx: _CallCtx,
    budget: _k.WorkBudget,
) -> tuple[int, bool, bool]:
    """Run one bounded background scope compaction step; returns ``(swept_count, has_more_backlog, uncertain_error)``."""
    try:
        # Outer worker dispatch already installed ctx.mutation_fence; pass fence=None to avoid duplicate fencing.
        comp_res = run_background_scope_compaction_step(
            store=ctx.store,
            project_id=ctx.binding_key.project_id,
            budget=budget,
            actor=ctx.actor,
            fence=None,
            runtime_root=ctx.runtime_root,
        )
    except (
        BindingAuthorityFenced,
        _s.MutationFenceError,
        _s.IoBoundaryViolationError,
        _s.ReadOnlyViolationError,
        _s.LockOrderViolationError,
    ):
        raise
    except (_s.StorageError, _k.FailClosedError, OSError):
        return 0, False, True
    return comp_res.swept_count, comp_res.has_more_backlog, False


def _handle_advance_obligation(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.AdvanceObligationStepRequestPayload],
    budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.AdvanceObligationStepResponsePayload]:
    payload = envelope.payload
    record: _p.ObligationRecord | None = None
    if payload.obligation_id is not None:
        record = ctx.store.reader.read_obligation_item(payload.obligation_id, ensure_durable=True)
    if record is None and payload.obligation_id is not None and payload.completed_local_cleanup_acks:
        tomb_status, tomb_cont = _wire_acks_settled_by_tombstone(
            ctx,
            payload.obligation_id,
            payload.completed_local_cleanup_acks,
            budget=budget,
            generation=payload.generation,
            outbox_continuation=payload.outbox_continuation,
        )
        if tomb_status == "settled":
            tail = ctx.store.confirm_outbox_tail(
                now_utc=_utc_now(),
                checked_slot=None,
                budget=budget,
                local_machine_name=ctx.machine_name,
            )
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.COMMITTED,
                reason=None,
                payload=_iso.AdvanceObligationStepResponsePayload(
                    obligation_id=payload.obligation_id,
                    progress_scope=_k.ProgressScope.OBLIGATION_COMPLETE,
                    wait_scope=_k.WaitScope.NONE,
                    next_cursor=None,
                    more=tail.more,
                    idle_blocking=tail.idle_blocking,
                    local_cleanup_intent=None,
                    outbox_revision=tail.outbox_rev.value,
                ),
            )
        if tomb_status == "budget_exhausted":
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=_iso.AdvanceObligationStepResponsePayload(
                    obligation_id=payload.obligation_id,
                    progress_scope=_k.ProgressScope.NONE,
                    wait_scope=_k.WaitScope.BUDGET_EXHAUSTED,
                    next_cursor=None,
                    more=True,
                    idle_blocking=True,
                    local_cleanup_intent=None,
                    outbox_continuation=tomb_cont,
                ),
            )
    acks = _convert_cleanup_acks(ctx, payload, record)

    expected_key: _k.ObligationKey | None = None
    if payload.obligation_id is not None:
        if record is None and (payload.generation is None or payload.phase is None):
            tail = ctx.store.confirm_outbox_tail(
                now_utc=_utc_now(),
                checked_slot=None,
                budget=budget,
                local_machine_name=ctx.machine_name,
            )
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=_p.project_reason(_p.ProjectReasonCode.OBLIGATION_CONFLICT),
                payload=_iso.AdvanceObligationStepResponsePayload(
                    obligation_id=payload.obligation_id,
                    progress_scope=_k.ProgressScope.NONE,
                    wait_scope=_k.WaitScope.NONE,
                    next_cursor=None,
                    more=tail.more,
                    idle_blocking=tail.idle_blocking,
                    local_cleanup_intent=None,
                ),
            )
        expected_gen = (
            payload.generation if payload.generation is not None else record.generation  # type: ignore[union-attr]
        )
        expected_phase = payload.phase if payload.phase is not None else record.phase  # type: ignore[union-attr]
        expected_key = _k.ObligationKey(
            obligation_id=payload.obligation_id,
            generation=expected_gen,
            phase=expected_phase,
            expected_cursor=payload.expected_cursor,
            expected_cursor_digest=payload.expected_cursor_digest,
            expected_progress_rev=payload.expected_progress_rev,
        )

    local_elig_path = (
        None
        if ctx.runtime_root is None
        else ctx.runtime_root / "maintenance-cursors" / f"outbox-eligibility-{ctx.binding_key.project_id.value}.json"
    )
    pid_key = ctx.binding_key.project_id.value
    draining = payload.draining_only or ctx.binding_state != "enabled"
    scope_sig = (
        ctx.binding_key.runtime_id.value,
        ctx.binding_key.project_id.value,
        ctx.binding_key.binding_gen.value,
        draining,
        None if expected_key is None else expected_key.obligation_id.value,
        bool(acks),
    )
    prev_sel_cont = None
    prev_tail_cont = None
    if payload.outbox_continuation is not None:
        prev_sel_cont, prev_tail_cont = _decode_outbox_continuation(payload.outbox_continuation, scope_sig)
    cont_store = ctx.outbox_continuations
    if cont_store is not None:
        saved = cont_store.get(pid_key)
        if prev_sel_cont is None and prev_tail_cont is None and saved is not None and saved[0] == scope_sig:
            prev_sel_cont, prev_tail_cont = saved[1], saved[2]
        elif saved is not None and saved[0] != scope_sig:
            cont_store.pop(pid_key, None)

    runner_ctx = _pj.RunnerContext(
        project_id=ctx.binding_key.project_id,
        layout=ctx.store.layout,
        local_machine_name=ctx.machine_name,
        store=ctx.store,
        reader=ctx.store.reader,
        now_utc=_utc_now,
        local_eligibility_path=local_elig_path,
        locks=ctx.store.locks.hierarchy,
        draining_only=draining,
        mutation_fence=ctx.mutation_fence,
    )
    report = _pj.ObligationRunner().advance_step(
        runner_ctx,
        budget,
        actor=ctx.actor,
        expected_key=expected_key,
        local_cleanup_port=None,
        completed_local_acks=acks,
        select_continuation=prev_sel_cont,
        tail_continuation=prev_tail_cont,
    )
    wire_cont = _encode_outbox_continuation(scope_sig, report.select_continuation, report.tail_continuation)
    if cont_store is not None:
        cont_store.pop(pid_key, None)
        if report.select_continuation is not None or report.tail_continuation is not None:
            while len(cont_store) >= _MAX_OUTBOX_CONTINUATIONS:
                cont_store.pop(next(iter(cont_store)), None)
            cont_store[pid_key] = (scope_sig, report.select_continuation, report.tail_continuation)
    conflict = report.reason == _p.project_reason(_p.ProjectReasonCode.OBLIGATION_CONFLICT)
    tail_proof = getattr(report, "tail_proof", None)
    tail_outbox_rev_obj = getattr(tail_proof, "outbox_rev", None)
    outbox_rev_val = tail_outbox_rev_obj.value if isinstance(tail_outbox_rev_obj, _k.Revision) else None
    if outbox_rev_val is None:
        outbox_rev_val = _read_outbox_revision_bounded(ctx)
    if (
        payload.gather_maintenance_task_id is not None
        and payload.obligation_id is None
        and not acks
        and not conflict
        and report.shared_write_effect is not _k.EffectStatus.UNKNOWN
        and report.progress_scope in {_k.ProgressScope.NONE, _k.ProgressScope.OUTBOX_DRAINED}
        and report.local_cleanup_intent is None
    ):
        gather_reason, gather_budget_exhausted = _maybe_reconcile_gather_maintenance(
            ctx,
            budget,
            target_task_id=payload.gather_maintenance_task_id,
        )
        if gather_reason is not None:
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.COMMITTED,
                reason=gather_reason,
                payload=_iso.AdvanceObligationStepResponsePayload(
                    obligation_id=None,
                    progress_scope=_k.ProgressScope.OBLIGATION_COMPLETE,
                    wait_scope=_k.WaitScope.NONE,
                    next_cursor=None,
                    more=report.tail_proof.more,
                    idle_blocking=report.tail_proof.idle_blocking,
                    local_cleanup_intent=None,
                    outbox_continuation=wire_cont,
                    outbox_revision=outbox_rev_val,
                ),
            )
        if gather_budget_exhausted:
            return _iso.HandlerResult(
                effect_status=report.shared_write_effect,
                reason=report.reason,
                payload=_iso.AdvanceObligationStepResponsePayload(
                    obligation_id=report.obligation_id,
                    progress_scope=report.progress_scope,
                    wait_scope=_k.WaitScope.BUDGET_EXHAUSTED,
                    next_cursor=None,
                    more=True,
                    idle_blocking=report.tail_proof.idle_blocking,
                    local_cleanup_intent=None,
                    outbox_continuation=wire_cont,
                    outbox_revision=outbox_rev_val,
                ),
            )
    progress_scope = report.progress_scope
    if acks:
        assert payload.obligation_id is not None and expected_key is not None
        all_persisted = _acks_durably_persisted(
            ctx,
            payload.obligation_id,
            acks,
            expected_generation=expected_key.generation,
        )
        if all_persisted:
            effect_status = _k.EffectStatus.COMMITTED
        elif report.shared_write_effect in {_k.EffectStatus.COMMITTED, _k.EffectStatus.UNKNOWN}:
            effect_status = _k.EffectStatus.UNKNOWN
        else:
            effect_status = _k.EffectStatus.PROVEN_NO_EFFECT
    else:
        effect_status = report.shared_write_effect
        if _can_run_background_scope_compaction(
            ctx,
            payload,
            report,
            budget,
            draining=draining,
            conflict=conflict,
        ):
            swept_n, has_more_backlog, partial_err = _run_worker_scope_compaction(ctx, budget)
            if partial_err:
                effect_status = _k.EffectStatus.UNKNOWN
            elif swept_n > 0:
                effect_status = _k.EffectStatus.COMMITTED
            elif has_more_backlog and progress_scope in {
                _k.ProgressScope.NONE,
                _k.ProgressScope.OUTBOX_DRAINED,
            }:
                progress_scope = _k.ProgressScope.LOCAL

    intent = report.local_cleanup_intent
    wire_intent = (
        None
        if intent is None
        else _iso.LocalCleanupIntent(
            obligation_id=intent.obligation_id,
            task_id=intent.task_id,
            cleanup_revision=intent.cleanup_revision,
            required_local_machine=intent.required_local_machine,
            expected_attempt_ids=intent.expected_attempt_ids,
            shared_proof_kind=intent.shared_proof_kind,
            shared_proof_ref=intent.shared_proof_ref,
            shared_proof_digest=intent.shared_proof_digest,
        )
    )
    return _iso.HandlerResult(
        effect_status=effect_status,
        reason=report.reason,
        payload=_iso.AdvanceObligationStepResponsePayload(
            obligation_id=report.obligation_id,
            progress_scope=progress_scope,
            wait_scope=report.wait_scope,
            next_cursor=report.next_cursor,
            more=report.tail_proof.more,
            idle_blocking=report.tail_proof.idle_blocking,
            local_cleanup_intent=wire_intent,
            outbox_continuation=wire_cont,
            outbox_revision=outbox_rev_val,
        ),
    )


_PROGRESS_REG_AUTH_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "registration_not_registered",
        "registration_retired",
        "registration_superseded",
        "registration_runtime_mismatch",
        "registration_generation_mismatch",
        "registration_machine_mismatch",
        "registration_project_mismatch",
        "registration_root_mismatch",
        "registration_lock_unavailable",
        "registration_indeterminate",
        "corrupt_registration_record",
    }
)


_PROGRESS_TERMINAL_REJECT_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "attempt_not_eligible",
        "attempt_not_live",
        "task_cleaned",
        "task_not_found",
        "attempt_mismatch",
        "fencing_token_mismatch",
    }
)


def _handle_publish_progress(
    ctx: _CallCtx,
    envelope: _iso.RequestEnvelope[_iso.PublishProgressRequestPayload],
    _budget: _k.WorkBudget,
) -> _iso.HandlerResult[_iso.PublishProgressResponsePayload]:
    from ..app.progress.projector import publish_v3_snapshot

    try:
        response = publish_v3_snapshot(
            ctx.store,
            envelope.payload,
            actor=ctx.actor,
            registration_generation=ctx.registration_generation,
            project_id=ctx.binding_key.project_id,
            fence=ctx.mutation_fence,
        )
    except (_k.ConflictError, _k.AuthorityStaleError, _k.FailClosedError) as exc:
        if exc.code in _PROGRESS_TERMINAL_REJECT_ERROR_CODES:
            return _iso.HandlerResult(
                effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
                reason=exc.reason or _p.project_reason(_p.ProjectReasonCode.INVARIANT_VIOLATION),
                payload=_iso.PublishProgressResponsePayload(
                    task_id=envelope.payload.task_id,
                    attempt_id=envelope.payload.attempt_id,
                    accepted_progress_seq=envelope.payload.progress_seq,
                    superseded=True,
                ),
            )
        if exc.code not in _PROGRESS_REG_AUTH_ERROR_CODES:
            raise
        return _iso.HandlerResult(
            effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
            reason=exc.reason or _p.project_reason(_p.ProjectReasonCode.INVARIANT_VIOLATION),
            payload=_iso.PublishProgressResponsePayload(
                task_id=envelope.payload.task_id,
                attempt_id=envelope.payload.attempt_id,
                accepted_progress_seq=0,
                superseded=True,
            ),
        )
    return _iso.HandlerResult(
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT if response.superseded else _k.EffectStatus.COMMITTED,
        payload=response,
    )


_HANDLER_TABLE: Final[tuple[tuple[_iso.OperationKind, _TypedHandler], ...]] = (
    (_iso.OperationKind.VALIDATE_AND_RENEW_REGISTRATION, _handle_registration),
    (_iso.OperationKind.PUBLISH_MACHINE_SNAPSHOT, _handle_machine_snapshot),
    (_iso.OperationKind.OBSERVE_SCOPE_STATE, _handle_observe_scope),
    (_iso.OperationKind.OBSERVE_CANDIDATES, _handle_observe_candidates),
    (_iso.OperationKind.COMMIT_CLAIM, _handle_commit_claim),
    (_iso.OperationKind.AUTHORIZE_LAUNCH, _handle_authorize_launch),
    (_iso.OperationKind.RECONCILE_TX, _handle_reconcile_tx),
    (_iso.OperationKind.SYNC_RUNNING_ATTEMPT, _handle_sync_running),
    (_iso.OperationKind.COMMIT_TERMINATION_SIGNAL, _handle_termination_signal),
    (_iso.OperationKind.COMMIT_TERMINAL_ATTEMPT, _handle_terminal_attempt),
    (_iso.OperationKind.ADVANCE_OBLIGATION_STEP, _handle_advance_obligation),
    (_iso.OperationKind.PUBLISH_PROGRESS, _handle_publish_progress),
)


def _wrap_handler(
    runtime_root: Path,
    guard: StorageBindingAuthorityGuard,
    op_kind: _iso.OperationKind,
    fn: _TypedHandler,
    outbox_continuations: dict[str, tuple[tuple[Any, ...], Any, Any]],
) -> _iso.WorkerHandler[Any, Any]:
    def _entry(
        envelope: _iso.RequestEnvelope[Any],
        actor: _k.VerifiedActor,
        fence: WorkerMutationFence,
        budget: _k.WorkBudget,
    ) -> _iso.HandlerResult[Any]:
        verify_policy = (op_kind in _VERIFY_POLICY_OPS) or (
            op_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
            and getattr(envelope.payload, "require_enabled_binding", False)
        )
        ctx = _open_ctx(
            runtime_root,
            guard,
            envelope,
            actor,
            fence,
            verify_policy=verify_policy,
            outbox_continuations=outbox_continuations,
        )
        if _iso.is_operation_mutating(_iso.OPERATION_CONTRACTS[op_kind], envelope.payload):
            with _s.fenced_mutations(ctx.mutation_fence):
                return fn(ctx, envelope, budget)
        return fn(ctx, envelope, budget)

    return _entry


def build_worker_registry(
    runtime_root: Path,
    *,
    authority_guard: StorageBindingAuthorityGuard | None = None,
) -> _iso.FrozenHandlerRegistry:
    """Build and freeze the exhaustive 12-family worker ``HandlerRegistry``."""
    resolved = Path(runtime_root)
    guard = StorageBindingAuthorityGuard(resolved) if authority_guard is None else authority_guard
    outbox_continuations: dict[str, tuple[tuple[Any, ...], Any, Any]] = {}
    registry = _iso.HandlerRegistry()
    for op_kind, fn in _HANDLER_TABLE:
        registry.register(op_kind, _wrap_handler(resolved, guard, op_kind, fn, outbox_continuations))
    return registry.freeze()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="qexp isolated worker entrypoint")
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("pool", "oneshot"))
    parser.add_argument("--channel-fd", required=True, type=int)
    parser.add_argument("--slot-fd", type=int, default=None)
    parser.add_argument("--slot-index", type=int, default=None)
    args = parser.parse_args(argv)
    if args.channel_fd < 0:
        parser.error("--channel-fd must be >= 0")
    if args.mode == "pool":
        if args.slot_fd is None or args.slot_fd < 0 or args.slot_index is None or args.slot_index < 0:
            parser.error("--mode pool requires non-negative --slot-fd and --slot-index")
    elif args.slot_fd is not None or args.slot_index is not None:
        parser.error("--mode oneshot does not accept --slot-fd or --slot-index")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint invoked by ``PooledWorkerPort`` and ``OneShotIsolatedPort``."""
    args = _parse_args(argv)
    guard = StorageBindingAuthorityGuard(args.runtime_root)
    registry = build_worker_registry(args.runtime_root, authority_guard=guard)
    runtime = _iso.WorkerRuntime(args.runtime_root, registry, authority_guard=guard)
    channel = socket.socket(fileno=args.channel_fd)
    try:
        if args.mode == "pool":
            return runtime.serve_pool(channel, slot_fd=args.slot_fd, slot_index=args.slot_index)
        return runtime.serve_oneshot(channel)
    finally:
        _s.assert_lock_stack_empty()


__all__ = (
    "REGISTRY_FILENAME",
    "REGISTRY_MAX_BYTES",
    "REGISTRY_SCHEMA_VERSION",
    "ResolvedBinding",
    "StorageBindingAuthorityGuard",
    "build_worker_registry",
    "main",
)

if __name__ == "__main__":
    raise SystemExit(main())
