"""Shared worker fencing, epoch validation, and binding verification."""

from __future__ import annotations

import hashlib
import json
import stat
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from ...infrastructure.clock import ClockObservation, _boot_id, holder_safe_deadline
from ...infrastructure.filesystem import read_regular_bytes_limited
from ...layout import load_machine_registration, load_root_config, validate_root_contract
from ...runtime.lease import LeasePolicy, load_lease_policy
from ...runtime.mutation_contracts import MutationFenceCapability
from ...runtime.paths import machine_project_paths, machine_runtime_paths, shared_paths
from ...runtime.registration_authority import registration_state
from ...runtime.registration_protocol import validate_registration as validate_registration_record
from ...runtime.store import fenced_mutations, read_json_limited
from ..bindings import ProjectBinding, decode_registry
from .protocol import (
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_OPERATIONS,
    ProjectIOEpoch,
    ProjectIOProcess,
    ProjectIORequest,
)

MAX_SHARED_RECORD_BYTES = 8 * 1024 * 1024
_REGISTRATION_CACHE_MAX_MONOTONIC_SECONDS = 0.5
_REGISTRATION_WRITE_BUDGET_SECONDS = 0.5
_active_mutation_fence: ContextVar[MutationFence | None] = ContextVar("qexp_active_mutation_fence", default=None)

_ALLOWS_DISABLED_BINDING_OPERATIONS = frozenset(
    {
        "upgrade_service",
        "progress_projection",
        "legacy_capture_read",
        "legacy_capture_scan",
        "recovery_source_hold",
        "recovery_admission",
        "recovery_source_release",
        "recovery_group_authority",
        "recovery_capture_transition",
        "scheduler_reservation_reconcile",
        "authority_service",
        "authority_renewal",
        "authority_orphan_recovery",
        "authority_termination_commit",
        "authority_terminal_observe",
        "authority_terminal_publish",
        "authority_running_publish",
        "scheduling_readiness_publish",
    }
)


class ExecutorEpochFenced(RuntimeError):
    """Raised when a worker loses its local executor mutation fence."""


class BindingAuthorityChanged(RuntimeError):
    """Raised when binding authority changes across a claim mutation window."""


class AuthorityReplayBlocked(RuntimeError):
    """Raised when a stale mutation has no exact persisted target to finish."""


def read_request(paths: dict[str, Path], request_id: str) -> ProjectIORequest:
    path = paths["project_io_requests"] / f"{request_id}.json"
    return ProjectIORequest.from_dict(
        read_json_limited(path, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type="project_io_request")
    )


def read_process(paths: dict[str, Path], request_id: str) -> ProjectIOProcess:
    path = paths["project_io_processes"] / f"{request_id}.json"
    return ProjectIOProcess.from_dict(
        read_json_limited(path, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type="project_io_process")
    )


def read_epoch(paths: dict[str, Path]) -> ProjectIOEpoch:
    return ProjectIOEpoch.from_dict(
        read_json_limited(
            paths["project_io_epoch"], max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type="project_io_epoch"
        )
    )


def registration_is_eligible(registration: dict[str, Any]) -> bool:
    try:
        expires_at = datetime.fromisoformat(registration["eligibility_expires_at"].replace("Z", "+00:00"))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return registration.get("state") == "eligible" and expires_at > datetime.now(timezone.utc)


def read_worker_registry(
    runtime_root: Path, *, allow_uninitialized_empty: bool = False
) -> tuple[int, tuple[ProjectBinding, ...]]:
    paths = machine_runtime_paths(runtime_root)
    path = paths["registry"]
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if allow_uninitialized_empty:
            try:
                paths["inventory"].lstat()
            except FileNotFoundError:
                return 0, ()
        raise
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError("machine registry must be a regular non-symlink file.")
    return decode_registry(read_json_limited(path, max_bytes=MAX_SHARED_RECORD_BYTES, record_type="machine_registry"))


def current_registry_binding(request: ProjectIORequest, runtime_root: Path) -> ProjectBinding | None:
    revision, bindings = read_worker_registry(runtime_root)
    if revision != request.registry_revision:
        return None
    matching = [
        item
        for item in bindings
        if item.project_id == request.project_id
        and str(item.shared_root) == request.canonical_shared_root
        and item.machine_name == request.parameters["machine_name"]
    ]
    if len(matching) != 1:
        return None
    binding = matching[0]
    allows_disabled_binding = request.operation_kind in _ALLOWS_DISABLED_BINDING_OPERATIONS
    if (
        (binding.enabled or allows_disabled_binding)
        and binding.registration_generation == request.registration_generation
        and binding.runtime_instance_id == request.runtime_id
        and binding.runtime_root == str(runtime_root)
    ):
        return binding
    return None


def registry_binding_is_current(request: ProjectIORequest, runtime_root: Path) -> bool:
    """Recheck captured local ownership without shared I/O or a local lock."""
    try:
        return current_registry_binding(request, runtime_root) is not None
    except (FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _local_recovery_or_rename_pending(runtime_root: Path, project_id: str) -> bool:
    """Return whether local recovery or logical-rename transactions are unconfirmed."""
    try:
        runtime_paths = machine_runtime_paths(runtime_root)
    except (OSError, ValueError):
        return True
    try:
        runtime_paths["registration_transaction"].lstat()
    except FileNotFoundError:
        pass
    except OSError:
        return True
    else:
        return True
    digest = hashlib.sha256(json.dumps(project_id, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    recovery_path = runtime_paths["root"] / "project-recovery" / f"current-{digest}.json"
    try:
        metadata = recovery_path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if not stat.S_ISREG(metadata.st_mode):
        return True
    try:
        encoded = read_regular_bytes_limited(
            recovery_path, max_bytes=MAX_SHARED_RECORD_BYTES, record_type="project_recovery"
        )
        document = json.loads(encoded.decode("utf-8"))
        recovery = document.get("project_recovery")
        return not isinstance(recovery, dict) or recovery.get("phase") != "confirmed"
    except (OSError, RuntimeError, TypeError, ValueError):
        return True


def _read_healthy_clock_observation(runtime_root: Path, project_id: str) -> ClockObservation | None:
    """Read-only check of cached local clock_health; never invokes clock_capability."""
    try:
        clock_path = machine_project_paths(runtime_root, project_id)["clock_health"]
        encoded = read_regular_bytes_limited(clock_path, max_bytes=65536, record_type="clock_health")
        document = json.loads(encoded.decode("utf-8"))
        cached = document.get("clock_capability")
        if not isinstance(cached, dict) or cached.get("status") != "healthy":
            return None
        observation = ClockObservation.from_dict(cached["observation"])
        if observation.boot_id != _boot_id():
            return None
        return observation
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None


def _clock_observation_within_policy(
    observation: ClockObservation | None,
    *,
    max_clock_skew_seconds: float,
    clock_observation_max_age_seconds: float,
) -> bool:
    if observation is None:
        return False
    now_mono = time.monotonic()
    return (
        0.0 <= now_mono - observation.monotonic_observed_at <= clock_observation_max_age_seconds
        and observation.bound_at(now_mono) <= max_clock_skew_seconds
    )


def _cached_clock_is_healthy(
    runtime_root: Path,
    project_id: str,
    *,
    max_clock_skew_seconds: float,
    clock_observation_max_age_seconds: float,
) -> bool:
    """Read-only check of cached local clock_health; never invokes clock_capability."""
    observation = _read_healthy_clock_observation(runtime_root, project_id)
    return _clock_observation_within_policy(
        observation,
        max_clock_skew_seconds=max_clock_skew_seconds,
        clock_observation_max_age_seconds=clock_observation_max_age_seconds,
    )


def _read_lease_policy_for_fence(cfg: object) -> LeasePolicy | None:
    try:
        return load_lease_policy(cfg)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


def claim_binding_is_current(
    request: ProjectIORequest, runtime_root: Path, cfg: object, *, require_eligible: bool = True
) -> bool:
    """Revalidate both local binding generation and its Project registration."""
    active_fence = _active_mutation_fence.get()
    fence = active_fence if active_fence is not None and active_fence.matches_request(request, runtime_root) else None
    if not registry_binding_is_current(request, runtime_root):
        if fence is not None:
            fence.invalidate_registration_cache()
        return False
    if fence is not None and fence.has_valid_cached_registration(require_eligible=require_eligible):
        return True
    try:
        envelope = load_machine_registration(cfg) or {}
        registration = envelope.get("registration")
        validate_registration_record(registration, request.project_id, cfg)
        is_valid = bool(
            isinstance(registration, dict)
            and registration.get("project_id") == request.project_id
            and registration.get("shared_root") == request.canonical_shared_root
            and registration.get("machine_name") == request.parameters["machine_name"]
            and registration.get("generation") == request.registration_generation
            and registration.get("runtime_instance_id") == request.runtime_id
            and registration.get("runtime_root") == str(runtime_root)
            and (
                registration_is_eligible(registration)
                or (
                    not require_eligible
                    and registration.get("state") == "eligible"
                    and registration_state(registration) == "expired"
                )
            )
        )
        if fence is not None:
            if is_valid:
                fence.try_cache_registration(cfg, registration, require_eligible=require_eligible)
            else:
                fence.invalidate_registration_cache()
        return is_valid
    except (FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        if fence is not None:
            fence.invalidate_registration_cache()
        return False


def validate_binding(
    request: ProjectIORequest,
    runtime_root: Path,
    *,
    validate_registration: bool = True,
) -> dict[str, Any]:
    if request.operation_kind not in PROJECT_IO_OPERATIONS or request.operation_kind == "idle_decision_guard":
        raise RuntimeError("worker operation is not allowlisted.")
    shared_root = Path(request.canonical_shared_root)
    machine_name = (
        next(
            (
                target["machine_name"]
                for target in request.parameters["targets"]
                if target.get("project_id") == request.project_id
            ),
            request.parameters["targets"][0]["machine_name"],
        )
        if request.operation_kind == "scheduler_verify_primary_emptiness"
        else request.parameters["machine_name"]
    )
    is_activating_upgrade = False
    is_legacy_upgrade = False
    if request.operation_kind == "upgrade_service":
        from ...config_types import RootConfig as _RootConfig
        from ...runtime.project_format import (
            UnsupportedFormatError,
            classify_project_activation_state,
            is_ranked_queue_activating,
        )

        probe_cfg = _RootConfig(
            project_root=shared_root.parent,
            shared_root=shared_root,
            machine_name=machine_name,
            runtime_root=runtime_root,
        )
        is_activating_upgrade = is_ranked_queue_activating(probe_cfg)
        if not is_activating_upgrade:
            try:
                is_legacy_upgrade = classify_project_activation_state(probe_cfg) == "legacy"
            except UnsupportedFormatError:
                is_legacy_upgrade = False
    if is_legacy_upgrade:
        from ...config_types import RootConfig as _RootConfig
        from ...runtime.attempt_logs import log_admission_status
        from ...runtime.group_discovery.activation import validate_group_service_readiness
        from ...runtime.group_working_set import require_active_index
        from ...runtime.project_contract import validate_project_layout

        cfg = _RootConfig.from_canonical_paths(
            shared_root=shared_root,
            project_root=shared_root.parent,
            machine_name=machine_name,
            runtime_root=runtime_root,
        )
        validate_project_layout(cfg)
        readiness = log_admission_status(cfg.shared_root)
        if readiness["state"] != "ready" and readiness.get("reason") != "current_attempt_log_unavailable":
            raise RuntimeError(f"Project Attempt log readiness is unverified ({readiness['reason']}).")
        require_active_index(cfg.shared_root)
        validate_group_service_readiness(cfg.shared_root)
    else:
        cfg = load_root_config(
            shared_root,
            machine_name,
            require_initialized=False,
            allow_activating_fence=is_activating_upgrade,
        )
        if request.operation_kind == "activation_consumer_retire" and cfg.shared_root != shared_root:
            raise ValueError("Project shared root was redirected before activation consumer retirement.")
        # Claim replay reads existing evidence before enforcing log admission for a new claim.
        validate_root_contract(
            cfg,
            check_attempt_logs=request.operation_kind != "scheduler_claim",
            allow_activating_fence=is_activating_upgrade,
        )
    project_identity = read_json_limited(
        shared_paths(shared_root)["project"] / "identity.json",
        max_bytes=PROJECT_IO_MAX_RECORD_BYTES,
        record_type="project_identity",
    )
    if set(project_identity) != {"project"} or not isinstance(project_identity["project"], dict):
        raise ValueError("Project identity record is malformed.")
    identity = project_identity["project"]
    if set(identity) != {"project_id", "shared_root"}:
        raise ValueError("Project identity fields are malformed.")
    if identity["project_id"] != request.project_id or identity["shared_root"] != request.canonical_shared_root:
        raise ValueError("Project identity does not match the request binding.")
    schema_record = read_json_limited(
        shared_paths(shared_root)["schema"] / "version.json",
        max_bytes=PROJECT_IO_MAX_RECORD_BYTES,
        record_type="project_schema",
    )
    schema = schema_record.get("schema")
    if not isinstance(schema, dict) or type(schema.get("version")) is not int or schema["version"] <= 0:
        raise ValueError("Project schema identity is malformed.")
    required_capabilities = schema.get("required_capabilities", [])
    if (
        not isinstance(required_capabilities, list)
        or len(required_capabilities) > 32
        or any(not isinstance(item, str) or not item or len(item) > 128 for item in required_capabilities)
        or len(set(required_capabilities)) != len(required_capabilities)
    ):
        raise ValueError("Project schema capabilities are malformed.")
    if validate_registration:
        registration_envelope = load_machine_registration(cfg)
        registration = registration_envelope.get("registration") if isinstance(registration_envelope, dict) else None
        validate_registration_record(registration, request.project_id, cfg)
        if (
            registration.get("project_id") != request.project_id
            or registration.get("shared_root") != request.canonical_shared_root
            or registration.get("machine_name") != machine_name
            or registration.get("generation") != request.registration_generation
            or registration.get("runtime_instance_id") != request.runtime_id
            or registration.get("runtime_root") != str(runtime_root)
            or not registration_is_eligible(registration)
        ):
            raise ValueError("machine registration does not match the current request binding.")
    evidence = {
        "project_id": identity["project_id"],
        "shared_root": identity["shared_root"],
        "schema_version": schema["version"],
        "required_capabilities": list(required_capabilities),
    }
    if request.operation_kind in {"registration_renew", "validate_binding"}:
        from ...runtime.upgrade.framework import has_empty_upgrade_state

        evidence["upgrade_idle"] = has_empty_upgrade_state(cfg)
    return evidence


@dataclass(frozen=True, slots=True)
class _CachedRegistrationValidity:
    generation: str
    safe_deadline_utc: datetime
    cached_monotonic: float
    max_clock_skew_seconds: float
    clock_observation_max_age_seconds: float


@dataclass(slots=True)
class MutationFence:
    """Per-request shared-mutation fence integrated with runtime.store.fenced_mutations."""

    request: ProjectIORequest
    runtime_root: Path
    paths: dict[str, Path]
    expected_epoch: str | None = None
    write_possible: bool = False
    substage: str | None = None
    binding_checker: Callable[[], bool] | None = None
    before_mark_write: Callable[[], None] | None = None
    authorize_io: Callable[[], AbstractContextManager[None]] | None = None
    _registration_cache: _CachedRegistrationValidity | None = field(default=None, init=False, repr=False)
    _cached_lease_policy: LeasePolicy | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.expected_epoch is None:
            self.expected_epoch = self.request.executor_epoch

    @contextmanager
    def registration_cache_scope(self) -> Iterator[None]:
        token = _active_mutation_fence.set(self)
        try:
            yield
        finally:
            _active_mutation_fence.reset(token)

    def invalidate_registration_cache(self) -> None:
        self._registration_cache = None

    def matches_request(self, request: ProjectIORequest, runtime_root: Path) -> bool:
        return (
            self.runtime_root == runtime_root
            and self.request.project_id == request.project_id
            and self.request.canonical_shared_root == request.canonical_shared_root
            and self.request.registration_generation == request.registration_generation
            and self.request.runtime_id == request.runtime_id
            and self.request.parameters.get("machine_name") == request.parameters.get("machine_name")
        )

    def try_cache_registration(
        self,
        cfg: object,
        registration: dict[str, Any],
        *,
        require_eligible: bool = True,
        policy: LeasePolicy | None = None,
    ) -> None:
        if (
            not require_eligible
            or not isinstance(registration, dict)
            or registration_state(registration) != "eligible"
            or registration.get("project_id") != self.request.project_id
            or registration.get("shared_root") != self.request.canonical_shared_root
            or registration.get("machine_name") != getattr(cfg, "machine_name", None)
            or registration.get("generation") != self.request.registration_generation
            or registration.get("runtime_instance_id") != self.request.runtime_id
            or registration.get("runtime_root") != str(self.runtime_root)
        ):
            self._registration_cache = None
            return
        if _local_recovery_or_rename_pending(self.runtime_root, self.request.project_id):
            self._registration_cache = None
            return
        # _read_healthy_clock_observation only accepts cached status == "healthy",
        # which implicitly excludes holder_bound / unhealthy-clock authority modes.
        observation = _read_healthy_clock_observation(self.runtime_root, self.request.project_id)
        if observation is None:
            self._registration_cache = None
            return
        resolved_policy = policy if policy is not None else self._cached_lease_policy
        if resolved_policy is None:
            resolved_policy = _read_lease_policy_for_fence(cfg)
            if resolved_policy is None:
                self._registration_cache = None
                return
        self._cached_lease_policy = resolved_policy
        if not _clock_observation_within_policy(
            observation,
            max_clock_skew_seconds=resolved_policy.max_clock_skew_seconds,
            clock_observation_max_age_seconds=resolved_policy.clock_observation_max_age_seconds,
        ):
            self._registration_cache = None
            return
        try:
            safe_deadline_utc = holder_safe_deadline(
                registration["eligibility_expires_at"],
                2 * resolved_policy.max_clock_skew_seconds + resolved_policy.renewal_commit_margin_seconds,
            )
        except (KeyError, OverflowError, TypeError, ValueError):
            self._registration_cache = None
            return
        if datetime.now(timezone.utc) + timedelta(seconds=_REGISTRATION_WRITE_BUDGET_SECONDS) >= safe_deadline_utc:
            self._registration_cache = None
            return
        self._registration_cache = _CachedRegistrationValidity(
            generation=self.request.registration_generation,
            safe_deadline_utc=safe_deadline_utc,
            cached_monotonic=time.monotonic(),
            max_clock_skew_seconds=resolved_policy.max_clock_skew_seconds,
            clock_observation_max_age_seconds=resolved_policy.clock_observation_max_age_seconds,
        )

    def has_valid_cached_registration(self, *, require_eligible: bool = True) -> bool:
        cached = self._registration_cache
        if not require_eligible or cached is None:
            self._registration_cache = None
            return False
        if cached.generation != self.request.registration_generation:
            self._registration_cache = None
            return False
        now_mono = time.monotonic()
        if not (0.0 <= now_mono - cached.cached_monotonic <= _REGISTRATION_CACHE_MAX_MONOTONIC_SECONDS):
            self._registration_cache = None
            return False
        if (
            datetime.now(timezone.utc) + timedelta(seconds=_REGISTRATION_WRITE_BUDGET_SECONDS)
            >= cached.safe_deadline_utc
        ):
            self._registration_cache = None
            return False
        if _local_recovery_or_rename_pending(self.runtime_root, self.request.project_id):
            self._registration_cache = None
            return False
        if not _cached_clock_is_healthy(
            self.runtime_root,
            self.request.project_id,
            max_clock_skew_seconds=cached.max_clock_skew_seconds,
            clock_observation_max_age_seconds=cached.clock_observation_max_age_seconds,
        ):
            self._registration_cache = None
            return False
        return True

    def check_epoch(self) -> None:
        epoch = read_epoch(self.paths)
        if (
            not epoch.active
            or epoch.runtime_id != self.request.runtime_id
            or epoch.executor_epoch != self.expected_epoch
        ):
            raise ExecutorEpochFenced

    def check_binding(self) -> None:
        if self.binding_checker is not None:
            with self.registration_cache_scope():
                if not self.binding_checker():
                    raise BindingAuthorityChanged

    def require_current(self) -> None:
        if self.authorize_io is not None:
            with self.authorize_io():
                self.check_epoch()
                self.check_binding()
        else:
            self.check_epoch()
            self.check_binding()

    def before_write(self) -> None:
        if self.authorize_io is not None:
            with self.authorize_io():
                self.check_epoch()
                if self.before_mark_write is not None:
                    self.before_mark_write()
                self.check_binding()
        else:
            self.check_epoch()
            if self.before_mark_write is not None:
                self.before_mark_write()
            self.check_binding()
        self.write_possible = True

    def mark_substage(self, substage: str) -> None:
        self.substage = substage

    @contextmanager
    def scope(self, shared_root: Path) -> Iterator[None]:
        """Fence all shared writes under shared_root through this fence."""
        with self.registration_cache_scope():
            with fenced_mutations(shared_root, self.before_write):
                yield


@dataclass(frozen=True, slots=True)
class CallableMutationFence:
    """Adapter exposing a fencing check callable as MutationFenceCapability."""

    check: Callable[[], None]

    def before_write(self) -> None:
        self.check()


assert issubclass(MutationFence, MutationFenceCapability)
assert issubclass(CallableMutationFence, MutationFenceCapability)
