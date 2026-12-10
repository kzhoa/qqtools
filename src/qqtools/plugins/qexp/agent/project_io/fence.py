"""Shared worker fencing, epoch validation, and binding verification."""

from __future__ import annotations

import stat
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ...layout import load_machine_registration, load_root_config, validate_root_contract
from ...runtime.paths import machine_runtime_paths, shared_paths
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


def claim_binding_is_current(
    request: ProjectIORequest, runtime_root: Path, cfg: object, *, require_eligible: bool = True
) -> bool:
    """Revalidate both local binding generation and its Project registration."""
    if not registry_binding_is_current(request, runtime_root):
        return False
    try:
        envelope = load_machine_registration(cfg) or {}
        registration = envelope.get("registration")
        validate_registration_record(registration, request.project_id, cfg)
        return bool(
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
    except (FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError):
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
    cfg = load_root_config(shared_root, machine_name)
    if request.operation_kind == "activation_consumer_retire" and cfg.shared_root != shared_root:
        raise ValueError("Project shared root was redirected before activation consumer retirement.")
    # Claim replay reads existing evidence before enforcing log admission for a new claim.
    validate_root_contract(cfg, check_attempt_logs=request.operation_kind != "scheduler_claim")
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

    def __post_init__(self) -> None:
        if self.expected_epoch is None:
            self.expected_epoch = self.request.executor_epoch

    def check_epoch(self) -> None:
        epoch = read_epoch(self.paths)
        if (
            not epoch.active
            or epoch.runtime_id != self.request.runtime_id
            or epoch.executor_epoch != self.expected_epoch
        ):
            raise ExecutorEpochFenced

    def check_binding(self) -> None:
        if self.binding_checker is not None and not self.binding_checker():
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
        with fenced_mutations(shared_root, self.before_write):
            yield
