"""Upgrade orchestration and maintenance descriptor/event-flush driver."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import stat
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from functools import partial
from typing import Any

from ....project_drain import DRAIN_DIAGNOSTIC, DRAIN_DIAGNOSTIC_BYTES, has_cleanup_debt
from ....runtime.authority_scan import validate_evidence_path
from ....runtime.paths import local_paths, machine_project_paths
from ....runtime.store import read_json_limited
from ...bindings import ProjectBinding
from ...working_set import BindingTurn
from ..executor import ProjectIOProtocolError
from ..ledger import OperationLedger
from ..protocol import ProjectIORequest, ValidationIdentity
from ..scheduling.rotation import BindingRotation
from .common import TERMINAL_CLEANUP_MAX_PROBE_SECONDS, TERMINAL_CLEANUP_PROBE_SECONDS, DriverServices, ServiceKey

_EVENT_FILENAME = re.compile(r"(?:[0-9a-f]{16}|[0-9a-f]{32})\.json\Z")
_SETTLED_GATHER_RECHECK_SECONDS = 30.0


class MaintenanceAndUpgradeDriver:
    """Own Project upgrade discovery/repair and maintenance descriptor/event-flush work."""

    def __init__(self, services: DriverServices) -> None:
        self._services = services
        self.upgrade_ledger: OperationLedger[ValidationIdentity, Mapping[str, Any]] = OperationLedger(
            monotonic=services.monotonic
        )
        self.upgrade_probe_required: set[ValidationIdentity] = set()
        self.terminal_cleanup_due: dict[ValidationIdentity, float | None] = {}
        self.terminal_cleanup_delay: dict[ValidationIdentity, float] = {}

        self.maintenance_descriptor_rotation = BindingRotation(services.max_retained_intents)
        self.maintenance_descriptor_settled: dict[ValidationIdentity, BindingTurn] = {}
        self.maintenance_settled_recheck_due: dict[ValidationIdentity, float] = {}
        self.maintenance_descriptor_dirty: set[ValidationIdentity] = set()
        self.maintenance_descriptor_turns: dict[str, BindingTurn] = {}

    @property
    def upgrade_status(self) -> dict[ValidationIdentity, Mapping[str, Any]]:
        return self.upgrade_ledger.entries

    @property
    def upgrade_due(self) -> dict[ValidationIdentity, float]:
        return self.upgrade_ledger.due_at

    @staticmethod
    def maintenance_descriptor_service_key(identity: ValidationIdentity) -> ServiceKey:
        return (identity, "maintenance_descriptor_advance", "descriptor", "advance")

    def observe_upgrade_idle(self, identity: ValidationIdentity, idle: bool | None) -> None:
        if idle is True:
            self.upgrade_probe_required.discard(identity)
            self.upgrade_ledger.set(
                identity,
                {
                    "state": "idle",
                    "pending": False,
                    "can_run": False,
                    "admission_blocked": False,
                    "idle_blocking": False,
                    "next_probe_at": None,
                },
            )
            self.upgrade_ledger.clear_due(identity)
        else:
            self.upgrade_probe_required.add(identity)
            self.terminal_cleanup_delay.pop(identity, None)
            self.terminal_cleanup_due.pop(identity, None)
        if idle is not True and not self.upgrade_ledger.get(identity, {}).get("pending"):
            self.upgrade_ledger.clear_entry(identity)
            self.upgrade_ledger.clear_due(identity)

    def on_activation_replay_advanced(self, identity: ValidationIdentity, *, descriptor_unresolved: bool) -> None:
        self.maintenance_descriptor_settled.pop(identity, None)
        self.maintenance_settled_recheck_due.pop(identity, None)
        self._services.clear_service_failure(self.maintenance_descriptor_service_key(identity))
        if descriptor_unresolved:
            self.maintenance_descriptor_dirty.add(identity)

    def advance_upgrade_work(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
        *,
        await_health_observation: bool = False,
    ) -> None:
        """Apply exact journal summaries locally and offer one fair upgrade slice."""
        status, unresolved = self._services.poll_admission()
        epoch = status.get("executor_epoch")
        if not isinstance(epoch, str) or status.get("envelope") == "unknown":
            self._services.runtime.upgrade_discovery_unknown = True
            return
        self._services.observed_executor_epoch = epoch
        current = {
            identity: binding
            for binding in bindings
            if (identity := self._services.binding_identity(binding, registry_revision, epoch)) is not None
        }
        self.upgrade_ledger.prune_entries(current)
        self.terminal_cleanup_due = {key: value for key, value in self.terminal_cleanup_due.items() if key in current}
        self.terminal_cleanup_delay = {
            key: value for key, value in self.terminal_cleanup_delay.items() if key in current
        }

        self.upgrade_probe_required.intersection_update(current)
        owners = {self._services.request_identity(request).request_owner for request in unresolved}
        for request in unresolved:
            if request.operation_kind != "upgrade_service":
                continue
            identity = self._services.request_identity(request)
            if identity not in current:
                if self._services.executor.resolve_stale_upgrade_service(request.request_id, request):
                    owners.discard(identity.request_owner)
                    self._services.started_requests.discard(request.request_id)
                continue
            key = (identity, "upgrade_service", "upgrade", "advance")
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                pass
            else:
                continue
            result = self._services.executor.load_result(request.request_id)
            if result is not None and result.request != request:
                raise ProjectIOProtocolError("upgrade service result changed request identity.")
            if result is not None and result.status == "outcome_unknown":
                if self._services.executor.reset_ambiguous_upgrade_service_for_retry(request.request_id, request):
                    self._services.record_service_failure(key)
                result = None
            if result is None:
                if self._services.service_retry_is_due(key):
                    self._services.start_request(request, key)
                continue
            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            owners.discard(identity.request_owner)
            self._services.started_requests.discard(request.request_id)
            local_root = machine_project_paths(self._services.runtime.root, identity.project_id)["root"]
            diagnostic_path = local_root / DRAIN_DIAGNOSTIC
            retired = False
            try:
                if validate_evidence_path(diagnostic_path, diagnostic_path.parent):
                    diagnostic = read_json_limited(
                        diagnostic_path, max_bytes=DRAIN_DIAGNOSTIC_BYTES, record_type="Project drain warning"
                    )
                    if diagnostic.get("request_id") == request.request_id:
                        count = diagnostic.get("retired")
                        retired = type(count) is int and count > 0
                        if isinstance(diagnostic.get("warning"), str):
                            logging.getLogger(__name__).warning(
                                "Project %s terminal evidence cleanup: %s", identity.project_id, diagnostic["warning"]
                            )
            except (OSError, ValueError):
                pass
            if consumed.status == "completed":
                self.upgrade_probe_required.discard(identity)
                previous_delay = self.terminal_cleanup_delay.pop(identity, None)
                cleanup_delay = TERMINAL_CLEANUP_PROBE_SECONDS
                if previous_delay is not None and not consumed.evidence["pending"] and not retired:
                    if has_cleanup_debt(local_root):
                        cleanup_delay = min(previous_delay * 2, TERMINAL_CLEANUP_MAX_PROBE_SECONDS)
                        self.terminal_cleanup_delay[identity] = cleanup_delay
                self.terminal_cleanup_due[identity] = self._services.monotonic() + cleanup_delay
                self.upgrade_ledger.set(identity, consumed.evidence)
                self._services.clear_service_failure(key)
                delay = 1.0
                next_probe = consumed.evidence["next_probe_at"]
                if next_probe is not None:
                    due_at = datetime.fromisoformat(next_probe.replace("Z", "+00:00"))
                    delay = max(delay, (due_at - datetime.now(timezone.utc)).total_seconds())
                self.upgrade_ledger.schedule_delay(identity, delay)
            else:
                self._services.record_service_failure(key)
                previous = self.upgrade_ledger.get(identity, {})
                if previous.get("census_blocking", previous.get("idle_blocking", False)):
                    # A failed refresh cannot release an already observed upgrade fence.
                    self.upgrade_ledger.set(
                        identity, dict(previous, pending=True, can_run=False, admission_blocked=True)
                    )
                else:
                    self.upgrade_ledger.clear_entry(identity)

        upgrade_status = self.upgrade_ledger.entries
        upgrade_due = self.upgrade_ledger.due_at
        unknown = {identity.project_id for identity in current if identity not in upgrade_status}
        runtime = self._services.runtime
        runtime.upgrade_discovery_unknown = False
        runtime.upgrade_pending_projects = unknown | {
            identity.project_id for identity, evidence in upgrade_status.items() if evidence["pending"]
        }
        runtime.upgrade_idle_blocked_projects = unknown | {
            identity.project_id for identity, evidence in upgrade_status.items() if evidence["idle_blocking"]
        }
        unknown_enabled = {
            identity.project_id
            for identity, binding in current.items()
            if binding.enabled and identity.project_id in unknown
        }
        runtime.upgrade_census_blocked_projects = unknown_enabled | {
            identity.project_id
            for identity, evidence in upgrade_status.items()
            if evidence.get("census_blocking", evidence["idle_blocking"])
        }
        runtime.upgrade_admission_blocked_projects = unknown | {
            identity.project_id for identity, evidence in upgrade_status.items() if evidence["admission_blocked"]
        }
        runtime.upgrade_runnable_projects = {
            identity.project_id for identity, evidence in upgrade_status.items() if evidence["can_run"]
        }
        runtime.upgrade_probe_deadlines = {
            identity.project_id: due
            for identity, due in upgrade_due.items()
            if upgrade_status.get(identity, {}).get("pending")
        }
        runtime.upgrade_discovery_complete = not unknown
        runtime.upgrade_registry_revision = registry_revision
        now = self._services.monotonic()
        for identity, binding in current.items():
            evidence = upgrade_status.get(identity)
            if (
                await_health_observation
                and binding.enabled
                and evidence is None
                and identity not in self.upgrade_probe_required
            ):
                continue
            if not self.upgrade_ledger.is_due(identity, now=now):
                continue
            key = (identity, "upgrade_service", "upgrade", "advance")
            if not self._services.service_retry_is_due(key):
                continue
            is_settled = (
                evidence is not None and not evidence["pending"] and identity not in self.upgrade_probe_required
            )
            if is_settled:
                cleanup_due = self.terminal_cleanup_due.setdefault(identity, now + TERMINAL_CLEANUP_PROBE_SECONDS)
                if cleanup_due is not None:
                    if cleanup_due > now:
                        continue
                    if not has_cleanup_debt(machine_project_paths(runtime.root, binding.project_id)["root"]):
                        self.terminal_cleanup_delay.pop(identity, None)
                        self.terminal_cleanup_due[identity] = now + TERMINAL_CLEANUP_PROBE_SECONDS
                        continue
                    self.terminal_cleanup_due[identity] = None
            self._services.offer_new_request(
                identity,
                "upgrade_service",
                partial(self._prepare_upgrade_request, binding, registry_revision, key, is_settled=is_settled),
                "upgrade",
                is_settled_recheck=is_settled,
            )

    def upgrade_wait_detail(self, binding: ProjectBinding, revision: int) -> dict[str, Any] | None:
        identity = self._services.binding_identity(binding, revision, self._services.observed_executor_epoch)
        summary = self.upgrade_ledger.get(identity, {}).get("migration") if identity is not None else None
        if summary is None:
            return None
        return {
            "project_id": binding.project_id,
            "shared_root": str(binding.shared_root),
            "migrations": [dict(summary, detail={"machines": list(summary.get("machines", []))})],
        }

    def _prepare_upgrade_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        key: ServiceKey,
        *,
        is_settled: bool,
    ) -> None:
        identity = key[0]
        if is_settled:
            self.terminal_cleanup_delay.setdefault(identity, TERMINAL_CLEANUP_PROBE_SECONDS)
        else:
            self.terminal_cleanup_delay.pop(identity, None)
        self.terminal_cleanup_due[identity] = self._services.monotonic() + TERMINAL_CLEANUP_PROBE_SECONDS
        try:
            request = self._services.executor.prepare_upgrade_service(binding, registry_revision)
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(key)
            return
        self._services.start_request(request, key)

    def advance_maintenance_descriptor_work(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
    ) -> dict[str, Mapping[str, Any]]:
        """Advance one descriptor-maintenance slice for a fairly selected binding."""
        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status.get("executor_epoch")
        if executor_status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            return {}
        self._services.observed_executor_epoch = executor_epoch
        current: dict[ValidationIdentity, ProjectBinding] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is not None and binding.enabled and identity in self._services.validated:
                current[identity] = binding
        working_set = self._services.runtime.working_set
        self.maintenance_descriptor_settled = {
            identity: turn
            for identity, turn in self.maintenance_descriptor_settled.items()
            if identity in current
            and (working_set.is_current_turn(turn) or working_set.is_turn_observation_pending(turn))
        }
        now_mono = self._services.monotonic()
        for identity in list(self.maintenance_descriptor_settled):
            due = self.maintenance_settled_recheck_due.get(identity)
            if due is not None and due <= now_mono:
                self.maintenance_descriptor_settled.pop(identity, None)
                self.maintenance_settled_recheck_due.pop(identity, None)
        self.maintenance_settled_recheck_due = {
            identity: due
            for identity, due in self.maintenance_settled_recheck_due.items()
            if identity in self.maintenance_descriptor_settled
        }
        self.maintenance_descriptor_dirty.intersection_update(current)

        unresolved_by_id = {request.request_id: request for request in unresolved}
        self.maintenance_descriptor_turns = {
            request_id: turn
            for request_id, turn in self.maintenance_descriptor_turns.items()
            if request_id in unresolved_by_id
        }
        self._services.started_requests.intersection_update(unresolved_by_id)
        completions: dict[str, Mapping[str, Any]] = {}
        processed: set[str] = set()
        for request in unresolved:
            if request.operation_kind != "maintenance_descriptor_advance":
                continue
            identity = self._services.request_identity(request)
            binding = current.get(identity)
            if binding is None:
                if self._services.executor.resolve_stale_maintenance_descriptor(request.request_id, request):
                    unresolved_by_id.pop(request.request_id, None)
                    self._services.started_requests.discard(request.request_id)
                    self.maintenance_descriptor_dirty.discard(identity)
                    self.maintenance_descriptor_turns.pop(request.request_id, None)
                continue
            processed.add(binding.project_id)
            key = self.maintenance_descriptor_service_key(identity)
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                was_started = request.request_id in self._services.started_requests
                self._services.started_requests.discard(request.request_id)
            else:
                self._services.started_requests.add(request.request_id)
                continue

            result = self._services.executor.load_result(request.request_id)
            if result is None:
                if was_started or key not in self._services.service_ledger.backoffs:
                    self._services.record_service_failure(key)
                if self._services.service_retry_is_due(key):
                    self._services.start_request(request, key, require_current_epoch=True)
                continue
            if result.request != request:
                raise ProjectIOProtocolError("descriptor maintenance result changed request identity.")
            if result.status == "outcome_unknown":
                if self._services.executor.reset_ambiguous_maintenance_descriptor_for_retry(
                    request.request_id, request
                ):
                    self._services.record_service_failure(key)
                    if self._services.service_retry_is_due(key):
                        self._services.start_request(request, key, require_current_epoch=True)
                continue
            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            unresolved_by_id.pop(request.request_id, None)
            self._services.started_requests.discard(request.request_id)
            turn = self.maintenance_descriptor_turns.pop(request.request_id, None)
            if consumed.status == "completed":
                evidence = dict(consumed.evidence)
                completions[binding.project_id] = evidence
                state = evidence.get("maintenance_state")
                observed_newer_activation = identity in self.maintenance_descriptor_dirty
                self.maintenance_descriptor_dirty.discard(identity)
                if turn is not None:
                    working_set.acknowledge(
                        turn,
                        quiescent=(
                            not observed_newer_activation
                            and (
                                state in {"idle", "completed", "intervention"}
                                and not evidence.get("more")
                                or state == "waiting"
                                and not evidence.get("idle_blocking")
                                and not evidence.get("more")
                            )
                        ),
                    )
                if (
                    not observed_newer_activation
                    and state in {"idle", "completed", "intervention"}
                    and not evidence.get("more")
                    and turn is not None
                    and (working_set.is_current_turn(turn) or working_set.is_turn_observation_pending(turn))
                ):
                    self.maintenance_descriptor_settled.pop(identity, None)
                    self.maintenance_descriptor_settled[identity] = turn
                    self.maintenance_settled_recheck_due[identity] = (
                        self._services.monotonic() + _SETTLED_GATHER_RECHECK_SECONDS
                    )
                    while len(self.maintenance_descriptor_settled) > self._services.max_retained_intents:
                        evicted = next(iter(self.maintenance_descriptor_settled))
                        del self.maintenance_descriptor_settled[evicted]
                        self.maintenance_settled_recheck_due.pop(evicted, None)
                    self._services.clear_service_failure(key)
                    self._services.runtime.maintenance_retry_deadlines.pop(binding.project_id, None)
                    self._services.runtime.maintenance_retry_idle_blocked_projects.discard(binding.project_id)
                elif state == "waiting" and isinstance(evidence.get("next_due_at"), str):
                    due_at = datetime.fromisoformat(evidence["next_due_at"].replace("Z", "+00:00"))
                    delay = max(0.0, (due_at - datetime.now(timezone.utc)).total_seconds())
                    retry_at = self._services.monotonic() + delay
                    self._services.service_ledger.set_backoff(key, retry_at, consecutive_failures=0)
                    self._services.runtime.maintenance_retry_deadlines[binding.project_id] = (binding, retry_at)
                    if evidence.get("idle_blocking"):
                        self._services.runtime.maintenance_retry_idle_blocked_projects.add(binding.project_id)
                    else:
                        self._services.runtime.maintenance_retry_idle_blocked_projects.discard(binding.project_id)
                else:
                    self._services.clear_service_failure(key)
                    self._services.runtime.maintenance_retry_deadlines.pop(binding.project_id, None)
                    self._services.runtime.maintenance_retry_idle_blocked_projects.discard(binding.project_id)
            else:
                self._services.record_service_failure(key)

        can_start = self._services.can_start(executor_status)
        for identity in self.maintenance_descriptor_rotation.candidates(current, can_start=can_start):
            binding = current[identity]
            if identity in self.maintenance_descriptor_settled or binding.project_id in processed:
                continue
            key = self.maintenance_descriptor_service_key(identity)
            if not self._services.service_retry_is_due(key):
                continue
            self._services.offer_new_request(
                identity,
                "maintenance_descriptor_advance",
                partial(
                    self._prepare_maintenance_descriptor_request,
                    binding,
                    registry_revision,
                    key,
                ),
                "descriptor",
            )
        return completions

    def _prepare_maintenance_descriptor_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        service_key: ServiceKey,
    ) -> None:
        try:
            request = self._services.executor.prepare_maintenance_descriptor_advance(binding, registry_revision)
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self.maintenance_descriptor_turns[request.request_id] = self._services.runtime.working_set.begin_turn(
            binding, "maintenance"
        )
        self._services.start_request(request, service_key, require_current_epoch=True)

    def advance_maintenance_event_flushes(
        self,
        bindings: Sequence[ProjectBinding],
        registry_revision: int,
    ) -> dict[str, Mapping[str, Any]]:
        """Advance one digest-bound local diagnostic flush per current binding."""
        executor_status, unresolved = self._services.poll_admission()
        executor_epoch = executor_status.get("executor_epoch")
        if executor_status.get("envelope") == "unknown" or not isinstance(executor_epoch, str):
            return {}
        self._services.observed_executor_epoch = executor_epoch
        current: dict[ValidationIdentity, ProjectBinding] = {}
        for binding in bindings:
            identity = self._services.binding_identity(binding, registry_revision, executor_epoch)
            if identity is not None and binding.enabled and identity in self._services.validated:
                current[identity] = binding

        self._services.started_requests.intersection_update(request.request_id for request in unresolved)
        completions: dict[str, Mapping[str, Any]] = {}
        processed: set[str] = set()
        for request in unresolved:
            if request.operation_kind != "maintenance_flush_event":
                continue
            identity = self._services.request_identity(request)
            binding = current.get(identity)
            if binding is None:
                if self._services.executor.resolve_stale_maintenance_event(request.request_id, request):
                    self._services.started_requests.discard(request.request_id)
                continue
            processed.add(binding.project_id)
            key = (identity, "maintenance_flush_event", "events", "flush")
            try:
                self._services.executor._load_process(request.request_id)
            except FileNotFoundError:
                self._services.started_requests.discard(request.request_id)
            else:
                self._services.started_requests.add(request.request_id)
                continue
            result = self._services.executor.load_result(request.request_id)
            if result is None:
                if self._services.service_retry_is_due(key):
                    self._services.start_request(request, key)
                continue
            if result.request != request:
                raise ProjectIOProtocolError("maintenance event result changed request identity.")
            if result.status == "outcome_unknown":
                if self._services.executor.reset_ambiguous_maintenance_event_for_retry(request.request_id, request):
                    self._services.record_service_failure(key)
                    if self._services.service_retry_is_due(key):
                        self._services.start_request(request, key)
                continue
            consumed = self._services.executor.consume(request.request_id, request)
            if consumed is None:
                continue
            self._services.started_requests.discard(request.request_id)
            if consumed.status == "completed":
                evidence = dict(consumed.evidence)
                completions[binding.project_id] = evidence
                if evidence.get("outcome") == "flushed" or evidence.get("reason") in {
                    "invalid_event",
                    "identity_mismatch",
                }:
                    if self._services.executor.retire_maintenance_event_source(request):
                        self._services.clear_service_failure(key)
                    else:
                        self._services.record_service_failure(key)
                else:
                    self._services.record_service_failure(key)
            else:
                self._services.record_service_failure(key)

        if not self._services.can_start(executor_status):
            return completions
        for identity, binding in current.items():
            if binding.project_id in processed:
                continue
            key = (identity, "maintenance_flush_event", "events", "flush")
            if not self._services.service_retry_is_due(key):
                continue
            candidate = self._next_local_event(binding.project_id)
            if candidate is None:
                continue
            bucket, filename, event_id, digest = candidate
            self._services.offer_new_request(
                identity,
                "maintenance_flush_event",
                partial(
                    self._prepare_maintenance_event_flush_request,
                    binding,
                    registry_revision,
                    bucket,
                    filename,
                    event_id,
                    digest,
                    key,
                ),
                bucket,
                filename,
                event_id,
                digest,
            )
        return completions

    def _prepare_maintenance_event_flush_request(
        self,
        binding: ProjectBinding,
        registry_revision: int,
        bucket: str,
        filename: str,
        event_id: str,
        digest: str,
        service_key: ServiceKey,
    ) -> None:
        try:
            request = self._services.executor.prepare_maintenance_flush_event(
                binding,
                registry_revision,
                bucket=bucket,
                filename=filename,
                event_id=event_id,
                sha256=digest,
            )
        except (OSError, RuntimeError, ValueError):
            self._services.record_service_failure(service_key)
            return
        self._services.start_request(request, service_key)

    def _next_local_event(self, project_id: str) -> tuple[str, str, str, str] | None:
        root = local_paths(self._services.runtime.project_paths(project_id)["root"])["events"]
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            root_fd = os.open(root, directory_flags)
        except (FileNotFoundError, OSError):
            return None
        try:
            root_metadata = os.fstat(root_fd)
            if not stat.S_ISDIR(root_metadata.st_mode) or root_metadata.st_uid != os.geteuid():
                return None
            with os.scandir(root_fd) as entries:
                buckets = sorted(
                    (entry.name, entry.inode())
                    for entry in entries
                    if entry.is_dir(follow_symlinks=False) and entry.name not in {".", ".."}
                )
            for bucket_name, bucket_inode in buckets:
                try:
                    bucket_fd = os.open(bucket_name, directory_flags, dir_fd=root_fd)
                except (FileNotFoundError, OSError):
                    continue
                try:
                    bucket_metadata = os.fstat(bucket_fd)
                    if (
                        not stat.S_ISDIR(bucket_metadata.st_mode)
                        or bucket_metadata.st_uid != os.geteuid()
                        or bucket_metadata.st_ino != bucket_inode
                    ):
                        continue
                    with os.scandir(bucket_fd) as entries:
                        candidates = sorted(
                            (entry.name, entry.inode())
                            for entry in entries
                            if _EVENT_FILENAME.fullmatch(entry.name) and entry.is_file(follow_symlinks=False)
                        )
                    for filename, file_inode in candidates:
                        try:
                            metadata = os.stat(filename, dir_fd=bucket_fd, follow_symlinks=False)
                            if (
                                not stat.S_ISREG(metadata.st_mode)
                                or metadata.st_uid != os.geteuid()
                                or metadata.st_nlink != 1
                                or metadata.st_size > 65_536
                                or metadata.st_ino != file_inode
                            ):
                                continue
                            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
                            descriptor = os.open(filename, flags, dir_fd=bucket_fd)
                            with os.fdopen(descriptor, "rb") as handle:
                                opened = os.fstat(handle.fileno())
                                encoded = handle.read(65_537)
                        except (FileNotFoundError, OSError):
                            continue
                        if len(encoded) > 65_536 or (opened.st_dev, opened.st_ino) != (
                            metadata.st_dev,
                            metadata.st_ino,
                        ):
                            continue
                        return (
                            bucket_name,
                            filename,
                            filename.removesuffix(".json"),
                            hashlib.sha256(encoded).hexdigest(),
                        )
                finally:
                    os.close(bucket_fd)
            return None
        finally:
            os.close(root_fd)
