"""Machine control plane."""

from __future__ import annotations

import math
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Callable, Mapping, Protocol

from ..gpu_policy import (
    GpuDiscovery,
    GpuPolicyView,
    GpuReservationPolicy,
    discover_gpu_inventory,
    parse_environment_gpu_ids,
    persist_gpu_policy_observation,
    resolve_gpu_policy,
)
from ..runtime.records import utc_now
from ..runtime.resources.reservations import reservation_snapshot
from ..runtime.store import atomic_replace
from ..runtime.work_budget import RuntimeDiagnostics, activate_diagnostics, diagnostic_increment
from .context import MachineRuntime, ProjectBinding
from .control_plane_health import ControlPlaneHealth
from .deadlines import advance_deadline
from .helpers import _read_pid
from .project_io.controller import ProjectIOController
from .scheduler_diagnostics import MAX_AUTOMATIC_RETIREMENTS, SchedulerDiagnosticStore

_MIN_MACHINE_SNAPSHOT_INTERVAL_SECONDS = 1.0
_INITIAL_CONTROL_PLANE_BINDINGS = 64
_SCHEDULER_DIAGNOSTIC_READ_LIMIT = 32
_HEARTBEAT_FINDING_REASONS = frozenset(
    {
        "heartbeat_thread_stopped",
        "heartbeat_cycle_stalled",
        "heartbeat_repeated_failure",
        "heartbeat_diagnostic_coverage_loss",
    }
)


class ControlPlaneStopBlockedError(RuntimeError):
    """A control-plane thread remained alive after a bounded stop attempt."""

    def __init__(self, *, instance_id: str, heartbeat_thread_alive: bool, authority_thread_alive: bool) -> None:
        self.reason = "recovery_blocked"
        self.instance_id = instance_id
        self.heartbeat_thread_alive = heartbeat_thread_alive
        self.authority_thread_alive = authority_thread_alive
        self.authority_liveness = authority_thread_alive
        super().__init__(
            "recovery_blocked: control-plane stop left live thread(s) "
            f"instance_id={instance_id!r} heartbeat_thread_alive={heartbeat_thread_alive} "
            f"authority_thread_alive={authority_thread_alive}"
        )


@contextmanager
def _measure_authority_phase(sample: dict[str, Any], phase: str) -> Iterator[None]:
    started = time.monotonic()
    try:
        yield
    finally:
        sample["phase_seconds"][phase] = max(0.0, time.monotonic() - started)


class _SchedulerWake(Protocol):
    def set(self) -> None: ...


class _MachineControlPlane:
    """Run deadline-sensitive heartbeats and authority renewal outside dispatch scans."""

    def __init__(
        self,
        runtime: MachineRuntime,
        *,
        instance_id: str,
        loop_interval: float,
        started_at: str,
        available_gpus: list[int] | None,
        scheduler_wakeup: _SchedulerWake | None = None,
        private_log: Callable[[str], None] | None = None,
        publish_instance_evidence: Callable[[Mapping[str, object]], bool] | None = None,
    ) -> None:
        if not math.isfinite(loop_interval) or loop_interval <= 0:
            raise ValueError("control-plane interval must be finite and positive")
        self._runtime = runtime
        self._runtime.authority_ready_generations = {}
        self._instance_id = instance_id
        self._loop_interval = loop_interval
        self._started_at = started_at
        self._available_gpus = list(available_gpus) if available_gpus is not None else None
        self._scheduler_wakeup = scheduler_wakeup
        self._private_log = private_log
        self._publish_instance_evidence = publish_instance_evidence
        self._health = ControlPlaneHealth(
            self._runtime.root,
            instance_id=self._instance_id,
            interval_seconds=self._loop_interval,
            private_log=private_log,
            publish_instance_evidence=publish_instance_evidence,
        )
        self._scheduler_diagnostics = SchedulerDiagnosticStore(self._runtime.root)
        self._registry_revision: int | None = None
        self._stop_event = threading.Event()
        self._next_authority_project: str | None = None
        self._authority_snapshot: dict[str, Any] | None = None
        self._heartbeat_snapshot: dict[str, Any] | None = None
        self._heartbeat_cycle_count = 0
        self._authority_cycle_count = 0
        self._authority_skipped_intervals = 0
        self._last_authority_diagnostics_at: float | None = None
        self._authority_thread = threading.Thread(
            target=self._run_authority_loop,
            name="qexp-machine-authority",
            daemon=True,
        )
        self._heartbeat_thread = threading.Thread(
            target=self._run_heartbeat_loop,
            name="qexp-machine-heartbeat",
            daemon=True,
        )

    def start(self) -> None:
        """Publish initial liveness before starting the control loops."""
        try:
            self._publish_heartbeat()
        except Exception as exc:
            self._log_heartbeat_exception(exc)
        self._authority_thread.start()
        self._heartbeat_thread.start()

    def stop(self, *, join_timeout: float = 2.0) -> None:
        """Stop control loops before publishing the terminal machine snapshot."""
        if (
            type(join_timeout) not in {int, float}
            or isinstance(join_timeout, bool)
            or not math.isfinite(float(join_timeout))
            or join_timeout < 0
        ):
            raise ValueError("join_timeout must be a finite nonnegative number")
        self._stop_event.set()
        deadline = time.monotonic() + float(join_timeout)
        for thread in (self._authority_thread, self._heartbeat_thread):
            if not thread.is_alive():
                continue
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)

        cleanup_error: Exception | None = None
        authority_thread_alive = self._authority_thread.is_alive()
        heartbeat_thread_alive = self._heartbeat_thread.is_alive()
        if authority_thread_alive or heartbeat_thread_alive:
            raise ControlPlaneStopBlockedError(
                instance_id=self._instance_id,
                heartbeat_thread_alive=heartbeat_thread_alive,
                authority_thread_alive=authority_thread_alive,
            ) from cleanup_error
        if cleanup_error is not None:
            raise cleanup_error

    def _supervised_bindings(self) -> list[ProjectBinding]:
        revision, registered = self._runtime.load_registry_snapshot()
        if (
            self._registry_revision is not None
            and revision != self._registry_revision
            and self._scheduler_wakeup is not None
        ):
            self._scheduler_wakeup.set()
        self._registry_revision = revision
        self._runtime.working_set.reconcile(registered, revision=revision)
        # Registry discovery is machine-local. Shared status is checked inside
        # each project's turn, so it cannot delay selection of all projects.
        return self._runtime.working_set.resident_bindings()

    def _ordered_authority_bindings(self, bindings: list[ProjectBinding]) -> list[ProjectBinding]:
        """Rotate the leading project without treating order as write eligibility.

        Every selected binding is still visited each cycle. This reduces fixed
        positional disadvantage; it is NOT a record budget or I/O time limit.
        """
        if not bindings:
            self._next_authority_project = None
            return []
        project_ids = [binding.project_id for binding in bindings]
        try:
            start = project_ids.index(self._next_authority_project)
        except ValueError:
            start = 0
        ordered = bindings[start:] + bindings[:start]
        self._next_authority_project = ordered[(16 if len(ordered) > 16 else 1) % len(ordered)].project_id
        return ordered

    def _run_authority_cycle(self) -> float:
        if not isinstance(getattr(self._runtime, "project_io_controller", None), ProjectIOController):
            raise RuntimeError("isolated authority cycle requires runtime.project_io_controller (ProjectIOController).")
        return self._run_isolated_authority_cycle()

    def _run_isolated_authority_cycle(self) -> float:
        """Record local control-plane state while dispatch owns Project I/O."""
        started = time.monotonic()
        self._authority_cycle_count += 1
        sample: dict[str, Any] = {
            "protocol_version": 1,
            "diagnostic_only": True,
            "isolated_owner": "project_io_dispatch",
            "instance_id": self._instance_id,
            "sequence": self._authority_cycle_count,
            "observation_status": "completed",
            "project_count": None,
            "phase_seconds": {},
            "projects": [],
            "schedule": None,
        }
        try:
            with _measure_authority_phase(sample, "registry"):
                bindings = self._ordered_authority_bindings(self._supervised_bindings())
        except (OSError, RuntimeError, ValueError) as exc:
            self._runtime.authority_ready_generations.clear()
            sample["observation_status"] = "registry_unavailable"
            sample["error_type"] = type(exc).__name__
            self._finish_authority_sample(sample, started, self._loop_interval)
            return self._loop_interval
        sample["project_count"] = len(bindings)
        # Isolated dispatch prunes readiness against the actual registry.
        # This diagnostic sample contains only the resident rotation.
        for binding in bindings[:_INITIAL_CONTROL_PLANE_BINDINGS]:
            sample["projects"].append(
                {
                    "project_id": binding.project_id,
                    "registration_generation": binding.registration_generation,
                    "observation_status": "dispatch_owner",
                    "ready": self._runtime.authority_ready_generations.get(binding.project_id)
                    == binding.registration_generation,
                }
            )
        self._finish_authority_sample(sample, started, self._loop_interval)
        return self._loop_interval

    def _finish_authority_sample(self, sample: dict[str, Any], started: float, interval: float) -> None:
        sample["sampled_at"] = utc_now()
        sample["work_seconds"] = max(0.0, time.monotonic() - started)
        sample["interval_seconds"] = interval
        self._health.update_authority(sample)
        self._health.persist(heartbeat_thread_alive=self._heartbeat_thread_liveness())
        # Publish only complete snapshots. The heartbeat thread never observes
        # lists or dictionaries while the authority thread is mutating them.
        self._authority_snapshot = sample

    def _heartbeat_thread_liveness(self) -> bool | None:
        """Return actual heartbeat thread liveness when the thread has been started."""
        thread = self._heartbeat_thread
        if thread.ident is None:
            return None
        return thread.is_alive()

    def monitor_health(self) -> dict[str, object]:
        """Watch heartbeat liveness and reconcile bounded scheduler findings."""
        heartbeat_thread_alive = self._heartbeat_thread_liveness()
        if isinstance(heartbeat_thread_alive, bool):
            try:
                self._health.monitor_heartbeat(heartbeat_thread_alive)
            except Exception:
                self._health.record_diagnostic_coverage_loss("health_monitor")
            else:
                self._health.record_diagnostic_coverage_recovery("health_monitor")
        has_current_publications = False
        try:
            controller = getattr(self._runtime, "project_io_controller", None)
            publications = (
                controller.machine_snapshot_health_view(limit=8)
                if isinstance(controller, ProjectIOController)
                else {"total": 0, "omitted_count": 0, "items": []}
            )
            self._health.update_project_snapshot_publications(publications)
            has_current_publications = True
        except Exception:
            self._health.record_diagnostic_coverage_loss("project_snapshot_health")
        else:
            self._health.record_diagnostic_coverage_recovery("project_snapshot_health")
        self._health.update_snapshot_batch_error(getattr(self._runtime, "snapshot_batch_error", None))
        try:
            controller = getattr(self._runtime, "project_io_controller", None)
            renewals = (
                controller.registration_renewal_health_view(limit=8)
                if isinstance(controller, ProjectIOController)
                else None
            )
            self._health.update_project_registration_renewals(renewals)
        except Exception:
            self._health.update_project_registration_renewals(None)
            self._health.record_diagnostic_coverage_loss("project_registration_renewal_health")
        else:
            self._health.record_diagnostic_coverage_recovery("project_registration_renewal_health")
        try:
            self._health.persist(heartbeat_thread_alive=heartbeat_thread_alive)
        except Exception:
            self._health.record_diagnostic_coverage_loss("health_monitor_persistence")
        snapshot = self._health.snapshot(heartbeat_thread_alive=heartbeat_thread_alive)
        if not has_current_publications:
            snapshot.pop("project_snapshot_publications", None)
        try:
            self._reconcile_scheduler_findings(snapshot)
        except Exception:
            self._health.record_diagnostic_coverage_loss("scheduler_diagnostics")
        else:
            self._health.record_diagnostic_coverage_recovery("scheduler_diagnostics")
        return self._health.snapshot(heartbeat_thread_alive=heartbeat_thread_alive)

    def _reconcile_scheduler_findings(self, snapshot: Mapping[str, object]) -> None:
        """Publish current findings and reconcile exact recovery evidence."""
        store = self._scheduler_diagnostics
        pending_snapshots = self._resolve_snapshot_findings(store, snapshot)
        active = store.active_view(
            producer="control_plane_health", scope="agent_instance", limit=_SCHEDULER_DIAGNOSTIC_READ_LIMIT
        )
        self._require_scheduler_diagnostic_read(active)
        findings = self._current_scheduler_findings(snapshot)
        for finding in findings:
            identity = finding["identity"]
            if self._snapshot_finding_binding(identity) in pending_snapshots:
                continue
            store.observe_finding(
                identity=identity,
                severity="fault",
                source_revision=finding["source_revision"],
                details=finding["details"],
                observed_at=finding["observed_at"],
            )

        desired = [finding["identity"] for finding in findings]
        for item in self._scheduler_items(active):
            identity = item.get("identity")
            if not isinstance(identity, Mapping):
                continue
            if identity.get("target_id") != self._instance_id:
                continue
            if identity.get("runtime_id") != self._runtime.instance_id:
                continue
            if identity.get("reason_code") not in _HEARTBEAT_FINDING_REASONS:
                continue
            if any(identity == candidate for candidate in desired):
                continue
            self._resolve_scheduler_finding(store, item, maintenance=True)

    def _resolve_snapshot_findings(
        self, store: SchedulerDiagnosticStore, snapshot: Mapping[str, object]
    ) -> set[tuple[str, str]]:
        controller = getattr(self._runtime, "project_io_controller", None)
        disabled_bindings: set[tuple[str, str]] = set()
        try:
            _, registered = self._runtime.load_registry_snapshot()
            disabled_bindings = {
                (item.project_id, item.registration_generation) for item in registered if not item.enabled
            }
        except (OSError, RuntimeError, ValueError):
            disabled_bindings = set()
        sampled_successes: dict[tuple[str, str], tuple[int | None, str]] = {}
        if not isinstance(controller, ProjectIOController):
            for publication in self._snapshot_publication_items(snapshot):
                if publication.get("stage") != "published":
                    continue
                identity = self._project_snapshot_finding_identity(publication)
                binding = self._snapshot_finding_binding(identity)
                published_at = publication.get("last_published_at")
                sequence = self._publication_sequence(publication.get("publication_sequence"))
                if binding is not None and isinstance(published_at, str) and sequence != 0:
                    sampled_successes[binding] = (sequence, published_at)
            if not sampled_successes and not disabled_bindings:
                return set()
        active = store.active_findings_for_target(
            producer="control_plane_health",
            runtime_id=self._runtime.instance_id,
            target_id=self._instance_id,
            reason="project_snapshot_overdue",
        )
        self._require_scheduler_diagnostic_read(active)
        pending: set[tuple[str, str]] = set()
        resolution_attempts = 0
        for item in self._scheduler_items(active):
            identity = item.get("identity")
            if not isinstance(identity, Mapping):
                continue
            binding = self._snapshot_finding_binding(identity)
            if binding is None:
                continue
            if binding not in disabled_bindings:
                if isinstance(controller, ProjectIOController):
                    success = controller.machine_snapshot_latest_success(
                        runtime_id=self._runtime.instance_id,
                        agent_instance_id=self._instance_id,
                        project_id=binding[0],
                        registration_generation=binding[1],
                    )
                else:
                    success = sampled_successes.get(binding)
                if success is None or not self._has_later_snapshot_success(item, *success):
                    continue
            if resolution_attempts >= MAX_AUTOMATIC_RETIREMENTS:
                pending.add(binding)
                continue
            resolution_attempts += 1
            if not self._resolve_scheduler_finding(store, item, maintenance=True):
                pending.add(binding)
        return pending

    def _snapshot_finding_binding(self, identity: Mapping[str, object]) -> tuple[str, str] | None:
        project = identity.get("project_id")
        generation = identity.get("registration_generation")
        if (
            identity.get("runtime_id") == self._runtime.instance_id
            and identity.get("target_id") == self._instance_id
            and identity.get("scope_type") == "project_binding"
            and identity.get("operation_kind") == "machine_snapshot_publish"
            and isinstance(project, str)
            and isinstance(generation, str)
        ):
            return project, generation
        return None

    @staticmethod
    def _publication_sequence(value: object) -> int | None:
        return value if type(value) is int and 0 <= value < (1 << 63) else None

    def _has_later_snapshot_success(self, item: Mapping[str, object], sequence: int | None, published_at: str) -> bool:
        revision = item.get("source_revision")
        previous = (
            self._publication_sequence(revision.get("publication_sequence")) if isinstance(revision, Mapping) else None
        )
        if sequence is not None and previous is not None:
            return sequence > previous
        last_observed_at = item.get("last_observed_at")
        if not isinstance(last_observed_at, str):
            return False
        try:
            published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            observed = datetime.fromisoformat(last_observed_at.replace("Z", "+00:00"))
            return published.tzinfo is not None and observed.tzinfo is not None and published > observed
        except ValueError:
            return False

    @staticmethod
    def _require_scheduler_diagnostic_read(view: Mapping[str, object]) -> None:
        reason = view.get("reason")
        if reason not in {
            None,
            "store_not_initialized",
            "recovery_pending",
            "active_overflow",
            "probe_coverage_incomplete",
        }:
            raise OSError(f"scheduler diagnostic read unavailable: {reason}")

    @staticmethod
    def _scheduler_items(view: Mapping[str, object]) -> list[Mapping[str, object]]:
        items = view.get("items")
        if not isinstance(items, list):
            return []
        return [item for item in items if isinstance(item, Mapping)]

    def _snapshot_publication_items(self, snapshot: Mapping[str, object]) -> list[Mapping[str, object]]:
        publications = snapshot.get("project_snapshot_publications")
        return self._scheduler_items(publications) if isinstance(publications, Mapping) else []

    def _resolve_scheduler_finding(
        self, store: SchedulerDiagnosticStore, item: Mapping[str, object], *, maintenance: bool = False
    ) -> bool:
        identity = item.get("identity")
        episode = item.get("episode")
        observation_revision = item.get("observation_revision")
        source_revision = item.get("source_revision")
        if (
            not isinstance(identity, Mapping)
            or not isinstance(episode, str)
            or type(observation_revision) is not int
            or not isinstance(source_revision, Mapping)
        ):
            return False
        return store.resolve_finding(
            identity=identity,
            episode=episode,
            observation_revision=observation_revision,
            source_revision=source_revision,
            resolved_at=utc_now(),
            maintenance=maintenance,
        )

    def _current_scheduler_findings(self, snapshot: Mapping[str, object]) -> list[dict[str, object]]:
        heartbeat = snapshot.get("heartbeat")
        heartbeat = heartbeat if isinstance(heartbeat, Mapping) else {}
        state = heartbeat.get("state")
        reason = {
            "stopped": "heartbeat_thread_stopped",
            "stalled": "heartbeat_cycle_stalled",
            "degraded": "heartbeat_repeated_failure",
        }.get(state)
        cycle_sequence = self._bounded_health_fact(heartbeat.get("cycle_sequence"))
        source_revision = {
            "cycle_sequence": cycle_sequence,
            "consecutive_failures": self._bounded_health_fact(heartbeat.get("consecutive_failures")),
            "missed_deadlines": self._bounded_health_fact(heartbeat.get("missed_deadlines")),
            "coverage_loss_count": self._bounded_health_fact(heartbeat.get("diagnostic_coverage_loss_count")),
        }
        observed_at = utc_now()
        findings: list[dict[str, object]] = []
        if reason is not None:
            findings.append(
                {
                    "identity": self._scheduler_finding_identity(reason),
                    "source_revision": source_revision,
                    "details": {"outcome": state},
                    "observed_at": observed_at,
                }
            )
        if heartbeat.get("diagnostic_coverage_degraded") is True:
            findings.append(
                {
                    "identity": self._scheduler_finding_identity("heartbeat_diagnostic_coverage_loss"),
                    "source_revision": source_revision,
                    "details": {"coverage": "degraded"},
                    "observed_at": observed_at,
                }
            )
        for publication in self._snapshot_publication_items(snapshot):
            if publication.get("overdue") is not True:
                continue
            identity = self._project_snapshot_finding_identity(publication)
            if self._snapshot_finding_binding(identity) is None:
                continue
            revision = {
                "registry_revision": self._bounded_health_fact(publication.get("registry_revision")),
                "consecutive_failures": self._bounded_health_fact(publication.get("consecutive_failures")),
            }
            sequence = self._publication_sequence(publication.get("publication_sequence"))
            if sequence is not None:
                revision["publication_sequence"] = sequence
            stage = publication.get("stage")
            details = {"progress": stage if isinstance(stage, str) else "unknown"}
            for key in ("request_id", "executor_epoch"):
                value = publication.get(key)
                if isinstance(value, str):
                    details[key] = value
            findings.append(
                {
                    "identity": identity,
                    "source_revision": revision,
                    "details": details,
                    "observed_at": observed_at,
                }
            )
        return findings

    @staticmethod
    def _project_snapshot_finding_identity(publication: Mapping[str, object]) -> dict[str, object]:
        return {
            "producer": "control_plane_health",
            "reason_code": "project_snapshot_overdue",
            "component": "control_plane",
            "stage": "snapshot_publication",
            "check": "progress",
            "scope_type": "project_binding",
            "runtime_id": publication.get("runtime_id"),
            "target_id": publication.get("agent_instance_id"),
            "project_id": publication.get("project_id"),
            "registration_generation": publication.get("registration_generation"),
            "operation_kind": "machine_snapshot_publish",
        }

    def _scheduler_finding_identity(self, reason: str) -> dict[str, object]:
        return {
            "producer": "control_plane_health",
            "reason_code": reason,
            "component": "control_plane",
            "stage": "heartbeat",
            "check": "liveness",
            "scope_type": "agent_instance",
            "target_id": self._instance_id,
            "runtime_id": self._runtime.instance_id,
        }

    @staticmethod
    def _bounded_health_fact(value: object) -> int:
        if type(value) is not int or value < 0:
            return 0
        return min((1 << 31) - 1, value)

    def _publish_authority_diagnostics(self) -> None:
        """Best-effort local diagnostics, never consulted for authority decisions."""
        heartbeat_thread_alive = self._heartbeat_thread_liveness()
        self._health.persist(heartbeat_thread_alive=heartbeat_thread_alive)
        snapshot = self._authority_snapshot
        if snapshot is None:
            return
        now = time.monotonic()
        previous = self._last_authority_diagnostics_at
        if previous is not None and now - previous < max(1.0, self._loop_interval):
            return
        # Rate-limit failed writes too, avoiding a new storage-outage hot loop.
        self._last_authority_diagnostics_at = now
        try:
            atomic_replace(
                self._runtime.root / "authority_control_plane.json",
                {
                    "authority_control_plane": {
                        **snapshot,
                        "heartbeat": self._heartbeat_snapshot,
                        "control_plane_health": self._health.snapshot(heartbeat_thread_alive=heartbeat_thread_alive),
                    }
                },
            )
        except Exception:
            self._health.record_diagnostic_coverage_loss("authority_snapshot")
        else:
            self._health.record_diagnostic_coverage_recovery("authority_snapshot")

    def _gpu_policy_view(self, reserved_gpu_ids: set[int]) -> GpuPolicyView:
        """Resolve current policy without holding reservation or shared-project locks."""
        if self._available_gpus is None:
            discovery = discover_gpu_inventory()
        else:
            injected = tuple(sorted(set(self._available_gpus)))
            discovery = GpuDiscovery(injected, "empty" if not injected else "available", "injected")
        environment_gpu_ids, environment_status = parse_environment_gpu_ids()
        reservation_policy = GpuReservationPolicy(discovery, environment_gpu_ids, environment_status)
        view = resolve_gpu_policy(
            self._runtime.root,
            discovery=discovery,
            environment_gpu_ids=environment_gpu_ids,
            environment_status=environment_status,
        ).with_reservations(reserved_gpu_ids)
        persist_gpu_policy_observation(
            self._runtime,
            instance_id=self._instance_id,
            pid=_read_pid(self._runtime),
            view=view,
            policy=reservation_policy,
        )
        return view

    def _publish_heartbeat(self) -> None:
        diagnostics = RuntimeDiagnostics()
        self._heartbeat_cycle_count = self._health.begin_heartbeat_cycle()
        sequence = self._heartbeat_cycle_count
        started = time.monotonic()
        status = "raised"
        try:
            with activate_diagnostics(diagnostics):
                status = self._publish_project_heartbeats()
        except Exception as exc:
            self._health.fail_heartbeat_cycle(sequence, exc)
            raise
        else:
            self._health.complete_heartbeat_cycle(sequence, status)
        finally:
            self._heartbeat_snapshot = {
                "sequence": sequence,
                "sampled_at": utc_now(),
                "work_seconds": max(0.0, time.monotonic() - started),
                "observation_status": status,
                "operations": diagnostics.snapshot(),
            }
            # Publish liveness first. Optional local diagnostics must not sit
            # ahead of this cycle's queued project heartbeat work.
            self._publish_authority_diagnostics()

    def _publish_project_heartbeats(self) -> str:
        begin_snapshot = getattr(self._runtime.working_set, "begin_snapshot_instance", None)
        if callable(begin_snapshot):
            begin_snapshot(self._instance_id)
        try:
            bindings = self._supervised_bindings()
        except (OSError, RuntimeError, ValueError):
            return "registry_unavailable"
        snapshot_required = getattr(self._runtime.working_set, "snapshot_required_bindings", None)
        if callable(snapshot_required):
            bindings = list(snapshot_required())
        registry_revision = self._registry_revision
        if registry_revision is None:
            return "registry_unavailable"
        renewal_intent = self._runtime.registration_renewal_intent()
        if renewal_intent is not None and renewal_intent.registry_revision != registry_revision:
            self._runtime.complete_registration_renewal_intent(renewal_intent)
            renewal_intent = None
        selected_count = 0
        if renewal_intent is None:
            renewal_bindings, renewal_horizon = self._runtime.working_set.select_registration_renewals(
                limit=64,
                heartbeat_interval_seconds=self._loop_interval,
            )
            selected_count = len(renewal_bindings)
            if renewal_bindings:
                self._runtime.publish_registration_renewal_intent(
                    bindings=renewal_bindings,
                    registry_revision=registry_revision,
                    renewal_horizon_seconds=renewal_horizon,
                    heartbeat_interval_seconds=self._loop_interval,
                )
                renewal_intent = self._runtime.registration_renewal_intent()
        diagnostic_increment("heartbeat.dormant_registration_checks", selected_count)
        diagnostic_increment(
            "heartbeat.dormant_registration_renewal_requests_queued",
            len(renewal_intent.bindings) if renewal_intent is not None else 0,
        )
        try:
            reservations = list(reservation_snapshot(self._runtime.root).reservations)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            # Persisted capacity records can have invalid container/field shapes.
            # Retain them and retry next cycle; do not advertise empty capacity.
            return "capacity_unavailable"
        reserved_gpu_ids = {
            gpu_id for reservation in reservations for gpu_id in reservation.get("gpu_ids", []) if type(gpu_id) is int
        }
        try:
            gpu_policy = self._gpu_policy_view(reserved_gpu_ids)
            gpu_policy_payload = gpu_policy.to_dict()
            ext_obs = getattr(self._runtime, "cycle_external_vram_observation", None)
            if ext_obs is not None:
                from .external_vram import snapshot_external_vram_summary

                ext_summary = snapshot_external_vram_summary(ext_obs)
                if ext_summary is not None:
                    gpu_policy_payload["external_vram"] = ext_summary
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            return "gpu_policy_unavailable"
        self._runtime.publish_machine_snapshot_intent(
            bindings=bindings,
            registry_revision=registry_revision,
            instance_id=self._instance_id,
            pid=_read_pid(self._runtime),
            visible_gpu_ids=gpu_policy.visible_gpu_ids or (),
            reservations=reservations,
            # Snapshot publication is isolated Project I/O. Very short agent
            # polling intervals can otherwise keep a replacement heartbeat
            # permanently in flight and prevent on-demand idle convergence.
            heartbeat_interval_seconds=max(_MIN_MACHINE_SNAPSHOT_INTERVAL_SECONDS, self._loop_interval),
            started_at=self._started_at,
            gpu_policy=gpu_policy_payload,
        )
        return "queued"

    def _run_authority_loop(self) -> None:
        deadline = time.monotonic()
        while not self._stop_event.is_set():
            wait_started = time.monotonic()
            remaining = max(0.0, deadline - wait_started)
            if remaining > 0 and self._stop_event.wait(remaining):
                return
            cycle_started = time.monotonic()
            interval = self._run_authority_cycle()
            finished = time.monotonic()
            next_deadline, skipped = advance_deadline(deadline, interval, finished)
            self._authority_skipped_intervals += skipped
            self._health.record_authority_missed_deadlines(skipped)
            self._authority_snapshot = {
                **(self._authority_snapshot or {}),
                "schedule": {
                    "requested_wait_seconds": remaining,
                    "observed_wait_seconds": max(0.0, cycle_started - wait_started),
                    "start_lateness_seconds": max(0.0, cycle_started - deadline),
                    "cycle_seconds": max(0.0, finished - cycle_started),
                    "skipped_intervals": skipped,
                    "skipped_intervals_total": self._authority_skipped_intervals,
                },
            }
            deadline = next_deadline

    def _run_heartbeat_loop(self) -> None:
        self._run_deadline_loop(self._publish_heartbeat, initial_delay=self._loop_interval)

    def _run_deadline_loop(self, operation, *, initial_delay: float = 0.0) -> None:
        """Run an operation on monotonic deadlines without adding execution time to the period."""
        deadline = time.monotonic() + initial_delay
        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining > 0 and self._stop_event.wait(remaining):
                return
            try:
                operation()
            except Exception as exc:
                # _publish_heartbeat records the failure before propagating it;
                # this boundary is deliberately defensive for injected or
                # replacement operations and remains ordinary-Exception-only.
                self._health.record_heartbeat_exception(exc)
                self._log_heartbeat_exception(exc)
            deadline, skipped = advance_deadline(deadline, self._loop_interval, time.monotonic())
            self._health.record_missed_deadlines(skipped)

    def _log_heartbeat_exception(self, exc: Exception) -> None:
        """Write unrestricted exception detail only to the owner-private log."""
        try:
            text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        except BaseException:
            text = f"{type(exc).__name__}\n"
        if self._private_log is None:
            return
        try:
            self._private_log(text)
        except Exception:
            self._health.record_diagnostic_coverage_loss("private_traceback")
        else:
            self._health.record_diagnostic_coverage_recovery("private_traceback")
