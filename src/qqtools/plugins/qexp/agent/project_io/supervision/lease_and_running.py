"""Authority lease renewals, running registration publication, and stop snapshots."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ....gpu_policy import show_gpu_policy
from ....runtime.authority_scan import EvidenceScan
from ....runtime.paths import machine_project_paths
from ....runtime.resources.reservations import reservation_snapshot
from ....runtime.store import atomic_replace
from ....runtime.work_budget import diagnostic_increment
from ...context import MachineRuntime, ProjectBinding
from ..executor import ProjectIOExecutor

if TYPE_CHECKING:
    from ..controller import ProjectIOController
from ..protocol import PROJECT_IO_CAPACITY
from .process_watch import authority_evidence_matches_intent
from .process_watch import binding_prefix as _authority_due_binding_prefix
from .process_watch import binding_signature as _authority_binding_signature
from .process_watch import read_isolated_authority_manifest as _read_isolated_authority_manifest
from .running_publication import RunningPublications

_MAX_AUTHORITY_DUE_KEYS = 256
_MAX_AUTHORITY_SCAN_STATES = 256
_AUTHORITY_DUE_INFLIGHT_RESERVE = PROJECT_IO_CAPACITY
PROJECT_STOP_PUBLICATION_BUDGET_SECONDS = 2.0


def _discard_authority_due_for_manifest(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    path: Path,
    *,
    keep_key: tuple[str, ...] | None = None,
) -> None:
    """Forget cadence for one local attempt after it disappears or changes identity."""
    prefix = _authority_due_binding_prefix(binding)
    for key in tuple(runtime.authority_process_next_due):
        if key[:6] == prefix and len(key) > 7 and key[7] == path.stem and key != keep_key:
            runtime.authority_process_next_due.pop(key, None)


def _is_current_authority_observation(evidence: Mapping[str, Any], intent: Mapping[str, Any]) -> bool:
    revisions = evidence.get("source_revisions")
    if (
        evidence.get("outcome") != "observed_current"
        or evidence.get("attempt_phase") != "running"
        or evidence.get("authority_granted") is not False
        or evidence.get("local_effects") not in ([], ())
        or not authority_evidence_matches_intent(evidence, intent)
        or not isinstance(revisions, Mapping)
        or set(revisions) != {"task", "attempt_digest"}
        or type(revisions.get("task")) is not int
    ):
        return False
    digest = revisions.get("attempt_digest")
    return isinstance(digest, str) and len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)


def _publish_local_authority_state(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    intent: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> None:
    """Update only a still-matching local manifest after an authority result."""
    outcome = evidence.get("outcome")
    if outcome == "not_required":
        authority_state = "local_safe"
    elif outcome in {"termination_requested", "observed_stale"}:
        authority_state = "isolated"
    elif outcome == "unavailable":
        authority_state = "suspect"
    else:
        return
    path = intent["path"]
    try:
        current = _read_isolated_authority_manifest(runtime, binding, path, intent["binding_signature"])
        if current is None or current["intent_signature"] != intent["intent_signature"]:
            return
        process = dict(current["process"])
        process["authority_state"] = authority_state
        atomic_replace(path, {"process": process})
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        diagnostic_increment("scheduler.isolated.authority_manifest_publish_failed")


def advance_authority_renewals(
    runtime: MachineRuntime,
    controller: ProjectIOController,
    bindings: Sequence[ProjectBinding],
    registry_revision: int,
) -> None:
    """Observe authority for running local manifests before this cycle's scheduler admission."""
    if type(registry_revision) is not int or registry_revision < 0:
        return
    eligible = list(bindings)
    current_signatures = {
        binding.project_id: _authority_binding_signature(binding, registry_revision) for binding in eligible
    }
    binding_by_project = {binding.project_id: binding for binding in eligible}
    intents: dict[str, dict[str, Any]] = runtime.authority_process_intents
    observations: dict[str, dict[str, Any]] = runtime.authority_process_observations
    for project_id in tuple(intents):
        if current_signatures.get(project_id) != intents[project_id]["binding_signature"]:
            intents.pop(project_id, None)
            observations.pop(project_id, None)

    scan_keys = set(current_signatures.values())
    for key in tuple(runtime.authority_process_scans):
        if key not in scan_keys:
            runtime.authority_process_scans.pop(key).close()
    live_due_prefixes = {_authority_due_binding_prefix(binding) for binding in eligible}
    now = time.monotonic()
    for key, due_at in tuple(runtime.authority_process_next_due.items()):
        # Cadence entries expire when due; this bounds stale-attempt retention by
        # the maximum renewal horizon even if a manifest is deleted without a scan.
        if key[:6] not in live_due_prefixes or due_at <= now:
            runtime.authority_process_next_due.pop(key, None)

    try:
        unresolved = controller.executor.unresolved_requests()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        diagnostic_increment("scheduler.isolated.authority_unresolved_read_failed")
        return
    pinned: list[ProjectBinding] = []
    pinned_ids: set[str] = set()
    for request in unresolved:
        if request.operation_kind not in {"authority_service", "authority_renewal"}:
            continue
        binding = binding_by_project.get(request.project_id)
        signature = current_signatures.get(request.project_id)
        if (
            binding is None
            or signature is None
            or request.registry_revision != registry_revision
            or request.canonical_shared_root != str(binding.shared_root)
            or request.registration_generation != binding.registration_generation
        ):
            continue
        path = machine_project_paths(runtime.root, binding.project_id)["processes"] / (
            f"{request.parameters['attempt_id']}.json"
        )
        entry = _read_isolated_authority_manifest(runtime, binding, path, signature)
        if entry is None or any(
            entry["parameters"].get(field) != request.parameters.get(field)
            for field in (
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "reservation_id",
                "process_identity",
            )
        ):
            continue
        intents[binding.project_id] = entry
        if request.operation_kind == "authority_renewal":
            observations[binding.project_id] = {
                "binding_signature": signature,
                "intent_signature": entry["intent_signature"],
                "executor_epoch": request.executor_epoch,
                "registry_revision": registry_revision,
                "evidence": {
                    "outcome": "observed_current",
                    "reason": None,
                    "runtime_id": request.runtime_id,
                    "executor_epoch": request.executor_epoch,
                    "project_id": request.project_id,
                    "canonical_shared_root": request.canonical_shared_root,
                    "registration_generation": request.registration_generation,
                    "registry_revision": request.registry_revision,
                    "machine_name": request.parameters["machine_name"],
                    "service_action": "observe_current_attempt",
                    **entry["parameters"],
                    "source_revisions": dict(request.source_revisions),
                    "attempt_phase": "running",
                    "authority_granted": False,
                    "local_effects": [],
                },
            }
        if binding.project_id not in pinned_ids:
            pinned.append(binding)
            pinned_ids.add(binding.project_id)

    if eligible:
        start = runtime.authority_process_offset % len(eligible)
        rotated = eligible[start:] + eligible[:start]
        selected = pinned + [binding for binding in rotated if binding.project_id not in pinned_ids][: 64 - len(pinned)]
        runtime.authority_process_offset = (start + max(1, min(64, len(eligible)))) % len(eligible)
    else:
        selected = []
        runtime.authority_process_offset = 0

    for binding in selected:
        project_id = binding.project_id
        signature = current_signatures[project_id]
        process_paths = machine_project_paths(runtime.root, project_id)
        selected_entry: dict[str, Any] | None = None
        cached = intents.get(project_id)
        if cached is not None:
            try:
                selected_entry = _read_isolated_authority_manifest(
                    runtime,
                    binding,
                    cached["path"],
                    signature,
                )
            except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                diagnostic_increment("scheduler.isolated.authority_manifest_read_failed")
            if selected_entry is None or selected_entry["intent_signature"] != cached["intent_signature"]:
                _discard_authority_due_for_manifest(runtime, binding, cached["path"])
                intents.pop(project_id, None)
                observations.pop(project_id, None)
                selected_entry = None
        if selected_entry is None:
            scan = runtime.authority_process_scans.get(signature)
            if scan is None:
                if len(runtime.authority_process_scans) >= _MAX_AUTHORITY_SCAN_STATES:
                    diagnostic_increment("scheduler.isolated.authority_scan_capacity_exhausted")
                    continue
                scan = EvidenceScan(process_paths["processes"])
                runtime.authority_process_scans[signature] = scan
            try:
                page = scan.take(1)
                if page.paths:
                    selected_entry = _read_isolated_authority_manifest(
                        runtime,
                        binding,
                        page.paths[0],
                        signature,
                    )
                    if selected_entry is None:
                        _discard_authority_due_for_manifest(runtime, binding, page.paths[0])
            except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                runtime.authority_process_scans.pop(signature, scan).close()
                diagnostic_increment("scheduler.isolated.authority_manifest_scan_failed")
            else:
                if page.is_complete:
                    runtime.authority_process_scans.pop(signature, scan).close()
        if selected_entry is not None:
            if runtime.authority_process_next_due.get(selected_entry["due_key"], 0.0) > time.monotonic():
                continue
            if (
                selected_entry["due_key"] not in runtime.authority_process_next_due
                and len(runtime.authority_process_next_due) >= _MAX_AUTHORITY_DUE_KEYS - _AUTHORITY_DUE_INFLIGHT_RESERVE
                and project_id not in pinned_ids
            ):
                # Preserve space for every already-submitted executor request's
                # completion cadence; never evict a live identity and renew it early.
                intents.pop(project_id, None)
                observations.pop(project_id, None)
                continue
            _discard_authority_due_for_manifest(
                runtime,
                binding,
                selected_entry["path"],
                keep_key=selected_entry["due_key"],
            )
            intents[project_id] = selected_entry

    selected_intents = {
        binding.project_id: intents[binding.project_id] for binding in selected if binding.project_id in intents
    }
    service_bindings = [
        selected_intents[binding.project_id]["binding"]
        for binding in selected
        if binding.project_id in selected_intents
    ]
    attempts = {project_id: intent["parameters"] for project_id, intent in selected_intents.items()}
    try:
        observed = controller.advance_authority_services(service_bindings, registry_revision, attempts)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        observed = {}
        diagnostic_increment("scheduler.isolated.authority_observation_failed")
    executor_epoch = getattr(controller, "_observed_executor_epoch", None)
    runtime_id = getattr(controller.executor, "runtime_id", None)
    for project_id, evidence in observed.items():
        intent = selected_intents.get(project_id)
        if intent is None or not isinstance(evidence, Mapping):
            continue
        if _is_current_authority_observation(evidence, intent):
            if (
                evidence.get("runtime_id") == runtime_id
                and evidence.get("executor_epoch") == executor_epoch
                and evidence.get("project_id") == project_id
                and evidence.get("canonical_shared_root") == str(intent["binding"].shared_root)
                and evidence.get("registration_generation") == intent["binding"].registration_generation
                and evidence.get("registry_revision") == registry_revision
                and executor_epoch is not None
                and runtime_id is not None
            ):
                observations[project_id] = {
                    "binding_signature": intent["binding_signature"],
                    "intent_signature": intent["intent_signature"],
                    "executor_epoch": executor_epoch,
                    "registry_revision": registry_revision,
                    "evidence": dict(evidence),
                }
        elif evidence.get("outcome") in {"observed_stale", "unavailable"}:
            _publish_local_authority_state(runtime, intent["binding"], intent, evidence)
            runtime.authority_process_next_due[intent["due_key"]] = time.monotonic() + 1.0
            observations.pop(project_id, None)
            intents.pop(project_id, None)

    current_observations: dict[str, Mapping[str, Any]] = {}
    for project_id, intent in selected_intents.items():
        cached = observations.get(project_id)
        if (
            cached is None
            or cached.get("binding_signature") != intent["binding_signature"]
            or cached.get("intent_signature") != intent["intent_signature"]
            or cached.get("executor_epoch") != executor_epoch
            or cached.get("registry_revision") != registry_revision
            or not _is_current_authority_observation(cached.get("evidence", {}), intent)
        ):
            continue
        current_observations[project_id] = cached["evidence"]
    current_bindings = [selected_intents[project_id]["binding"] for project_id in current_observations]
    try:
        renewed = controller.advance_authority_renewals(
            current_bindings,
            registry_revision,
            current_observations,
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        diagnostic_increment("scheduler.isolated.authority_renewal_failed")
        return
    for project_id, evidence in renewed.items():
        intent = selected_intents.get(project_id)
        if intent is None or not isinstance(evidence, Mapping):
            continue
        outcome = evidence.get("outcome")
        _publish_local_authority_state(runtime, intent["binding"], intent, evidence)
        if outcome in {"not_required", "termination_requested", "observed_stale", "unavailable"}:
            if (
                intent["due_key"] not in runtime.authority_process_next_due
                and len(runtime.authority_process_next_due) >= _MAX_AUTHORITY_DUE_KEYS
            ):
                diagnostic_increment("scheduler.isolated.authority_due_capacity_exhausted")
                continue
            delay = 5.0 if outcome == "not_required" else 1.0
            runtime.authority_process_next_due[intent["due_key"]] = time.monotonic() + delay
            observations.pop(project_id, None)
            intents.pop(project_id, None)


def publish_project_stop_snapshots(
    runtime: MachineRuntime,
    executor: ProjectIOExecutor,
    *,
    instance_id: str,
    available_gpus: Sequence[int] | None,
    heartbeat_interval_seconds: float,
    started_at: str,
    stop_reason: str,
    budget_seconds: float = PROJECT_STOP_PUBLICATION_BUDGET_SECONDS,
) -> None:
    """Attempt every eligible stop snapshot through a fresh bounded executor epoch.

    Old unresolved requests retain their evidence and owner slots. Responsive
    bindings use any remaining slots; blocked bindings make this cleanup step
    fail without moving shared I/O back into the controller.
    """
    if budget_seconds <= 0:
        raise ValueError("Project stop publication budget must be positive.")
    try:
        gpu_policy = show_gpu_policy(runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        gpu_policy = {}
    try:
        reservations = list(reservation_snapshot(runtime.root).reservations)
        reserved_gpu_ids = sorted({gpu_id for item in reservations for gpu_id in item.get("gpu_ids", [])})
    except (KeyError, OSError, ValueError):
        reservations = []
        reserved_gpu_ids = []
    try:
        registry_revision, registered = runtime.load_registry()
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError("Project registry is unavailable during stop publication.") from exc

    visible_value = gpu_policy.get("visible_gpu_ids")
    visible_gpu_ids = (
        sorted(set(visible_value))
        if isinstance(visible_value, list) and all(type(item) is int and item >= 0 for item in visible_value)
        else sorted(set(available_gpus or ()))
    )
    pending = [binding for binding in registered if binding.enabled]
    if not pending:
        return
    started: dict[str, ProjectBinding] = {}
    failures: list[str] = []
    deadline = time.monotonic() + budget_seconds
    executor.begin_epoch()
    try:
        while time.monotonic() < deadline and (pending or started):
            made_progress = _consume_stop_results(executor, started, failures)
            unresolved = executor.unresolved_requests()
            blocked_owners = {
                (request.runtime_id, request.project_id, request.registration_generation) for request in unresolved
            }
            free_slots = max(0, executor.status_view()["capacity"] - len(unresolved))
            for binding in tuple(pending):
                if free_slots <= 0:
                    break
                owner = (executor.runtime_id, binding.project_id, binding.registration_generation)
                if owner in blocked_owners:
                    continue
                summaries = [dict(item) for item in reservations if item.get("project_id") == binding.project_id]
                try:
                    request = executor.prepare_machine_snapshot_publish(
                        binding,
                        registry_revision,
                        instance_id=instance_id,
                        pid=None,
                        visible_gpu_ids=visible_gpu_ids,
                        reserved_gpu_ids=reserved_gpu_ids,
                        reservation_summaries=summaries,
                        heartbeat_interval_seconds=heartbeat_interval_seconds,
                        started_at=started_at,
                        gpu_policy=gpu_policy,
                        stop_reason=stop_reason,
                    )
                    process = executor.start(request.request_id)
                except (OSError, RuntimeError, ValueError):
                    continue
                if process is None:
                    continue
                pending.remove(binding)
                started[request.request_id] = binding
                blocked_owners.add(owner)
                free_slots -= 1
                made_progress = True
            if not made_progress:
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
    finally:
        executor.shutdown()

    incomplete = {(binding.project_id, binding.registration_generation) for binding in pending} | {
        (binding.project_id, binding.registration_generation) for binding in started.values()
    }
    if failures or incomplete:
        raise RuntimeError(f"{len(failures) + len(incomplete)} Project stop publication(s) did not settle")


def _consume_stop_results(
    executor: ProjectIOExecutor,
    started: dict[str, ProjectBinding],
    failures: list[str],
) -> bool:
    made_progress = False
    executor.poll()
    for request_id, binding in tuple(started.items()):
        result = executor.load_result(request_id)
        if result is None or result.status == "outcome_unknown":
            continue
        consumed = executor.consume(request_id, result.request)
        if consumed is None:
            continue
        started.pop(request_id)
        if consumed.status != "completed" or consumed.evidence.get("outcome") not in {
            "published",
            "stale",
        }:
            failures.append(binding.project_id)
        made_progress = True
    return made_progress


__all__ = [
    "PROJECT_STOP_PUBLICATION_BUDGET_SECONDS",
    "RunningPublications",
    "_AUTHORITY_DUE_INFLIGHT_RESERVE",
    "_MAX_AUTHORITY_DUE_KEYS",
    "_MAX_AUTHORITY_SCAN_STATES",
    "_discard_authority_due_for_manifest",
    "_is_current_authority_observation",
    "_publish_local_authority_state",
    "advance_authority_renewals",
    "publish_project_stop_snapshots",
]
