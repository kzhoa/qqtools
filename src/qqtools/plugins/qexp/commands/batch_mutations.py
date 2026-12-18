"""Guarded bulk/single Porcelain cancel and retry orchestration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import observer
from ..agent.context import ExecutionContext
from ..cli.errors import CliUsageError
from ..cli.target_resolver import PHASE_HANDLES, resolve_target
from ..config_types import RootConfig
from ..layout import project_id
from ..runtime.historical_retry import HistoricalRetryError
from ..runtime.machine_observation import MachineLivenessObservation
from ..runtime.observation.api import ObservationError
from ..runtime.ownership_observation import observe_claim_ownership
from ..runtime.records import TaskRecord
from ..runtime.tasks import load_task
from ..scheduling.offline_authority import ConditionalMutationSkipped, cancel_task
from . import task as task_commands
from .retry_outcome import GuardedRetryCheck, _RetryCommittedWithIndexError

DEFAULT_BULK_BUDGET = 200
_ACTIVE_CANCEL_PHASES = ("queued", "running", "blocked")


@dataclass(frozen=True, slots=True)
class FrozenTaskTarget:
    """Immutable snapshot captured before user confirmation."""

    task_id: str
    project_id: str
    expected_revision: int | None
    expected_projection: str
    expected_attempt_id: str | None
    expected_attempt_number: int | None
    expected_has_active_claim: bool
    selected_phases: tuple[str, ...] = ()
    name: str | None = None
    group_name: str | None = None
    is_running_or_claimed: bool = False


def _freeze_task(
    cfg: RootConfig, selected_project_id: str, task_id: str, *, selected_phases: tuple[str, ...] = ()
) -> FrozenTaskTarget:
    try:
        task = load_task(cfg, task_id)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ObservationError("task_unavailable", f"Could not freeze Task {task_id!r}: {exc}", 6) from exc
    if task.task_id != task_id:
        raise ObservationError(
            "task_unavailable",
            f"Could not freeze Task {task_id!r}: record contains Task ID {task.task_id!r}.",
            6,
        )
    projection = str(task.state.get("projection") or "")
    claim = task.claim_control.get("active_claim")
    has_claim = isinstance(claim, dict) and bool(claim)
    is_running_or_claimed = projection == "running" or has_claim
    return FrozenTaskTarget(
        task_id=task_id,
        project_id=selected_project_id,
        expected_revision=task.meta.get("revision") if isinstance(task.meta.get("revision"), int) else None,
        expected_projection=projection,
        expected_attempt_id=task.attempt_control.get("current_attempt_id"),
        expected_attempt_number=task.attempt_control.get("current_attempt_number"),
        expected_has_active_claim=has_claim,
        selected_phases=selected_phases,
        name=task.name,
        group_name=task.group_name,
        is_running_or_claimed=is_running_or_claimed,
    )


def _scan_phase_ids(cfg: RootConfig, phase: str, *, group: str | None = None, budget: int) -> list[str]:
    page = observer.list_tasks_page(cfg, phase=phase, group=group, page_size=budget + 1)
    if page.get("next_cursor") is not None or len(page["items"]) > budget:
        raise CliUsageError(
            f"Selection for phase {phase!r} exceeds the {budget}-Task safety budget; narrow the selection.",
        )
    return [str(item["task_id"]) for item in page.get("items", ()) if isinstance(item, dict) and item.get("task_id")]


def _unique_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def collect_cancel_targets(
    cfg: RootConfig,
    runtime_root: Path,
    selectors: Sequence[str],
    *,
    all_active: bool = False,
    group: str | None = None,
    max_selected: int = DEFAULT_BULK_BUDGET,
) -> tuple[list[FrozenTaskTarget], bool]:
    """Resolve and freeze targets for `qexp cancel`. Returns `(targets, is_bulk)`."""
    if all_active and selectors:
        raise CliUsageError("--all cannot be combined with positional Task targets.")
    if not all_active and not selectors and group is None:
        raise CliUsageError("cancel requires TARGET, @last, @running, @queued, @blocked, --group, or --all.")

    selected_project_id = project_id(cfg.shared_root)
    candidate_ids: list[str] = []
    is_bulk = all_active or (group is not None and not selectors)

    phase_filters: dict[str, set[str]] = {}
    explicit_ids: set[str] = set()

    def collect_phase(phase: str) -> None:
        ids = (
            _scan_phase_ids(cfg, phase, budget=max_selected)
            if group is None
            else _scan_phase_ids(cfg, phase, group=group, budget=max_selected)
        )
        for task_id in ids:
            phase_filters.setdefault(task_id, set()).add(phase)
            candidate_ids.append(task_id)

    if all_active or (group is not None and not selectors):
        for phase in _ACTIVE_CANCEL_PHASES:
            collect_phase(phase)
    else:
        for selector in selectors:
            token = selector.strip()
            if token in {"@running", "@queued", "@blocked"}:
                is_bulk = True
                collect_phase(token[1:])
            elif token in PHASE_HANDLES:
                raise CliUsageError(
                    f"{token!r} is not a cancellable phase selector; use @running, @queued, or @blocked."
                )
            else:
                task_id = resolve_target(cfg, runtime_root, token, mode="write")
                explicit_ids.add(task_id)
                candidate_ids.append(task_id)

    unique_ids = _unique_preserve(candidate_ids)
    if len(unique_ids) > max_selected:
        raise CliUsageError(f"Selection exceeds the {max_selected}-Task safety budget; narrow the selection.")
    is_bulk = is_bulk or len(unique_ids) > 1
    frozen = [
        _freeze_task(
            cfg,
            selected_project_id,
            task_id,
            selected_phases=() if task_id in explicit_ids else tuple(phase_filters[task_id]),
        )
        for task_id in unique_ids
    ]
    if group is not None and explicit_ids:
        for target in frozen:
            if target.task_id in explicit_ids and target.group_name != group:
                raise CliUsageError(f"Task {target.task_id} is not in Group {group!r}.")
    return frozen, is_bulk


def collect_retry_targets(
    cfg: RootConfig,
    runtime_root: Path,
    selectors: Sequence[str],
    *,
    group: str | None = None,
    max_selected: int = DEFAULT_BULK_BUDGET,
) -> tuple[list[FrozenTaskTarget], bool]:
    """Resolve and freeze targets for `qexp retry`. Returns `(targets, is_bulk)`."""
    if not selectors and group is None:
        raise CliUsageError("retry requires TARGET, @last, @failed, or --group.")

    selected_project_id = project_id(cfg.shared_root)
    candidate_ids: list[str] = []
    explicit_ids: set[str] = set()
    is_bulk = group is not None and not selectors
    if not selectors and group is not None:
        candidate_ids.extend(_scan_phase_ids(cfg, "failed", group=group, budget=max_selected))
    for selector in selectors:
        token = selector.strip()
        if token == "@failed":
            is_bulk = True
            ids = (
                _scan_phase_ids(cfg, "failed", budget=max_selected)
                if group is None
                else _scan_phase_ids(cfg, "failed", group=group, budget=max_selected)
            )
            candidate_ids.extend(ids)
        elif token in PHASE_HANDLES:
            raise CliUsageError(f"{token!r} is not valid for retry; use @failed or explicit failed Tasks.")
        else:
            task_id = resolve_target(cfg, runtime_root, token, mode="write")
            explicit_ids.add(task_id)
            candidate_ids.append(task_id)
    if len(_unique_preserve(candidate_ids)) > max_selected:
        raise CliUsageError(f"Selection exceeds the {max_selected}-Task safety budget; narrow the selection.")
    is_bulk = is_bulk or len(_unique_preserve(candidate_ids)) > 1

    frozen: list[FrozenTaskTarget] = []
    for task_id in _unique_preserve(candidate_ids):
        frozen.append(_freeze_task(cfg, selected_project_id, task_id))
    if group is not None and explicit_ids:
        for target in frozen:
            if target.task_id in explicit_ids and target.group_name != group:
                raise CliUsageError(f"Task {target.task_id} is not in Group {group!r}.")
    return frozen, is_bulk


def _emit_batch_status(
    on_status: Callable[[dict[str, Any]], None] | None,
    completed: int,
    total: int,
) -> None:
    if on_status is None:
        return
    try:
        on_status({"phase": "progress", "completed": completed, "total": total})
    except Exception:
        return


def execute_guarded_cancel(
    cfg: RootConfig,
    execution_context: ExecutionContext,
    frozen_targets: Sequence[FrozenTaskTarget],
    *,
    terminate_running: bool = True,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], int]:
    """Revalidate each frozen Task under its authority lock and record cancel outcomes."""
    selected_project_id = project_id(cfg.shared_root)
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    has_observation_failure = False
    ownership_cache: dict[str, MachineLivenessObservation] = {}
    total = len(frozen_targets)
    if total > 1:
        _emit_batch_status(on_status, 0, total)

    for idx, target in enumerate(frozen_targets, start=1):
        try:
            if target.project_id != selected_project_id:
                skipped.append({"task_id": target.task_id, "reason": "project_identity_mismatch"})
                continue
            if target.selected_phases and target.expected_projection not in target.selected_phases:
                skipped.append({"task_id": target.task_id, "reason": "state_changed_since_preview"})
                continue
            if target.expected_projection in {"succeeded", "failed", "cancelled"}:
                skipped.append({"task_id": target.task_id, "reason": f"already_{target.expected_projection}"})
                continue

            def check_unchanged(task: TaskRecord, _target: FrozenTaskTarget = target) -> str | None:
                current_claim = isinstance(task.claim_control.get("active_claim"), dict) and bool(
                    task.claim_control.get("active_claim")
                )
                if task.task_id != _target.task_id:
                    return "state_changed_since_preview"
                if task.meta.get("revision") != _target.expected_revision:
                    return "state_changed_since_preview"
                if str(task.state.get("projection") or "") != _target.expected_projection:
                    return "state_changed_since_preview"
                if task.attempt_control.get("current_attempt_id") != _target.expected_attempt_id:
                    return "state_changed_since_preview"
                if task.attempt_control.get("current_attempt_number") != _target.expected_attempt_number:
                    return "state_changed_since_preview"
                if current_claim != _target.expected_has_active_claim:
                    return "state_changed_since_preview"
                return None

            try:
                updated = cancel_task(
                    cfg,
                    target.task_id,
                    terminate_running=terminate_running,
                    reservation_runtime_root=execution_context.reservation_root,
                    expected_check=check_unchanged,
                )
            except ObservationError as exc:
                failed.append({"task_id": target.task_id, "reason": exc.code})
                has_observation_failure = True
                continue
            except ConditionalMutationSkipped as exc:
                skipped.append({"task_id": target.task_id, "reason": exc.reason})
                continue
            except FileNotFoundError:
                failed.append({"task_id": target.task_id, "reason": "task_not_found"})
                continue
            except (ValueError, OSError, RuntimeError) as exc:
                failed.append({"task_id": target.task_id, "reason": str(exc)})
                continue

            reason = "cancelled" if updated.state.get("projection") == "cancelled" else "cancellation_requested"
            entry: dict[str, Any] = {"task_id": target.task_id, "reason": reason}
            if reason == "cancellation_requested":
                try:
                    obs = observe_claim_ownership(
                        cfg,
                        updated.claim_control.get("active_claim"),
                        cancellation_requested=True,
                        machine_cache=ownership_cache,
                    )
                except Exception:
                    obs = None
                if obs is not None and obs.is_unsupervised:
                    entry["ownership_observation"] = obs.to_dict()
            accepted.append(entry)
        finally:
            if total > 1:
                _emit_batch_status(on_status, idx, total)

    payload = {
        "schema_version": 1,
        "project_id": selected_project_id,
        "action": "cancel",
        "accepted": accepted,
        "skipped": skipped,
        "failed": failed,
    }
    exit_code = 1 if (skipped or failed) else 0
    return payload, 6 if has_observation_failure else exit_code


def execute_guarded_retry(
    cfg: RootConfig,
    frozen_targets: Sequence[FrozenTaskTarget],
    *,
    is_bulk: bool = False,
    raise_single_historical_error: bool = False,
    on_status: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], int]:
    """Revalidate each frozen Task under its authority lock and retry eligible Tasks."""
    selected_project_id = project_id(cfg.shared_root)
    accepted: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    has_observation_failure = False
    total = len(frozen_targets)
    if total > 1:
        _emit_batch_status(on_status, 0, total)

    for idx, target in enumerate(frozen_targets, start=1):
        try:
            if target.project_id != selected_project_id:
                skipped.append({"task_id": target.task_id, "reason": "project_identity_mismatch"})
                continue
            if is_bulk and target.expected_projection != "failed":
                skipped.append({"task_id": target.task_id, "reason": f"ineligible_state_{target.expected_projection}"})
                continue

            try:
                task_commands.retry(cfg, target.task_id, expected_check=GuardedRetryCheck(target))
            except _RetryCommittedWithIndexError:
                accepted.append({"task_id": target.task_id, "reason": "queued_next_attempt_index_recovery"})
                continue
            except ObservationError as exc:
                failed.append({"task_id": target.task_id, "reason": exc.code})
                has_observation_failure = True
                continue
            except ConditionalMutationSkipped as exc:
                skipped.append({"task_id": target.task_id, "reason": exc.reason})
                continue
            except HistoricalRetryError as exc:
                if raise_single_historical_error and not is_bulk and len(frozen_targets) == 1:
                    raise
                skipped.append({"task_id": target.task_id, "reason": f"{exc.reason}: {exc}"})
                continue
            except ValueError as exc:
                skipped.append({"task_id": target.task_id, "reason": str(exc)})
                continue
            except (FileNotFoundError, OSError, RuntimeError) as exc:
                failed.append({"task_id": target.task_id, "reason": str(exc)})
                continue

            accepted.append({"task_id": target.task_id, "reason": "queued_next_attempt"})
        finally:
            if total > 1:
                _emit_batch_status(on_status, idx, total)

    payload = {
        "schema_version": 1,
        "project_id": selected_project_id,
        "action": "retry",
        "accepted": accepted,
        "skipped": skipped,
        "failed": failed,
    }
    exit_code = 1 if (skipped or failed) else 0
    return payload, 6 if has_observation_failure else exit_code


__all__ = [
    "DEFAULT_BULK_BUDGET",
    "FrozenTaskTarget",
    "collect_cancel_targets",
    "collect_retry_targets",
    "execute_guarded_cancel",
    "execute_guarded_retry",
]
