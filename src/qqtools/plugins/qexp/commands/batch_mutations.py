"""Guarded bulk/single Porcelain cancel and retry orchestration."""

from __future__ import annotations

from collections.abc import Sequence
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
from ..runtime.observation.api import ObservationError
from ..runtime.records import AttemptRecord, TaskRecord
from ..runtime.tasks import load_task
from ..scheduler import ConditionalMutationSkipped, cancel_task
from . import task as task_commands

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
        is_running_or_claimed=is_running_or_claimed,
    )


def _scan_phase_ids(cfg: RootConfig, phase: str, *, budget: int) -> list[str]:
    page = observer.list_tasks_page(cfg, phase=phase, page_size=budget + 1)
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
    queued_only: bool = False,
    all_active: bool = False,
    max_selected: int = DEFAULT_BULK_BUDGET,
) -> tuple[list[FrozenTaskTarget], bool]:
    """Resolve and freeze targets for `qexp cancel`. Returns `(targets, is_bulk)`."""
    if queued_only and all_active:
        raise CliUsageError("--queued and --all are mutually exclusive.")
    if (queued_only or all_active) and selectors:
        raise CliUsageError("--queued and --all cannot be combined with positional Task targets.")
    if not queued_only and not all_active and not selectors:
        raise CliUsageError("cancel requires TARGET, @last, @running, @queued, --queued, or --all.")

    selected_project_id = project_id(cfg.shared_root)
    candidate_ids: list[str] = []
    is_bulk = bool(queued_only or all_active)

    phase_filters: dict[str, set[str]] = {}
    explicit_ids: set[str] = set()

    def collect_phase(phase: str) -> None:
        for task_id in _scan_phase_ids(cfg, phase, budget=max_selected):
            phase_filters.setdefault(task_id, set()).add(phase)
            candidate_ids.append(task_id)

    if queued_only:
        collect_phase("queued")
    elif all_active:
        for phase in _ACTIVE_CANCEL_PHASES:
            collect_phase(phase)
    else:
        for selector in selectors:
            token = selector.strip()
            if token in {"@running", "@queued"}:
                is_bulk = True
                collect_phase(token[1:])
            elif token in PHASE_HANDLES:
                raise CliUsageError(f"{token!r} is not a cancellable phase selector; use @running or @queued.")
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
    return frozen, is_bulk


def collect_retry_targets(
    cfg: RootConfig,
    runtime_root: Path,
    selectors: Sequence[str],
    *,
    failed_only: bool = False,
    max_selected: int = DEFAULT_BULK_BUDGET,
) -> tuple[list[FrozenTaskTarget], bool]:
    """Resolve and freeze targets for `qexp retry`. Returns `(targets, is_bulk)`."""
    if failed_only and selectors:
        raise CliUsageError("--failed cannot be combined with positional Task targets.")
    if not failed_only and not selectors:
        raise CliUsageError("retry requires TARGET, @last, @failed, or --failed.")

    selected_project_id = project_id(cfg.shared_root)
    candidate_ids: list[str] = []
    is_bulk = bool(failed_only)

    if failed_only:
        candidate_ids = _scan_phase_ids(cfg, "failed", budget=max_selected)
    else:
        for selector in selectors:
            token = selector.strip()
            if token == "@failed":
                is_bulk = True
                candidate_ids.extend(_scan_phase_ids(cfg, "failed", budget=max_selected))
            elif token in PHASE_HANDLES:
                raise CliUsageError(f"{token!r} is not valid for retry; use @failed or explicit failed Tasks.")
            else:
                candidate_ids.append(resolve_target(cfg, runtime_root, token, mode="write"))
        if len(_unique_preserve(candidate_ids)) > max_selected:
            raise CliUsageError(f"Selection exceeds the {max_selected}-Task safety budget; narrow the selection.")
        is_bulk = is_bulk or len(_unique_preserve(candidate_ids)) > 1

    frozen: list[FrozenTaskTarget] = []
    for task_id in _unique_preserve(candidate_ids):
        frozen.append(_freeze_task(cfg, selected_project_id, task_id))
    return frozen, is_bulk


def execute_guarded_cancel(
    cfg: RootConfig,
    execution_context: ExecutionContext,
    frozen_targets: Sequence[FrozenTaskTarget],
    *,
    terminate_running: bool = True,
) -> tuple[dict[str, Any], int]:
    """Revalidate each frozen Task under its authority lock and record cancel outcomes."""
    selected_project_id = project_id(cfg.shared_root)
    accepted: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    has_observation_failure = False

    for target in frozen_targets:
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
        accepted.append({"task_id": target.task_id, "reason": reason})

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
) -> tuple[dict[str, Any], int]:
    """Revalidate each frozen Task under its authority lock and retry eligible Tasks."""
    selected_project_id = project_id(cfg.shared_root)
    accepted: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    has_observation_failure = False

    for target in frozen_targets:
        if target.project_id != selected_project_id:
            skipped.append({"task_id": target.task_id, "reason": "project_identity_mismatch"})
            continue
        if is_bulk and target.expected_projection != "failed":
            skipped.append({"task_id": target.task_id, "reason": f"ineligible_state_{target.expected_projection}"})
            continue

        def check_unchanged(
            task: TaskRecord,
            current: AttemptRecord | None,
            _target: FrozenTaskTarget = target,
        ) -> str | None:
            current_claim = isinstance(task.claim_control.get("active_claim"), dict) and bool(
                task.claim_control.get("active_claim")
            )
            if task.task_id != _target.task_id:
                return "state_changed_since_preview"
            if current_claim:
                return "active_claim_present"
            if task.meta.get("revision") != _target.expected_revision:
                return "state_changed_since_preview"
            if str(task.state.get("projection") or "") != _target.expected_projection:
                return "state_changed_since_preview"
            if task.attempt_control.get("current_attempt_id") != _target.expected_attempt_id:
                return "state_changed_since_preview"
            if task.attempt_control.get("current_attempt_number") != _target.expected_attempt_number:
                return "state_changed_since_preview"
            if current is not None and (
                current.task_id != _target.task_id
                or current.attempt_number != _target.expected_attempt_number
                or current.attempt_id != _target.expected_attempt_id
            ):
                return "state_changed_since_preview"
            return None

        try:
            task_commands.retry(cfg, target.task_id, expected_check=check_unchanged)
        except ObservationError as exc:
            failed.append({"task_id": target.task_id, "reason": exc.code})
            has_observation_failure = True
            continue
        except ConditionalMutationSkipped as exc:
            skipped.append({"task_id": target.task_id, "reason": exc.reason})
            continue
        except HistoricalRetryError as exc:
            skipped.append({"task_id": target.task_id, "reason": f"{exc.code}: {exc}"})
            continue
        except ValueError as exc:
            skipped.append({"task_id": target.task_id, "reason": str(exc)})
            continue
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            failed.append({"task_id": target.task_id, "reason": str(exc)})
            continue

        accepted.append({"task_id": target.task_id, "reason": "queued_next_attempt"})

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
