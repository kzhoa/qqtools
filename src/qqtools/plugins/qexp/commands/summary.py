"""Bounded Porcelain summaries (`ps`, `top`, `why`) composing Plumbing primitives."""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import shlex
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .. import observer
from ..agent.bindings import ProjectBinding
from ..agent.config import load_agent_config
from ..agent.context import MachineRuntime
from ..agent.inventory import binding_presentation, load_inventory
from ..agent.lifecycle import get_machine_agent_status
from ..agent.machine_naming import name_mismatch_details
from ..agent.setup import _load_project_identity
from ..config_types import RootConfig
from ..layout import load_root_config, project_id, validate_root_contract
from ..progress_format import format_progress_compact
from ..runtime.attempt_logs import extract_traceback_or_tail
from ..runtime.group_namespace import group_directory, group_visibility
from ..runtime.observation.api import ObservationError
from ..runtime.paths import shared_paths
from ..runtime.records import validate_group_name
from ..runtime.store import read_json_limited
from .logs import LogUnavailableError
from .plumbing import inspect_agent_reservations, inspect_ready_index, read_task_log_range

_DEFAULT_PROJECT_LIMIT = 16
_DEFAULT_TASK_LIMIT = 50
_DEFAULT_TOTAL_BUDGET = 800
_PS_RECENT_FAILED_WINDOW_SECONDS = 24 * 60 * 60
_MAX_GROUP_READS = 5
_MAX_GROUP_BYTES = 256 * 1024
_PROJECT_CURSOR_FIELDS = frozenset({"v", "offset"})
_CANONICAL_BASE64_PATTERN = re.compile(r"^(?:[A-Za-z0-9_-]{4})*(?:[A-Za-z0-9_-]{2}(?:==)?|[A-Za-z0-9_-]{3}=?){0,1}$")


def _encode_project_cursor(offset: int) -> str:
    encoded = json.dumps({"offset": offset, "v": 1}, ensure_ascii=True, separators=(",", ":"))
    return base64.urlsafe_b64encode(encoded.encode("utf-8")).decode("ascii").rstrip("=")


def _decode_project_cursor(cursor: str) -> int:
    if (
        not isinstance(cursor, str)
        or not cursor
        or len(cursor) > 1024
        or "=" in cursor
        or _CANONICAL_BASE64_PATTERN.fullmatch(cursor) is None
    ):
        raise ValueError("ps cursor is invalid; restart without --cursor.")
    try:
        raw = cursor.encode("ascii")
        decoded = base64.b64decode(raw + b"=" * (-len(raw) % 4), altchars=b"-_", validate=True)
        if base64.urlsafe_b64encode(decoded).decode("ascii").rstrip("=") != cursor:
            raise ValueError("non-canonical cursor")
        payload = json.loads(decoded.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error) as exc:
        raise ValueError("ps cursor is invalid; restart without --cursor.") from exc
    if not isinstance(payload, dict) or frozenset(payload) != _PROJECT_CURSOR_FIELDS:
        raise ValueError("ps cursor is invalid; restart without --cursor.")
    if (
        type(payload["v"]) is not int
        or payload["v"] != 1
        or type(payload["offset"]) is not int
        or payload["offset"] < 0
    ):
        raise ValueError("ps cursor offset is invalid; restart without --cursor.")
    return payload["offset"]


def _observed_borrow_blocks(agent: Mapping[str, Any]) -> list[str]:
    """Read the latest recorded primary-demand decision per resource lane."""
    diagnostics = agent.get("scheduler_diagnostics") or {}
    if diagnostics.get("status") != "available" or not isinstance(agent.get("runtime_id"), str):
        return []
    latest: dict[str, dict[str, Any]] = {}
    for sample in diagnostics.get("decision_samples", ()):
        identity = sample.get("identity") or {}
        lane = identity.get("resource_lane")
        if (
            lane in {"gpu", "cpu"}
            and identity.get("runtime_id") == agent["runtime_id"]
            and identity.get("producer") == "primary_probe"
            and identity.get("check") == "primary_demand"
            and str(sample.get("observed_at", "")) >= str(latest.get(lane, {}).get("observed_at", ""))
        ):
            latest[lane] = sample
    return sorted(
        lane
        for lane, sample in latest.items()
        if sample.get("outcome") == "blocked"
        and sample["identity"].get("reason_code") == "borrow_blocked_unresolved_primary"
    )


def _machine_header(runtime: MachineRuntime) -> dict[str, Any]:
    if not runtime.paths["identity"].exists():
        return {
            "initialized": False,
            "machine_name": None,
            "machine_runtime_root": str(runtime.root),
            "agent_running": False,
            "agent_state": "uninitialized",
            "gpu_slots": [],
            "cpu_lane": {"capacity": 0, "reserved_slots": 0, "free_slots": 0},
        }
    agent_diag = {}
    try:
        agent_diag = get_machine_agent_status(runtime)
        agent_running = bool(agent_diag.get("is_running") or agent_diag.get("running"))
        agent_state = (
            "running" if agent_running else str(agent_diag.get("agent_state") or agent_diag.get("state") or "idle")
        )
    except (OSError, ValueError, RuntimeError):
        agent_running = False
        agent_state = "unknown"

    try:
        reservations = inspect_agent_reservations(runtime)
    except (OSError, ValueError, RuntimeError):
        agent_cfg = load_agent_config(runtime, require_initialized=False)
        return {
            "initialized": agent_cfg is not None,
            "machine_name": agent_cfg.name if agent_cfg is not None else None,
            "machine_runtime_root": str(runtime.root),
            "agent_running": False,
            "agent_state": "unavailable",
            "_binding_snapshot": agent_diag.get("projects", []),
            "gpu_slots": [],
            "cpu_lane": {"capacity": 0, "reserved_slots": 0, "free_slots": 0},
        }

    gpu_to_task: dict[int, str] = {}
    for reservation in reservations.get("reservations", ()):
        if reservation.get("lane") == "gpu" and reservation.get("task_id"):
            for gpu_id in reservation.get("gpu_ids") or ():
                if isinstance(gpu_id, int):
                    gpu_to_task[gpu_id] = str(reservation["task_id"])

    gpu_policy = reservations.get("gpu_policy", {})
    visible_gpus = gpu_policy.get("visible_gpu_ids")
    ext_vram = gpu_policy.get("external_vram") if isinstance(gpu_policy.get("external_vram"), Mapping) else None
    ext_gpus = ext_vram.get("gpus") if ext_vram and isinstance(ext_vram.get("gpus"), Mapping) else {}
    gpu_ids: list[int] = sorted({*(visible_gpus or ()), *gpu_to_task.keys()})
    gpu_slots = []
    for gpu_id in gpu_ids:
        slot: dict[str, Any] = {"gpu_id": gpu_id, "task_id": gpu_to_task.get(gpu_id)}
        ext_entry = ext_gpus.get(str(gpu_id))
        if isinstance(ext_entry, Mapping):
            slot["external_vram_mib"] = ext_entry.get("external_vram_mib")
            slot["external_vram_busy"] = bool(ext_entry.get("busy"))
            if ext_entry.get("excluded_reason") is not None:
                slot["external_vram_excluded_reason"] = ext_entry.get("excluded_reason")
        gpu_slots.append(slot)
    borrow_blocked = _observed_borrow_blocks(agent_diag) if agent_running else []
    return {
        "initialized": True,
        "machine_name": reservations["machine_name"],
        "machine_runtime_root": str(runtime.root),
        "agent_running": agent_running,
        "agent_state": agent_state,
        "gpu_slots": gpu_slots,
        "_binding_snapshot": agent_diag.get("projects", []),
        "ready_scan_stalls": agent_diag.get("ready_scan_stalls", []) if agent_running else [],
        "cpu_lane": reservations["cpu_lane"],
        **({"external_vram": ext_vram} if ext_vram is not None else {}),
        **({"borrow_blocked_lanes": borrow_blocked} if borrow_blocked else {}),
    }


def _progress_note(item: dict[str, Any]) -> str | None:
    progress = item.get("progress")
    if isinstance(progress, dict):
        legacy_parts: list[str] = []
        if progress.get("summary"):
            legacy_parts.append(str(progress["summary"]))
        metrics = progress.get("metrics")
        if isinstance(metrics, dict) and metrics:
            legacy_parts.append(", ".join(f"{k}={metrics[k]}" for k in list(metrics)[:3]))
        if legacy_parts:
            return " · ".join(legacy_parts)

        selected_version = item.get("selected_progress_protocol_version")
        if type(selected_version) is not int:
            selected_version = 1 if progress.get("status") == "available" else None
        selected = item.get("selected_progress")
        if isinstance(selected, Mapping):
            try:
                compact = format_progress_compact(selected, progress_version=selected_version)
            except (TypeError, ValueError, KeyError, AttributeError):
                compact = ()
            parts = [
                str(value)
                for label, value in compact
                if label in {"Stage", "Progress", "Message", "Metrics"}
                and value not in {None, "", "unavailable"}
                and not (label == "Metrics" and str(value).startswith("unavailable"))
            ]
            if parts:
                return " · ".join(parts)
    # These historical note strings are part of the finite JSON contract.
    phase = item.get("phase")
    deps = item.get("depends_on_task_ids")
    if phase == "blocked" and isinstance(deps, list) and deps:
        return f"waiting on {deps[0]}"
    if phase == "failed":
        code = item.get("exit_code")
        prefix = f"exit {code} · " if code is not None else ""
        return f"{prefix}run `qexp why {item['task_id']}`"
    reason = item.get("reason")
    return str(reason) if reason else None


def _paused_sample_groups(cfg: RootConfig, items: list[dict[str, Any]]) -> set[str]:
    queued_groups = dict.fromkeys(
        row["group"]
        for row in items
        if isinstance(row, dict) and row.get("phase") == "queued" and isinstance(row.get("group"), str)
    )
    if not queued_groups:
        return set()
    try:
        directory = group_directory(cfg.shared_root)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return set()
    paused = set()
    for name in list(queued_groups)[:_MAX_GROUP_READS]:
        try:
            validate_group_name(name)
            record = read_json_limited(directory / f"{name}.json", max_bytes=_MAX_GROUP_BYTES)
            if record["group"]["name"] != name or record["group"].get("dispatch_state") != "paused":
                continue
            # Only Group creation can affect the visibility of its dispatch state.
            record["group"]["worker_set"] = {}
            group_visibility(cfg.shared_root, name, record, should_request_repair=False)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            continue
        paused.add(name)
    return paused


def _collect_project_external_vram(cfg: RootConfig) -> list[dict[str, Any]]:
    """Read bounded per-machine GPU external VRAM snapshots published in the Project."""
    machines_dir = shared_paths(cfg.shared_root)["machines"]
    if not machines_dir.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    try:
        entries = sorted(machines_dir.iterdir(), key=lambda item: item.name)[:_DEFAULT_PROJECT_LIMIT]
    except OSError:
        return []
    for entry in entries:
        gpu_path = entry / "state" / "gpu.json"
        if not gpu_path.is_file():
            continue
        try:
            gpu = read_json_limited(gpu_path, max_bytes=_MAX_GROUP_BYTES).get("gpu")
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if not isinstance(gpu, Mapping):
            continue
        ext = gpu.get("external_vram")
        if not isinstance(ext, Mapping):
            ext = (gpu.get("gpu_policy") or {}).get("external_vram")
        if not isinstance(ext, Mapping):
            continue
        summaries.append(
            {
                "machine_name": str(gpu.get("machine_name") or entry.name),
                "policy": ext.get("policy"),
                "threshold_mib": ext.get("threshold_mib"),
                "status": ext.get("status"),
                "busy_gpu_ids": list(ext.get("busy_gpu_ids") or ()),
                "blocked_gpu_ids": list(ext.get("blocked_gpu_ids") or ()),
                "free_gpu_ids": list(gpu.get("free_gpu_ids") or ()),
                "gpus": dict(ext.get("gpus") or {}),
            }
        )
    return summaries


def _summarize_project_tasks(
    cfg: RootConfig,
    *,
    selected_project_id: str,
    task_limit: int,
    group: str | None = None,
) -> dict[str, Any]:
    recent_failed_since = datetime.now(timezone.utc) - timedelta(seconds=_PS_RECENT_FAILED_WINDOW_SECONDS)
    dashboard = observer.read_dashboard_summary(
        cfg,
        total_limit=task_limit,
        active_limit=task_limit,
        recent_failed_limit=min(5, task_limit),
        recent_terminal_limit=min(5, task_limit),
        group=group,
        recent_failed_since=recent_failed_since,
    )
    active = dashboard["active_samples"]
    items = active + dashboard["recent_failed_samples"] if active else dashboard["recent_terminal_samples"]
    counts = dashboard["phase_counts"]
    paused_groups = _paused_sample_groups(cfg, items)
    rows: list[dict[str, Any]] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        phase = str(raw.get("phase") or "unknown")
        raw_group = raw.get("group")
        group_paused = phase == "queued" and isinstance(raw_group, str) and raw_group in paused_groups
        rows.append(
            {
                "task_id": str(raw.get("task_id") or ""),
                "name": raw.get("name"),
                "group": raw_group,
                "placement": raw.get("placement"),
                "queue_rank": raw.get("queue_rank"),
                "paused": bool(raw.get("paused")),
                "claim_machine": raw.get("claim_machine"),
                "phase": phase,
                "lane": raw.get("lane"),
                "requested_gpus": raw.get("requested_gpus"),
                "requested_cpus": raw.get("requested_cpus"),
                "created_at": raw.get("created_at"),
                "started_at": raw.get("started_at"),
                "finished_at": raw.get("finished_at"),
                "phase_changed_at": raw.get("phase_changed_at"),
                "note": _progress_note(raw),
                "depends_on_task_ids": raw.get("depends_on_task_ids"),
                "exit_code": raw.get("exit_code"),
                **({"group_dispatch_paused": True} if group_paused else {}),
            }
        )

    cont_cmd = ["qexp", "task", "list", "--project", str(cfg.project_root)]
    if group is not None:
        cont_cmd.extend(["--group", group])
    machine_ext = _collect_project_external_vram(cfg)
    raw_recent_failed = dashboard.get("recent_failed_count")
    recent_failed_count = raw_recent_failed if type(raw_recent_failed) is int else int(counts.get("failed", 0))
    return {
        "project_id": selected_project_id,
        "project_root": str(cfg.project_root),
        "shared_root": str(cfg.shared_root),
        "status": "complete" if dashboard["counts_exact"] else "partial",
        "counts": counts,
        "recent_failed_count": recent_failed_count,
        "recent_failed_window_seconds": _PS_RECENT_FAILED_WINDOW_SECONDS,
        "counts_exact": dashboard["counts_exact"],
        "observation_state": dashboard["observation_state"],
        "observation_generation": dashboard["generation"],
        "observation_revision": dashboard["revision"],
        "reads_consumed": dashboard["reads_consumed"],
        "completeness": dashboard["completeness"],
        "observed_total": len(rows),
        "tasks": rows,
        **({"group_filter": group} if group is not None else {}),
        **({"machine_external_vram": machine_ext} if machine_ext else {}),
        "error": None,
        "continuation_command": shlex.join(cont_cmd) if sum(counts.values()) > len(rows) else None,
    }


def _annotate_name_mismatch(
    summary: dict[str, Any], runtime: MachineRuntime, machine: Mapping[str, Any], binding_machine_name: str
) -> dict[str, Any]:
    """Flag a Project whose binding name differs from the runtime machine name shown in the header."""
    machine_name = machine.get("machine_name")
    if isinstance(machine_name, str) and binding_machine_name != machine_name:
        summary["name_mismatch"] = name_mismatch_details(
            runtime.root, summary["shared_root"], binding_machine_name, machine_name
        )
    return summary


def build_ps_summary(
    runtime: MachineRuntime,
    *,
    cfg: RootConfig | None = None,
    all_projects: bool = False,
    limit: int = _DEFAULT_PROJECT_LIMIT,
    cursor: str | None = None,
    task_limit: int = _DEFAULT_TASK_LIMIT,
    max_total_candidates: int = _DEFAULT_TOTAL_BUDGET,
    group: str | None = None,
) -> dict[str, Any]:
    """Build bounded finite summary for `qexp ps` / `qexp ps -a`."""
    if type(limit) is not int or not 1 <= limit <= _DEFAULT_PROJECT_LIMIT:
        raise ValueError(f"--limit must be an integer from 1 through {_DEFAULT_PROJECT_LIMIT}.")
    if type(task_limit) is not int or not 1 <= task_limit <= _DEFAULT_TASK_LIMIT:
        raise ValueError(f"task limit must be an integer from 1 through {_DEFAULT_TASK_LIMIT}.")

    machine = _machine_header(runtime)
    observed_bindings = {
        (item["project_id"], item["shared_root"]): item for item in machine.pop("_binding_snapshot", ())
    }

    def observed_presentation(binding: ProjectBinding, runtime_id: str) -> dict[str, Any]:
        item = observed_bindings.get((binding.project_id, str(binding.shared_root)))
        if not item or any(item.get(key) != value for key, value in binding.to_dict().items()):
            return {}
        return binding_presentation(
            runtime, binding, runtime_id, eligibility=item["eligibility"], observed_state=item["state"]
        )

    projects: list[dict[str, Any]] = []
    next_cursor: str | None = None

    runtime_id = None
    if machine["initialized"]:
        try:
            runtime_id = runtime.observe_instance_id()
        except (OSError, RuntimeError, ValueError):
            pass

    if not all_projects:
        if cfg is None:
            raise ValueError("Project configuration is required when --all is not set.")
        selected_project_id = _load_project_identity(cfg.shared_root)
        summary = _summarize_project_tasks(
            cfg, selected_project_id=selected_project_id, task_limit=task_limit, group=group
        )
        if runtime_id is not None:
            try:
                _, bindings = runtime.load_registry_uncached()
            except (OSError, RuntimeError, ValueError, TypeError):
                bindings = []
            matches = [
                binding
                for binding in bindings
                if binding.project_id == selected_project_id or binding.shared_root == cfg.shared_root
            ]
            if len(matches) == 1:
                binding = matches[0]
                if binding.project_id == selected_project_id and binding.shared_root == cfg.shared_root:
                    summary.update(observed_presentation(binding, runtime_id))
        projects.append(_annotate_name_mismatch(summary, runtime, machine, cfg.machine_name))
    else:
        offset = _decode_project_cursor(cursor) if cursor is not None else 0
        _, bindings = runtime.load_registry_uncached()
        _, inventory = load_inventory(runtime)
        entries: list[tuple[str, Path, str, ProjectBinding | None]] = []
        seen_roots: set[Path] = set()
        for binding in sorted(bindings, key=lambda b: (str(b.shared_root), b.project_id)):
            if binding.shared_root not in seen_roots:
                seen_roots.add(binding.shared_root)
                entries.append((binding.project_id, binding.shared_root, binding.machine_name, binding))
        for item in sorted(inventory, key=lambda i: (str(i.shared_root), i.project_id)):
            if item.shared_root not in seen_roots:
                seen_roots.add(item.shared_root)
                entries.append((item.project_id, item.shared_root, machine.get("machine_name") or "default", None))

        remaining_entries = entries[offset:]
        budget_left = max_total_candidates
        consumed = 0
        for selected_project_id, shared_root, machine_name, binding in remaining_entries[:limit]:
            if budget_left <= 0:
                break
            per_project = min(task_limit, budget_left)
            presentation = (
                observed_presentation(binding, runtime_id) if binding is not None and runtime_id is not None else {}
            )
            try:
                if not shared_root.is_dir() or not os.access(shared_root, os.R_OK | os.X_OK):
                    raise OSError(f"shared root is inaccessible: {shared_root}")
                project_config = load_root_config(shared_root, machine_name=machine_name, runtime_root=runtime.root)
                validate_root_contract(project_config)
            except (OSError, ValueError, RuntimeError) as exc:
                projects.append(
                    {
                        "project_id": selected_project_id,
                        "project_root": str(shared_root.parent),
                        "shared_root": str(shared_root),
                        "status": "unavailable",
                        "counts": None,
                        "counts_exact": False,
                        "observation_state": "unavailable",
                        "observation_generation": None,
                        "observation_revision": None,
                        "reads_consumed": 0,
                        "completeness": None,
                        "observed_total": 0,
                        "tasks": [],
                        "error": str(exc),
                        "continuation_command": None,
                        **presentation,
                    }
                )
                consumed += 1
                continue
            summary = _summarize_project_tasks(
                project_config, selected_project_id=selected_project_id, task_limit=per_project, group=group
            )
            summary.update(presentation)
            projects.append(_annotate_name_mismatch(summary, runtime, machine, machine_name))
            budget_left -= max(summary["observed_total"], summary["reads_consumed"])
            consumed += 1
        if offset + consumed < len(entries):
            next_cursor = _encode_project_cursor(offset + consumed)

    return {
        "schema_version": 1,
        "machine": machine,
        "all_projects": all_projects,
        "projects": projects,
        "next_cursor": next_cursor,
    }


def build_task_why(
    cfg: RootConfig,
    runtime: MachineRuntime,
    task_id: str,
    *,
    log_tail_lines: int = 10,
) -> dict[str, Any]:
    """Compose Task inspection, reservation state, Ready index health, and bounded log tail."""
    task_view = observer.inspect_task(cfg, task_id, machine_runtime=runtime)
    try:
        reservations = inspect_agent_reservations(runtime) if runtime.paths["identity"].exists() else None
    except (OSError, ValueError, RuntimeError):
        reservations = None
    try:
        ready_info = inspect_ready_index(cfg, cursor_limit=10)
    except (OSError, ValueError, RuntimeError, ObservationError):
        ready_info = None

    if type(log_tail_lines) is not int or log_tail_lines < 1:
        raise ValueError("log_tail_lines must be a positive integer.")
    log_tail: list[str] | None = None
    log_tail_is_traceback = False
    log_error: str | None = None
    try:
        log_chunk = read_task_log_range(cfg, task_id, offset=0, max_bytes=32768)
        file_size = int(log_chunk["file_size"])
        if file_size > 32768:
            log_chunk = read_task_log_range(cfg, task_id, offset=max(0, file_size - 32768), max_bytes=32768)
        lines = str(log_chunk["content"]).splitlines()
        log_tail, log_tail_is_traceback = extract_traceback_or_tail(lines, log_tail_lines)
    except (LogUnavailableError, FileNotFoundError) as exc:
        log_error = str(exc)

    task = task_view["task"]
    phase = task["state"]["projection"]
    project_args = ["--project", str(cfg.project_root)]
    next_actions: list[str] = []
    if phase == "failed":
        next_actions.append(shlex.join(["qexp", "logs", task_id, "-n", "100", *project_args]))
        next_actions.append(shlex.join(["qexp", "retry", task_id, *project_args]))
    elif phase in {"queued", "blocked", "running"}:
        next_actions.append(shlex.join(["qexp", "show", task_id, "--details", *project_args]))
    attempt_number = task["attempt_control"].get("current_attempt_number")
    if attempt_number is not None:
        next_actions.append(
            shlex.join(["qexp", "admin", "attempts", task_id, str(attempt_number), "--project", str(cfg.project_root)])
        )
    else:
        next_actions.append(shlex.join(["qexp", "admin", "attempts", task_id, "--project", str(cfg.project_root)]))

    external_vram_holds: list[dict[str, Any]] = []
    if phase == "queued" and task.get("spec", {}).get("lane") == "gpu":
        from ..runtime.placement import TaskPlacement

        placement_filter: TaskPlacement | None = None
        if isinstance(task.get("placement"), Mapping):
            try:
                placement_filter = TaskPlacement.from_dict(task["placement"])
            except ValueError:
                placement_filter = None
        requested_gpus = int(task.get("spec", {}).get("requested_gpus") or 1)
        seen_machines: set[str] = set()
        if isinstance(reservations, Mapping):
            m_name = reservations.get("machine_name")
            gpu_policy = reservations.get("gpu_policy") or {}
            ext = gpu_policy.get("external_vram") if isinstance(gpu_policy, Mapping) else None
            unreserved = list(gpu_policy.get("unreserved_gpu_ids") or ())
            if (
                isinstance(m_name, str)
                and (placement_filter is None or placement_filter.allows_machine(m_name))
                and isinstance(ext, Mapping)
                and ext.get("policy") == "skip-busy"
            ):
                blocked = set(ext.get("blocked_gpu_ids") or ext.get("busy_gpu_ids") or ())
                usable = [gid for gid in unreserved if gid not in blocked]
                if blocked and len(usable) < requested_gpus:
                    seen_machines.add(m_name)
                    gpus_map = ext.get("gpus") if isinstance(ext.get("gpus"), Mapping) else {}
                    external_vram_holds.append(
                        {
                            "machine_name": m_name,
                            "policy": "skip-busy",
                            "threshold_mib": ext.get("threshold_mib"),
                            "blocked_gpu_ids": sorted(blocked),
                            "gpu_vram_mib": {
                                gid: (gpus_map.get(str(gid)) or {}).get("external_vram_mib") for gid in sorted(blocked)
                            },
                        }
                    )
        for item in _collect_project_external_vram(cfg):
            m_name = item["machine_name"]
            if (
                m_name in seen_machines
                or item.get("policy") != "skip-busy"
                or (placement_filter is not None and not placement_filter.allows_machine(m_name))
            ):
                continue
            blocked = set(item.get("blocked_gpu_ids") or item.get("busy_gpu_ids") or ())
            free = list(item.get("free_gpu_ids") or ())
            usable = [gid for gid in free if gid not in blocked]
            if blocked and len(usable) < requested_gpus:
                gpus_map = item.get("gpus") if isinstance(item.get("gpus"), Mapping) else {}
                external_vram_holds.append(
                    {
                        "machine_name": m_name,
                        "policy": "skip-busy",
                        "threshold_mib": item.get("threshold_mib"),
                        "blocked_gpu_ids": sorted(blocked),
                        "gpu_vram_mib": {
                            gid: (gpus_map.get(str(gid)) or {}).get("external_vram_mib") for gid in sorted(blocked)
                        },
                    }
                )

    return {
        "schema_version": 1,
        "project_root": str(cfg.project_root),
        "shared_root": str(cfg.shared_root),
        "project_id": project_id(cfg.shared_root),
        "task": task_view,
        "machine_resources": reservations,
        "ready_index": ready_info,
        "log_tail": log_tail,
        "log_error": log_error,
        **({"log_tail_kind": "traceback"} if log_tail_is_traceback else {}),
        **({"external_vram_holds": external_vram_holds} if external_vram_holds else {}),
        "next_actions": next_actions,
    }


__all__ = ["build_ps_summary", "build_task_why"]
