"""Bounded Porcelain summaries (`ps`, `top`, `why`) composing Plumbing primitives."""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import re
import shlex
from collections.abc import Mapping, Sequence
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
from ..infrastructure.clock import parse_utc
from ..layout import load_root_config, project_id, validate_root_contract
from ..progress_format import format_progress_compact
from ..runtime.attempt_logs import extract_traceback_or_tail
from ..runtime.gather import read_gather_slot, validate_gather_target_capability
from ..runtime.gather_policy import GatherPolicyDecision, evaluate_gather_competitor_admission, evaluate_gather_policy
from ..runtime.group_namespace import group_directory, group_visibility
from ..runtime.lease import decode_lease_policy
from ..runtime.observation.api import ObservationError
from ..runtime.paths import machine_registration_path, shared_paths
from ..runtime.placement import base_placement, effective_dispatch_eligibility, task_machine_matches
from ..runtime.queue_contracts import MachineView
from ..runtime.records import TaskRecord, validate_group_name, validate_identifier
from ..runtime.scheduling_mutations import RankedSchedulingState
from ..runtime.store import read_json_limited
from ..runtime.tasks import load_task
from .logs import LogUnavailableError
from .plumbing import inspect_agent_reservations, inspect_ready_index, read_task_log_range

_DEFAULT_PROJECT_LIMIT = 16
_DEFAULT_TASK_LIMIT = 50
_DEFAULT_TOTAL_BUDGET = 800
_PS_RECENT_FAILED_WINDOW_SECONDS = 24 * 60 * 60
_MAX_GROUP_READS = 5
_MAX_GROUP_BYTES = 256 * 1024
_MAX_SNAPSHOT_BYTES = 262144
_DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0
_MAX_HEARTBEAT_INTERVAL_SECONDS = 300.0
_DEFAULT_FUTURE_SKEW_SECONDS = 30.0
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


def _bounded_machine_names(
    cfg: RootConfig,
    *,
    priority_machines: Sequence[str] = (),
    limit: int = _DEFAULT_PROJECT_LIMIT,
) -> list[str]:
    """Return up to ``limit`` valid Machine directory names without eager full-directory sorting."""
    machines_dir = shared_paths(cfg.shared_root)["machines"]
    if not machines_dir.is_dir() or limit <= 0:
        return []
    selected: list[str] = []
    seen: set[str] = set()
    for raw_name in priority_machines:
        if len(selected) >= limit:
            break
        if not isinstance(raw_name, str) or raw_name in seen:
            continue
        try:
            name = validate_identifier(raw_name, "machine_name")
        except ValueError:
            continue
        if (machines_dir / name).is_dir():
            seen.add(name)
            selected.append(name)
    if len(selected) < limit:
        max_scan = limit * 4
        scanned = 0
        try:
            with os.scandir(machines_dir) as entries:
                for entry in entries:
                    scanned += 1
                    if len(selected) >= limit or scanned > max_scan:
                        break
                    name = entry.name
                    if name in seen or not entry.is_dir(follow_symlinks=False):
                        continue
                    try:
                        validate_identifier(name, "machine_name")
                    except ValueError:
                        continue
                    seen.add(name)
                    selected.append(name)
        except OSError:
            pass
    return sorted(selected)


def _collect_project_external_vram(cfg: RootConfig) -> list[dict[str, Any]]:
    """Read bounded per-machine GPU external VRAM snapshots published in the Project."""
    machines_dir = shared_paths(cfg.shared_root)["machines"]
    if not machines_dir.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for machine_name in _bounded_machine_names(cfg, limit=_DEFAULT_PROJECT_LIMIT):
        gpu_path = machines_dir / machine_name / "state" / "gpu.json"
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
                "machine_name": str(gpu.get("machine_name") or machine_name),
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


def _parse_utc_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = parse_utc(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _read_skew_allowance_seconds(cfg: RootConfig) -> float:
    skew_allowance = _DEFAULT_FUTURE_SKEW_SECONDS
    lease_policy_file = shared_paths(cfg.shared_root)["lease_policy"]
    if lease_policy_file.is_file():
        try:
            policy = decode_lease_policy(read_json_limited(lease_policy_file, max_bytes=_MAX_GROUP_BYTES))
            skew_allowance = max(skew_allowance, float(policy.max_clock_skew_seconds))
        except (OSError, TypeError, ValueError):
            pass
    return skew_allowance


def _read_group_doc_readonly(
    cfg: RootConfig,
    group_name: str | None,
    cache: dict[str | None, tuple[dict[str, Any] | None, bool]],
) -> tuple[dict[str, Any] | None, bool]:
    if group_name is None:
        return None, True
    if group_name in cache:
        return cache[group_name]
    try:
        validate_group_name(group_name)
        directory = group_directory(cfg.shared_root)
        record = read_json_limited(directory / f"{group_name}.json", max_bytes=_MAX_GROUP_BYTES)
        if not isinstance(record, dict) or not isinstance(record.get("group"), Mapping):
            raise ValueError("malformed group record")
        if record["group"].get("name") != group_name:
            raise ValueError("mismatched group name")
        group_visibility(cfg.shared_root, group_name, record, should_request_repair=False)
        result = (record, True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        result = (None, False)
    cache[group_name] = result
    return result


def _group_worker_gpu_limit(group_doc: Mapping[str, Any] | None, machine_name: str) -> int | None:
    if not isinstance(group_doc, Mapping):
        return None
    inner = group_doc.get("group")
    group_body = inner if isinstance(inner, Mapping) else group_doc
    workers = group_body.get("worker_set")
    if not isinstance(workers, Mapping):
        return None
    worker = workers.get(machine_name)
    if not isinstance(worker, Mapping):
        return None
    limit = worker.get("gpu_limit_gpus")
    if type(limit) is int and limit >= 0:
        return limit
    return None


def _valid_gpu_id_list(raw: object) -> list[int] | None:
    if not isinstance(raw, list):
        return None
    if any(type(item) is not int or item < 0 for item in raw):
        return None
    return sorted(set(raw))


def _inspect_machine_snapshot_readonly(
    cfg: RootConfig,
    machine_name: str,
    *,
    now_dt: datetime,
    skew_allowance: float,
) -> dict[str, Any]:
    """Read and validate one Machine's agent/gpu/summary/registration snapshots without side effects."""
    state_dir = shared_paths(cfg.shared_root)["machines"] / machine_name / "state"
    agent: Mapping[str, Any] | None = None
    gpu: Mapping[str, Any] | None = None
    summary: Mapping[str, Any] | None = None
    reg: Mapping[str, Any] | None = None

    try:
        doc = read_json_limited(state_dir / "agent.json", max_bytes=_MAX_SNAPSHOT_BYTES)
        if isinstance(doc, Mapping) and isinstance(doc.get("agent"), Mapping):
            agent = doc["agent"]
    except (OSError, ValueError, TypeError):
        agent = None

    try:
        doc = read_json_limited(state_dir / "gpu.json", max_bytes=_MAX_SNAPSHOT_BYTES)
        if isinstance(doc, Mapping) and isinstance(doc.get("gpu"), Mapping):
            gpu = doc["gpu"]
    except (OSError, ValueError, TypeError):
        gpu = None

    try:
        doc = read_json_limited(state_dir / "summary.json", max_bytes=_MAX_SNAPSHOT_BYTES)
        if isinstance(doc, Mapping) and isinstance(doc.get("summary"), Mapping):
            summary = doc["summary"]
    except (OSError, ValueError, TypeError):
        summary = None

    try:
        reg_doc = read_json_limited(
            machine_registration_path(cfg.shared_root, machine_name),
            max_bytes=_MAX_SNAPSHOT_BYTES,
        )
        if isinstance(reg_doc, Mapping) and isinstance(reg_doc.get("registration"), Mapping):
            reg = reg_doc["registration"]
    except (OSError, ValueError, TypeError):
        reg = None

    fresh = False
    stale_reason: str | None = None
    if agent is None:
        stale_reason = "agent_unavailable"
    elif agent.get("machine_name") != machine_name:
        stale_reason = "agent_machine_mismatch"
    elif agent.get("observed_state") not in {"active", "idle"}:
        stale_reason = f"agent_{agent.get('observed_state') or 'inactive'}"
    else:
        raw_interval = agent.get("heartbeat_interval_seconds")
        if raw_interval is None:
            interval = _DEFAULT_HEARTBEAT_INTERVAL_SECONDS
        elif (
            type(raw_interval) in {int, float}
            and math.isfinite(float(raw_interval))
            and 0.0 < float(raw_interval) <= _MAX_HEARTBEAT_INTERVAL_SECONDS
        ):
            interval = float(raw_interval)
        else:
            interval = -1.0
        hb_dt = _parse_utc_timestamp(agent.get("heartbeat_at"))
        if interval <= 0.0 or hb_dt is None:
            stale_reason = "invalid_heartbeat"
        else:
            elapsed = (now_dt - hb_dt).total_seconds()
            if elapsed < -skew_allowance:
                stale_reason = "heartbeat_future_skew"
            elif elapsed > 3.0 * interval:
                stale_reason = "heartbeat_stale"
            else:
                fresh = True

    capacity_known = False
    visible_gpu_ids: list[int] = []
    reserved_gpu_ids: list[int] = []
    draining_gpu_ids: list[int] = []
    ext_vram: Mapping[str, Any] | None = None
    ext_valid = False
    group_gpu_usage: dict[str, int] = {}
    group_gpu_usage_known = False
    snapshot_generation: str | None = None

    if fresh and gpu is not None:
        gpu_machine = gpu.get("machine_name")
        gpu_obs_dt = _parse_utc_timestamp(gpu.get("observed_at"))
        agent_gen = agent.get("registration_generation") if agent is not None else None
        gpu_gen = gpu.get("registration_generation")
        reg_gen = reg.get("generation") if reg is not None else None

        gen_ok = True
        if isinstance(agent_gen, str) and isinstance(gpu_gen, str) and agent_gen != gpu_gen:
            gen_ok = False
        if isinstance(reg_gen, str):
            if isinstance(agent_gen, str) and agent_gen != reg_gen:
                gen_ok = False
            if isinstance(gpu_gen, str) and gpu_gen != reg_gen:
                gen_ok = False

        visible_status = gpu.get("visible_status")
        discovery_status = gpu.get("discovery_status")
        parsed_visible = _valid_gpu_id_list(gpu.get("visible_gpu_ids"))
        parsed_reserved = _valid_gpu_id_list(gpu.get("reserved_gpu_ids") if "reserved_gpu_ids" in gpu else [])
        parsed_draining = _valid_gpu_id_list(gpu.get("draining_gpu_ids") if "draining_gpu_ids" in gpu else [])

        if (
            (gpu_machine in (None, machine_name))
            and gpu_obs_dt is not None
            and (now_dt - gpu_obs_dt).total_seconds() >= -skew_allowance
            and gen_ok
            and visible_status not in {"invalid", "unavailable"}
            and discovery_status not in {"invalid", "unavailable"}
            and parsed_visible is not None
            and parsed_reserved is not None
            and parsed_draining is not None
        ):
            capacity_known = True
            visible_gpu_ids = parsed_visible
            reserved_set = set(parsed_reserved)
            visible_set = set(parsed_visible)
            draining_gpu_ids = sorted(set(parsed_draining) | (reserved_set - visible_set))
            reserved_gpu_ids = parsed_reserved
            snapshot_generation = (
                gpu_gen if isinstance(gpu_gen, str) else (agent_gen if isinstance(agent_gen, str) else None)
            )

            raw_ext = gpu.get("external_vram")
            if not isinstance(raw_ext, Mapping):
                policy_raw = gpu.get("gpu_policy")
                if isinstance(policy_raw, Mapping) and isinstance(policy_raw.get("external_vram"), Mapping):
                    raw_ext = policy_raw["external_vram"]
            if isinstance(raw_ext, Mapping):
                ext_vram = raw_ext
                ext_valid = ext_vram.get("policy") == "skip-busy" and ext_vram.get("status") == "available"

            if not reserved_gpu_ids:
                group_gpu_usage_known = True
            elif (
                summary is not None
                and summary.get("observed_at") == gpu.get("observed_at")
                and _valid_gpu_id_list(summary.get("reserved_gpu_ids")) == reserved_gpu_ids
                and isinstance(summary.get("machine_reservations"), list)
            ):
                raw_res = summary["machine_reservations"]
                valid_res = all(
                    isinstance(res, Mapping)
                    and _valid_gpu_id_list(res.get("gpu_ids")) is not None
                    and res.get("state") in {"active", "provisional"}
                    for res in raw_res
                )
                if valid_res:
                    group_gpu_usage_known = True
                    for res in raw_res:
                        res_group = res.get("group_name")
                        if isinstance(res_group, str) and res_group:
                            gids = [g for g in res["gpu_ids"] if g in reserved_set]
                            group_gpu_usage[res_group] = group_gpu_usage.get(res_group, 0) + len(gids)
        elif not gen_ok:
            stale_reason = "registration_generation_mismatch"
        elif gpu_obs_dt is not None and (now_dt - gpu_obs_dt).total_seconds() < -skew_allowance:
            stale_reason = "gpu_snapshot_future_skew"

    return {
        "machine_name": machine_name,
        "fresh": fresh,
        "stale_reason": stale_reason,
        "capacity_known": capacity_known,
        "visible_gpu_ids": visible_gpu_ids,
        "reserved_gpu_ids": reserved_gpu_ids,
        "draining_gpu_ids": draining_gpu_ids,
        "external_vram": ext_vram,
        "external_vram_valid": ext_valid,
        "group_gpu_usage": group_gpu_usage,
        "group_gpu_usage_known": group_gpu_usage_known,
        "snapshot_generation": snapshot_generation,
    }


def _machine_view_from_snapshot(snapshot: Mapping[str, Any]) -> MachineView:
    visible = tuple(snapshot.get("visible_gpu_ids") or ())
    draining = tuple(snapshot.get("draining_gpu_ids") or ())
    reserved = tuple(snapshot.get("reserved_gpu_ids") or ())
    ext = snapshot.get("external_vram")
    ext_valid = bool(snapshot.get("external_vram_valid")) and isinstance(ext, Mapping)
    busy = (
        tuple(sorted({g for g in (ext.get("blocked_gpu_ids") or ext.get("busy_gpu_ids") or ()) if type(g) is int}))
        if ext_valid
        else ()
    )
    unreserved_cap = len(set(visible) - set(draining) - set(reserved))
    return MachineView(
        machine_name=str(snapshot["machine_name"]),
        visible_gpus=visible,
        draining_gpus=draining,
        reserved_gpus=reserved,
        external_busy_gpus=busy,
        unreserved_gpu_capacity=unreserved_cap,
        group_gpu_usage=dict(snapshot.get("group_gpu_usage") or {}),
        snapshot_generation=snapshot.get("snapshot_generation"),
        is_stale=not bool(snapshot.get("fresh")),
        external_vram_policy=ext.get("policy") if ext_valid else None,
        capacity_known=bool(snapshot.get("capacity_known")),
        group_usage_known=bool(snapshot.get("group_gpu_usage_known")),
    )


def _machine_view_from_local_reservations(
    cfg: RootConfig,
    reservations: Mapping[str, Any],
    proj_id: str,
) -> tuple[MachineView, Mapping[str, Any] | None]:
    m_name = str(reservations.get("machine_name") or "")
    gpu_policy = reservations.get("gpu_policy") if isinstance(reservations.get("gpu_policy"), Mapping) else {}
    visible_raw = gpu_policy.get("visible_gpu_ids")
    visible_valid = isinstance(visible_raw, list) and all(type(g) is int and g >= 0 for g in visible_raw)
    visible_status = gpu_policy.get("visible_status")
    discovery_status = gpu_policy.get("discovery_status")
    capacity_known = (
        visible_valid
        and visible_status in {None, "available", "empty"}
        and discovery_status not in {"unavailable", "invalid"}
        and gpu_policy.get("capacity_known") is not False
    )
    visible = tuple(sorted(set(visible_raw))) if visible_valid else ()
    draining = tuple(sorted({g for g in (gpu_policy.get("draining_gpu_ids") or ()) if type(g) is int and g >= 0}))
    reserved = tuple(sorted({g for g in (gpu_policy.get("reserved_gpu_ids") or ()) if type(g) is int and g >= 0}))
    unreserved = [g for g in (gpu_policy.get("unreserved_gpu_ids") or ()) if type(g) is int and g >= 0]
    ext = gpu_policy.get("external_vram") if isinstance(gpu_policy.get("external_vram"), Mapping) else None
    ext_valid = (
        isinstance(ext, Mapping) and ext.get("policy") == "skip-busy" and ext.get("status") in (None, "available")
    )
    busy = (
        tuple(sorted({g for g in (ext.get("blocked_gpu_ids") or ext.get("busy_gpu_ids") or ()) if type(g) is int}))
        if ext_valid
        else ()
    )

    group_usage: dict[str, int] = {}
    group_usage_known = True
    seen_task_groups: dict[str, str | None] = {}
    for rec in reservations.get("records") or ():
        if not isinstance(rec, Mapping) or rec.get("lane") != "gpu":
            continue
        if rec.get("project_id") != proj_id or rec.get("raw_state") not in {"active", "provisional"}:
            continue
        rec_task_id = rec.get("task_id")
        if not isinstance(rec_task_id, str):
            continue
        if rec_task_id not in seen_task_groups:
            try:
                seen_task_groups[rec_task_id] = load_task(cfg, rec_task_id).group_name
            except (OSError, ValueError, RuntimeError):
                group_usage_known = False
                break
        grp = seen_task_groups[rec_task_id]
        if grp is not None:
            gids = [g for g in (rec.get("gpu_ids") or ()) if type(g) is int and g >= 0]
            group_usage[grp] = group_usage.get(grp, 0) + len(gids)

    view = MachineView(
        machine_name=m_name,
        visible_gpus=visible,
        draining_gpus=draining,
        reserved_gpus=reserved,
        external_busy_gpus=busy,
        unreserved_gpu_capacity=len(unreserved) if unreserved else len(set(visible) - set(draining) - set(reserved)),
        group_gpu_usage=group_usage,
        is_stale=False,
        external_vram_policy=ext.get("policy") if ext_valid else None,
        capacity_known=capacity_known,
        group_usage_known=group_usage_known,
    )
    return view, ext if ext_valid else None


def _external_vram_hold_entry(
    machine_name: str,
    ext: Mapping[str, Any],
    visible_unreserved: Sequence[int],
    requested_gpus: int,
) -> dict[str, Any] | None:
    if ext.get("policy") != "skip-busy" or ext.get("status") not in (None, "available"):
        return None
    if len(visible_unreserved) < requested_gpus:
        # Physical reservation shortage already explains why the Task cannot fit here.
        return None
    blocked = {g for g in (ext.get("blocked_gpu_ids") or ext.get("busy_gpu_ids") or ()) if type(g) is int}
    usable = [gid for gid in visible_unreserved if gid not in blocked]
    if not blocked or len(usable) >= requested_gpus:
        return None
    gpus_map = ext.get("gpus") if isinstance(ext.get("gpus"), Mapping) else {}
    return {
        "machine_name": machine_name,
        "policy": "skip-busy",
        "threshold_mib": ext.get("threshold_mib"),
        "blocked_gpu_ids": sorted(blocked),
        "gpu_vram_mib": {gid: (gpus_map.get(str(gid)) or {}).get("external_vram_mib") for gid in sorted(blocked)},
    }


def _evaluate_gather_target_why(
    cfg: RootConfig,
    task_record: TaskRecord,
    task_view: Mapping[str, Any],
    *,
    local_view: MachineView | None,
    local_ext: Mapping[str, Any] | None,
    snapshots: Mapping[str, dict[str, Any]],
    group_cache: dict[str | None, tuple[dict[str, Any] | None, bool]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sched_state = RankedSchedulingState.from_task(task_record)
    overlay = sched_state.gather if sched_state is not None else None
    assert overlay is not None
    target_machine = overlay.target_machine
    requested_gpus = int(task_record.spec.requested_gpus or 1)
    holds: list[dict[str, Any]] = []

    base_diag: dict[str, Any] = {
        "role": "target",
        "target_machine": target_machine,
        "gather_id": overlay.gather_id,
        "generation": overlay.generation,
        "requested_gpus": requested_gpus,
        "non_target_excluded": True,
        "eligible_machines": [target_machine],
    }

    try:
        slot = read_gather_slot(cfg.shared_root, target_machine)
    except (OSError, ValueError, TypeError) as exc:
        return (
            {
                **base_diag,
                "status": "gather_unresolved",
                "slot_state": "corrupt",
                "detail": f"Derived Gather slot for {target_machine} is unreadable: {exc}",
            },
            holds,
        )

    if slot is None:
        return (
            {
                **base_diag,
                "status": "gather_stale_lookup",
                "slot_state": "missing",
                "detail": f"Derived Gather slot for {target_machine} is missing; overlay is stale.",
            },
            holds,
        )
    if slot.state != "active" or not slot.matches_overlay(overlay) or slot.task_id != task_record.task_id:
        return (
            {
                **base_diag,
                "status": "gather_stale_lookup",
                "slot_state": slot.state if slot.task_id == task_record.task_id else "mismatched",
                "detail": f"Derived Gather slot for {target_machine} does not match Task overlay.",
            },
            holds,
        )

    cap = validate_gather_target_capability(cfg, target_machine, require_gpu_policy=False)
    if not cap.eligible:
        confirmed_offline = (
            cap.reason in {"registration_retired", "registration_lease_expired"}
            or (cap.reason == "registration_not_eligible" and cap.detail == "state='superseded'")
            or (cap.registration_generation is not None and cap.registration_generation != slot.registration_generation)
        )
        status = "gather_target_offline" if confirmed_offline else "gather_target_unverified"
        detail = (
            f"Gather target {target_machine} is unavailable ({cap.reason})."
            if confirmed_offline
            else f"Gather target {target_machine} capability is unverified ({cap.reason})."
        )
        return (
            {
                **base_diag,
                "status": status,
                "slot_state": "active",
                "capability_reason": cap.reason,
                "detail": detail,
            },
            holds,
        )

    group_doc, group_known = _read_group_doc_readonly(cfg, task_record.group_name, group_cache)
    gate_state = (task_view.get("dependency_gate") or {}).get("state")
    structurally_eligible = (
        group_known
        and effective_dispatch_eligibility(task_record, group_doc, target_machine)
        and gate_state in (None, "ready")
    )

    machine_view: MachineView | None = None
    ext_map: Mapping[str, Any] | None = None
    if local_view is not None and local_view.machine_name == target_machine:
        machine_view = local_view
        ext_map = local_ext
    elif target_machine in snapshots:
        snap = snapshots[target_machine]
        machine_view = _machine_view_from_snapshot(snap)
        if snap.get("external_vram_valid") and isinstance(snap.get("external_vram"), Mapping):
            ext_map = snap["external_vram"]

    if machine_view is None or not group_known:
        return (
            {
                **base_diag,
                "status": "gather_unresolved",
                "slot_state": "active",
                "detail": f"Capacity or Group evidence for {target_machine} could not be verified.",
            },
            holds,
        )

    group_usage = machine_view.group_gpu_usage.get(task_record.group_name, 0) if task_record.group_name else 0
    group_limit = _group_worker_gpu_limit(group_doc, target_machine)
    decision: GatherPolicyDecision = evaluate_gather_policy(
        machine_view,
        requested_gpus=requested_gpus,
        group_gpu_usage=group_usage,
        group_gpu_limit=group_limit,
        target_task_id=task_record.task_id,
        target_structurally_infeasible=not structurally_eligible,
        authority_known=True,
    )

    status_map = {
        "accumulating": "gather_accumulating",
        "runnable": "gather_target_runnable",
        "local_quota_draining": "group_gpu_limit_draining",
        "external_vram_suspended": "external_vram_hold",
        "unresolved": "gather_unresolved",
    }
    if decision.state == "permanently_infeasible":
        if decision.c_structural < requested_gpus or (group_limit is not None and requested_gpus > group_limit):
            mapped_status = "infeasible_width"
        else:
            mapped_status = "gather_infeasible"
    else:
        mapped_status = status_map[decision.state]

    if mapped_status == "external_vram_hold" and ext_map is not None:
        visible_unreserved = sorted(
            set(machine_view.visible_gpus) - set(machine_view.draining_gpus) - set(machine_view.reserved_gpus)
        )
        hold = _external_vram_hold_entry(target_machine, ext_map, visible_unreserved, requested_gpus)
        if hold is not None:
            holds.append(hold)

    detail_map = {
        "gather_accumulating": (
            f"Accumulating on {target_machine}: needs {requested_gpus} GPUs, {decision.u_usable} usable unreserved."
        ),
        "gather_target_runnable": (
            f"Target-first runnable on {target_machine}: {decision.u_usable} usable GPUs >= {requested_gpus} needed."
        ),
        "group_gpu_limit_draining": (
            f"Waiting for local Group quota drain on {target_machine}: "
            f"usage {decision.group_gpu_usage} + {requested_gpus} > limit {decision.group_gpu_limit}."
        ),
        "external_vram_hold": (
            f"Gather suspended on {target_machine} by external VRAM: usable ceiling {decision.c_ext} < {requested_gpus}."
        ),
        "infeasible_width": (
            f"Infeasible width on {target_machine}: needs {requested_gpus} GPUs, structural ceiling {decision.c_structural}."
        ),
        "gather_infeasible": f"Gather on {target_machine} is no longer eligible.",
        "gather_unresolved": f"Gather evidence on {target_machine} is unresolved.",
    }
    return (
        {
            **base_diag,
            "status": mapped_status,
            "slot_state": "active",
            "usable_gpus": decision.u_usable,
            "c_structural": decision.c_structural,
            "c_ext": decision.c_ext,
            "group_gpu_usage": decision.group_gpu_usage,
            "group_gpu_limit": decision.group_gpu_limit,
            "detail": detail_map[mapped_status],
        },
        holds,
    )


def _diagnose_gather_and_external_vram(
    cfg: RootConfig,
    task_record: TaskRecord,
    task_view: Mapping[str, Any],
    reservations: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Compute strictly read-only Gather diagnostics and DEV-29-safe external VRAM holds."""
    phase = task_record.state.get("projection")
    sched_state = RankedSchedulingState.from_task(task_record)
    task_overlay = sched_state.gather if sched_state is not None else None
    if task_overlay is None and (phase != "queued" or task_record.spec.lane != "gpu"):
        return None, []

    now_dt = datetime.now(timezone.utc)
    skew_allowance = _read_skew_allowance_seconds(cfg)
    proj_id = project_id(cfg.shared_root)
    group_cache: dict[str | None, tuple[dict[str, Any] | None, bool]] = {}

    local_view: MachineView | None = None
    local_ext: Mapping[str, Any] | None = None
    if isinstance(reservations, Mapping) and isinstance(reservations.get("machine_name"), str):
        local_view, local_ext = _machine_view_from_local_reservations(cfg, reservations, proj_id)

    priority: list[str] = []
    if task_record.gather_target is not None:
        priority.append(task_record.gather_target)
    if local_view is not None:
        priority.append(local_view.machine_name)
    try:
        placement = base_placement(task_record)
        priority.extend(placement.machines)
    except ValueError:
        pass

    snapshots: dict[str, dict[str, Any]] = {}
    for m_name in _bounded_machine_names(cfg, priority_machines=priority, limit=_DEFAULT_PROJECT_LIMIT):
        snapshots[m_name] = _inspect_machine_snapshot_readonly(
            cfg,
            m_name,
            now_dt=now_dt,
            skew_allowance=skew_allowance,
        )

    if task_overlay is not None:
        return _evaluate_gather_target_why(
            cfg,
            task_record,
            task_view,
            local_view=local_view,
            local_ext=local_ext,
            snapshots=snapshots,
            group_cache=group_cache,
        )

    # Non-gather queued GPU Task: evaluate eligible Machines for Gather holds, quota, physical shortage, and VRAM.
    requested_gpus = int(task_record.spec.requested_gpus or 1)
    group_doc, group_known = _read_group_doc_readonly(cfg, task_record.group_name, group_cache)
    candidate_machines: list[tuple[str, MachineView, Mapping[str, Any] | None]] = []
    seen_machines: set[str] = set()
    if local_view is not None and local_view.machine_name:
        seen_machines.add(local_view.machine_name)
        candidate_machines.append((local_view.machine_name, local_view, local_ext))
    for m_name, snap in sorted(snapshots.items()):
        if m_name in seen_machines:
            continue
        seen_machines.add(m_name)
        ext_map = snap["external_vram"] if snap.get("external_vram_valid") else None
        candidate_machines.append((m_name, _machine_view_from_snapshot(snap), ext_map))

    external_vram_holds: list[dict[str, Any]] = []
    held_by_gather: list[dict[str, Any]] = []
    machine_waits: list[dict[str, Any]] = []

    for m_name, machine_view, ext_map in candidate_machines:
        if not task_machine_matches(task_record, m_name):
            continue
        if task_record.group_name is not None:
            if not group_known or not effective_dispatch_eligibility(task_record, group_doc, m_name):
                continue
        elif not effective_dispatch_eligibility(task_record, None, m_name):
            continue

        if machine_view.is_stale or not machine_view.capacity_known:
            continue

        visible_set = set(machine_view.visible_gpus)
        draining_set = set(machine_view.draining_gpus)
        reserved_set = set(machine_view.reserved_gpus)
        visible_unreserved = sorted(visible_set - draining_set - reserved_set)
        c_structural = len(visible_set - draining_set)
        group_limit = _group_worker_gpu_limit(group_doc, m_name)
        group_usage = machine_view.group_gpu_usage.get(task_record.group_name, 0) if task_record.group_name else 0

        if requested_gpus > c_structural or (group_limit is not None and requested_gpus > group_limit):
            machine_waits.append(
                {
                    "machine_name": m_name,
                    "reason": "infeasible_width",
                    "c_structural": c_structural,
                    "group_gpu_limit": group_limit,
                    "detail": f"Needs {requested_gpus} GPUs; {m_name} structural ceiling is {c_structural}.",
                }
            )
            continue

        if len(visible_unreserved) < requested_gpus:
            machine_waits.append(
                {
                    "machine_name": m_name,
                    "reason": "waiting_gpus",
                    "unreserved_gpus": len(visible_unreserved),
                    "detail": (
                        f"Physical reservation shortage on {m_name}: "
                        f"{len(visible_unreserved)} unreserved < {requested_gpus} needed."
                    ),
                }
            )
            continue

        if group_limit is not None and machine_view.group_usage_known and group_usage + requested_gpus > group_limit:
            machine_waits.append(
                {
                    "machine_name": m_name,
                    "reason": "group_gpu_limit",
                    "group_gpu_usage": group_usage,
                    "group_gpu_limit": group_limit,
                    "detail": f"Group GPU limit on {m_name}: usage {group_usage} + {requested_gpus} > limit {group_limit}.",
                }
            )
            continue

        # Check active Gather slot on this Machine only after ordinary structural/physical/quota checks.
        gather_blocked = False
        try:
            slot = read_gather_slot(cfg.shared_root, m_name)
        except (OSError, ValueError, TypeError):
            slot = None
            gather_blocked = True
            machine_waits.append(
                {
                    "machine_name": m_name,
                    "reason": "gather_unresolved",
                    "detail": f"Gather slot on {m_name} is unreadable.",
                }
            )
        if slot is not None and slot.task_id != task_record.task_id and slot.state == "active":
            try:
                other_task = load_task(cfg, slot.task_id)
            except (OSError, ValueError, RuntimeError):
                other_task = None
            other_sched_state = RankedSchedulingState.from_task(other_task) if other_task is not None else None
            other_overlay = other_sched_state.gather if other_sched_state is not None else None
            if other_task is not None and other_overlay is not None and slot.matches_overlay(other_overlay):
                other_group_doc, other_group_known = _read_group_doc_readonly(cfg, other_task.group_name, group_cache)
                other_group_usage = (
                    machine_view.group_gpu_usage.get(other_task.group_name, 0) if other_task.group_name else 0
                )
                other_group_limit = _group_worker_gpu_limit(other_group_doc, m_name)
                other_decision = evaluate_gather_policy(
                    machine_view,
                    requested_gpus=max(1, int(other_task.spec.requested_gpus or 1)),
                    group_gpu_usage=other_group_usage,
                    group_gpu_limit=other_group_limit,
                    target_task_id=other_task.task_id,
                    target_structurally_infeasible=not (
                        other_group_known and effective_dispatch_eligibility(other_task, other_group_doc, m_name)
                    ),
                    authority_known=other_group_known,
                )
                comp = evaluate_gather_competitor_admission(
                    other_decision,
                    competitor_gpus=requested_gpus,
                    same_group=(task_record.group_name is not None and task_record.group_name == other_task.group_name),
                    machine_view=machine_view,
                    competitor_task_id=task_record.task_id,
                )
                if not comp.allowed and comp.reason == "held_by_gather":
                    gather_blocked = True
                    held_entry = {
                        "machine_name": m_name,
                        "held_by_task_id": other_task.task_id,
                        "gather_id": slot.gather_id,
                        "generation": slot.generation,
                        "target_requested_gpus": other_decision.requested_gpus,
                        "usable_gpus": other_decision.u_usable,
                    }
                    held_by_gather.append(held_entry)
                    machine_waits.append(
                        {
                            "machine_name": m_name,
                            "reason": "held_by_gather",
                            "held_by_task_id": other_task.task_id,
                            "detail": (
                                f"Held by Gather target {other_task.task_id} on {m_name} "
                                f"(needs {other_decision.requested_gpus} GPUs, {other_decision.u_usable} usable)."
                            ),
                        }
                    )
                elif not comp.allowed and comp.reason == "gather_unresolved":
                    gather_blocked = True
                    machine_waits.append(
                        {
                            "machine_name": m_name,
                            "reason": "gather_unresolved",
                            "held_by_task_id": other_task.task_id,
                            "detail": f"Gather barrier on {m_name} for {other_task.task_id} is unresolved.",
                        }
                    )

        if gather_blocked:
            continue

        if ext_map is not None:
            hold = _external_vram_hold_entry(m_name, ext_map, visible_unreserved, requested_gpus)
            if hold is not None:
                external_vram_holds.append(hold)
                machine_waits.append(
                    {
                        "machine_name": m_name,
                        "reason": "external_vram_hold",
                        "detail": f"External VRAM skip-busy on {m_name} left fewer than {requested_gpus} usable GPUs.",
                    }
                )
                continue

    if not held_by_gather and not machine_waits:
        return None, external_vram_holds

    if held_by_gather and len(held_by_gather) == len(machine_waits):
        status = "held_by_gather"
        detail = "; ".join(w["detail"] for w in machine_waits)
    elif held_by_gather:
        status = "held_by_gather"
        detail = machine_waits[0]["detail"]
    else:
        status = machine_waits[0]["reason"]
        detail = machine_waits[0]["detail"]

    return (
        {
            "role": "competitor" if held_by_gather else "observer",
            "status": status,
            "requested_gpus": requested_gpus,
            "held_by_gather": held_by_gather,
            "machine_waits": machine_waits,
            "detail": detail,
        },
        external_vram_holds,
    )


def build_task_why(
    cfg: RootConfig,
    runtime: MachineRuntime,
    task_id: str,
    *,
    log_tail_lines: int = 10,
) -> dict[str, Any]:
    """Compose Task inspection, reservation state, Ready index health, and bounded log tail."""
    task_record = load_task(cfg, task_id)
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

    gather_diagnostics, external_vram_holds = _diagnose_gather_and_external_vram(
        cfg,
        task_record,
        task_view,
        reservations,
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
        **({"gather_diagnostics": gather_diagnostics} if gather_diagnostics is not None else {}),
        "next_actions": next_actions,
    }


__all__ = ["build_ps_summary", "build_task_why"]
