"""Batch manifest parsing and normalization for qexp submissions."""

from __future__ import annotations

import re
import shlex
from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from .runtime.records import validate_gpu_limit, validate_group_name, validate_identifier
from .runtime.task_env import _check_env_wrapper_smuggling, validate_explicit_env, validate_inherit_mode
from .submission_contracts import UNSET as UNSET

_ROOT_KEYS = {"group", "defaults", "tasks"}
_GROUP_KEYS = {"name", "workers"}
_DEFAULTS_KEYS = {
    "requested_gpus",
    "requested_cpus",
    "working_directory",
    "placement",
    "live_progress",
    "env",
}
_TASK_KEYS = {
    "key",
    "depends_on_keys",
    "name",
    "command",
    "requested_gpus",
    "requested_cpus",
    "working_directory",
    "placement",
    "depends_on_task_ids",
    "live_progress",
    "env",
}
_PLACEMENT_KEYS = {"mode", "machines"}
_LEGACY_PLACEMENT_KEYS = frozenset(
    {
        "home_machine",
        "sharing",
        "sharing_mode",
        "fallback_machines",
        "offer_after_seconds",
    }
)
_FORK_B_PLACEMENT_HINT = (
    "use Fork B+ placement: {mode: group | machines, machines: [...]} "
    "(omit 'machines' when mode is 'group'; provide a non-empty 'machines' list when mode is 'machines')."
)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Reject duplicate keys while PyYAML still has mapping pairs available."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, MappingNode):
            raise ConstructorError(
                None,
                None,
                f"expected a mapping node, but found {node.id}",
                node.start_mark,
            )
        explicit_keys: set[Hashable] = set()
        for key_node, _ in node.value:
            key = "<<" if key_node.tag == "tag:yaml.org,2002:merge" else self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                raise ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    "found unhashable key",
                    key_node.start_mark,
                )
            if key in explicit_keys:
                raise ValueError(f"YAML mapping contains duplicate key {key!r} (line {key_node.start_mark.line + 1}).")
            explicit_keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping.")
    return value


def _optional_mapping(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    return _mapping(value, path)


def _reject_legacy_placement_keys(value: Mapping[str, Any], path: str) -> None:
    for key in value:
        if key in _LEGACY_PLACEMENT_KEYS:
            raise ValueError(f"{path}.{key} uses removed legacy placement syntax; {_FORK_B_PLACEMENT_HINT}")


def _reject_unknown(value: dict[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{path}.{unknown[0]} is not allowed.")


def _command(value: Any, path: str) -> list[str]:
    if isinstance(value, str):
        try:
            parsed = shlex.split(value)
        except ValueError as exc:
            raise ValueError(f"{path} has invalid shell-quoted command syntax: {exc}") from exc
        if not parsed:
            raise ValueError(f"{path} must parse to a non-empty command.")
        return parsed
    if not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{path} must be a non-empty list of strings or a POSIX-quoted command string.")
    return list(value)


def _requested_gpus(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{path} must be a non-negative integer.")
    return value


def _requested_cpus(value: Any, path: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{path} must be a positive integer.")
    return value


def _working_directory(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path} must be a non-empty string.")
    return value


def _live_progress(value: Any, path: str) -> bool | None:
    """Validate an optional manifest live-progress choice without coercion."""
    if value is None or type(value) is bool:
        return value
    raise ValueError(f"{path} must be a boolean or null.")


def _manifest_key(value: object, path: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value):
        raise ValueError(f"{path} must be an identifier of at most 64 characters.")


def read_submission_manifest(path: Path) -> dict[str, Any]:
    """Read one input snapshot and validate manifest-local references before Project discovery."""
    try:
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid submission manifest: {exc}") from exc
    root = _mapping(value, "root")
    if "defaults" in root and root["defaults"] is not None:
        defaults_map = _mapping(root["defaults"], "defaults")
        _reject_legacy_placement_keys(defaults_map, "defaults")
        if "placement" in defaults_map and defaults_map["placement"] is not None:
            defaults_placement = _mapping(defaults_map["placement"], "defaults.placement")
            _reject_legacy_placement_keys(defaults_placement, "defaults.placement")
    entries = root.get("tasks")
    if not isinstance(entries, list) or not entries:
        raise ValueError("tasks must be a non-empty list.")
    for i, raw in enumerate(entries):
        label = f"tasks[{i}]"
        entry_map = _mapping(raw, label)
        _reject_legacy_placement_keys(entry_map, label)
        _reject_unknown(entry_map, _TASK_KEYS, label)
        if "placement" in entry_map and entry_map["placement"] is not None:
            task_placement = _mapping(entry_map["placement"], f"{label}.placement")
            _reject_legacy_placement_keys(task_placement, f"{label}.placement")
    validate_manifest_keys(entries)
    return root


def validate_manifest_keys(entries: Sequence[Mapping[str, Any]]) -> None:
    """Validate local Task references before any Project reads or Task allocation."""
    keys = set()
    references = set()
    graph = TopologicalSorter()
    for i, entry in enumerate(entries):
        label = f"tasks[{i}]"
        refs = entry.get("depends_on_keys", [])
        if not isinstance(refs, (list, tuple)):
            raise ValueError(f"{label}.depends_on_keys must be a list of keys.")
        for ref in refs:
            _manifest_key(ref, f"{label}.depends_on_keys")
            references.add(ref)
        if "key" in entry:
            key = entry["key"]
            _manifest_key(key, f"{label}.key")
            if key in keys:
                raise ValueError(f"duplicate manifest key {key!r}.")
            keys.add(key)
            graph.add(key, *refs)
    missing = references - keys
    if missing:
        raise ValueError(f"unknown manifest dependency key {min(missing)!r}.")
    try:
        graph.prepare()
    except CycleError as exc:
        raise ValueError(f"manifest dependency cycle: {exc.args[1]}") from exc


def _depends_on(value: Any, path: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{path} must be a list of task IDs.")
    seen: set[str] = set()
    result: list[str] = []
    for index, item in enumerate(value):
        validate_identifier(item, f"{path}[{index}]")
        if item in seen:
            raise ValueError(f"{path} must not contain duplicate task ID {item!r}.")
        seen.add(item)
        result.append(item)
    return result


def _worker_names(value: Any, path: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be a list of machine names.")
    seen: set[str] = set()
    result: list[str] = []
    for index, item in enumerate(value):
        validate_identifier(item, f"{path}[{index}]")
        if item in seen:
            raise ValueError(f"{path} must not contain duplicate machine {item!r}.")
        seen.add(item)
        result.append(item)
    return result


def _worker_pool(value: Any, path: str) -> dict[str, int | None]:
    if isinstance(value, list):
        return {machine: None for machine in _worker_names(value, path)}
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a list or mapping of machine names to GPU limits.")
    result: dict[str, int | None] = {}
    for machine, limit in value.items():
        validate_identifier(machine, f"{path}.{machine}")
        if machine in result:
            raise ValueError(f"{path} must not contain duplicate machine {machine!r}.")
        result[machine] = validate_gpu_limit(limit, f"{path}.{machine}")
    return result


def _workers(value: Any, path: str) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    if isinstance(value, list):
        return {
            machine: {"scheduling_role": "primary", "gpu_limit_gpus": None} for machine in _worker_names(value, path)
        }
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a list or mapping of Worker pools.")
    unknown = sorted(set(value) - {"primary", "borrow"})
    if unknown:
        raise ValueError(f"{path}.{unknown[0]} is not allowed.")
    primary = _worker_pool(value.get("primary", []), f"{path}.primary")
    borrow = _worker_pool(value.get("borrow", []), f"{path}.borrow")
    result: dict[str, dict[str, Any]] = {}
    for machine, limit in primary.items():
        result[machine] = {"scheduling_role": "primary", "gpu_limit_gpus": limit}
    for machine, limit in borrow.items():
        if machine in result:
            raise ValueError(f"{path} declares machine {machine!r} as both primary and borrow.")
        result[machine] = {"scheduling_role": "borrow", "gpu_limit_gpus": limit}
    return result


@dataclass(frozen=True, slots=True)
class ManifestNormalization:
    """Normalized self-contained manifest plus input provenance."""

    specs: tuple[dict[str, Any], ...]
    workers: dict[str, dict[str, Any]]
    workers_declared: bool
    group_name: str | None
    group_source: str | None
    field_sources: tuple[dict[str, str], ...]
    manifest_path: Path

    def __iter__(self):
        """Keep the historical ``normalized, workers = ...`` unpacking useful."""
        yield [dict(item) for item in self.specs]
        yield {machine: dict(declaration) for machine, declaration in self.workers.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "specs": [dict(item) for item in self.specs],
            "workers": {machine: dict(declaration) for machine, declaration in self.workers.items()},
            "workers_declared": self.workers_declared,
            "group_name": self.group_name,
            "group_source": self.group_source,
            "field_sources": [dict(item) for item in self.field_sources],
            "manifest_path": str(self.manifest_path),
        }


def _parse_fork_b_placement(
    value: Any,
    path: str,
    *,
    group_name: str | None,
    submitting_machine: str | None = None,
    inherited_mode: str | None = None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    placement = _mapping(value, path)
    _reject_legacy_placement_keys(placement, path)
    _reject_unknown(placement, _PLACEMENT_KEYS, path)
    if "mode" in placement:
        mode = placement["mode"]
    elif inherited_mode == "machines" and "machines" in placement:
        mode = "machines"
    else:
        raise ValueError(f"{path}.mode must be 'group' or 'machines'; {_FORK_B_PLACEMENT_HINT}")
    if mode not in {"group", "machines"}:
        raise ValueError(f"{path}.mode must be 'group' or 'machines'; {_FORK_B_PLACEMENT_HINT}")
    if mode == "group":
        if "machines" in placement:
            raw_machines = placement["machines"]
            if not isinstance(raw_machines, list) or len(raw_machines) > 0:
                raise ValueError(
                    f"{path}.machines is forbidden when {path}.mode is 'group' (omit 'machines' or pass [])."
                )
        if group_name is None:
            raise ValueError(f"{path}.mode 'group' requires a grouped manifest (set group.name or pass --group).")
        return {"mode": "group", "machines": []}
    raw_machines = placement.get("machines")
    if not isinstance(raw_machines, list) or not raw_machines:
        raise ValueError(
            f"{path}.machines is required and must be a non-empty list of machine names when {path}.mode is 'machines'."
        )
    resolved: set[str] = set()
    for index, item in enumerate(raw_machines):
        if item == "current":
            target = submitting_machine if submitting_machine is not None else "current"
        else:
            validate_identifier(item, f"{path}.machines[{index}]")
            target = item
        resolved.add(target)
    return {"mode": "machines", "machines": sorted(resolved)}


def _resolve_working_directory(value: str, *, manifest_directory: Path) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_directory / path
    return str(path.resolve())


def _validate_lane(spec: dict[str, Any], index: int) -> None:
    gpus = spec["requested_gpus"]
    cpus = spec.get("requested_cpus")
    if gpus > 0 and cpus is not None:
        raise ValueError(f"tasks[{index}] cannot request CPUs with requested_gpus > 0.")
    if gpus == 0 and (cpus is None or cpus <= 0):
        raise ValueError(f"tasks[{index}] requested_gpus == 0 requires positive requested_cpus.")


def _normalize_only_patterns(only: Sequence[str]) -> tuple[str, ...]:
    patterns: list[str] = []
    for raw in only:
        if not isinstance(raw, str):
            raise ValueError("--only patterns must be strings.")
        for item in raw.split(","):
            if not item:
                raise ValueError("--only patterns must not be empty.")
            patterns.append(item)
    if not patterns:
        raise ValueError("--only requires at least one key pattern.")
    return tuple(patterns)


def _filter_manifest_entries(
    entries: list[dict[str, Any]],
    *,
    only: Sequence[str],
    deps_mode: str,
) -> list[dict[str, Any]]:
    if deps_mode not in {"fail", "include", "ignore"}:
        raise ValueError("--deps must be one of 'fail', 'include', or 'ignore'.")
    validate_manifest_keys(entries)
    patterns = _normalize_only_patterns(only)

    key_to_index: dict[str, int] = {}
    for index, entry in enumerate(entries):
        key = entry.get("key")
        if isinstance(key, str):
            key_to_index[key] = index

    matched_indices = [
        index
        for index, entry in enumerate(entries)
        if isinstance(entry.get("key"), str) and any(fnmatchcase(entry["key"], pattern) for pattern in patterns)
    ]
    if not matched_indices:
        raise ValueError(f"no manifest tasks matched --only patterns: {', '.join(patterns)}.")

    selected_set = set(matched_indices)
    selected_keys = {entries[index]["key"] for index in selected_set}

    if deps_mode == "fail":
        missing_upstream: set[str] = set()
        dependent_keys: list[str] = []
        for index in matched_indices:
            refs = entries[index].get("depends_on_keys", ())
            omitted = [ref for ref in refs if ref not in selected_keys]
            if omitted:
                missing_upstream.update(omitted)
                dependent_keys.append(str(entries[index]["key"]))
        if missing_upstream:
            raise ValueError(
                f"manifest --only selection omits upstream depends_on_keys ({', '.join(sorted(missing_upstream))}) "
                f"required by {', '.join(dependent_keys)}; pass --deps include to include them or "
                "--deps ignore to drop those dependencies."
            )
        selected_indices = matched_indices
    elif deps_mode == "include":
        queue = deque(matched_indices)
        while queue:
            current = queue.popleft()
            for ref in entries[current].get("depends_on_keys", ()):
                dep_index = key_to_index[ref]
                if dep_index not in selected_set:
                    selected_set.add(dep_index)
                    queue.append(dep_index)
        selected_indices = [index for index in range(len(entries)) if index in selected_set]
    else:
        selected_indices = matched_indices

    filtered: list[dict[str, Any]] = []
    for index in selected_indices:
        entry = dict(entries[index])
        if deps_mode == "ignore" and "depends_on_keys" in entry:
            kept_refs = [ref for ref in entry.get("depends_on_keys", ()) if ref in selected_keys]
            if kept_refs:
                entry["depends_on_keys"] = kept_refs
            else:
                entry.pop("depends_on_keys", None)
        filtered.append(entry)
    return filtered


def parse_submission_manifest(
    path: Path,
    *,
    document: dict[str, Any] | None = None,
    group_name: str | None | object = UNSET,
    live_progress_override: bool | None | object = UNSET,
    requested_gpus: int | None | object = UNSET,
    requested_cpus: int | None | object = UNSET,
    home_machine: str | None | object = UNSET,
    submitting_machine: str | None = None,
    working_directory: str | Path | None | object = UNSET,
    env_override: Mapping[str, str] | None | object = UNSET,
    inherit_env: str | object = UNSET,
    only: Sequence[str] | None = None,
    deps_mode: str = "fail",
    project_directory: Path | None = None,
    invocation_cwd: Path | None = None,
) -> ManifestNormalization:
    """Parse and normalize one self-contained submission manifest.

    ``UNSET`` is deliberately distinct from ``None`` for overrides: an omitted
    CLI option must not overwrite a file value, while an explicit null in the
    manifest may clear fields whose schema permits it.
    """
    manifest_path = Path(path).expanduser()
    if invocation_cwd is None:
        invocation_cwd = Path.cwd()
    invocation_cwd = Path(invocation_cwd).expanduser().resolve()
    if not manifest_path.is_absolute():
        manifest_path = invocation_cwd / manifest_path
    manifest_path = manifest_path.resolve()
    if submitting_machine is not None:
        validate_identifier(submitting_machine, "submitting_machine")
    live_progress_value = _live_progress(
        None if live_progress_override is UNSET else live_progress_override,
        "live_progress_override",
    )
    cli_env = (
        {}
        if env_override is UNSET or env_override is None
        else validate_explicit_env(env_override, "env override", allow_none=False)
    )
    inherit_env_value = "auto" if inherit_env is UNSET else validate_inherit_mode(inherit_env, "inherit_env override")
    for label, value in (("requested_gpus", requested_gpus), ("requested_cpus", requested_cpus)):
        if value is not UNSET and value is not None and (type(value) is not int or value < 0):
            if label == "requested_cpus" and type(value) is int and value >= 1:
                continue
            raise ValueError(f"{label} override must be a non-negative integer or null.")
    if (
        requested_cpus is not UNSET
        and requested_cpus is not None
        and (type(requested_cpus) is not int or requested_cpus < 1)
    ):
        raise ValueError("requested_cpus override must be a positive integer or null.")
    if home_machine is not UNSET and home_machine is not None:
        raise ValueError(f"home_machine override is no longer supported for manifests; {_FORK_B_PLACEMENT_HINT}")
    if (
        working_directory is not UNSET
        and working_directory is not None
        and not isinstance(working_directory, (str, Path))
    ):
        raise ValueError("working_directory override must be a path or null.")

    root = read_submission_manifest(manifest_path) if document is None else _mapping(document, "root")
    _reject_unknown(root, _ROOT_KEYS, "root")
    group = _optional_mapping(root.get("group"), "group")
    _reject_unknown(group, _GROUP_KEYS, "group")
    manifest_group = group.get("name")
    if manifest_group is not None and not isinstance(manifest_group, str):
        raise ValueError("group.name must be a string or null.")
    if manifest_group is not None:
        validate_group_name(manifest_group)
    workers_declared = "workers" in group and group.get("workers") is not None
    workers = _workers(group.get("workers"), "group.workers") if workers_declared else {}
    if group_name is UNSET:
        effective_group = manifest_group
        effective_group_source = "manifest" if manifest_group is not None else "none"
    else:
        if group_name is not None:
            validate_group_name(group_name)
        effective_group = group_name
        effective_group_source = "cli" if group_name is not None else "none"
    if workers_declared and effective_group is None:
        raise ValueError("manifest group.workers requires an effective Group name.")

    defaults = _optional_mapping(root.get("defaults"), "defaults")
    _reject_legacy_placement_keys(defaults, "defaults")
    _reject_unknown(defaults, _DEFAULTS_KEYS, "defaults")
    default_placement = _parse_fork_b_placement(
        defaults.get("placement"),
        "defaults.placement",
        group_name=effective_group,
        submitting_machine=submitting_machine,
    )
    default_live_progress = None
    if "live_progress" in defaults:
        default_live_progress = _live_progress(defaults["live_progress"], "defaults.live_progress")
    if "requested_gpus" in defaults:
        default_gpus = _requested_gpus(defaults["requested_gpus"], "defaults.requested_gpus")
    else:
        default_gpus = 1
    default_cpus = _requested_cpus(defaults.get("requested_cpus"), "defaults.requested_cpus")
    default_env = (
        validate_explicit_env(defaults.get("env"), "defaults.env", allow_none=False) if "env" in defaults else {}
    )
    default_cwd = defaults.get("working_directory")
    if default_cwd is not None:
        default_cwd = _resolve_working_directory(
            _working_directory(default_cwd, "defaults.working_directory"), manifest_directory=manifest_path.parent
        )
    tasks = root.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a non-empty list.")
    for raw_idx, raw_entry in enumerate(tasks):
        raw_path = f"tasks[{raw_idx}]"
        raw_map = _mapping(raw_entry, raw_path)
        _reject_legacy_placement_keys(raw_map, raw_path)
        _reject_unknown(raw_map, _TASK_KEYS, raw_path)
        if "placement" in raw_map and raw_map["placement"] is not None:
            raw_placement = _mapping(raw_map["placement"], f"{raw_path}.placement")
            _reject_legacy_placement_keys(raw_placement, f"{raw_path}.placement")
    validate_manifest_keys(tasks)
    if only is not None:
        tasks = _filter_manifest_entries(tasks, only=only, deps_mode=deps_mode)

    default_single_machine = submitting_machine if submitting_machine is not None else "current"
    omitted_default_placement = (
        {"mode": "group", "machines": []}
        if effective_group is not None
        else {"mode": "machines", "machines": [default_single_machine]}
    )

    normalized: list[dict[str, Any]] = []
    sources: list[dict[str, str]] = []
    project_base = project_directory.expanduser().resolve() if project_directory is not None else manifest_path.parent
    for index, raw_entry in enumerate(tasks):
        task_path = f"tasks[{index}]"
        entry = _mapping(raw_entry, task_path)
        _reject_legacy_placement_keys(entry, task_path)
        _reject_unknown(entry, _TASK_KEYS, task_path)
        if "command" not in entry:
            raise ValueError(f"{task_path}.command is required.")
        task_placement = _parse_fork_b_placement(
            entry.get("placement"),
            f"{task_path}.placement",
            group_name=effective_group,
            submitting_machine=submitting_machine,
            inherited_mode=default_placement["mode"] if default_placement is not None else None,
        )
        if task_placement is not None:
            effective_placement = {
                "mode": task_placement["mode"],
                "machines": list(task_placement["machines"]),
            }
            placement_source = "task"
        elif default_placement is not None:
            effective_placement = {
                "mode": default_placement["mode"],
                "machines": list(default_placement["machines"]),
            }
            placement_source = "defaults"
        else:
            effective_placement = {
                "mode": omitted_default_placement["mode"],
                "machines": list(omitted_default_placement["machines"]),
            }
            placement_source = "builtin"

        task_live_progress = (
            _live_progress(entry.get("live_progress"), f"{task_path}.live_progress")
            if "live_progress" in entry
            else None
        )
        if live_progress_value is not None:
            effective_live_progress, live_progress_source = live_progress_value, "cli"
        elif task_live_progress is not None:
            effective_live_progress, live_progress_source = task_live_progress, "task"
        elif default_live_progress is not None:
            effective_live_progress, live_progress_source = default_live_progress, "defaults"
        else:
            effective_live_progress, live_progress_source = None, "group"

        if requested_gpus is not UNSET:
            effective_gpus, gpu_source = requested_gpus, "cli"
        elif "requested_gpus" in entry:
            effective_gpus, gpu_source = _requested_gpus(entry["requested_gpus"], f"{task_path}.requested_gpus"), "task"
        else:
            effective_gpus, gpu_source = default_gpus, "defaults" if "requested_gpus" in defaults else "builtin"
        if effective_gpus is None or type(effective_gpus) is not int or effective_gpus < 0:
            raise ValueError(f"{task_path}.requested_gpus must be a non-negative integer.")

        if requested_cpus is not UNSET:
            effective_cpus, cpu_source = requested_cpus, "cli"
        elif "requested_cpus" in entry:
            effective_cpus, cpu_source = _requested_cpus(entry["requested_cpus"], f"{task_path}.requested_cpus"), "task"
        elif "requested_cpus" in defaults:
            effective_cpus, cpu_source = default_cpus, "defaults"
        else:
            effective_cpus, cpu_source = None, "builtin"

        if working_directory is not UNSET:
            effective_cwd, cwd_source = working_directory, "cli"
            if effective_cwd is None:
                raise ValueError("working_directory override cannot be null.")
            effective_cwd = _resolve_working_directory(str(effective_cwd), manifest_directory=invocation_cwd)
        elif "working_directory" in entry:
            effective_cwd, cwd_source = (
                _resolve_working_directory(
                    _working_directory(entry["working_directory"], f"{task_path}.working_directory"),
                    manifest_directory=manifest_path.parent,
                ),
                "task",
            )
        elif default_cwd is not None:
            effective_cwd, cwd_source = default_cwd, "defaults"
        else:
            effective_cwd, cwd_source = str(project_base), "project_policy"

        key = entry.get("key")
        refs = entry.get("depends_on_keys", [])
        name = entry.get("name")
        if name is not None and not isinstance(name, str):
            raise ValueError(f"{task_path}.name must be a string or null.")
        dependencies = _depends_on(entry.get("depends_on_task_ids", []), f"{task_path}.depends_on_task_ids")
        if "depends_on_task_ids" in entry and entry["depends_on_task_ids"] is None:
            raise ValueError(f"{task_path}.depends_on_task_ids cannot be null.")

        # Placement fields use task > defaults > built-in.  A task CPU/GPU lane
        # is checked after every supported bulk override has been applied.
        task_command = _command(entry["command"], f"{task_path}.command")
        _check_env_wrapper_smuggling(task_command)
        item: dict[str, Any] = {
            **({"key": key} if key is not None else {}),
            **({"depends_on_keys": sorted(set(refs))} if refs else {}),
            "name": name,
            "command": task_command,
            "requested_gpus": effective_gpus,
            "requested_cpus": effective_cpus,
            "working_directory": effective_cwd,
            "depends_on_task_ids": dependencies,
            "placement": effective_placement,
        }
        # Released keyless manifests included an unset ID in their idempotency digest.
        if key is None and not refs:
            item["task_id"] = None
        if effective_live_progress is not None:
            item["live_progress"] = effective_live_progress
        merged_env: dict[str, str] = dict(default_env)
        task_env_keys: set[str] = set()
        if "env" in entry:
            task_env = validate_explicit_env(entry.get("env"), f"{task_path}.env", allow_none=True)
            for env_key, env_val in task_env.items():
                if env_val is None:
                    merged_env.pop(env_key, None)
                else:
                    merged_env[env_key] = env_val
                task_env_keys.add(env_key)
        if cli_env:
            merged_env.update(cli_env)
        merged_env = validate_explicit_env(merged_env, f"{task_path}.env", allow_none=False)
        if merged_env:
            item["env"] = merged_env
        if inherit_env_value != "auto":
            item["inherit_env"] = inherit_env_value
        env_source = "cli" if cli_env else "task" if task_env_keys else "defaults" if default_env else "builtin"
        inherit_source = "cli" if inherit_env_value != "auto" else "builtin"
        _validate_lane(item, index)
        normalized.append(item)
        sources.append(
            {
                **({"key": "task"} if key is not None else {}),
                **({"depends_on_keys": "task"} if refs else {}),
                "name": "task" if name is not None else "builtin",
                "command": "task",
                "requested_gpus": gpu_source,
                "requested_cpus": cpu_source,
                "working_directory": cwd_source,
                "placement": placement_source,
                "depends_on_task_ids": "task" if "depends_on_task_ids" in entry else "builtin",
                "live_progress": live_progress_source,
                "env": env_source,
                "inherit_env": inherit_source,
            }
        )
    return ManifestNormalization(
        tuple(normalized),
        workers,
        workers_declared,
        effective_group,
        effective_group_source,
        tuple(sources),
        manifest_path,
    )


def normalize_manifest(*args: Any, **kwargs: Any) -> ManifestNormalization:
    """Descriptive alias for callers that do not use the historical name."""
    return parse_submission_manifest(*args, **kwargs)


def normalize_command_submission(
    command: list[str],
    *,
    requested_gpus: int = 1,
    requested_cpus: int | None = None,
    name: str | None = None,
    group: str | None = None,
    working_directory: str | Path | None = None,
    placement: Mapping[str, Any] | None = None,
    depends_on_task_ids: list[str] | None = None,
    live_progress_override: bool | None = None,
    env: Mapping[str, str] | None = None,
    inherit_env: str = "auto",
    invocation_cwd: Path | None = None,
    project_directory: Path | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Normalize command mode using the canonical Fork B+ runtime-facing Task keys."""
    if not command or any(not isinstance(item, str) for item in command):
        raise ValueError("submit requires a non-empty command argv.")
    _check_env_wrapper_smuggling(command)
    validated_env = validate_explicit_env(env, "env", allow_none=False)
    validated_inherit = validate_inherit_mode(inherit_env, "inherit_env")
    cwd = Path(invocation_cwd or Path.cwd()).expanduser().resolve()
    directory = Path(working_directory or cwd)
    if not directory.is_absolute():
        directory = cwd / directory
    directory = directory.resolve()
    if name is not None and not isinstance(name, str):
        raise ValueError("name must be a string or null.")
    validate_group_name(group)
    _requested_gpus(requested_gpus, "requested_gpus")
    _requested_cpus(requested_cpus, "requested_cpus")
    live_progress_value = _live_progress(live_progress_override, "live_progress_override")
    if placement is not None:
        parsed_placement = _parse_fork_b_placement(
            dict(placement) if isinstance(placement, Mapping) else placement,
            "placement",
            group_name=group,
        )
        assert parsed_placement is not None
        effective_placement = parsed_placement
        placement_source = "cli"
    elif group is not None:
        effective_placement = {"mode": "group", "machines": []}
        placement_source = "builtin"
    else:
        effective_placement = {"mode": "machines", "machines": ["current"]}
        placement_source = "builtin"
    item: dict[str, Any] = {
        "task_id": None,
        "name": name,
        "command": list(command),
        "requested_gpus": requested_gpus,
        "requested_cpus": requested_cpus,
        "working_directory": str(directory),
        "placement": effective_placement,
        "depends_on_task_ids": _depends_on(depends_on_task_ids or [], "depends_on_task_ids"),
    }
    if live_progress_value is not None:
        item["live_progress"] = live_progress_value
    if validated_env:
        item["env"] = validated_env
    if validated_inherit != "auto":
        item["inherit_env"] = validated_inherit
    _validate_lane(item, 0)
    return item, {
        "task_id": "builtin",
        "name": "task" if name is not None else "builtin",
        "command": "task",
        "requested_gpus": "cli",
        "requested_cpus": "cli" if requested_cpus is not None else "builtin",
        "working_directory": "cli" if working_directory is not None else "builtin",
        "placement": placement_source,
        "depends_on_task_ids": "cli" if depends_on_task_ids else "builtin",
        "live_progress": "cli" if live_progress_value is not None else "group",
        "env": "cli" if validated_env else "builtin",
        "inherit_env": "cli" if validated_inherit != "auto" else "builtin",
    }


def parse_batch_manifest(
    path: Path, *, group_name: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compatibility wrapper retaining the programmatic batch-submit API."""
    result = parse_submission_manifest(
        Path(path),
        group_name=group_name if group_name is not None else UNSET,
    )
    return list(result.specs), result.workers
