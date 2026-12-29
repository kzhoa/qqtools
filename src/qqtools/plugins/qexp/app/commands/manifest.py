"""Submission manifest parsing and CLI single-task request builder."""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import secrets
import shlex
from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from ...kernel import (
    GroupName,
    Lane,
    MachineName,
    PlacementMode,
    RuntimeId,
    TaskId,
    TaskPlacement,
    ValidationError,
    require_strict_bool,
)
from ...project.layout import lexical_absolute_path
from ...project.submission import SubmissionItemInput, SubmissionRequest
from ...project.task_env import capture_submission_env, validate_task_env
from ...storage import (
    DurableStore,
    InvalidFileTypeError,
    RecordSizeError,
    StrictJsonCodec,
    StrictJsonError,
    SymlinkRejectedError,
)
from ..progress.policy import normalize_live_progress_option
from .context import _expand_home
from .models import UNSET, UsageError

MAX_MANIFEST_BYTES: Final[int] = 1_048_576
_ROOT_KEYS = frozenset({"group", "defaults", "tasks"})
_GROUP_KEYS = frozenset({"name", "workers"})
_DEFAULTS_KEYS = frozenset(
    {"requested_gpus", "requested_cpus", "working_directory", "placement", "live_progress", "env", "expedited"}
)
_TASK_KEYS = _DEFAULTS_KEYS | {"key", "depends_on_keys", "name", "command", "depends_on_task_ids"}
_PLACEMENT_KEYS = frozenset({"mode", "machines"})
_LEGACY_KEYS = frozenset(
    {"cursor_v1", "home_machine", "sharing", "sharing_mode", "fallback_machines", "offer_after_seconds"}
)
_MANIFEST_KEY_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z", re.ASCII)
_CODEC = StrictJsonCodec()


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader subclass that rejects duplicate mapping keys."""

    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, MappingNode):
            raise ConstructorError(None, None, f"expected mapping node, got {node.id}", node.start_mark)
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise UsageError(
                    f"YAML merge key '<<' is not allowed (line {key_node.start_mark.line + 1}).",
                    code="yaml_merge_rejected",
                )
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                raise ConstructorError("mapping", node.start_mark, "unhashable YAML key", key_node.start_mark)
            if key in seen:
                raise UsageError(
                    f"YAML mapping contains duplicate key {key!r} (line {key_node.start_mark.line + 1}).",
                    code="duplicate_yaml_key",
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True, slots=True)
class ManifestParseResult:
    """Validated L1 ``SubmissionRequest`` plus manifest/CLI metadata."""

    request: SubmissionRequest
    items: tuple[SubmissionItemInput, ...]
    manifest_path: Path | None
    group_name: str | None
    group_source: str
    workers_declared: bool
    live_progress_by_item: tuple[bool | None, ...]
    live_progress_mode_by_item: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "group_name": self.group_name,
            "group_source": self.group_source,
            "workers_declared": self.workers_declared,
            "item_count": len(self.items),
            "position_intent": self.request.position_intent,
            "idempotency_key": self.request.idempotency_key,
            "live_progress_by_item": list(self.live_progress_by_item),
            "live_progress_mode_by_item": list(self.live_progress_mode_by_item),
        }


def _require_map(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(type(k) is not str for k in value):
        raise UsageError(f"{label} must be a mapping with string keys.", code="invalid_manifest")
    return value


def _reject_unknown(mapping: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    for key in mapping:
        if key in _LEGACY_KEYS:
            raise UsageError(
                f"{label}.{key} uses removed legacy placement syntax; use {{mode: group | machines, machines: [...]}}.",
                code="legacy_placement_rejected",
                details={"field": f"{label}.{key}"},
            )
    if unknown := sorted(set(mapping) - allowed):
        raise UsageError(f"{label}.{unknown[0]} is not allowed.", code="unknown_manifest_key")


def _check_section(value: Any, allowed: frozenset[str], label: str) -> None:
    _reject_unknown(m := _require_map(value, label), allowed, label)
    if (p := m.get("placement")) is not None:
        _reject_unknown(_require_map(p, f"{label}.placement"), _PLACEMENT_KEYS, f"{label}.placement")


def _parse_optional_bool(value: Any, label: str, code: str) -> bool | None:
    if value is None:
        return None
    return _wrap(require_strict_bool, value, label, label=label, code=code)


def _wrap(fn: Any, *args: Any, label: str, code: str | None = None) -> Any:
    try:
        return fn(*args)
    except ValidationError as exc:
        raise UsageError(f"{label}: {exc.message}", code=code or exc.code) from exc


def _parse_command(value: Any, label: str) -> tuple[str, ...]:
    if type(value) is str:
        try:
            tokens = shlex.split(value)
        except ValueError as exc:
            raise UsageError(f"{label} has invalid shell quoting: {exc}", code="invalid_command") from exc
        if tokens:
            return tuple(tokens)
    elif isinstance(value, (list, tuple)) and value and all(type(item) is str and item for item in value):
        return tuple(value)
    raise UsageError(f"{label} must be a non-empty list of strings or POSIX-quoted command.", code="invalid_command")


def _parse_workdir(value: Any, base_dir: Path, label: str, *, env: Mapping[str, str] | None = None) -> str:
    if type(value) is not str or not value:
        raise UsageError(f"{label} must be a non-empty string.", code="invalid_working_directory")
    expanded = _expand_home(value, env)
    joined = expanded if posixpath.isabs(expanded) else posixpath.join(os.fspath(base_dir), expanded)
    return os.fspath(lexical_absolute_path(joined))


def _parse_machine(name: Any, label: str) -> MachineName:
    if type(name) is not str:
        raise UsageError(f"{label} must be a machine name string.", code="invalid_placement")
    return _wrap(MachineName, name, label=label, code="invalid_placement")


def _parse_group(value: Any) -> GroupName | None:
    if value is None:
        return None
    if type(value) is not str:
        raise UsageError("group name must be a string or null.", code="invalid_group_name")
    return _wrap(GroupName, value, label="group", code="invalid_group_name")


def _parse_placement(
    value: Any,
    label: str,
    *,
    group_name: str | None,
    machine: str | None,
) -> TaskPlacement | None:
    if value is None:
        return None
    mapping = _require_map(value, label)
    _reject_unknown(mapping, _PLACEMENT_KEYS, label)
    mode = mapping.get("mode")
    raw_machines = mapping.get("machines")
    if mode == "group":
        if raw_machines is not None and (not isinstance(raw_machines, (list, tuple)) or raw_machines):
            raise UsageError(f"{label}.machines must be omitted or empty for mode='group'.", code="invalid_placement")
        if group_name is None:
            raise UsageError(f"{label}.mode='group' requires a group name.", code="invalid_placement")
        return TaskPlacement(mode=PlacementMode.GROUP, machines=())
    if mode != "machines" or not isinstance(raw_machines, (list, tuple)) or not raw_machines:
        raise UsageError(f"{label} requires mode='group' or mode='machines' with machines.", code="invalid_placement")
    names: set[MachineName] = set()
    for i, m in enumerate(raw_machines):
        if m == "current":
            if not machine:
                raise UsageError(
                    f"{label}[{i}]: placement 'current' requires a known submitting machine.",
                    code="placement_required",
                )
            names.add(_parse_machine(machine, f"{label}[{i}]"))
        else:
            names.add(_parse_machine(m, f"{label}[{i}]"))
    return TaskPlacement(mode=PlacementMode.MACHINES, machines=tuple(sorted(names, key=lambda m: m.value)))


def _parse_workers(value: Any, label: str) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    mapping = {"primary": list(value)} if isinstance(value, (list, tuple)) else _require_map(value, label)
    _reject_unknown(mapping, frozenset({"primary", "borrow"}), label)
    result: dict[str, dict[str, Any]] = {}
    for role in ("primary", "borrow"):
        if (pool := mapping.get(role)) is None:
            continue
        if not isinstance(pool, (list, tuple, Mapping)):
            raise UsageError(f"{label}.{role} must be a list or mapping.", code="invalid_workers")
        entries = list(pool.items()) if isinstance(pool, Mapping) else [(m, None) for m in pool]
        for idx, (mach, limit) in enumerate(entries):
            name = _parse_machine(mach, f"{label}.{role}[{idx}]").value
            if name in result:
                raise UsageError(f"{label} declares duplicate machine {name!r}.", code="invalid_workers")
            if limit is not None and (type(limit) is not int or limit < 1):
                raise UsageError(f"{label}.{role}.{name} GPU limit must be int >= 1 or null.", code="invalid_workers")
            result[name] = {"scheduling_role": role, "gpu_limit_gpus": limit}
    return result


def validate_manifest_keys(entries: Sequence[Mapping[str, Any]]) -> None:
    """Validate task ``key`` identifiers, references, and acyclicity."""
    keys: set[str] = set()
    refs_all: set[str] = set()
    sorter: TopologicalSorter[str] = TopologicalSorter()
    for idx, entry in enumerate(entries):
        label = f"tasks[{idx}]"
        refs = entry.get("depends_on_keys", ())
        if not isinstance(refs, (list, tuple)) or any(
            type(r) is not str or _MANIFEST_KEY_RE.fullmatch(r) is None for r in refs
        ):
            raise UsageError(f"{label}.depends_on_keys must contain valid keys.", code="invalid_manifest_key")
        refs_all.update(refs)
        if "key" in entry:
            key = entry["key"]
            if type(key) is not str or _MANIFEST_KEY_RE.fullmatch(key) is None:
                raise UsageError(f"{label}.key must match [A-Za-z0-9._-]{{1,64}}.", code="invalid_manifest_key")
            if key in keys:
                raise UsageError(f"Duplicate manifest key {key!r}.", code="duplicate_manifest_key")
            keys.add(key)
            sorter.add(key, *refs)
    if missing := refs_all - keys:
        raise UsageError(f"Unknown manifest dependency key {min(missing)!r}.", code="unknown_dependency_key")
    try:
        sorter.prepare()
    except CycleError as exc:
        raise UsageError(f"Manifest dependency cycle: {exc.args[1]}", code="dependency_cycle") from exc


def _build_item(label: str, gpus: Any, cpus: Any, name: Any, **kw: Any) -> SubmissionItemInput:
    if type(gpus) is not int or gpus < 0:
        raise UsageError(f"{label}.requested_gpus must be int >= 0.", code="invalid_requested_gpus")
    if cpus is not None and (type(cpus) is not int or cpus < 1):
        raise UsageError(f"{label}.requested_cpus must be int >= 1 or null.", code="invalid_requested_cpus")
    lane = Lane.GPU if gpus > 0 else Lane.CPU
    if (lane is Lane.CPU and cpus is None) or (lane is Lane.GPU and cpus is not None):
        raise UsageError(f"{label}: invalid GPU/CPU lane combination ({gpus=}, {cpus=}).", code="invalid_lane")
    if name is not None and type(name) is not str:
        raise UsageError(f"{label}.name must be a string or null.", code="invalid_task_name")
    kw["depends_on_task_ids"] = tuple(dict.fromkeys(kw.get("depends_on_task_ids", ())))
    return _wrap(
        lambda: SubmissionItemInput(lane=lane, requested_gpus=gpus, requested_cpus=cpus, name=name, **kw), label=label
    )


def _filter_entries(entries: list[Mapping[str, Any]], only: Sequence[str], deps_mode: str) -> list[dict[str, Any]]:
    if deps_mode not in {"fail", "include", "ignore"}:
        raise UsageError("--deps must be 'fail', 'include', or 'ignore'.", code="invalid_deps_mode")
    if not (patterns := [p for raw in only for p in raw.split(",") if p]):
        raise UsageError("--only requires at least one non-empty pattern.", code="invalid_only_pattern")
    k2i = {str(e["key"]): i for i, e in enumerate(entries) if isinstance(e.get("key"), str)}
    matched = [
        i
        for i, e in enumerate(entries)
        if isinstance(e.get("key"), str) and any(fnmatchcase(str(e["key"]), p) for p in patterns)
    ]
    if not matched:
        raise UsageError(f"No manifest tasks matched --only patterns: {', '.join(patterns)}.", code="empty_selection")
    sel = set(matched)
    skeys = {str(entries[i]["key"]) for i in sel}
    if deps_mode == "fail" and (
        omitted := {r for i in matched for r in entries[i].get("depends_on_keys", ()) if r not in skeys}
    ):
        raise UsageError(f"Selection omits upstream keys: {', '.join(sorted(omitted))}.", code="missing_upstream_keys")
    if deps_mode == "include":
        q = deque(matched)
        while q:
            for ref in entries[q.popleft()].get("depends_on_keys", ()):
                if (di := k2i[ref]) not in sel:
                    sel.add(di)
                    q.append(di)
    out = [
        dict(entries[i]) for i in ([i for i in range(len(entries)) if i in sel] if deps_mode == "include" else matched)
    ]
    if deps_mode == "ignore":
        for copy in out:
            if "depends_on_keys" in copy:
                kept = [r for r in copy["depends_on_keys"] if r in skeys]
                copy["depends_on_keys"] = kept
                if not kept:
                    copy.pop("depends_on_keys")
    return out


def read_submission_manifest(
    path: Path | str,
    *,
    storage: DurableStore | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Read and structurally validate a bounded YAML/JSON manifest file."""
    store = storage if storage is not None else DurableStore()
    mpath = lexical_absolute_path(_expand_home(os.fspath(path), env))
    try:
        raw = store.read_bytes_limited(mpath, max_bytes=MAX_MANIFEST_BYTES, record_type="submission_manifest")
    except RecordSizeError as exc:
        raise UsageError(f"Submission manifest exceeds {MAX_MANIFEST_BYTES} bytes.", code="manifest_too_large") from exc
    except (SymlinkRejectedError, InvalidFileTypeError, OSError) as exc:
        raise UsageError(f"Failed to read manifest {mpath}: {exc}", code="manifest_unreadable") from exc
    try:
        doc = (
            _CODEC.decode_object(raw, max_bytes=MAX_MANIFEST_BYTES, record_type="submission_manifest")
            if mpath.suffix.lower() == ".json"
            else yaml.load(raw.decode("utf-8", errors="strict"), Loader=_UniqueKeySafeLoader)
        )
    except (StrictJsonError, RecordSizeError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise UsageError(f"Invalid submission manifest: {exc}", code="invalid_manifest") from exc
    root = dict(_require_map(doc, "root"))
    _reject_unknown(root, _ROOT_KEYS, "root")
    if root.get("defaults") is not None:
        _check_section(root["defaults"], _DEFAULTS_KEYS, "defaults")
    tasks = root.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise UsageError("tasks must be a non-empty list.", code="invalid_manifest")
    for idx, entry in enumerate(tasks):
        _check_section(entry, _TASK_KEYS, f"tasks[{idx}]")
    validate_manifest_keys(tasks)
    return root


def _parse_explicit_task_deps(entry: Mapping[str, Any], label: str) -> tuple[TaskId, ...]:
    raw = entry.get("depends_on_task_ids", ())
    if not isinstance(raw, (list, tuple)) or any(type(d) is not str for d in raw):
        raise UsageError(f"{label}.depends_on_task_ids must be a list of strings.", code="invalid_depends_on")
    return tuple(_wrap(TaskId, d, label=f"{label}.depends_on_task_ids", code="invalid_depends_on") for d in raw)


def _standalone_default(typed_grp: GroupName | None, machine: str | None) -> TaskPlacement | None:
    if typed_grp is not None:
        return TaskPlacement(mode=PlacementMode.GROUP, machines=())
    return (
        None
        if not machine
        else TaskPlacement(mode=PlacementMode.MACHINES, machines=(_parse_machine(machine, "submitting_machine"),))
    )


def _make_req(items: tuple[SubmissionItemInput, ...], grp: GroupName | None, **kw: Any) -> SubmissionRequest:
    try:
        return SubmissionRequest(items=items, target_group=grp, **kw)
    except ValidationError as exc:
        raise UsageError(exc.message, code=exc.code) from exc


def parse_manifest_file(
    path: Path | str,
    *,
    storage: DurableStore | None = None,
    group_name: str | None | object = UNSET,
    requested_gpus: int | None | object = UNSET,
    requested_cpus: int | None | object = UNSET,
    working_directory: str | Path | None | object = UNSET,
    live_progress: Any = UNSET,
    expedited: bool | None | object = UNSET,
    env_override: Mapping[str, str] | None | object = UNSET,
    inherit_mode: Literal["auto", "none", "local"] = "auto",
    submission_env: Mapping[str, str] | None = None,
    submitting_runtime_id: RuntimeId | str | None = None,
    idempotency_key: str | None = None,
    position_intent: Literal["back", "front"] = "back",
    create_group: bool | None = None,
    submitting_machine: str | None = None,
    only: Sequence[str] | None = None,
    deps_mode: str = "fail",
    project_root: Path | str | None = None,
    invocation_cwd: Path | str | None = None,
) -> ManifestParseResult:
    """Parse a YAML/JSON manifest into a validated L1 ``SubmissionRequest``."""
    cwd = lexical_absolute_path(os.getcwd()) if invocation_cwd is None else lexical_absolute_path(invocation_cwd)
    raw_path = _expand_home(os.fspath(path), submission_env)
    mpath = lexical_absolute_path(raw_path if posixpath.isabs(raw_path) else posixpath.join(os.fspath(cwd), raw_path))
    root = read_submission_manifest(mpath, storage=storage, env=submission_env)
    grp_cfg = {} if root.get("group") is None else _require_map(root["group"], "group")
    _reject_unknown(grp_cfg, _GROUP_KEYS, "group")
    eff_grp = grp_cfg.get("name") if group_name is UNSET else group_name
    grp_src = ("manifest" if group_name is UNSET else "cli") if eff_grp is not None else "none"
    typed_grp = _parse_group(eff_grp)
    gname = None if typed_grp is None else typed_grp.value
    w_decl = grp_cfg.get("workers") is not None
    workers = _parse_workers(grp_cfg.get("workers"), "group.workers") if w_decl else {}
    if w_decl and typed_grp is None:
        raise UsageError("group.workers requires an effective group name.", code="workers_without_group")
    if w_decl and not workers:
        raise UsageError("group.workers must not be empty.", code="invalid_workers")
    defs = {} if root.get("defaults") is None else _require_map(root["defaults"], "defaults")
    default_base_wd = (
        os.fspath(lexical_absolute_path(project_root)) if project_root is not None else os.fspath(mpath.parent)
    )
    def_wd = (
        _parse_workdir(defs["working_directory"], mpath.parent, "defaults.working_directory", env=submission_env)
        if defs.get("working_directory") is not None
        else default_base_wd
    )
    def_env = _wrap(validate_task_env, defs.get("env"), label="defaults.env")
    def_place = _parse_placement(
        defs.get("placement"), "defaults.placement", group_name=gname, machine=submitting_machine
    )
    def_place_mode = def_place.mode.value if def_place is not None else None
    cli_env = {} if env_override in (UNSET, None) else _wrap(validate_task_env, env_override, label="env override")
    def_lp = _wrap(normalize_live_progress_option, defs.get("live_progress"), label="defaults.live_progress")
    cli_lp = (
        None if live_progress is UNSET else _wrap(normalize_live_progress_option, live_progress, label="live_progress")
    )
    def_exp = _parse_optional_bool(defs.get("expedited"), "defaults.expedited", "invalid_expedited")
    cli_exp = None if expedited is UNSET else _parse_optional_bool(expedited, "expedited", "invalid_expedited")
    all_tasks = list(root["tasks"])
    eff_idempotency_key = idempotency_key if idempotency_key is not None else f"submit:{secrets.token_hex(16)}"
    def_standalone = _standalone_default(typed_grp, submitting_machine)

    def _build_entries(
        entries: Sequence[Mapping[str, Any]],
    ) -> tuple[list[SubmissionItemInput], list[Any], list[str], list[Any]]:
        kmap = {
            str(e["key"]): TaskId.from_entropy(
                hashlib.sha256(f"{eff_idempotency_key}\x1f{e['key']}".encode()).digest()[:8]
            )
            for e in entries
            if isinstance(e.get("key"), str)
        }
        items_out: list[SubmissionItemInput] = []
        lp_vals_out: list[Any] = []
        lp_modes_out: list[str] = []
        raw_placement_intents_out: list[Any] = []
        for idx, entry in enumerate(entries):
            label = f"tasks[{idx}]"
            if "command" not in entry:
                raise UsageError(f"{label}.command is required.", code="missing_command")
            wd = (
                _parse_workdir(os.fspath(working_directory), cwd, "working_directory", env=submission_env)
                if working_directory is not UNSET
                else _parse_workdir(
                    entry["working_directory"], mpath.parent, f"{label}.working_directory", env=submission_env
                )
                if "working_directory" in entry
                else def_wd
            )
            if entry.get("placement") is not None:
                raw_place_entry: Any = entry["placement"]
                if (
                    isinstance(raw_place_entry, Mapping)
                    and "mode" not in raw_place_entry
                    and def_place_mode is not None
                ):
                    raw_place: Any = {"mode": def_place_mode, **raw_place_entry}
                else:
                    raw_place = raw_place_entry
                place = _parse_placement(raw_place, f"{label}.placement", group_name=gname, machine=submitting_machine)
            elif def_place is not None:
                raw_place = defs.get("placement")
                place = def_place
            else:
                raw_place = None
                place = def_standalone
            raw_placement_intents_out.append(raw_place)
            if typed_grp is None and place is None:
                raise UsageError(
                    f"{label}: standalone task requires placement or submitting_machine.", code="placement_required"
                )
            tenv = _require_map(entry["env"], f"{label}.env") if entry.get("env") is not None else {}
            env = {k: v for k, v in def_env.items() if tenv.get(k, "") is not None}
            env.update(_wrap(validate_task_env, {k: v for k, v in tenv.items() if v is not None}, label=f"{label}.env"))
            env = _wrap(validate_task_env, {**env, **cli_env}, label=f"{label}.env")
            task_lp = _wrap(normalize_live_progress_option, entry.get("live_progress"), label=f"{label}.live_progress")
            if cli_lp is not None and cli_lp[0] is not None:
                lp_val, lp_mode = cli_lp
            elif task_lp[0] is not None:
                lp_val, lp_mode = task_lp
            elif def_lp[0] is not None:
                lp_val, lp_mode = def_lp
            else:
                lp_val, lp_mode = None, "auto"
            task_exp = _parse_optional_bool(entry.get("expedited"), f"{label}.expedited", "invalid_expedited")
            if cli_exp is not None:
                eff_exp = cli_exp
            elif task_exp is not None:
                eff_exp = task_exp
            elif def_exp is not None:
                eff_exp = def_exp
            else:
                eff_exp = False
            manifest_key = str(entry["key"]) if isinstance(entry.get("key"), str) else None
            tid = kmap.get(manifest_key) if manifest_key is not None else None
            explicit_task_deps = _parse_explicit_task_deps(entry, label)
            dep_keys = tuple(str(k) for k in entry.get("depends_on_keys", ()))
            if requested_gpus is UNSET:
                if requested_cpus is not UNSET and requested_cpus is not None:
                    gpus: Any = 0
                else:
                    gpus = entry.get("requested_gpus", defs.get("requested_gpus", 1))
            else:
                gpus = requested_gpus
            if requested_cpus is UNSET:
                if requested_gpus is not UNSET and type(requested_gpus) is int and requested_gpus > 0:
                    cpus: Any = None
                else:
                    cpus = entry.get("requested_cpus", defs.get("requested_cpus"))
            else:
                cpus = requested_cpus
            items_out.append(
                _build_item(
                    label,
                    gpus,
                    cpus,
                    entry.get("name"),
                    command=_parse_command(entry["command"], f"{label}.command"),
                    working_directory=wd,
                    task_id=tid,
                    env=env or None,
                    inherit_mode=inherit_mode,
                    placement=place,
                    depends_on_task_ids=(*explicit_task_deps, *(kmap[key] for key in dep_keys)),
                    live_progress=lp_val,
                    expedited=eff_exp,
                    manifest_key=manifest_key,
                    depends_on_keys=dep_keys,
                    explicit_depends_on_task_ids=explicit_task_deps,
                )
            )
            lp_vals_out.append(lp_val)
            lp_modes_out.append(lp_mode)
        return items_out, lp_vals_out, lp_modes_out, raw_placement_intents_out

    items, lp_vals, lp_modes, raw_placement_intents = _build_entries(all_tasks)
    if only is not None:
        filtered = _filter_entries(all_tasks, only, deps_mode)
        kmap_all = {
            str(e["key"]): items[i].task_id
            for i, e in enumerate(all_tasks)
            if isinstance(e.get("key"), str) and items[i].task_id is not None
        }
        by_key = {
            str(e["key"]): (items[i], lp_vals[i], lp_modes[i], raw_placement_intents[i])
            for i, e in enumerate(all_tasks)
            if isinstance(e.get("key"), str)
        }
        sel_items: list[SubmissionItemInput] = []
        sel_lp_vals: list[Any] = []
        sel_lp_modes: list[str] = []
        sel_raw_places: list[Any] = []
        for entry in filtered:
            key = str(entry["key"])
            item_v, lp_v, lp_m, raw_p = by_key[key]
            if deps_mode == "ignore":
                dep_keys = tuple(str(k) for k in entry.get("depends_on_keys", ()))
                if dep_keys != item_v.depends_on_keys:
                    item_v = replace(
                        item_v,
                        depends_on_keys=dep_keys,
                        depends_on_task_ids=tuple(
                            dict.fromkeys(
                                (
                                    *item_v.explicit_depends_on_task_ids,
                                    *(kmap_all[k] for k in dep_keys if k in kmap_all),
                                )
                            )
                        ),
                    )
            sel_items.append(item_v)
            sel_lp_vals.append(lp_v)
            sel_lp_modes.append(lp_m)
            sel_raw_places.append(raw_p)
        items, lp_vals, lp_modes, raw_placement_intents = sel_items, sel_lp_vals, sel_lp_modes, sel_raw_places
    item_tuple = tuple(items)
    env_capture = (
        _wrap(
            lambda: capture_submission_env(
                submission_env,
                submitting_runtime_id=submitting_runtime_id,
                inherit_mode=inherit_mode,
            ),
            label="submission_env",
        )
        if submission_env is not None and inherit_mode != "none"
        else None
    )
    eff_create_group = (typed_grp is not None) if create_group is None else create_group
    req = _make_req(
        item_tuple,
        typed_grp,
        create_group=eff_create_group,
        worker_delta=workers,
        position_intent=position_intent,
        idempotency_key=eff_idempotency_key,
        env_capture=env_capture,
        raw_placement_intents=tuple(raw_placement_intents),
    )
    return ManifestParseResult(req, item_tuple, mpath, gname, grp_src, w_decl, tuple(lp_vals), tuple(lp_modes))


def build_cli_submission_request(
    command: Sequence[str],
    *,
    requested_gpus: int = 1,
    requested_cpus: int | None = None,
    name: str | None = None,
    group: str | None = None,
    working_directory: str | Path | None = None,
    placement: Mapping[str, Any] | TaskPlacement | None = None,
    depends_on_task_ids: Sequence[str | TaskId] = (),
    live_progress: Any = None,
    expedited: bool = False,
    env: Mapping[str, str] | None = None,
    inherit_mode: Literal["auto", "none", "local"] = "auto",
    submission_env: Mapping[str, str] | None = None,
    submitting_runtime_id: RuntimeId | str | None = None,
    idempotency_key: str | None = None,
    position_intent: Literal["back", "front"] = "back",
    create_group: bool = False,
    submitting_machine: str | None = None,
    invocation_cwd: Path | str | None = None,
) -> ManifestParseResult:
    """Build a validated L1 ``SubmissionRequest`` from single-task CLI options."""
    cmd = _parse_command(command if isinstance(command, (list, tuple, str)) else list(command), "command")
    cwd = lexical_absolute_path(os.getcwd()) if invocation_cwd is None else lexical_absolute_path(invocation_cwd)
    wd = (
        os.fspath(cwd)
        if working_directory is None
        else _parse_workdir(os.fspath(working_directory), cwd, "working_directory", env=submission_env)
    )
    typed_group = _parse_group(group)
    if isinstance(placement, TaskPlacement):
        place: TaskPlacement | None = placement
        raw_place: Any = {"mode": placement.mode.value, "machines": [m.value for m in placement.machines]}
    elif placement is not None:
        place = _parse_placement(placement, "placement", group_name=group, machine=submitting_machine)
        raw_place = dict(placement)
    else:
        place = _standalone_default(typed_group, submitting_machine)
        raw_place = None
    lp_val, lp_mode = _wrap(normalize_live_progress_option, live_progress, label="live_progress")
    eff_exp = _wrap(require_strict_bool, expedited, "expedited", label="expedited", code="invalid_expedited")
    deps = tuple(
        d if type(d) is TaskId else _wrap(TaskId, str(d), label="depends_on_task_ids", code="invalid_depends_on")
        for d in depends_on_task_ids
    )
    item = _build_item(
        "cli",
        requested_gpus,
        requested_cpus,
        name,
        command=cmd,
        working_directory=wd,
        env=_wrap(validate_task_env, env, label="env") or None,
        inherit_mode=inherit_mode,
        placement=place,
        depends_on_task_ids=deps,
        live_progress=lp_val,
        expedited=eff_exp,
    )
    env_capture = (
        _wrap(
            lambda: capture_submission_env(
                submission_env,
                submitting_runtime_id=submitting_runtime_id,
                inherit_mode=inherit_mode,
            ),
            label="submission_env",
        )
        if submission_env is not None and inherit_mode != "none"
        else None
    )
    req = _make_req(
        (item,),
        typed_group,
        create_group=create_group,
        position_intent=position_intent,
        idempotency_key=idempotency_key,
        env_capture=env_capture,
        raw_placement_intents=(raw_place,),
    )
    return ManifestParseResult(
        req, (item,), None, group, "cli" if group is not None else "none", False, (lp_val,), (lp_mode,)
    )


__all__ = (
    "MAX_MANIFEST_BYTES",
    "ManifestParseResult",
    "build_cli_submission_request",
    "parse_manifest_file",
    "read_submission_manifest",
    "validate_manifest_keys",
)
