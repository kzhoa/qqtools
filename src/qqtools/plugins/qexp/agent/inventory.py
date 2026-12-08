"""Machine-local Project inventory and the bounded registry-v1 import."""

from __future__ import annotations

import os
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from stat import S_ISREG
from typing import Any, Iterable, Protocol, TypeVar

from ..runtime.store import atomic_replace, read_json
from .bindings import ProjectBinding

INVENTORY_VERSION = 1
NAME_SOURCES = frozenset({"default", "explicit", "unresolved"})


def canonical_shared_root(value: str | Path, *, cwd: Path | None = None) -> Path:
    """Normalize a Project directory or explicit ``.qexp`` path."""
    raw = Path(value)
    if not raw.is_absolute():
        raw = (cwd or Path.cwd()) / raw
    if raw.name != ".qexp":
        raw = raw / ".qexp"
    return raw.expanduser().resolve()


def lexical_shared_root(value: str | Path, *, cwd: Path | None = None) -> Path:
    """Normalize a selector without following symlinks or requiring existence."""
    raw = Path(value)
    if not raw.is_absolute():
        raw = (cwd or Path.cwd()) / raw
    if raw.name != ".qexp":
        raw = raw / ".qexp"
    return Path(os.path.normpath(os.path.abspath(os.fspath(raw))))


@dataclass(frozen=True, slots=True)
class ProjectInventoryEntry:
    """Reusable local enrollment intent, independent from a live binding."""

    project_id: str
    shared_root: Path
    enabled: bool = True
    name_source: str = "default"
    name_override: str | None = None
    _canonical_paths: InitVar[bool] = field(default=False, kw_only=True)

    def __post_init__(self, _canonical_paths: bool) -> None:
        if not isinstance(self.project_id, str) or not self.project_id or "/" in self.project_id:
            raise ValueError("inventory project_id is invalid.")
        if type(_canonical_paths) is not bool:
            raise ValueError("_canonical_paths must be a bool.")
        if _canonical_paths:
            path = Path(self.shared_root)
            if not path.is_absolute() or ".." in path.parts or "\x00" in str(path):
                raise ValueError("shared_root must be a canonical absolute path.")
            object.__setattr__(self, "shared_root", path)
        else:
            object.__setattr__(self, "shared_root", Path(self.shared_root).expanduser().resolve())
        if type(self.enabled) is not bool:
            raise ValueError("inventory enabled must be a bool.")
        if not isinstance(self.name_source, str) or self.name_source not in NAME_SOURCES:
            raise ValueError("inventory name_source must be default, explicit, or unresolved.")
        if self.name_override is not None and (not isinstance(self.name_override, str) or not self.name_override):
            raise ValueError("inventory name_override is invalid.")
        if self.name_source == "default" and self.name_override is not None:
            raise ValueError("default inventory entries cannot have a name_override.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "shared_root": str(self.shared_root),
            "enabled": self.enabled,
            "name_source": self.name_source,
            "name_override": self.name_override,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ProjectInventoryEntry":
        if not isinstance(value, dict):
            raise ValueError("inventory entry must be an object.")
        try:
            return cls(
                project_id=value["project_id"],
                shared_root=value["shared_root"],
                enabled=value["enabled"],
                name_source=value.get("name_source", "default"),
                name_override=value.get("name_override"),
                _canonical_paths=True,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("inventory entry is malformed.") from exc


InventoryEntry = ProjectInventoryEntry


class BindingIndex:
    """Match only when ID and canonical root each identify the same unique row."""

    def __init__(self, bindings: Iterable[Any]) -> None:
        self._by_id: dict[str, Any] = {}
        self._by_root: dict[Path, Any] = {}
        for binding in bindings:
            key, root = binding.project_id, binding.shared_root
            self._by_id[key] = None if key in self._by_id else binding
            self._by_root[root] = None if root in self._by_root else binding

    def match(self, entry: ProjectInventoryEntry) -> tuple[Any | None, bool]:
        binding = self._by_id.get(entry.project_id)
        if binding is not None and self._by_root.get(entry.shared_root) is binding:
            return binding, False
        return None, entry.project_id in self._by_id or entry.shared_root in self._by_root


@dataclass(frozen=True, slots=True)
class InventoryReconciliation:
    """Observed registry and inventory view after exact-binding repair."""

    registry_revision: int
    inventory_revision: int
    entries: tuple[ProjectInventoryEntry, ...]
    bindings: tuple[Any, ...]
    blockers: tuple[str, ...]
    converged: bool
    changed: bool


def exact_binding_for_entry(entry: ProjectInventoryEntry, bindings: Iterable[Any]) -> tuple[Any | None, bool]:
    """Match one entry against a single observation of the registry."""
    return BindingIndex(bindings).match(entry)


def _as_runtime(runtime: Any):
    if hasattr(runtime, "paths") and hasattr(runtime, "load_registry"):
        return runtime
    from .context import MachineRuntime

    return MachineRuntime(runtime)


def _inventory_path(runtime: Any) -> Path:
    return _as_runtime(runtime).paths["inventory"]


def decode_inventory(value: dict[str, Any]) -> tuple[int, list[ProjectInventoryEntry]]:
    raw = value.get("inventory")
    if not isinstance(raw, dict) or raw.get("version") != INVENTORY_VERSION:
        raise RuntimeError("machine Project inventory is malformed or unsupported.")
    revision = raw.get("revision")
    entries = raw.get("entries")
    if type(revision) is not int or revision < 0 or not isinstance(entries, list):
        raise RuntimeError("machine Project inventory is malformed.")
    try:
        parsed = [ProjectInventoryEntry.from_dict(item) for item in entries]
    except (TypeError, ValueError) as exc:
        raise RuntimeError("machine Project inventory contains a malformed entry.") from exc
    ids = [entry.project_id for entry in parsed]
    roots = [entry.shared_root for entry in parsed]
    if len(ids) != len(set(ids)) or len(roots) != len(set(roots)):
        raise RuntimeError("machine Project inventory contains duplicate identity or path.")
    return revision, parsed


def _encode(revision: int, entries: Iterable[ProjectInventoryEntry]) -> dict[str, Any]:
    return {
        "inventory": {
            "version": INVENTORY_VERSION,
            "revision": revision,
            "entries": [entry.to_dict() for entry in sorted(entries, key=lambda item: item.project_id)],
        }
    }


def ensure_inventory(runtime: Any, *, require_initialized: bool = True) -> tuple[int, list[ProjectInventoryEntry]]:
    """Load the inventory, creating an empty canonical record when absent."""
    machine_runtime = _as_runtime(runtime)
    if require_initialized:
        machine_runtime.require_initialized()
    path = _inventory_path(machine_runtime)
    if path.exists():
        return decode_inventory(read_json(path))
    if getattr(machine_runtime, "_inventory_lock_depth", 0):
        if path.exists():
            return decode_inventory(read_json(path))
        atomic_replace(path, _encode(0, ()))
        return 0, []
    with machine_runtime.inventory_guard():
        if path.exists():
            return decode_inventory(read_json(path))
        atomic_replace(path, _encode(0, ()))
        return 0, []


def load_inventory(runtime: Any, *, require_initialized: bool = True) -> tuple[int, list[ProjectInventoryEntry]]:
    return ensure_inventory(runtime, require_initialized=require_initialized)


def save_inventory_locked(runtime: Any, revision: int, entries: Iterable[ProjectInventoryEntry]):
    """Persist an inventory revision while the caller holds inventory_guard."""
    machine_runtime = _as_runtime(runtime)
    try:
        return atomic_replace(_inventory_path(machine_runtime), _encode(revision, entries))
    finally:
        machine_runtime.invalidate_inventory_cache()


def observe_live_bindings(runtime: Any, *, runtime_id: str) -> InventoryReconciliation:
    """Read one consistent roster without creating layout, lock files, or records."""
    from .registration_replacement import _intent_path

    paths = (runtime.paths["identity"], _inventory_path(runtime), runtime.paths["registry"], _intent_path(runtime))

    def roster_witness() -> tuple[object, ...]:
        witness = []
        for path in paths:
            try:
                info = path.lstat()
            except FileNotFoundError:
                if path == paths[-1]:
                    witness.append(None)
                    continue
                raise
            if not S_ISREG(info.st_mode):
                raise RuntimeError(f"MachineRuntime roster record is not a regular file: {path}")
            witness.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        return tuple(witness)

    before = roster_witness()
    if runtime.observe_instance_id() != runtime_id:
        raise RuntimeError("MachineRuntime identity changed during roster observation.")
    result = _reconcile_live_bindings(runtime, repair=False, runtime_id=runtime_id)
    if roster_witness() != before:
        raise RuntimeError("MachineRuntime roster changed during observation.")
    return result


def reconcile_live_bindings_locked(runtime: Any) -> InventoryReconciliation:
    """Repair exact live mirrors under inventory and registry locks."""
    machine_runtime = _as_runtime(runtime)
    if not machine_runtime._inventory_lock_depth or not machine_runtime._registry_guard_depth.get():
        raise RuntimeError("Project inventory reconciliation requires inventory and registry guards.")
    return _reconcile_live_bindings(machine_runtime, repair=True, runtime_id=machine_runtime.instance_id)


def _reconcile_live_bindings(machine_runtime: Any, *, repair: bool, runtime_id: str) -> InventoryReconciliation:
    if repair:
        inventory_revision, entries = load_inventory(machine_runtime)
    else:
        inventory_revision, entries = decode_inventory(read_json(_inventory_path(machine_runtime)))
    registry_revision, bindings = machine_runtime.load_registry_uncached()
    from .registration_replacement import read_registration_intents

    pending, takeover = read_registration_intents(machine_runtime)
    pending_project = pending["project_id"] if pending is not None else None
    if takeover is not None:
        pending_project = takeover.transition.project_id
    next_entries = list(entries)
    blockers = ["project_registration_transition_pending"] if not repair and pending_project is not None else []
    runtime_root = str(machine_runtime.root)

    # decode_inventory enforces uniqueness of both IDs and roots.
    positions = {entry.project_id: i for i, entry in enumerate(entries)}
    roots = {entry.shared_root for entry in entries}
    for binding in bindings:
        position = positions.get(binding.project_id)
        if position is None or entries[position].shared_root != binding.shared_root:
            conflict = position is not None or binding.shared_root in roots
            blockers.append("inventory_identity_path_conflict" if conflict else "inventory_entry_missing")
            continue
        if (
            binding.runtime_instance_id != runtime_id
            or binding.runtime_root not in {None, runtime_root}
            or not isinstance(binding.registration_generation, str)
            or not binding.registration_generation
        ):
            blockers.append("binding_identity_changed")
            continue
        entry = entries[position]
        if binding.project_id == pending_project:
            continue
        if entry.enabled == binding.enabled:
            continue
        updated = ProjectInventoryEntry(
            entry.project_id,
            entry.shared_root,
            binding.enabled,
            entry.name_source,
            entry.name_override,
            _canonical_paths=True,
        )
        next_entries[position] = updated

    changed = next_entries != entries
    if changed and not repair:
        blockers.append("enablement_mirror_diverged")
    elif changed:
        try:
            persisted = save_inventory_locked(machine_runtime, inventory_revision + 1, next_entries)
        except OSError:
            persisted = None
        if persisted is not None:
            inventory_revision += 1
            entries = next_entries
        else:
            blockers.append("inventory_mirror_incomplete")
            try:
                inventory_revision, entries = load_inventory(machine_runtime)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                pass

    is_converged = not blockers and all(
        entries[positions[binding.project_id]].enabled == binding.enabled
        for binding in bindings
        if binding.project_id != pending_project
    )
    return InventoryReconciliation(
        registry_revision=registry_revision,
        inventory_revision=inventory_revision,
        entries=tuple(entries),
        bindings=tuple(bindings),
        blockers=tuple(sorted(set(blockers))),
        converged=is_converged,
        changed=repair and changed and "inventory_mirror_incomplete" not in blockers,
    )


def project_inventory_entry(
    project_id_value: str,
    shared_root: str | Path,
    *,
    enabled: bool = True,
    name_source: str = "default",
    name_override: str | None = None,
) -> ProjectInventoryEntry:
    return ProjectInventoryEntry(project_id_value, shared_root, enabled, name_source, name_override)


def inventory_payload(runtime: Any) -> dict[str, Any]:
    """Return inventory entries as stable dictionaries."""
    revision, entries = load_inventory(runtime)
    return {"revision": revision, "entries": [entry.to_dict() for entry in entries]}


class _ProjectLocator(Protocol):
    @property
    def project_id(self) -> str: ...

    @property
    def shared_root(self) -> Path: ...


_Locator = TypeVar("_Locator", bound=_ProjectLocator)


def find_inventory_entries(
    entries: Iterable[_Locator],
    selector: str | Path,
    *,
    cwd: Path | None = None,
    path_only: bool = False,
) -> list[_Locator]:
    """Match an ID, stored path, symlink target, or bare Project directory name."""
    entries = tuple(entries)
    candidate = str(selector)
    if not path_only:
        by_id = [entry for entry in entries if entry.project_id == candidate]
        if by_id:
            return by_id
    try:
        path = Path(selector).expanduser()
    except RuntimeError:
        return []
    lexical = lexical_shared_root(path, cwd=cwd)
    by_path = [entry for entry in entries if entry.shared_root == lexical]
    if by_path:
        return by_path
    try:
        canonical = canonical_shared_root(path, cwd=cwd)
    except (OSError, RuntimeError, ValueError):
        canonical = None
    by_target = [entry for entry in entries if entry.shared_root == canonical]
    if by_target:
        return by_target
    if (
        not path_only
        and candidate not in {"", ".", "..", ".qexp"}
        and "/" not in candidate
        and not candidate.startswith("~")
    ):
        return [entry for entry in entries if entry.shared_root.parent.name == candidate]
    return []


def inventory_selection_error(
    selector: str | Path,
    matches: Iterable[_ProjectLocator],
    entries: Iterable[_ProjectLocator],
) -> str:
    """Explain ambiguous and unknown selectors with a bounded disambiguation list."""
    matches = list(matches)
    if matches:
        message = f"machine Project inventory selector {str(selector)!r} is ambiguous."
        candidates = matches
    else:
        message = f"machine Project inventory has no entry for {str(selector)!r}."
        candidates = list(entries)
    if candidates:
        shown = sorted(candidates, key=lambda item: (str(item.shared_root), item.project_id))[:5]
        choices = ", ".join(f"{item.project_id} ({str(item.shared_root.parent)!r})" for item in shown)
        remaining = len(candidates) - len(shown)
        if remaining:
            choices += f", and {remaining} more"
        message += f" Select a Project by ID or full path. Candidates: {choices}."
    return message


def binding_presentation(
    runtime: Any,
    binding: ProjectBinding,
    runtime_id: str,
    *,
    eligibility: dict[str, Any] | None = None,
    observed_state: str | None = None,
) -> dict[str, Any]:
    """Describe a verified local binding and count its read-only drain blockers."""
    if (
        binding.runtime_instance_id != runtime_id
        or binding.runtime_root not in {None, str(runtime.root)}
        or not binding.registration_generation
    ):
        return {}
    if eligibility is None:
        eligibility = runtime.registration_status(binding, runtime_id=runtime_id)
    state = eligibility["state"]
    blockers = None
    if state not in {"superseded", "retired", "invalid", "unregistered", "unknown"}:
        if binding.enabled:
            state = "enabled" if state == "eligible" else state
        elif observed_state is not None:
            state = observed_state
        else:
            try:
                blockers = len(runtime.binding_blockers(binding, read_only=True))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                state = "unavailable"
            else:
                state = "draining" if blockers else "disabled"
    return {"bound_machine_name": binding.machine_name, "binding_state": state, "drain_blocker_count": blockers}


def inventory_status(runtime: Any) -> dict[str, Any]:
    """Classify each inventory item against current effective bindings."""
    machine_runtime = _as_runtime(runtime)
    from .registration_replacement import CANCELLABLE_PHASES, read_replacement_intent

    try:
        pending_replacement = read_replacement_intent(machine_runtime)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        pending_replacement = {"phase": "unavailable", "error": str(exc)}
    with machine_runtime.inventory_guard():
        with machine_runtime.registry_guard():
            revision, entries = load_inventory(machine_runtime)
            registry_revision, bindings = machine_runtime.load_registry_uncached()
    runtime_id = machine_runtime.observe_instance_id()
    result: list[dict[str, Any]] = []
    binding_index = BindingIndex(bindings)
    for entry in entries:
        binding, conflict = binding_index.match(entry)
        mount_available = entry.shared_root.is_dir()
        if conflict:
            state = "conflicting"
        elif binding is None:
            state = "inventory_only"
        elif binding.enabled:
            state = "registered"
        else:
            state = "disabled"
        item: dict[str, Any] = {
            **entry.to_dict(),
            "status": state,
            "mount_available": mount_available,
            "machine_name": binding.machine_name if binding is not None else entry.name_override,
            "registration_generation": binding.registration_generation if binding is not None else None,
            "runtime_instance_id": binding.runtime_instance_id if binding is not None else None,
            "effective_enabled": binding.enabled if binding is not None and not conflict else None,
            "inventory_enabled": entry.enabled,
            "inventory_converged": (not conflict and (binding is None or binding.enabled == entry.enabled)),
            "registry_revision": registry_revision,
            "inventory_revision": revision,
        }
        if isinstance(pending_replacement, dict) and pending_replacement.get("project_id") == entry.project_id:
            item["replacement"] = {
                "action": "project_registration_replacement",
                "phase": pending_replacement.get("phase"),
                "old_machine_name": pending_replacement.get("old_machine_name"),
                "requested_machine_name": pending_replacement.get("requested_machine_name"),
                "cancellable": pending_replacement.get("phase") in CANCELLABLE_PHASES,
                "blockers": [],
            }
        if binding is not None:
            try:
                item["eligibility"] = machine_runtime.registration_status(binding, runtime_id=runtime_id)
                item["write_eligible"] = bool(item["eligibility"].get("write_eligible"))
                item.update(binding_presentation(machine_runtime, binding, runtime_id, eligibility=item["eligibility"]))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                item["eligibility"] = {"state": "invalid", "error": str(exc), "write_eligible": False}
                item["write_eligible"] = False
        else:
            item["eligibility"] = {"state": "unregistered", "write_eligible": False}
            item["write_eligible"] = False
        result.append(item)
    return {
        "revision": revision,
        "inventory_revision": revision,
        "registry_revision": registry_revision,
        "pending_replacement": pending_replacement,
        "projects": result,
    }


__all__ = [
    "INVENTORY_VERSION",
    "NAME_SOURCES",
    "InventoryEntry",
    "InventoryReconciliation",
    "ProjectInventoryEntry",
    "binding_presentation",
    "canonical_shared_root",
    "ensure_inventory",
    "BindingIndex",
    "exact_binding_for_entry",
    "find_inventory_entries",
    "inventory_payload",
    "inventory_selection_error",
    "inventory_status",
    "lexical_shared_root",
    "load_inventory",
    "project_inventory_entry",
    "reconcile_live_bindings_locked",
    "save_inventory_locked",
]
