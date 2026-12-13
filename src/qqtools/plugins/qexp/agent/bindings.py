"""Project-to-machine registration bindings."""

from __future__ import annotations

import stat
from dataclasses import InitVar, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from ..runtime.store import read_json

if TYPE_CHECKING:
    from ..config_types import RootConfig

REGISTRY_VERSION = 2
RECOVERY_REGISTRY_VERSION = 3


class MachineRegistryError(RuntimeError):
    """The local Project registry cannot supply trustworthy evidence."""


@dataclass(frozen=True, slots=True)
class ProjectBinding:
    project_id: str
    shared_root: Path
    machine_name: str
    enabled: bool = True
    registration_generation: str | None = None
    runtime_instance_id: str | None = None
    runtime_root: str | None = None
    recovery_operation_id: str | None = field(default=None, kw_only=True)
    recovery_generation: str | None = field(default=None, kw_only=True)
    recovery_confirmed_at: str | None = field(default=None, kw_only=True)
    _canonical_paths: InitVar[bool] = field(default=False, kw_only=True)

    def __post_init__(self, _canonical_paths: bool) -> None:
        if type(_canonical_paths) is not bool:
            raise ValueError("_canonical_paths must be a bool.")
        if _canonical_paths:
            path = Path(self.shared_root)
            if not path.is_absolute() or ".." in path.parts or "\x00" in str(path):
                raise ValueError("shared_root must be a canonical absolute path.")
            object.__setattr__(self, "shared_root", path)
        else:
            object.__setattr__(self, "shared_root", Path(self.shared_root).expanduser().resolve())
        if not self.project_id or "/" in self.project_id or "\\" in self.project_id or ".." in self.project_id:
            raise ValueError("project_id is invalid.")
        if not self.machine_name or "/" in self.machine_name or "\\" in self.machine_name or ".." in self.machine_name:
            raise ValueError("machine_name is invalid.")
        for value, label in (
            (self.registration_generation, "registration_generation"),
            (self.runtime_instance_id, "runtime_instance_id"),
            (self.runtime_root, "runtime_root"),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{label} is invalid.")
        if _canonical_paths and self.runtime_root is not None:
            path = Path(self.runtime_root)
            if not path.is_absolute() or ".." in path.parts or "\x00" in str(path):
                raise ValueError("runtime_root must be a canonical absolute path.")
        if self.recovery_operation_id is None:
            if self.recovery_generation is not None or self.recovery_confirmed_at is not None:
                raise ValueError("recovery metadata requires an operation ID.")
        elif (
            not isinstance(self.recovery_operation_id, str)
            or UUID(self.recovery_operation_id).hex != self.recovery_operation_id
            or not isinstance(self.recovery_generation, str)
            or not self.recovery_generation
            or self.recovery_generation == self.registration_generation
            or (self.recovery_confirmed_at is None and self.enabled)
            or (self.recovery_confirmed_at is not None and not isinstance(self.recovery_confirmed_at, str))
        ):
            raise ValueError("project binding recovery metadata is invalid.")

    def to_dict(self) -> dict[str, Any]:
        value = {
            "project_id": self.project_id,
            "shared_root": str(self.shared_root),
            "machine_name": self.machine_name,
            "enabled": self.enabled,
            "registration_generation": self.registration_generation,
            "runtime_instance_id": self.runtime_instance_id,
            "runtime_root": self.runtime_root,
        }
        if self.recovery_operation_id is not None:
            value.update(
                recovery_operation_id=self.recovery_operation_id,
                recovery_generation=self.recovery_generation,
                recovery_confirmed_at=self.recovery_confirmed_at,
            )
        return value

    @property
    def generation(self) -> str | None:
        """Compatibility alias for the logical registration generation."""
        return self.registration_generation

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ProjectBinding":
        if not isinstance(value, dict):
            raise ValueError("project binding must be an object.")
        enabled = value.get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError("project binding enabled must be a bool.")
        try:
            return cls(
                project_id=value["project_id"],
                shared_root=Path(value["shared_root"]),
                machine_name=value["machine_name"],
                enabled=enabled,
                registration_generation=value.get("registration_generation"),
                runtime_instance_id=value.get("runtime_instance_id"),
                runtime_root=value.get("runtime_root"),
                recovery_operation_id=value.get("recovery_operation_id"),
                recovery_generation=value.get("recovery_generation"),
                recovery_confirmed_at=value.get("recovery_confirmed_at"),
                _canonical_paths=True,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("project binding has invalid identity fields.") from exc

    @classmethod
    def from_canonical_paths(
        cls,
        project_id: str,
        shared_root: Path,
        machine_name: str,
        enabled: bool = True,
        registration_generation: str | None = None,
        runtime_instance_id: str | None = None,
        runtime_root: str | None = None,
    ) -> ProjectBinding:
        """Build a binding from absolute paths without resolving filesystem links."""
        return cls(
            project_id=project_id,
            shared_root=shared_root,
            machine_name=machine_name,
            enabled=enabled,
            registration_generation=registration_generation,
            runtime_instance_id=runtime_instance_id,
            runtime_root=runtime_root,
            _canonical_paths=True,
        )

    def root_config(self, *, require_initialized: bool = True) -> RootConfig:
        from ..layout import load_machine_record, load_root_config

        cfg = load_root_config(self.shared_root, self.machine_name, require_initialized=require_initialized)
        record = load_machine_record(cfg) or {}
        machine = record.get("machine")
        runtime_root = machine.get("runtime_root") if isinstance(machine, dict) else None
        if not isinstance(runtime_root, str) or not runtime_root:
            raise RuntimeError(
                f"machine {self.machine_name!r} has no valid standalone runtime_root in {self.shared_root}."
            )
        # Runtime selection is independent of root validation. Read-only upgrade
        # diagnostics defer validation to their coordinator's status classifier.
        return replace(cfg, runtime_root=Path(runtime_root))

    def upgrade_recovery_root_config(self) -> RootConfig:
        """Load RootConfig for upgrade/activation recovery without rejecting the activating fence.

        Validates Project identity (`project_id`) and machine `runtime_root` while allowing
        `ranked-queue-activating-v1` so operators and agents can resume interrupted activation.
        """
        from ..config_types import RootConfig
        from ..layout import load_machine_record, load_root_config
        from ..runtime.project_activation import read_project_id
        from ..runtime.project_format import (
            is_ranked_queue_activating,
            read_project_schema,
            validate_project_schema_for_activation,
        )

        probe_cfg = RootConfig(
            project_root=self.shared_root.parent,
            shared_root=self.shared_root,
            machine_name=self.machine_name,
            runtime_root=Path(self.runtime_root) if self.runtime_root else self.shared_root,
        )
        if not is_ranked_queue_activating(probe_cfg):
            return self.root_config()
        validate_project_schema_for_activation(read_project_schema(probe_cfg))
        actual_pid = read_project_id(self.shared_root)
        if actual_pid != self.project_id:
            raise RuntimeError(
                f"Project identity mismatch for {self.shared_root}: expected {self.project_id!r}, got {actual_pid!r}."
            )
        cfg = load_root_config(
            self.shared_root,
            self.machine_name,
            require_initialized=False,
            allow_activating_fence=True,
        )
        record = load_machine_record(cfg) or {}
        machine = record.get("machine")
        runtime_root = machine.get("runtime_root") if isinstance(machine, dict) else self.runtime_root
        if not isinstance(runtime_root, str) or not runtime_root:
            raise RuntimeError(
                f"machine {self.machine_name!r} has no valid standalone runtime_root in {self.shared_root}."
            )
        if self.runtime_root:
            expected_rt = Path(self.runtime_root).expanduser().resolve()
            actual_rt = Path(runtime_root).expanduser().resolve()
            if actual_rt != expected_rt:
                raise RuntimeError(
                    f"machine {self.machine_name!r} runtime_root {runtime_root!r} does not match binding {self.runtime_root!r}."
                )
        return replace(cfg, runtime_root=Path(runtime_root))


def decode_registry(value: dict[str, Any]) -> tuple[int, tuple[ProjectBinding, ...]]:
    """Decode an immutable local roster without resolving any Project path."""
    registry = value.get("registry")
    if (
        not isinstance(registry, dict)
        or type(registry.get("version")) is not int
        or registry["version"] not in {REGISTRY_VERSION, RECOVERY_REGISTRY_VERSION}
    ):
        raise MachineRegistryError("machine registry is malformed or unsupported.")
    revision = registry.get("revision")
    bindings = registry.get("bindings")
    if type(revision) is not int or revision < 0 or not isinstance(bindings, list):
        raise MachineRegistryError("machine registry is malformed.")
    try:
        parsed = tuple(sorted((ProjectBinding.from_dict(item) for item in bindings), key=lambda item: item.project_id))
    except (TypeError, ValueError) as exc:
        raise MachineRegistryError("machine registry contains a malformed project binding.") from exc
    return revision, parsed


def read_registry_uncached(registry_path: Path, inventory_path: Path) -> tuple[int, list[ProjectBinding]]:
    """Read and validate the physical registry without consulting process cache."""
    while True:
        try:
            metadata = registry_path.lstat()
        except FileNotFoundError:
            if inventory_path.exists():
                raise MachineRegistryError("machine registry is missing.")
            return 0, []
        if not stat.S_ISREG(metadata.st_mode):
            raise MachineRegistryError("machine registry must be a regular non-symlink file.")
        witness = (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        )
        try:
            value = read_json(registry_path)
        except (ValueError, RecursionError) as exc:
            raise MachineRegistryError(f"machine registry is unreadable at {registry_path}: {exc}") from exc
        revision, parsed = decode_registry(value)
        try:
            after = registry_path.lstat()
        except FileNotFoundError:
            continue
        after_witness = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if not stat.S_ISREG(after.st_mode) or after_witness != witness:
            continue
        return revision, list(parsed)
