"""Shared Gather sidecar persistence, ABA-safe generation, and target capability predicate."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from ..config_types import RootConfig
from ..infrastructure.clock import parse_utc
from .gpu_resources import evaluate_gpu_capacity_known, select_gpu_policy_sources
from .machine_observation import observe_machine_liveness, parse_gpu_id_list, read_snapshot_section
from .paths import gather_generation_path, gather_slot_path, shared_paths
from .project_activation import read_project_id
from .project_format import RANKED_QUEUE_CAPABILITY
from .records import validate_identifier
from .scheduling_mutations import GatherOverlay
from .store import atomic_replace, read_json

GATHER_WRITER_CAPABILITY = "gather-v1"
GATHER_SLOT_SCHEMA_VERSION = 1

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_VALID_SLOT_STATES = frozenset({"arming", "active"})
_SLOT_FIELDS = frozenset(
    {
        "schema_version",
        "state",
        "project_id",
        "machine_name",
        "registration_generation",
        "task_id",
        "group_name",
        "requested_gpus",
        "gather_id",
        "generation",
        "created_at",
        "created_by_machine",
    }
)


def _require_strict_int(value: Any, field: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}.")
    return value


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string.")
    return value


def _validate_gather_id(value: Any) -> str:
    if not isinstance(value, str) or not value.startswith("gth_") or len(value) <= 4:
        raise ValueError("gather_id must be a non-empty 'gth_<hex>' string.")
    suffix = value[4:]
    if not all(ch in _HEX_CHARS for ch in suffix):
        raise ValueError("gather_id must have a hexadecimal suffix after 'gth_'.")
    return value


def _validate_utc_timestamp(value: Any, field: str) -> str:
    text = _require_nonempty_str(value, field)
    try:
        parsed = parse_utc(text)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a valid UTC ISO timestamp.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include UTC timezone offset.")
    return text


def new_gather_id() -> str:
    """Allocate a globally unique Gather binding ID."""
    return f"gth_{uuid4().hex}"


@dataclass(frozen=True, slots=True)
class GatherSlotRecord:
    """Derived per-(Project, Machine) Gather lookup record."""

    schema_version: int
    state: Literal["arming", "active"]
    project_id: str
    machine_name: str
    registration_generation: str
    task_id: str
    group_name: str | None
    requested_gpus: int
    gather_id: str
    generation: int
    created_at: str
    created_by_machine: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != GATHER_SLOT_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GATHER_SLOT_SCHEMA_VERSION}.")
        if self.state not in _VALID_SLOT_STATES:
            raise ValueError("state must be 'arming' or 'active'.")
        _require_nonempty_str(self.project_id, "project_id")
        validate_identifier(self.machine_name, "machine_name")
        _require_nonempty_str(self.registration_generation, "registration_generation")
        validate_identifier(self.task_id, "task_id")
        if self.group_name is not None:
            validate_identifier(self.group_name, "group_name")
        _require_strict_int(self.requested_gpus, "requested_gpus", minimum=1)
        _validate_gather_id(self.gather_id)
        _require_strict_int(self.generation, "generation", minimum=1)
        _validate_utc_timestamp(self.created_at, "created_at")
        validate_identifier(self.created_by_machine, "created_by_machine")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gather": {
                "schema_version": self.schema_version,
                "state": self.state,
                "project_id": self.project_id,
                "machine_name": self.machine_name,
                "registration_generation": self.registration_generation,
                "task_id": self.task_id,
                "group_name": self.group_name,
                "requested_gpus": self.requested_gpus,
                "gather_id": self.gather_id,
                "generation": self.generation,
                "created_at": self.created_at,
                "created_by_machine": self.created_by_machine,
            }
        }

    def to_overlay(self) -> GatherOverlay:
        return GatherOverlay(
            gather_id=self.gather_id,
            target_machine=self.machine_name,
            generation=self.generation,
        )

    def matches_overlay(self, overlay: GatherOverlay | Mapping[str, Any] | None) -> bool:
        if overlay is None:
            return False
        if isinstance(overlay, GatherOverlay):
            return (
                overlay.gather_id == self.gather_id
                and overlay.target_machine == self.machine_name
                and overlay.generation == self.generation
            )
        if not isinstance(overlay, Mapping):
            return False
        return (
            overlay.get("gather_id") == self.gather_id
            and overlay.get("target_machine") == self.machine_name
            and type(overlay.get("generation")) is int
            and overlay.get("generation") == self.generation
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GatherSlotRecord":
        if not isinstance(data, Mapping) or set(data) != {"gather"}:
            raise ValueError("Gather slot document must have exact top-level key {'gather'}.")
        payload = data["gather"]
        if not isinstance(payload, Mapping) or set(payload) != _SLOT_FIELDS:
            raise ValueError("Gather slot record has missing or unknown fields.")
        return cls(
            schema_version=payload["schema_version"],
            state=payload["state"],
            project_id=payload["project_id"],
            machine_name=payload["machine_name"],
            registration_generation=payload["registration_generation"],
            task_id=payload["task_id"],
            group_name=payload["group_name"],
            requested_gpus=payload["requested_gpus"],
            gather_id=payload["gather_id"],
            generation=payload["generation"],
            created_at=payload["created_at"],
            created_by_machine=payload["created_by_machine"],
        )


@dataclass(frozen=True, slots=True)
class CorruptGatherSlot:
    """Diagnostic entry for an unreadable or schema-invalid Gather slot file."""

    machine_name: str
    path: Path
    error: str


@dataclass(frozen=True, slots=True)
class GatherSlotListing:
    """Bounded directory listing of derived Gather slots."""

    slots: tuple[GatherSlotRecord, ...]
    corrupt: tuple[CorruptGatherSlot, ...]


def allocate_gather_generation(root: Path, machine: str) -> int:
    """Allocate the next strictly monotonic generation for (Project, Machine).

    Callers must hold ``gather_slot_lock(root, machine)``.
    """
    validate_identifier(machine, "machine_name")
    gen_path = gather_generation_path(root, machine)
    legacy_gen_path = shared_paths(root)["gathers"] / f"{machine}.gen.json"
    current = 0
    if gen_path.exists():
        doc = read_json(gen_path)
        if not isinstance(doc, Mapping) or set(doc) != {"generation"}:
            raise ValueError(f"Corrupt gather generation counter at {gen_path}.")
        current = _require_strict_int(doc["generation"], "generation", minimum=0)
    elif legacy_gen_path.exists():
        doc = read_json(legacy_gen_path)
        if isinstance(doc, Mapping) and set(doc) == {"generation"}:
            current = _require_strict_int(doc["generation"], "generation", minimum=0)
        elif not (isinstance(doc, Mapping) and "machine_name" in doc and "gather_id" in doc):
            raise ValueError(f"Corrupt gather generation counter at {legacy_gen_path}.")

    slot_path = gather_slot_path(root, machine)
    if slot_path.exists():
        try:
            existing = read_gather_slot(root, machine)
        except (OSError, ValueError, TypeError):
            existing = None
        if existing is not None and existing.generation > current:
            current = existing.generation

    next_gen = current + 1
    gen_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(gen_path, {"generation": next_gen})
    return next_gen


def read_gather_slot(root: Path, machine: str) -> GatherSlotRecord | None:
    """Read and strictly validate the derived Gather slot for ``machine``."""
    validate_identifier(machine, "machine_name")
    path = gather_slot_path(root, machine)
    try:
        doc = read_json(path)
    except FileNotFoundError:
        return None
    record = GatherSlotRecord.from_dict(doc)
    if record.machine_name != machine:
        raise ValueError(f"Gather slot machine_name {record.machine_name!r} does not match path {machine!r}.")
    return record


def write_gather_slot(root: Path, record: GatherSlotRecord) -> None:
    """Atomically write ``record`` to its derived Machine Gather slot path."""
    path = gather_slot_path(root, record.machine_name)
    atomic_replace(path, record.to_dict())


def unlink_gather_slot_if_matches(
    root: Path,
    machine: str,
    *,
    gather_id: str,
    generation: int,
    task_id: str,
) -> bool:
    """Conditionally unlink the Machine Gather slot only on exact ABA-safe match."""
    validate_identifier(machine, "machine_name")
    validate_identifier(task_id, "task_id")
    _validate_gather_id(gather_id)
    _require_strict_int(generation, "generation", minimum=1)

    path = gather_slot_path(root, machine)
    try:
        existing = read_gather_slot(root, machine)
    except (OSError, ValueError, TypeError):
        return False
    if existing is None:
        return False
    if existing.gather_id != gather_id or existing.generation != generation or existing.task_id != task_id:
        return False
    path.unlink(missing_ok=True)
    return True


def list_gather_slots(root: Path) -> GatherSlotListing:
    """Bounded read of ``scheduling/gathers/*.json``, skipping legacy counter files."""
    gathers_dir = shared_paths(root)["gathers"]
    if not gathers_dir.exists():
        return GatherSlotListing(slots=(), corrupt=())

    slots: list[GatherSlotRecord] = []
    corrupt: list[CorruptGatherSlot] = []
    for entry in sorted(gathers_dir.iterdir()):
        if not entry.is_file() or not entry.name.endswith(".json"):
            continue
        machine_name = entry.stem
        try:
            validate_identifier(machine_name, "machine_name")
            doc = read_json(entry)
            if (
                entry.name.endswith(".gen.json")
                and isinstance(doc, Mapping)
                and set(doc) == {"generation"}
                and type(doc["generation"]) is int
            ):
                continue
            record = GatherSlotRecord.from_dict(doc)
            if record.machine_name != machine_name:
                raise ValueError(f"Gather slot machine_name {record.machine_name!r} does not match {machine_name!r}.")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            corrupt.append(CorruptGatherSlot(machine_name=machine_name, path=entry, error=str(exc)))
            continue
        slots.append(record)
    return GatherSlotListing(slots=tuple(slots), corrupt=tuple(corrupt))


@dataclass(frozen=True, slots=True)
class GatherTargetCapabilityResult:
    """Result of validating a target Machine's registration and Gather capability."""

    eligible: bool
    reason: str | None = None
    detail: str | None = None
    project_id: str | None = None
    machine_name: str | None = None
    registration_generation: str | None = None


def _validate_gpu_policy_evidence(policy: object, *, require_gpu_policy: bool) -> tuple[bool, str | None]:
    if not isinstance(policy, Mapping) or not policy:
        if require_gpu_policy:
            return False, "missing gpu_policy evidence"
        return True, None
    known, reason = evaluate_gpu_capacity_known(policy, require_visible_status=True)
    if not known:
        return False, f"invalid gpu_policy {reason}"
    for key in ("visible_gpu_ids", "draining_gpu_ids"):
        if key in policy and policy[key] is not None and parse_gpu_id_list(policy[key]) is None:
            return False, f"invalid gpu_policy {key}"
    return True, None


def evaluate_gather_target_capability_from_evidence(
    cfg: RootConfig,
    machine_name: str,
    reg_override: tuple[Mapping[str, Any] | None, str | None, str | None],
    agent_override: tuple[Mapping[str, Any] | None, str | None, str | None],
    *,
    project_id: str,
    gpu_section: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
    skew_allowance: float | None = None,
    require_gpu_policy: bool = True,
) -> GatherTargetCapabilityResult:
    """Pure capability predicate over pre-read registration, agent, and optional gpu sections."""
    try:
        validate_identifier(machine_name, "machine_name")
    except ValueError as exc:
        return GatherTargetCapabilityResult(False, "invalid_machine_name", str(exc))

    obs = observe_machine_liveness(
        cfg,
        machine_name,
        project_id=project_id,
        now_utc=now_utc,
        skew_allowance=skew_allowance,
        reg_override=reg_override,
        agent_override=agent_override,
    )
    if not obs.fresh or obs.agent is None or obs.registration_generation is None:
        return GatherTargetCapabilityResult(
            False,
            obs.reason or "agent_state_unavailable",
            obs.detail,
            project_id,
            machine_name,
            obs.registration_generation,
        )

    reg_gen, agent = obs.registration_generation, obs.agent
    caps = agent.get("writer_capabilities")
    if not isinstance(caps, list):
        return GatherTargetCapabilityResult(
            False, "missing_writer_capabilities", None, project_id, machine_name, reg_gen
        )
    if RANKED_QUEUE_CAPABILITY not in caps:
        return GatherTargetCapabilityResult(False, "missing_ranked_capability", None, project_id, machine_name, reg_gen)
    if GATHER_WRITER_CAPABILITY not in caps:
        return GatherTargetCapabilityResult(False, "missing_gather_capability", None, project_id, machine_name, reg_gen)

    policy_sources = select_gpu_policy_sources(agent, gpu_section if require_gpu_policy else None)
    gpu_policy = next((src for src in policy_sources if src is not agent), None)
    policy_ok, policy_detail = _validate_gpu_policy_evidence(gpu_policy, require_gpu_policy=require_gpu_policy)
    if not policy_ok:
        return GatherTargetCapabilityResult(
            False, "invalid_gpu_policy", policy_detail, project_id, machine_name, reg_gen
        )
    return GatherTargetCapabilityResult(True, None, None, project_id, machine_name, reg_gen)


def validate_gather_target_capability(
    cfg: RootConfig, machine_name: str, *, now_utc: datetime | None = None, require_gpu_policy: bool = True
) -> GatherTargetCapabilityResult:
    """Pure/read-only predicate checking whether ``machine_name`` can host Gather."""
    try:
        validate_identifier(machine_name, "machine_name")
    except ValueError as exc:
        return GatherTargetCapabilityResult(False, "invalid_machine_name", str(exc))
    canonical_root = cfg.shared_root.resolve()
    try:
        project_id = read_project_id(canonical_root)
    except (OSError, ValueError, RuntimeError) as exc:
        return GatherTargetCapabilityResult(False, "invalid_project_identity", str(exc), None, machine_name)
    machine_dir = shared_paths(canonical_root)["machines"] / machine_name
    reg_ov = read_snapshot_section(machine_dir / "registration.json", "registration")
    agent_ov = read_snapshot_section(machine_dir / "state" / "agent.json", "agent")
    agent = agent_ov[0]
    gpu_sec = (
        read_snapshot_section(machine_dir / "state" / "gpu.json", "gpu")[0]
        if require_gpu_policy
        and isinstance(agent, Mapping)
        and not any(src is not agent for src in select_gpu_policy_sources(agent))
        else None
    )
    return evaluate_gather_target_capability_from_evidence(
        cfg,
        machine_name,
        reg_ov,
        agent_ov,
        project_id=project_id,
        gpu_section=gpu_sec,
        now_utc=now_utc,
        require_gpu_policy=require_gpu_policy,
    )
