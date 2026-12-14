"""Shared Gather sidecar persistence, ABA-safe generation, and target capability predicate."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from ..config_types import RootConfig
from ..infrastructure.clock import parse_utc
from .lease import decode_lease_policy
from .paths import gather_generation_path, gather_slot_path, machine_registration_path, shared_paths
from .project_activation import read_project_id
from .project_format import RANKED_QUEUE_CAPABILITY
from .records import validate_identifier
from .registration_protocol import validate_registration
from .scheduling_mutations import GatherOverlay
from .store import atomic_replace, read_json

GATHER_WRITER_CAPABILITY = "gather-v1"
GATHER_SLOT_SCHEMA_VERSION = 1

_MAX_HEARTBEAT_INTERVAL_SECONDS = 300.0
_MAX_HEARTBEAT_FUTURE_SKEW_SECONDS = 5.0
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_VALID_SLOT_STATES = frozenset({"arming", "active"})
_VALID_GPU_VISIBLE_STATUSES = frozenset({"available", "empty"})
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
    visible_status = policy.get("visible_status")
    if visible_status not in _VALID_GPU_VISIBLE_STATUSES:
        return False, f"invalid gpu_policy visible_status={visible_status!r}"
    discovery_status = policy.get("discovery_status")
    if discovery_status in {"invalid", "unavailable"}:
        return False, f"invalid gpu_policy discovery_status={discovery_status!r}"
    for key in ("visible_gpu_ids", "draining_gpu_ids"):
        if key in policy and policy[key] is not None:
            raw_ids = policy[key]
            if not isinstance(raw_ids, list) or any(type(item) is not int or item < 0 for item in raw_ids):
                return False, f"invalid gpu_policy {key}"
    return True, None


def validate_gather_target_capability(
    cfg: RootConfig,
    machine_name: str,
    *,
    now_utc: datetime | None = None,
    require_gpu_policy: bool = True,
) -> GatherTargetCapabilityResult:
    """Pure/read-only predicate checking whether ``machine_name`` can host Gather."""
    try:
        validate_identifier(machine_name, "machine_name")
    except ValueError as exc:
        return GatherTargetCapabilityResult(eligible=False, reason="invalid_machine_name", detail=str(exc))

    canonical_root = cfg.shared_root.resolve()
    try:
        project_id = read_project_id(canonical_root)
    except (OSError, ValueError, RuntimeError) as exc:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="invalid_project_identity",
            detail=str(exc),
            machine_name=machine_name,
        )

    reg_path = machine_registration_path(canonical_root, machine_name)
    try:
        reg_doc = read_json(reg_path)
    except FileNotFoundError:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_missing",
            project_id=project_id,
            machine_name=machine_name,
        )
    except (OSError, ValueError, TypeError) as exc:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_unreadable",
            detail=str(exc),
            project_id=project_id,
            machine_name=machine_name,
        )

    reg = reg_doc.get("registration") if isinstance(reg_doc, Mapping) else None
    if not isinstance(reg, dict):
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_malformed",
            project_id=project_id,
            machine_name=machine_name,
        )

    raw_shared_root = reg.get("shared_root")
    if not isinstance(raw_shared_root, str) or Path(raw_shared_root).resolve() != canonical_root:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="shared_root_mismatch",
            project_id=project_id,
            machine_name=machine_name,
        )

    peer_cfg = replace(cfg, machine_name=machine_name, shared_root=canonical_root)
    try:
        validate_registration(reg, project_id, peer_cfg)
    except Exception as exc:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_invalid",
            detail=str(exc),
            project_id=project_id,
            machine_name=machine_name,
        )

    reg_state = reg.get("state")
    if reg_state == "retired":
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_retired",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg.get("generation"),
        )
    if reg_state != "eligible":
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_not_eligible",
            detail=f"state={reg_state!r}",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg.get("generation"),
        )

    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    expiry = parse_utc(reg["eligibility_expires_at"]).astimezone(timezone.utc)
    if expiry <= now:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_lease_expired",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    skew_allowance = _MAX_HEARTBEAT_FUTURE_SKEW_SECONDS
    lease_policy_file = shared_paths(canonical_root)["lease_policy"]
    if lease_policy_file.exists():
        try:
            policy = decode_lease_policy(read_json(lease_policy_file))
            skew_allowance = max(skew_allowance, float(policy.max_clock_skew_seconds))
        except (OSError, TypeError, ValueError):
            pass

    machine_dir = shared_paths(canonical_root)["machines"] / machine_name
    agent_path = machine_dir / "state" / "agent.json"
    try:
        agent_doc = read_json(agent_path)
    except FileNotFoundError:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="agent_state_missing",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )
    except (OSError, ValueError, TypeError) as exc:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="agent_state_unreadable",
            detail=str(exc),
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    agent = agent_doc.get("agent") if isinstance(agent_doc, Mapping) else None
    if not isinstance(agent, Mapping):
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="agent_state_malformed",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    if agent.get("machine_name") != machine_name:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="agent_machine_mismatch",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    if agent.get("registration_generation") != reg["generation"]:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="registration_generation_mismatch",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    if agent.get("observed_state") not in {"active", "idle"}:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="agent_not_active",
            detail=f"observed_state={agent.get('observed_state')!r}",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    interval = agent.get("heartbeat_interval_seconds")
    if (
        type(interval) not in {int, float}
        or not math.isfinite(float(interval))
        or not (0.0 < float(interval) <= _MAX_HEARTBEAT_INTERVAL_SECONDS)
    ):
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="invalid_heartbeat_interval",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    heartbeat_at = agent.get("heartbeat_at")
    if not isinstance(heartbeat_at, str) or not heartbeat_at:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="missing_heartbeat",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )
    try:
        parsed_hb = parse_utc(heartbeat_at)
    except (TypeError, ValueError, OverflowError):
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="invalid_heartbeat",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )
    if parsed_hb.tzinfo is None or parsed_hb.utcoffset() is None:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="invalid_heartbeat",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    elapsed = (now - parsed_hb.astimezone(timezone.utc)).total_seconds()
    if elapsed < -skew_allowance:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="heartbeat_future_skew",
            detail=f"elapsed={elapsed:.3f}s, skew_allowance={skew_allowance:.3f}s",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )
    if elapsed > 3.0 * float(interval):
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="heartbeat_stale",
            detail=f"elapsed={elapsed:.3f}s, limit={3.0 * float(interval):.3f}s",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    caps = agent.get("writer_capabilities")
    if not isinstance(caps, list):
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="missing_writer_capabilities",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )
    if RANKED_QUEUE_CAPABILITY not in caps:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="missing_ranked_capability",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )
    if GATHER_WRITER_CAPABILITY not in caps:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="missing_gather_capability",
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    gpu_policy = agent.get("gpu_policy")
    if (not isinstance(gpu_policy, Mapping) or not gpu_policy) and require_gpu_policy:
        gpu_path = machine_dir / "state" / "gpu.json"
        if gpu_path.exists():
            try:
                gpu_doc = read_json(gpu_path)
                if isinstance(gpu_doc, Mapping) and isinstance(gpu_doc.get("gpu"), Mapping):
                    gpu_section = gpu_doc["gpu"]
                    gpu_policy = gpu_section.get("gpu_policy") or gpu_section
            except (OSError, ValueError, TypeError):
                gpu_policy = None

    policy_ok, policy_detail = _validate_gpu_policy_evidence(gpu_policy, require_gpu_policy=require_gpu_policy)
    if not policy_ok:
        return GatherTargetCapabilityResult(
            eligible=False,
            reason="invalid_gpu_policy",
            detail=policy_detail,
            project_id=project_id,
            machine_name=machine_name,
            registration_generation=reg["generation"],
        )

    return GatherTargetCapabilityResult(
        eligible=True,
        reason=None,
        project_id=project_id,
        machine_name=machine_name,
        registration_generation=reg["generation"],
    )
