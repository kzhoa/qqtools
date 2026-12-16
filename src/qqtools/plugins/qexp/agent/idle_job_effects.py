"""Machine-local supervision effects for one exact Idle Job instance."""

from __future__ import annotations

import os
import shutil
import stat
import time
import uuid
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from socket import socket
from subprocess import Popen
from typing import TYPE_CHECKING, Any

from ..infrastructure.process import process_start_time_ticks
from ..runtime.records import utc_now
from ..runtime.resources.idle_job import (
    clear_idle_job_ownership,
    idle_job_instance_path,
    read_idle_job_ownership,
    write_idle_job_ownership,
)
from ..runtime.responsibility_store import DurableIO
from ..runtime.store import atomic_replace
from .idle_job_authorization import IdleDecisionRejected
from .idle_job_config import IdleJobConfig, command_argv
from .idle_job_interval import IdleInterval
from .idle_job_policy import EffectStatus, PermitState
from .idle_job_process import (
    IdleJobProcessObservation,
    IdleJobSpawnFailed,
    IdleJobSpawnRevoked,
    observe_idle_job_process,
    request_idle_job_stop,
    spawn_idle_job,
)
from .idle_job_records import INSTANCE_IDENTITY_FIELDS, read_instance_record, read_stop_reason, safe_instance_id
from .idle_job_status import utc_epoch
from .idle_launch_permit import create_idle_launch_permit

if TYPE_CHECKING:
    from .idle_job_authorization import IdlePermitAuthorization

PREPARATION_TIMEOUT_SECONDS = 30.0
MAX_RETAINED_IDLE_JOB_INSTANCES = 5
_EFFECT_ERRORS = (OSError, RuntimeError, TypeError, ValueError, KeyError)


class SpawnState(Enum):
    PENDING = auto()
    UNKNOWN = auto()
    NOT_STARTED = auto()
    REVOKED = auto()
    STARTED = auto()


@dataclass(slots=True)
class PreparedIdleJob:
    """Caller-owned resources for one preparation, never recovered from disk."""

    owner: dict[str, Any]
    intent: dict[str, Any]
    directory: Path
    observation_key: str
    idle_since: float
    ready_until: float
    endpoint: socket | None = None
    child: Popen[bytes] | None = None
    ready: bool = False
    permit_sent: bool = False
    spawn_state: SpawnState = SpawnState.PENDING
    _published: bool = False

    def can_seal(self, owner: dict[str, Any] | None) -> bool:
        """Only the original caller can prove a failed launch or reap its helper."""
        if owner is None or not self.matches(owner):
            return False
        if self.child is not None:
            return self.child.poll() is not None
        return self.spawn_state in {SpawnState.NOT_STARTED, SpawnState.REVOKED}

    def permit_state(self, now: float) -> PermitState:
        if self.permit_sent:
            return PermitState.SENT
        if self.endpoint is None or now >= self.ready_until:
            return PermitState.UNAVAILABLE
        return PermitState.PENDING

    def close_permit(self) -> None:
        endpoint, self.endpoint = self.endpoint, None
        if endpoint is not None:
            endpoint.close()

    def verify_identity(self, interval: IdleInterval, key: str) -> None:
        if (
            interval.since != self.idle_since
            or key != self.observation_key
            or not self.intent_matches()
            or read_stop_reason(self.directory) is not None
        ):
            raise IdleDecisionRejected("demand_census_unknown")

    def deliver_permit(self, permit: IdlePermitAuthorization, demand_revision: int) -> None:
        try:
            permit.deliver(self, self.endpoint, self.owner["instance_id"], demand_revision)
            self.permit_sent = True
        finally:
            self.close_permit()

    def matches(self, owner: dict[str, Any]) -> bool:
        return self.owner == {**owner, "phase": "prepared"}

    def intent_matches(self) -> bool:
        try:
            return stat.S_ISDIR(self.directory.lstat().st_mode) and read_instance_record(self.directory, "intent") == {
                "idle_job_intent": self.intent
            }
        except (FileNotFoundError, ValueError):
            return False


@dataclass(frozen=True, slots=True)
class PreparationOutcome:
    status: EffectStatus
    preparation: PreparedIdleJob | None = None
    error: Exception | None = None


@dataclass(frozen=True, slots=True)
class SpawnOutcome:
    status: EffectStatus
    error: Exception | None = None


@dataclass(frozen=True, slots=True)
class StopOutcome:
    status: EffectStatus
    owner: dict[str, Any] | None
    first_request: bool = False
    error: Exception | None = None


@dataclass(frozen=True, slots=True)
class ReleaseOutcome:
    status: EffectStatus
    owner: dict[str, Any] | None
    error: Exception | None = None


def _make_instance_directory(root: Path, instance_id: str) -> Path:
    instances = root / "idle-job" / "instances"
    if instances.exists():
        metadata = instances.lstat()
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise RuntimeError("Idle Job instance root is unsafe")
    else:
        instances.mkdir(parents=True, exist_ok=True)
    path = idle_job_instance_path(root, instance_id)
    if path.exists() or path.is_symlink():
        raise RuntimeError("Idle Job instance already exists")
    path.mkdir()
    durability = DurableIO()
    for parent in (instances, instances.parent, root):
        durability.sync_directory(parent, "idle_job_prepare")
    return path


def prepare_idle_job(
    root: Path,
    runtime_id: str,
    config: IdleJobConfig,
    resolved: tuple[int, ...],
    boot_id: str,
    *,
    observation_key: str,
    idle_since: float,
) -> PreparationOutcome:
    """Publish intent then ownership under admission after verifying no current owner."""
    preparation = None
    try:
        instance_id = uuid.uuid4().hex
        parent_pid = os.getpid()
        parent_start_ticks = process_start_time_ticks(parent_pid)
        if parent_start_ticks is None:
            raise RuntimeError("cannot establish Idle Job preparation identity")
        directory = _make_instance_directory(root, instance_id)
        owner = {
            "version": 2,
            "runtime_id": runtime_id,
            "boot_id": boot_id,
            "instance_id": instance_id,
            "phase": "prepared",
            "config_revision": config.revision,
            "gpu_ids": list(resolved),
            "parent_pid": parent_pid,
            "parent_start_ticks": parent_start_ticks,
            "created_at": utc_now(),
        }
        intent = {
            "version": 2,
            "runtime_id": runtime_id,
            "instance_id": instance_id,
            "command": list(command_argv(config.command)),
            "working_directory": str(Path(config.working_directory) if config.working_directory else root),
            "gpu_ids": list(resolved),
            "stop_timeout_seconds": config.stop_timeout_seconds,
            "parent_pid": parent_pid,
            "parent_start_ticks": parent_start_ticks,
            "boot_id": boot_id,
        }
        preparation = PreparedIdleJob(
            owner, intent, directory, observation_key, idle_since, time.monotonic() + PREPARATION_TIMEOUT_SECONDS
        )
        atomic_replace(directory / "intent.json", {"idle_job_intent": intent})
    except _EFFECT_ERRORS as exc:
        if preparation is not None:
            preparation.spawn_state = SpawnState.NOT_STARTED
        return PreparationOutcome(EffectStatus.FAILED, preparation, exc)

    try:
        write_idle_job_ownership(root, owner)
    except _EFFECT_ERRORS as exc:
        # A failed sync can leave the owner visible, but no helper was started.
        preparation.spawn_state = SpawnState.NOT_STARTED
        return PreparationOutcome(EffectStatus.UNCERTAIN, preparation, exc)
    preparation._published = True
    return PreparationOutcome(EffectStatus.SUCCEEDED, preparation)


def spawn_prepared_idle_job(preparation: PreparedIdleJob) -> SpawnOutcome:
    """Start one gated helper after releasing both Project locks and admission."""
    if not preparation._published or preparation.spawn_state is not SpawnState.PENDING:
        return SpawnOutcome(EffectStatus.REJECTED)
    preparation.spawn_state = SpawnState.UNKNOWN
    try:
        if time.monotonic() >= preparation.ready_until:
            raise RuntimeError("Idle Job preparation expired before spawn")
        controller, helper = create_idle_launch_permit()
    except _EFFECT_ERRORS as exc:
        preparation.spawn_state = SpawnState.NOT_STARTED
        return SpawnOutcome(EffectStatus.FAILED, exc)

    preparation.endpoint = controller
    intent = preparation.intent
    try:
        with helper:
            preparation.child = spawn_idle_job(
                preparation.directory,
                runtime_id=intent["runtime_id"],
                instance_id=intent["instance_id"],
                command=tuple(intent["command"]),
                working_directory=Path(intent["working_directory"]),
                gpu_ids=tuple(intent["gpu_ids"]),
                stop_timeout_seconds=intent["stop_timeout_seconds"],
                parent_pid=intent["parent_pid"],
                parent_start_ticks=intent["parent_start_ticks"],
                permit_socket=helper,
            )
        preparation.spawn_state = SpawnState.STARTED
    except IdleJobSpawnRevoked as exc:
        preparation.spawn_state = SpawnState.REVOKED
        return SpawnOutcome(EffectStatus.FAILED, exc)
    except IdleJobSpawnFailed as exc:
        preparation.spawn_state = SpawnState.NOT_STARTED
        return SpawnOutcome(EffectStatus.FAILED, exc)
    except _EFFECT_ERRORS as exc:
        # The spawn boundary could have started a helper before reporting failure.
        return SpawnOutcome(EffectStatus.UNCERTAIN, exc)
    finally:
        if preparation.spawn_state is not SpawnState.STARTED:
            preparation.close_permit()
    return SpawnOutcome(EffectStatus.SUCCEEDED)


def seal_unstarted_idle_job(preparation: PreparedIdleJob) -> bool:
    """Publish terminal evidence under admission for an unspawned or reaped helper."""
    if not preparation.can_seal(preparation.owner):
        return False
    if not preparation.intent_matches():
        return False
    for name in ("supervisor.json", "process.json"):
        try:
            (preparation.directory / name).lstat()
        except FileNotFoundError:
            continue
        return False
    exit_path = preparation.directory / "exit.json"
    try:
        exit_path.lstat()
    except FileNotFoundError:
        atomic_replace(
            exit_path,
            {
                "idle_job_exit": {
                    "version": 1,
                    "runtime_id": preparation.owner["runtime_id"],
                    "instance_id": preparation.owner["instance_id"],
                    "boot_id": preparation.owner["boot_id"],
                    "returncode": None,
                    "reason": "launch_failed",
                    "exited_at": utc_now(),
                }
            },
        )
    return True


def stop_idle_job(root: Path, runtime_id: str, owner: dict[str, Any] | None, reason: str) -> StopOutcome:
    """Publish a stop for the exact owner just observed under admission."""
    if owner is None:
        return StopOutcome(EffectStatus.SUCCEEDED, None)
    if owner["runtime_id"] != runtime_id:
        return StopOutcome(EffectStatus.REJECTED, owner)

    first_request = False
    try:
        directory = idle_job_instance_path(root, owner["instance_id"])
        already_stopping = owner["phase"] == "stopping"
        if already_stopping and read_stop_reason(directory) is not None:
            return StopOutcome(EffectStatus.SUCCEEDED, owner)
        if not already_stopping:
            try:
                (directory / "stop.json").lstat()
            except FileNotFoundError:
                first_request = True
            except OSError:
                # An unreadable marker cannot prove who initiated the stop.
                pass
    except _EFFECT_ERRORS as exc:
        return StopOutcome(EffectStatus.FAILED, owner, error=exc)

    try:
        request_idle_job_stop(directory, reason)
    except _EFFECT_ERRORS as exc:
        return StopOutcome(EffectStatus.UNCERTAIN, owner, error=exc)
    try:
        stopping = {**owner, "phase": "stopping"}
        write_idle_job_ownership(root, stopping)
    except _EFFECT_ERRORS as exc:
        return StopOutcome(EffectStatus.UNCERTAIN, owner, first_request, exc)
    return StopOutcome(EffectStatus.SUCCEEDED, stopping, first_request)


def release_idle_job(
    root: Path, owner: dict[str, Any], observation: IdleJobProcessObservation, *, exit_record: dict[str, Any]
) -> ReleaseOutcome:
    """Release an exact absent owner under admission after durable retry accounting."""
    if observation.presence != "absent" or any(exit_record.get(key) != owner[key] for key in INSTANCE_IDENTITY_FIELDS):
        return ReleaseOutcome(EffectStatus.REJECTED, owner)
    try:
        directory = idle_job_instance_path(root, owner["instance_id"])
        if observation.exit_record is None:
            atomic_replace(directory / "exit.json", {"idle_job_exit": exit_record})
    except _EFFECT_ERRORS as exc:
        return ReleaseOutcome(EffectStatus.FAILED, owner, exc)

    try:
        clear_idle_job_ownership(root, owner["instance_id"])
        current = read_idle_job_ownership(root)
    except _EFFECT_ERRORS as exc:
        return ReleaseOutcome(EffectStatus.UNCERTAIN, owner, exc)
    if current is not None:
        return ReleaseOutcome(EffectStatus.REJECTED, current)
    return ReleaseOutcome(EffectStatus.SUCCEEDED, None)


def _flat_instance_directory(path: Path) -> bool:
    """Accept only an instance directory containing regular files."""
    try:
        return stat.S_ISDIR(path.lstat().st_mode) and all(
            stat.S_ISREG(entry.lstat().st_mode) for entry in path.iterdir()
        )
    except OSError:
        return False


def _terminal_timestamp(path: Path, runtime_id: str) -> float | None:
    if not safe_instance_id(path.name) or not _flat_instance_directory(path):
        return None
    try:
        if not stat.S_ISREG((path / "exit.json").lstat().st_mode):
            return None
    except OSError:
        return None
    observation = observe_idle_job_process(path)
    terminal = observation.exit_record
    if observation.presence != "absent" or terminal is None:
        return None
    if terminal["runtime_id"] != runtime_id or terminal["instance_id"] != path.name:
        return None
    return utc_epoch(terminal["exited_at"])


def prune_terminal_idle_job_instances(root: Path, runtime_id: str) -> None:
    """Keep the newest five verified terminal instances after release, under caller-held admission."""
    idle_root = root / "idle-job"
    instances = idle_root / "instances"
    verified: list[tuple[float, Path]] = []
    try:
        if not stat.S_ISDIR(idle_root.lstat().st_mode) or not stat.S_ISDIR(instances.lstat().st_mode):
            return
        if read_idle_job_ownership(root) is not None:
            return
        for path in instances.iterdir():
            timestamp = _terminal_timestamp(path, runtime_id)
            if timestamp is not None:
                verified.append((timestamp, path))
    except _EFFECT_ERRORS:
        return

    verified.sort(key=lambda item: item[0])
    for _timestamp, path in verified[:-MAX_RETAINED_IDLE_JOB_INSTANCES]:
        if not _flat_instance_directory(path):
            continue
        try:
            shutil.rmtree(path)
        except OSError:
            continue
