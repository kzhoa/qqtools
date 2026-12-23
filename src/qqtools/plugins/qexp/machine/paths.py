"""Machine runtime paths, volume qualification, and ``IdleInstanceId`` for ``qexp.machine``.

Lock-rank ``IntEnum`` constants are declared exclusively in their owning modules
(``lifecycle.py``, ``config.py``, ``registry.py``, ``capacity.py``, etc.), never here.
"""

from __future__ import annotations

import os
import posixpath
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from ..kernel import AcquisitionId, AttemptId, ProjectId, ValidationError
from ..storage import MountClassification, ensure_directory, os_env
from .errors import MachineReasonCode, MachineVolumeError

MACHINE_SCHEMA_VERSION: Final[int] = 2
MACHINE_RUNTIME_ROOT_ENV: Final[str] = "QEXP_MACHINE_RUNTIME_ROOT"
DEFAULT_MACHINE_RUNTIME_ROOT: Final[str] = "~/.qqtools/qexp-machine"

_IDLE_INSTANCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\Z", re.ASCII)


@dataclass(frozen=True, slots=True)
class IdleInstanceId:
    """L1 ``machine/`` strong identifier for Idle Job instances.

    Strictly distinct from ``kernel.InstanceId`` (which identifies Agent daemons).
    """

    value: str

    def __post_init__(self) -> None:
        if type(self.value) is not str or _IDLE_INSTANCE_ID_RE.fullmatch(self.value) is None:
            raise ValidationError(
                "invalid_idle_instance_id",
                f"IdleInstanceId must match 1..64 chars [a-z0-9][a-z0-9_-]*: {self.value!r}.",
            )


def _expand_user_with_env(raw: str, env: Mapping[str, str] | None) -> str:
    if raw == "~" or raw.startswith("~/"):
        if env is not None and "HOME" in env:
            home = env["HOME"]
            if not home or "\x00" in home:
                raise MachineVolumeError(
                    MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.value,
                    "HOME environment variable is invalid for expanding machine runtime root.",
                    reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
                )
            if raw == "~":
                return home
            return posixpath.join(home, raw[2:])
        return os.path.expanduser(raw)
    if raw.startswith("~"):
        return os.path.expanduser(raw)
    return raw


def _lexical_absolute_path(raw: Path | str, *, env: Mapping[str, str] | None = None) -> Path:
    if isinstance(raw, Path):
        text = os.fspath(raw)
    elif type(raw) is str:
        text = raw
    else:
        raise MachineVolumeError(
            MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.value,
            f"Machine runtime root must be Path or str, got {type(raw).__name__}.",
            reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
        )
    if not text or "\x00" in text:
        raise MachineVolumeError(
            MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.value,
            f"Machine runtime root must be a non-empty path without NUL bytes: {text!r}.",
            reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
        )
    expanded = _expand_user_with_env(text, env)
    if not expanded or "\x00" in expanded:
        raise MachineVolumeError(
            MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.value,
            f"Expanded machine runtime root is invalid: {expanded!r}.",
            reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
        )
    joined = expanded if posixpath.isabs(expanded) else posixpath.join(os.getcwd(), expanded)
    normalized = posixpath.normpath(joined)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    return Path(normalized)


def _reject_symlink_or_nondir_ancestors(root: Path) -> None:
    parts = [part for part in os.fspath(root).split("/") if part]
    current = Path("/")
    for part in parts:
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            # Remaining suffix does not exist yet (valid for fresh roots under read-only mode).
            return
        except OSError as exc:
            raise MachineVolumeError(
                MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.value,
                f"Failed to lstat machine runtime path component {current}: {exc}",
                reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
                details={"path": os.fspath(current), "errno": exc.errno},
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise MachineVolumeError(
                "symlink_rejected",
                f"Machine runtime root rejects symlink component: {current}",
                reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
                details={"path": os.fspath(current)},
            )
        if not stat.S_ISDIR(st.st_mode):
            raise MachineVolumeError(
                "not_a_directory",
                f"Machine runtime root component is not a directory: {current}",
                reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
                details={"path": os.fspath(current)},
            )


def _reject_qexp_project_root(root: Path) -> None:
    if ".qexp" in root.parts:
        raise MachineVolumeError(
            "qexp_root_rejected",
            f"Machine runtime root must never be or reside under a .qexp directory: {root}",
            reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
            details={"path": os.fspath(root)},
        )
    marker = root / "schema" / "version.json"
    try:
        os.lstat(marker)
    except FileNotFoundError:
        return
    except NotADirectoryError:
        return
    except OSError as exc:
        raise MachineVolumeError(
            "qexp_marker_unreadable",
            f"Failed to inspect potential project schema marker {marker}: {exc}",
            reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
            details={"path": os.fspath(marker), "errno": exc.errno},
        ) from exc
    raise MachineVolumeError(
        "qexp_root_rejected",
        f"Machine runtime root must not contain project marker schema/version.json: {root}",
        reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
        details={"path": os.fspath(root)},
    )


def verify_local_persistent_volume(
    root: Path,
    *,
    allow_volatile_for_test: bool = False,
    mountinfo_text: str | None = None,
) -> MountClassification:
    """Verify ``root`` is not a ``.qexp``/symlink path and resides on local persistent storage."""
    normalized = _lexical_absolute_path(root)
    _reject_qexp_project_root(normalized)
    _reject_symlink_or_nondir_ancestors(normalized)

    classification = os_env.classify_filesystem_mount(normalized, mountinfo_text=mountinfo_text)
    if classification.locality == "local_persistent":
        return classification
    if classification.locality == "local_volatile":
        if allow_volatile_for_test:
            return classification
        raise MachineVolumeError(
            MachineReasonCode.VOLUME_VOLATILE.value,
            (
                f"Machine runtime root {normalized} is on volatile filesystem "
                f"{classification.fstype!r} at {classification.mount_point!r}."
            ),
            reason=MachineReasonCode.VOLUME_VOLATILE.to_reason_ref(),
            details={
                "path": os.fspath(normalized),
                "fstype": classification.fstype,
                "mount_point": classification.mount_point,
                "locality": classification.locality,
            },
        )
    raise MachineVolumeError(
        MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.value,
        (
            f"Machine runtime root {normalized} requires a local_persistent filesystem, "
            f"got {classification.locality} (fstype={classification.fstype!r}, "
            f"mount_point={classification.mount_point!r})."
        ),
        reason=MachineReasonCode.VOLUME_SHARED_OR_UNKNOWN.to_reason_ref(),
        details={
            "path": os.fspath(normalized),
            "fstype": classification.fstype,
            "mount_point": classification.mount_point,
            "locality": classification.locality,
        },
    )


def _require_idle_instance_id(idle_instance_id: IdleInstanceId) -> IdleInstanceId:
    if type(idle_instance_id) is not IdleInstanceId:
        raise ValidationError(
            "invalid_idle_instance_id",
            f"Expected IdleInstanceId, got {type(idle_instance_id).__name__}.",
        )
    return idle_instance_id


def _require_project_id(project_id: ProjectId) -> ProjectId:
    if type(project_id) is not ProjectId:
        raise ValidationError("invalid_project_id", f"Expected ProjectId, got {type(project_id).__name__}.")
    return project_id


def _require_attempt_id(attempt_id: AttemptId) -> AttemptId:
    if type(attempt_id) is not AttemptId:
        raise ValidationError("invalid_attempt_id", f"Expected AttemptId, got {type(attempt_id).__name__}.")
    return attempt_id


def _require_acquisition_id(acquisition_id: AcquisitionId) -> AcquisitionId:
    if type(acquisition_id) is not AcquisitionId:
        raise ValidationError(
            "invalid_acquisition_id",
            f"Expected AcquisitionId, got {type(acquisition_id).__name__}.",
        )
    return acquisition_id


@dataclass(frozen=True, slots=True)
class MachinePaths:
    """Canonical path layout for ``<MachineRuntime>`` with zero shared ``.qexp`` paths."""

    root: Path
    allow_volatile_for_test: bool = field(default=False, repr=False, compare=False, kw_only=True)
    mountinfo_text: str | None = field(default=None, repr=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise TypeError(f"MachinePaths.root must be a Path, got {type(self.root).__name__}")
        raw = os.fspath(self.root)
        if not raw or "\x00" in raw or not posixpath.isabs(raw):
            raise ValidationError("invalid_machine_root", f"MachinePaths.root must be an absolute path: {raw!r}.")
        if type(self.allow_volatile_for_test) is not bool:
            raise ValidationError(
                "invalid_machine_root",
                f"allow_volatile_for_test must be bool, got {type(self.allow_volatile_for_test).__name__}.",
            )
        if self.mountinfo_text is not None and type(self.mountinfo_text) is not str:
            raise ValidationError(
                "invalid_machine_root",
                f"mountinfo_text must be str or None, got {type(self.mountinfo_text).__name__}.",
            )
        normalized = posixpath.normpath(raw)
        if normalized.startswith("//"):
            normalized = "/" + normalized.lstrip("/")
        normalized_path = Path(normalized)
        verify_local_persistent_volume(
            normalized_path,
            allow_volatile_for_test=self.allow_volatile_for_test,
            mountinfo_text=self.mountinfo_text,
        )
        if normalized != raw:
            object.__setattr__(self, "root", normalized_path)

    @classmethod
    def resolve(
        cls,
        root: Path | str | None = None,
        *,
        env: Mapping[str, str] | None = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> MachinePaths:
        """Resolve and volume-qualify ``<MachineRuntime>`` without creating any files or dirs."""
        env_map: Mapping[str, str] = os.environ if env is None else env
        if root is None:
            env_value = env_map.get(MACHINE_RUNTIME_ROOT_ENV)
            raw_root: Path | str = (
                env_value if isinstance(env_value, str) and env_value.strip() else DEFAULT_MACHINE_RUNTIME_ROOT
            )
        else:
            raw_root = root
        normalized = _lexical_absolute_path(raw_root, env=env_map)
        return cls(
            root=normalized,
            allow_volatile_for_test=allow_volatile_for_test,
            mountinfo_text=mountinfo_text,
        )

    @property
    def identity_file(self) -> Path:
        return self.root / "identity.json"

    @property
    def current_generation_file(self) -> Path:
        return self.root / "current-generation.json"

    @property
    def replacement_transaction_file(self) -> Path:
        return self.root / "replacement-transaction.json"

    @property
    def config_file(self) -> Path:
        return self.root / "config.json"

    @property
    def gpu_policy_file(self) -> Path:
        return self.root / "gpu-policy.json"

    @property
    def cpu_policy_file(self) -> Path:
        return self.root / "cpu-policy.json"

    @property
    def projects_registry_file(self) -> Path:
        return self.root / "projects-registry.json"

    @property
    def locks_dir(self) -> Path:
        return self.root / "locks"

    @property
    def scheduler_lock(self) -> Path:
        return self.locks_dir / "scheduler.lock"

    @property
    def agent_lifecycle_lock(self) -> Path:
        return self.locks_dir / "agent_lifecycle.lock"

    @property
    def config_lock(self) -> Path:
        return self.locks_dir / "config.lock"

    @property
    def registry_lock(self) -> Path:
        return self.locks_dir / "registry.lock"

    @property
    def local_admission_lock(self) -> Path:
        return self.locks_dir / "local_admission.lock"

    @property
    def maintenance_local_eligibility_lock(self) -> Path:
        return self.locks_dir / "maintenance-local-eligibility.lock"

    def launch_lock(self, project_id: ProjectId, attempt_id: AttemptId) -> Path:
        pid = _require_project_id(project_id)
        aid = _require_attempt_id(attempt_id)
        return self.locks_dir / f"launch-{pid.value}-{aid.value}.lock"

    def attempt_control_lock(self, project_id: ProjectId, attempt_id: AttemptId) -> Path:
        pid = _require_project_id(project_id)
        aid = _require_attempt_id(attempt_id)
        return self.locks_dir / f"attempt-control-{pid.value}-{aid.value}.lock"

    @property
    def isolation_dir(self) -> Path:
        return self.root / "isolation"

    @property
    def isolation_epoch_file(self) -> Path:
        return self.isolation_dir / "epoch.json"

    @property
    def responsibilities_dir(self) -> Path:
        return self.root / "responsibilities"

    def responsibility_file(self, acquisition_id: AcquisitionId) -> Path:
        aid = _require_acquisition_id(acquisition_id)
        return self.responsibilities_dir / f"{aid.value}.json"

    @property
    def project_recovery_dir(self) -> Path:
        return self.root / "project-recovery"

    @property
    def preemptible_lease_file(self) -> Path:
        return self.root / "preemptible-lease.json"

    @property
    def idle_job_dir(self) -> Path:
        return self.root / "idle-job"

    @property
    def idle_job_config_file(self) -> Path:
        return self.idle_job_dir / "config.json"

    @property
    def idle_job_status_file(self) -> Path:
        return self.idle_job_dir / "status.json"

    @property
    def idle_job_instances_dir(self) -> Path:
        return self.idle_job_dir / "instances"

    def idle_job_instance_dir(self, idle_instance_id: IdleInstanceId) -> Path:
        iid = _require_idle_instance_id(idle_instance_id)
        return self.idle_job_instances_dir / iid.value

    def idle_job_exit_receipt_file(self, idle_instance_id: IdleInstanceId) -> Path:
        return self.idle_job_instance_dir(idle_instance_id) / "exit-receipt.json"

    @property
    def evidence_dir(self) -> Path:
        return self.root / "evidence"

    def attempt_evidence_dir(self, project_id: ProjectId, attempt_id: AttemptId) -> Path:
        pid = _require_project_id(project_id)
        aid = _require_attempt_id(attempt_id)
        return self.evidence_dir / pid.value / aid.value

    @property
    def agent_dir(self) -> Path:
        return self.root / "agent"

    @property
    def agent_lifecycle_file(self) -> Path:
        return self.agent_dir / "lifecycle.json"

    @property
    def diagnostics_dir(self) -> Path:
        return self.root / "diagnostics"

    @property
    def diagnostics_instance_file(self) -> Path:
        return self.diagnostics_dir / "instance.json"

    @property
    def diagnostics_health_file(self) -> Path:
        return self.diagnostics_dir / "control-plane-health.json"

    @property
    def diagnostics_faults_file(self) -> Path:
        return self.diagnostics_dir / "faults.json"

    @property
    def notifications_dir(self) -> Path:
        return self.root / "notifications"

    @property
    def archives_dir(self) -> Path:
        return self.root / "archives"

    def ensure_layout(self) -> None:
        """Create required ``<MachineRuntime>`` directories (fails closed under ``read_only_guard``)."""
        ensure_directory(self.root, mode=0o755)
        for directory in (
            self.locks_dir,
            self.isolation_dir,
            self.responsibilities_dir,
            self.project_recovery_dir,
            self.project_recovery_dir / "ops",
            self.project_recovery_dir / "receipts",
            self.idle_job_dir,
            self.idle_job_instances_dir,
            self.evidence_dir,
            self.agent_dir,
            self.diagnostics_dir,
            self.archives_dir,
        ):
            ensure_directory(directory, mode=0o755)
        ensure_directory(self.notifications_dir, mode=0o700, private=True)


__all__ = (
    "DEFAULT_MACHINE_RUNTIME_ROOT",
    "MACHINE_RUNTIME_ROOT_ENV",
    "MACHINE_SCHEMA_VERSION",
    "IdleInstanceId",
    "MachinePaths",
    "verify_local_persistent_volume",
)
