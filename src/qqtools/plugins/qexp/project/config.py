"""Format-7 project configuration policies and Class A mount qualification (Rank 69 ``PROJECT_CONFIG``)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any, Final, Literal, TypeVar

from .. import kernel, storage
from ..storage import DurableStore, MountQualificationReport, MutationFence
from .format import FORMAT_VERSION
from .layout import MOUNT_QUALIFICATION_MAX_BYTES, PROJECT_CONFIG_MAX_BYTES, ProjectLayout, lexical_absolute_path
from .locks import LockSpec, ProjectLockManager

QualificationMode = Literal["two_endpoint", "single_host_simulation"]
LiveProgressMode = Literal["auto", "disabled"]

DEFAULT_PROGRESS_INTERVAL_SECONDS: Final[float] = 30.0
MIN_PROGRESS_INTERVAL_SECONDS: Final[float] = 1.0
FIXED_PROGRESS_PAYLOAD_BYTES: Final[int] = 8192
MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS: Final[float] = 1.0
MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS: Final[float] = 300.0

REQUIRED_CLASS_A_CHECKS: Final[frozenset[str]] = frozenset(
    {
        "atomic_link_excl",
        "fsync_durability_path",
        "flock_cross_endpoint_mutex",
        "flock_handoff_visibility",
        "class_a_exclusive_isolation",
    }
)

_DEFAULT_UTC: Final = "1970-01-01T00:00:00Z"
_QUALIFICATION_MODES: Final = frozenset({"two_endpoint", "single_host_simulation"})
_PROGRESS_MODES: Final = frozenset({"auto", "disabled"})
_FIELD_ENCODERS: Final = {"report_digest": lambda value: value.value, "endpoints": list, "checks": dict}
_LOCK_ERROR_CODE: Final = "project_config_lock_unavailable"
_T = TypeVar("_T")


class SharedProjectConfigLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/config.py``."""

    PROJECT_CONFIG = 69


def _require(condition: bool, code: str, message: str, *, fail_closed: bool = False) -> None:
    if not condition:
        raise (kernel.FailClosedError if fail_closed else kernel.ValidationError)(code, message)


def _check_header(schema_format: object, timestamp: object, field_name: str) -> None:
    fmt = kernel.require_strict_int(schema_format, "schema_format")
    _require(
        fmt == FORMAT_VERSION,
        "unsupported_project_format",
        f"Need Format-{FORMAT_VERSION}, got {fmt!r}.",
        fail_closed=True,
    )
    _require(kernel.is_valid_utc_timestamp(timestamp), "invalid_utc_timestamp", f"Bad {field_name}: {timestamp!r}.")


def _normalize_checks(raw: object) -> tuple[tuple[str, bool], ...]:
    _require(isinstance(raw, Mapping) or type(raw) is tuple, "invalid_checks", "checks must be Mapping or tuple.")
    seen: set[str] = set()
    normalized: list[tuple[str, bool]] = []
    for entry in raw.items() if isinstance(raw, Mapping) else raw:  # type: ignore[union-attr]
        _require(type(entry) is tuple and len(entry) == 2, "invalid_checks", f"Malformed check entry: {entry!r}.")
        try:
            name = storage.require_strict_str(entry[0], field_name="check_name", non_empty=True, max_bytes=128)
        except storage.StrictJsonError as exc:
            raise kernel.ValidationError("invalid_checks", str(exc)) from exc
        _require(name not in seen, "invalid_checks", f"Duplicate check name: {name!r}.")
        seen.add(name)
        normalized.append((name, kernel.require_strict_bool(entry[1], f"checks[{name}]")))
    return tuple(sorted(normalized))


def _class_a_evidence_errors(
    qualification_mode: str, endpoints: tuple[str, ...], checks: tuple[tuple[str, bool], ...]
) -> list[str]:
    names = {name for name, _ in checks}
    errors: list[str] = []
    if qualification_mode != "two_endpoint":
        errors.append(f"unsupported qualification_mode {qualification_mode!r}")
    if len(set(endpoints)) < 2:
        errors.append("two distinct endpoints are required")
    for label, bad in (
        ("missing required checks", sorted(REQUIRED_CLASS_A_CHECKS - names)),
        ("unknown checks", sorted(names - REQUIRED_CLASS_A_CHECKS)),
        ("failed checks", sorted(name for name, passed in checks if not passed)),
    ):
        if bad:
            errors.append(f"{label}: {bad}")
    return errors


class _JsonRecordMixin:
    def to_dict(self) -> dict[str, object]:
        return {
            field.name: _FIELD_ENCODERS.get(field.name, lambda value: value)(getattr(self, field.name))
            for field in fields(self)  # type: ignore[arg-type]
        }

    @classmethod
    def _decode(cls: type[_T], data: object) -> Mapping[str, Any]:
        expected = {field.name for field in fields(cls)}  # type: ignore[arg-type]
        try:
            return storage.require_mapping_exact_keys(data, expected, record_type=cls.__name__)
        except storage.StrictJsonError as exc:
            raise kernel.FailClosedError("corrupt_project_config", str(exc)) from exc

    @classmethod
    def from_dict(cls: type[_T], data: object) -> _T:
        return cls(**cls._decode(data))  # type: ignore[attr-defined]


@dataclass(frozen=True, slots=True)
class LaunchHandoffPolicy(_JsonRecordMixin):
    """Validated Format-7 ``project/launch-handoff-policy.json`` policy."""

    handoff_timeout_seconds: float = 30.0
    max_handoff_timeout_seconds: float = 300.0
    updated_at: str = _DEFAULT_UTC
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        _check_header(self.schema_format, self.updated_at, "updated_at")
        timeout = kernel.require_finite_float(self.handoff_timeout_seconds, "handoff_timeout_seconds")
        max_timeout = kernel.require_finite_float(self.max_handoff_timeout_seconds, "max_handoff_timeout_seconds")
        _require(
            MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS <= max_timeout <= MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS,
            "invalid_handoff_policy",
            f"max_handoff_timeout_seconds must be within [{MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS:g}, {MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS:g}], got {max_timeout}.",
        )
        _require(
            MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS <= timeout <= max_timeout,
            "invalid_handoff_policy",
            f"Invalid bounds: {timeout} not in [{MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS:g}, {max_timeout:g}].",
        )
        object.__setattr__(self, "handoff_timeout_seconds", timeout)
        object.__setattr__(self, "max_handoff_timeout_seconds", max_timeout)


@dataclass(frozen=True, slots=True)
class ProgressPolicy(_JsonRecordMixin):
    """Validated Format-7 ``project/progress-policy.json`` policy."""

    enabled: bool = True
    sample_interval_seconds: float = DEFAULT_PROGRESS_INTERVAL_SECONDS
    max_payload_bytes: int = FIXED_PROGRESS_PAYLOAD_BYTES
    live_progress_mode: LiveProgressMode = "auto"
    updated_at: str = _DEFAULT_UTC
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        _check_header(self.schema_format, self.updated_at, "updated_at")
        kernel.require_strict_bool(self.enabled, "enabled")
        interval = kernel.require_finite_float(self.sample_interval_seconds, "sample_interval_seconds")
        _require(
            interval >= MIN_PROGRESS_INTERVAL_SECONDS,
            "invalid_progress_policy",
            f"sample_interval_seconds must be >= {MIN_PROGRESS_INTERVAL_SECONDS:g}, got {interval}.",
        )
        kernel.require_strict_int(self.max_payload_bytes, "max_payload_bytes", min_value=256, max_value=16 * 1024)
        mode = self.live_progress_mode
        _require(type(mode) is str and mode in _PROGRESS_MODES, "invalid_progress_policy", f"Unknown mode: {mode!r}.")
        object.__setattr__(self, "sample_interval_seconds", interval)


@dataclass(frozen=True, slots=True)
class MountQualificationRecord(_JsonRecordMixin):
    """Validated Format-7 ``project/mount-qualification.json`` Class A certificate."""

    qualified: bool
    qualification_mode: QualificationMode
    class_a_qualified: bool
    canonical_shared_root: str
    qualified_at: str
    endpoints: tuple[str, ...]
    report_digest: kernel.Digest
    checks: tuple[tuple[str, bool], ...] | Mapping[str, bool]
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        _check_header(self.schema_format, self.qualified_at, "qualified_at")
        kernel.require_strict_bool(self.qualified, "qualified")
        kernel.require_strict_bool(self.class_a_qualified, "class_a_qualified")
        mode, root, endpoints = self.qualification_mode, self.canonical_shared_root, self.endpoints
        _require(
            type(mode) is str and mode in _QUALIFICATION_MODES, "invalid_qualification_mode", f"Bad mode: {mode!r}."
        )
        normalized_root = os.fspath(lexical_absolute_path(root)) if type(root) is str and root.startswith("/") else None
        _require(normalized_root == root, "invalid_shared_root", f"Must be normalized abs path: {root!r}.")
        valid_eps = type(endpoints) is tuple and all(type(e) is str and e and "\x00" not in e for e in endpoints)
        _require(valid_eps, "invalid_endpoints", "endpoints must be a tuple of non-empty strings.")
        _require(type(self.report_digest) is kernel.Digest, "invalid_report_digest", "Expected kernel.Digest.")
        checks = _normalize_checks(self.checks)
        object.__setattr__(self, "checks", checks)
        if self.qualified or self.class_a_qualified:
            errors = _class_a_evidence_errors(mode, endpoints, checks)
            if self.qualified and not self.class_a_qualified:
                errors.append("qualified=True requires class_a_qualified=True")
            _require(not errors, "invalid_qualification_record", f"Contradictory record: {'; '.join(errors)}.")

    @classmethod
    def from_dict(cls, data: object) -> MountQualificationRecord:
        mapping = cls._decode(data)
        endpoints, digest, checks = mapping["endpoints"], mapping["report_digest"], mapping["checks"]
        valid = type(endpoints) is list and all(type(item) is str for item in endpoints)
        valid = valid and type(digest) is str and type(checks) is dict
        _require(valid, "corrupt_project_config", "Bad endpoints, report_digest, or checks.", fail_closed=True)
        return cls(**{**mapping, "endpoints": tuple(endpoints), "report_digest": kernel.Digest(digest)})

    @classmethod
    def from_report(
        cls,
        report: MountQualificationReport,
        *,
        qualified_at: datetime | str | None = None,
        canonical_shared_root: str | Path | None = None,
    ) -> MountQualificationRecord:
        """Build a record bound strictly to ``report.target_root`` without elevating weak runs."""
        report_root = lexical_absolute_path(report.target_root)
        if canonical_shared_root is not None:
            requested = lexical_absolute_path(canonical_shared_root)
            _require(
                requested == report_root,
                "qualification_root_mismatch",
                f"canonical_shared_root {os.fspath(requested)!r} != report.target_root {os.fspath(report_root)!r}.",
            )
        timestamp = (
            qualified_at
            if isinstance(qualified_at, str)
            else kernel.format_utc_seconds(qualified_at or datetime.now(timezone.utc))
        )
        checks = tuple((check.name, check.passed) for check in report.checks)
        endpoints = (report.endpoint_a_host, report.endpoint_b_host)
        mode: QualificationMode = "single_host_simulation" if report.single_host_simulation else "two_endpoint"
        qualified = bool(
            report.class_a_qualified
            and not report.failure_reasons
            and not _class_a_evidence_errors(mode, endpoints, checks)
        )
        digest = kernel.Digest(storage.canonical_json_digest(asdict(report)))
        return cls(
            qualified, mode, report.class_a_qualified, os.fspath(report_root), timestamp, endpoints, digest, checks
        )


_SPECS: Final[dict[str, tuple[str, int, type[Any]]]] = {
    "launch_handoff_policy": ("launch_handoff_policy_file", PROJECT_CONFIG_MAX_BYTES, LaunchHandoffPolicy),
    "progress_policy": ("progress_policy_file", PROJECT_CONFIG_MAX_BYTES, ProgressPolicy),
    "mount_qualification": ("mount_qualification_file", MOUNT_QUALIFICATION_MAX_BYTES, MountQualificationRecord),
}


class ProjectConfigStore:
    """Rank-69 (``PROJECT_CONFIG``) store for Format-7 project policies and mount qualification."""

    def __init__(
        self, layout: ProjectLayout | Path, *, storage: DurableStore, locks: ProjectLockManager | None = None
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)

    @contextmanager
    def _locked(self, kind: str, *, write: bool, create: bool | None = None) -> Iterator[bool]:
        held_paths = {key.canonical_path for key, _ in self._locks.held_locks() if key.domain == "shared"}
        schema_key = self._locks.schema_key()
        config_key = self._locks.project_config_key()
        effective_create = write if create is None else create
        if config_key.canonical_path in held_paths:
            self._locks.assert_held(schema_key, min_mode="shared")
            if write:
                self._locks.assert_held(config_key, min_mode="exclusive")
            specs: tuple[LockSpec, ...] = ()
        elif schema_key.canonical_path in held_paths:
            specs = (LockSpec(config_key, mode="exclusive" if write else "shared", create=effective_create),)
        else:
            specs = (
                LockSpec(schema_key, mode="shared", create=False),
                LockSpec(config_key, mode="exclusive" if write else "shared", create=effective_create),
            )
        with self._locks.acquire_specs(specs) as acqs:
            missed = [acq for acq in acqs if not acq.acquired]
            ok = not missed or (not write and all(acq.is_missing for acq in missed))
            _require(ok, _LOCK_ERROR_CODE, f"Failed to acquire lock for {kind}.", fail_closed=True)
            yield not missed

    def _read_unlocked(self, kind: str, default: _T) -> _T:
        attr, limit, record_cls = _SPECS[kind]
        try:
            raw = self._storage.read_json_limited(getattr(self._layout, attr), max_bytes=limit, record_type=kind)
        except FileNotFoundError:
            return default
        return record_cls.from_dict(raw)

    def _read(self, kind: str, default: _T) -> _T:
        attr, _, _ = _SPECS[kind]
        with self._locked(kind, write=False) as acquired:
            if not acquired:
                _require(
                    not getattr(self._layout, attr).exists() and not self._layout.schema_version_file.exists(),
                    _LOCK_ERROR_CODE,
                    f"Missing lock file for {kind} on initialized project or existing policy file.",
                    fail_closed=True,
                )
                return default
            return self._read_unlocked(kind, default)

    def _write(self, kind: str, value: _T, mutation_fence: MutationFence | None) -> _T:
        attr, limit, record_cls = _SPECS[kind]
        _require(type(value) is record_cls, "invalid_project_config", f"Expected {record_cls.__name__}.")
        with storage.fenced_mutations(mutation_fence), self._locked(kind, write=True):
            self._storage.atomic_replace_json(
                getattr(self._layout, attr),
                value.to_dict(),  # type: ignore[attr-defined]
                max_bytes=limit,
            )
        return value

    def read_launch_handoff_policy(self) -> LaunchHandoffPolicy:
        return self._read("launch_handoff_policy", LaunchHandoffPolicy())

    def save_launch_handoff_policy(
        self, policy: LaunchHandoffPolicy, *, mutation_fence: MutationFence | None = None
    ) -> LaunchHandoffPolicy:
        return self._write("launch_handoff_policy", policy, mutation_fence)

    def update_launch_handoff_policy(
        self,
        updater: Callable[[LaunchHandoffPolicy], LaunchHandoffPolicy],
        *,
        mutation_fence: MutationFence | None = None,
    ) -> tuple[LaunchHandoffPolicy, LaunchHandoffPolicy]:
        create_lock = not (
            self._layout.schema_version_file.exists() or self._layout.launch_handoff_policy_file.exists()
        )
        with (
            storage.fenced_mutations(mutation_fence),
            self._locked("launch_handoff_policy", write=True, create=create_lock),
        ):
            current = self._read_unlocked("launch_handoff_policy", LaunchHandoffPolicy())
            updated = updater(current)
            _require(
                type(updated) is LaunchHandoffPolicy,
                "invalid_project_config",
                "Expected LaunchHandoffPolicy.",
            )
            self._storage.atomic_replace_json(
                self._layout.launch_handoff_policy_file,
                updated.to_dict(),
                max_bytes=PROJECT_CONFIG_MAX_BYTES,
            )
            return current, updated

    def read_progress_policy(self) -> ProgressPolicy:
        return self._read("progress_policy", ProgressPolicy())

    def save_progress_policy(
        self, policy: ProgressPolicy, *, mutation_fence: MutationFence | None = None
    ) -> ProgressPolicy:
        _require(type(policy) is ProgressPolicy, "invalid_project_config", "Expected ProgressPolicy.")
        _require(
            policy.max_payload_bytes == FIXED_PROGRESS_PAYLOAD_BYTES,
            "unsupported_progress_payload_limit",
            f"Format-7 fixes progress payload limit at {FIXED_PROGRESS_PAYLOAD_BYTES} bytes, "
            f"got {policy.max_payload_bytes}.",
        )
        return self._write("progress_policy", policy, mutation_fence)

    def read_mount_qualification(self) -> MountQualificationRecord | None:
        return self._read("mount_qualification", None)

    def write_mount_qualification(
        self, record: MountQualificationRecord, *, mutation_fence: MutationFence | None = None
    ) -> MountQualificationRecord:
        return self._write("mount_qualification", record, mutation_fence)

    def require_multiwriter_qualified(self) -> MountQualificationRecord:
        """Fail-closed gate rejecting missing, simulated, incomplete, failed, or mismatched-root certificates."""
        record = self.read_mount_qualification()
        expected_root = os.fspath(self._layout.shared_root)
        _require(
            record is not None, "mount_unqualified", f"Missing certificate at {expected_root!r}.", fail_closed=True
        )
        assert record is not None
        checks: tuple[tuple[str, bool], ...] = record.checks  # type: ignore[assignment]
        errors = _class_a_evidence_errors(record.qualification_mode, record.endpoints, checks)
        if not record.qualified or not record.class_a_qualified:
            errors.append("mount is not Class A qualified")
        if record.canonical_shared_root != expected_root:
            errors.append(f"canonical_shared_root {record.canonical_shared_root!r} != {expected_root!r}")
        _require(not errors, "mount_unqualified", f"Unqualified mount: {'; '.join(errors)}.", fail_closed=True)
        return record


__all__ = (
    "DEFAULT_PROGRESS_INTERVAL_SECONDS",
    "FIXED_PROGRESS_PAYLOAD_BYTES",
    "MIN_PROGRESS_INTERVAL_SECONDS",
    "REQUIRED_CLASS_A_CHECKS",
    "LaunchHandoffPolicy",
    "LiveProgressMode",
    "MountQualificationRecord",
    "ProgressPolicy",
    "ProjectConfigStore",
    "QualificationMode",
    "SharedProjectConfigLockRank",
)
