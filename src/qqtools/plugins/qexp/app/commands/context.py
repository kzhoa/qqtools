"""Project resolution, saved CLI context, ``@last`` pointer, and unified target resolver."""

from __future__ import annotations

import os
import posixpath
import shlex
import stat
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Final, Literal

from ...kernel import FailClosedError, GroupName, MachineName, ProjectId, TaskId, ValidationError, format_utc_seconds
from ...machine.config import MachineConfigStore
from ...machine.errors import MachineError
from ...machine.paths import DEFAULT_MACHINE_RUNTIME_ROOT, MachinePaths
from ...machine.registry import ProjectBinding, ProjectRegistry, RegistrySnapshot, validate_canonical_shared_root
from ...project.format import FORMAT_VERSION, read_project_identity, validate_project_schema
from ...project.layout import ProjectLayout, lexical_absolute_path, validate_no_symlink_components
from ...projections.coverage import CoverageState
from ...projections.observation import ObservationQueryStore, ObservationRow
from ...storage import (
    DurableStore,
    InvalidFileTypeError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
    require_mapping_exact_keys,
    require_strict_int,
    require_strict_str,
)
from ..formatting import encode_display_text
from ..project_path import resolve_project_path
from .models import (
    AmbiguousTargetError,
    LastPointerRecord,
    OperationalError,
    ProjectResolution,
    ProjectSource,
    RemediationStep,
    SavedContextRecord,
    TargetCandidate,
    TargetResolution,
    UsageError,
)

SAVED_CONTEXT_MAX_BYTES: Final[int] = 4_096
LAST_POINTER_MAX_BYTES: Final[int] = 4_096
SHARED_ROOT_ENV: Final[str] = "QEXP_SHARED_ROOT"
PHASE_HANDLES: Final[frozenset[str]] = frozenset({"@queued", "@running", "@blocked", "@failed", "@active"})
_DEFAULT_CANDIDATE_LIMIT: Final[int] = 20
_DEFAULT_SCAN_LIMIT: Final[int] = 100
_MAX_ANCESTOR_DEPTH: Final[int] = 4_096
_SAVED_CONTEXT_KEYS: Final[frozenset[str]] = frozenset({"schema_version", "shared_root", "project_id", "updated_at"})
_LAST_POINTER_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "project_id", "task_id", "group_name", "updated_at"}
)
_GLOB_CHARS: Final[frozenset[str]] = frozenset({"*", "?", "["})
_READ_ERRORS = (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, OSError)


def _disp(value: object) -> str:
    return encode_display_text(str(value))


def _utc_now() -> str:
    return format_utc_seconds(datetime.now(timezone.utc))


def _expand_home(raw: str, env: Mapping[str, str] | None = None) -> str:
    """Expand ``~`` / ``~/...`` using ``env["HOME"]`` when provided, else ``os.path.expanduser``."""
    if env is not None and (raw == "~" or raw.startswith("~/")):
        home = env.get("HOME")
        if home:
            return home if raw == "~" else f"{home.rstrip('/')}/{raw[2:]}"
    return os.path.expanduser(raw)


def _runtime_path(runtime_root: Path | str, *, env: Mapping[str, str] | None = None) -> Path:
    return lexical_absolute_path(_expand_home(os.fspath(runtime_root), env))


def _cwd_path(invocation_cwd: Path | str | None) -> Path:
    return lexical_absolute_path(os.getcwd()) if invocation_cwd is None else lexical_absolute_path(invocation_cwd)


def _read_local_json(
    target: Path,
    *,
    store: DurableStore,
    max_bytes: int,
    record_type: str,
    expected_keys: frozenset[str],
    error_code: str,
    remediation: tuple[RemediationStep, ...] = (),
) -> Mapping[str, Any] | None:
    try:
        raw = store.read_json_limited(target, max_bytes=max_bytes, record_type=record_type)
        return require_mapping_exact_keys(raw, expected_keys, record_type=record_type)
    except FileNotFoundError:
        return None
    except _READ_ERRORS as exc:
        raise OperationalError(
            f"Local {record_type} at {_disp(target)} is invalid: {_disp(exc)}", code=error_code, remediation=remediation
        ) from exc


def cli_project_path(
    value: str | Path, *, invocation_cwd: Path, env: Mapping[str, str] | None = None, allow_parent: bool = False
) -> Path:
    raw = _expand_home(os.fspath(value), env)
    if not raw or "\x00" in raw:
        raise UsageError("Project path must be non-empty without NUL bytes.", code="invalid_project_path")
    try:
        return resolve_project_path(invocation_cwd / raw, allow_parent=allow_parent)
    except (OSError, ValueError) as exc:
        raise OperationalError(f"Invalid Project path: {_disp(exc)}", code="invalid_project_path") from exc


def _normalize_shared_root(
    value: str | Path,
    *,
    invocation_cwd: Path,
    env: Mapping[str, str] | None = None,
    cli_input: bool = False,
) -> Path:
    if cli_input:
        target = cli_project_path(value, invocation_cwd=invocation_cwd, env=env)
        return target if target.name == ".qexp" else target / ".qexp"
    raw = _expand_home(os.fspath(value), env)
    if not raw or "\x00" in raw:
        raise UsageError("Project path must be non-empty without NUL bytes.", code="invalid_project_path")
    joined = raw if posixpath.isabs(raw) else posixpath.join(os.fspath(invocation_cwd), raw)
    try:
        validate_no_symlink_components(joined)
        raw_clean = posixpath.normpath(joined)
        if not raw_clean.startswith("/"):
            raw_clean = f"/{raw_clean}"
        raw_control = raw_clean if posixpath.basename(raw_clean) == ".qexp" else f"{raw_clean.rstrip('/')}/.qexp"
        validate_no_symlink_components(raw_control)
    except (SymlinkRejectedError, InvalidFileTypeError, ValidationError) as exc:
        raise OperationalError(
            f"Project path failed canonical validation: {_disp(exc)}",
            code="invalid_project_path",
            remediation=(RemediationStep("Use a real directory path with no symlink components"),),
        ) from exc
    return lexical_absolute_path(raw_control)


def runtime_root_flag(runtime_root: Path | str | None, *, env: Mapping[str, str] | None = None) -> str:
    """Return ``'--runtime-root <quoted> '`` when ``runtime_root`` differs from default, else ``''``."""
    if runtime_root is None:
        return ""
    env_map = os.environ if env is None else env
    default_raw = _expand_home(DEFAULT_MACHINE_RUNTIME_ROOT, env_map)
    default_root = os.path.normpath(os.path.abspath(default_raw))
    actual_root = os.path.normpath(os.path.abspath(_expand_home(os.fspath(runtime_root), env_map)))
    return f"--runtime-root {shlex.quote(os.fspath(runtime_root))} " if actual_root != default_root else ""


def _load_schema_and_identity(
    shared_root: Path,
    *,
    source: ProjectSource,
    store: DurableStore,
    machine_name: MachineName | None = None,
    expected_project_id: ProjectId | None = None,
) -> ProjectResolution:
    layout = ProjectLayout(shared_root)
    if not layout.schema_version_file.exists():
        raise OperationalError(
            f"Project root (source: {source}) is not initialized: {_disp(shared_root)}",
            code="project_not_initialized",
            remediation=(
                RemediationStep(
                    "Initialize a Format-7 project",
                    f"qexp project init {shlex.quote(os.fspath(shared_root))}",
                ),
            ),
            details={"shared_root": str(shared_root), "source": source},
        )
    try:
        validate_project_schema(shared_root, storage=store)
        identity = read_project_identity(shared_root, storage=store)
    except FailClosedError as exc:
        rem = (
            (
                RemediationStep(
                    "Follow the Format-7 L3 archive-and-reinitialize cutover runbook in docs/spec/qexp/qexp_upgrade_guide.md"
                ),
            )
            if exc.code == "unsupported_project_format"
            else ()
        )
        raise OperationalError(
            f"Project validation failed at {_disp(shared_root)}: {_disp(exc.message)}",
            code=exc.code,
            remediation=rem,
            details={"shared_root": str(shared_root), "source": source, "expected_format": FORMAT_VERSION},
        ) from exc
    except _READ_ERRORS as exc:
        raise OperationalError(
            f"Failed to read project metadata at {_disp(shared_root)}: {_disp(exc)}",
            code="corrupt_project_schema",
            details={"shared_root": str(shared_root), "source": source},
        ) from exc

    if identity.canonical_shared_root != os.fspath(shared_root):
        raise OperationalError(
            f"Project identity root mismatch at {_disp(shared_root)}: {_disp(identity.canonical_shared_root)}",
            code="project_root_mismatch",
            details={"shared_root": str(shared_root), "identity_root": identity.canonical_shared_root},
        )
    if expected_project_id is not None and identity.project_id != expected_project_id:
        raise OperationalError(
            f"Project identity mismatch at {_disp(shared_root)}: expected {expected_project_id.value}, got {identity.project_id.value}.",
            code="project_id_mismatch",
            details={"expected_project_id": expected_project_id.value, "actual_project_id": identity.project_id.value},
        )
    return ProjectResolution(shared_root, shared_root.parent, identity.project_id, source, machine_name)


def _load_registry_snapshot(
    runtime_root: Path | str | None, *, env: Mapping[str, str] | None, allow_volatile_for_test: bool
) -> RegistrySnapshot | None:
    if runtime_root is None:
        return None
    try:
        paths = MachinePaths.resolve(
            _runtime_path(runtime_root, env=env), env=env, allow_volatile_for_test=allow_volatile_for_test
        )
        return ProjectRegistry(paths).load_snapshot()
    except MachineError as exc:
        raise OperationalError(
            f"Failed to load machine project registry: {_disp(exc)}", code="registry_unavailable"
        ) from exc


def saved_context_path(runtime_root: Path | str, *, env: Mapping[str, str] | None = None) -> Path:
    """Return ``<runtime_root>/cli/saved-context.json`` without dereferencing symlinks."""
    return _runtime_path(runtime_root, env=env) / "cli" / "saved-context.json"


def _coerce(value: Any, cls: type[Any]) -> Any:
    return value if type(value) is cls else cls(value)


def _opt_str(data: Mapping[str, Any], key: str, validator: type[Any] | None = None) -> str | None:
    if data[key] is None:
        return None
    val = require_strict_str(data[key], field_name=key)
    if validator is not None:
        validator(val)
    return val


def _write_local_json(store: DurableStore, target: Path, payload: Mapping[str, Any], max_bytes: int) -> Path:
    store.ensure_directory(target.parent, mode=0o700, private=True)
    store.atomic_replace_json(target, payload, max_bytes=max_bytes, mode=0o600, private=True)
    return target


def save_context(
    runtime_root: Path | str,
    shared_root: str | Path,
    *,
    project_id: ProjectId | str | None = None,
    storage: DurableStore | None = None,
    invocation_cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Persist the default project context atomically via ``DurableStore``."""
    store = storage if storage is not None else DurableStore()
    canonical = _normalize_shared_root(shared_root, invocation_cwd=_cwd_path(invocation_cwd), env=env, cli_input=True)
    pid_val = None if project_id is None else _coerce(project_id, ProjectId).value
    record = SavedContextRecord(shared_root=str(canonical), project_id=pid_val, updated_at=_utc_now())
    return _write_local_json(
        store, saved_context_path(runtime_root, env=env), record.to_dict(), SAVED_CONTEXT_MAX_BYTES
    )


def load_saved_context(
    runtime_root: Path | str,
    *,
    storage: DurableStore | None = None,
    env: Mapping[str, str] | None = None,
) -> SavedContextRecord | None:
    """Load the persisted default project context, returning ``None`` when absent."""
    store = storage if storage is not None else DurableStore()
    target = saved_context_path(runtime_root, env=env)
    rt_flag = runtime_root_flag(runtime_root, env=env)
    rem = (RemediationStep("Reset saved project context", f"qexp {rt_flag}use --clear"),)
    data = _read_local_json(
        target,
        store=store,
        max_bytes=SAVED_CONTEXT_MAX_BYTES,
        record_type="saved_context",
        expected_keys=_SAVED_CONTEXT_KEYS,
        error_code="corrupt_saved_context",
        remediation=rem,
    )
    if data is None:
        return None
    try:
        ver = require_strict_int(data["schema_version"], field_name="schema_version", min_value=1, max_value=1)
        shared_root = require_strict_str(data["shared_root"], field_name="shared_root")
        if not shared_root.strip():
            raise StrictJsonError("invalid_field_value", "saved_context", "shared_root must be non-empty.")
        return SavedContextRecord(
            shared_root, _opt_str(data, "project_id", ProjectId), _opt_str(data, "updated_at"), ver
        )
    except (StrictJsonError, ValidationError) as exc:
        raise OperationalError(
            f"Saved CLI context at {_disp(target)} is malformed: {_disp(exc)}",
            code="corrupt_saved_context",
            remediation=rem,
        ) from exc


def clear_saved_context(
    runtime_root: Path | str,
    *,
    storage: DurableStore | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Delete ``<runtime_root>/cli/saved-context.json`` if present (same-inode safe)."""
    store = storage if storage is not None else DurableStore()
    target = saved_context_path(runtime_root, env=env)
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise OperationalError(
            f"Saved CLI context at {_disp(target)} is not a regular file.", code="corrupt_saved_context"
        )
    return store.unlink_if_same_inode(target, st.st_dev, st.st_ino)


def last_pointer_path(runtime_root: Path | str, project_id: ProjectId | str) -> Path:
    """Return ``<runtime_root>/cli/last-submitted/<project_id>.json``."""
    return _runtime_path(runtime_root) / "cli" / "last-submitted" / f"{_coerce(project_id, ProjectId).value}.json"


def save_last_pointer(
    runtime_root: Path | str,
    project_id: ProjectId | str,
    task_id: TaskId | str,
    *,
    group_name: GroupName | str | None = None,
    storage: DurableStore | None = None,
) -> Path:
    """Atomically save the per-project ``@last`` pointer via ``DurableStore``."""
    store = storage if storage is not None else DurableStore()
    pid = _coerce(project_id, ProjectId)
    grp_val = None if group_name is None else _coerce(group_name, GroupName).value
    record = LastPointerRecord(pid.value, _coerce(task_id, TaskId).value, _utc_now(), grp_val)
    return _write_local_json(store, last_pointer_path(runtime_root, pid), record.to_dict(), LAST_POINTER_MAX_BYTES)


def load_last_pointer(
    runtime_root: Path | str, project_id: ProjectId | str, *, storage: DurableStore | None = None
) -> LastPointerRecord | None:
    """Load the per-project ``@last`` pointer, returning ``None`` when absent."""
    store = storage if storage is not None else DurableStore()
    pid = _coerce(project_id, ProjectId)
    target = last_pointer_path(runtime_root, pid)
    data = _read_local_json(
        target,
        store=store,
        max_bytes=LAST_POINTER_MAX_BYTES,
        record_type="last_pointer",
        expected_keys=_LAST_POINTER_KEYS,
        error_code="target_unavailable",
    )
    if data is None:
        return None
    try:
        ver = require_strict_int(data["schema_version"], field_name="schema_version", min_value=1, max_value=1)
        stored_pid = require_strict_str(data["project_id"], field_name="project_id")
        if stored_pid != pid.value:
            raise ValidationError("project_id_mismatch", f"Expected project_id {pid.value!r}, got {stored_pid!r}.")
        tid = require_strict_str(data["task_id"], field_name="task_id")
        TaskId(tid)
        return LastPointerRecord(
            stored_pid,
            tid,
            require_strict_str(data["updated_at"], field_name="updated_at"),
            _opt_str(data, "group_name", GroupName),
            ver,
        )
    except (StrictJsonError, ValidationError) as exc:
        raise OperationalError(
            f"Local @last pointer at {_disp(target)} is invalid: {_disp(exc)}", code="target_unavailable"
        ) from exc


def _parse_optional_pid(raw: object) -> ProjectId | None:
    if raw is None or type(raw) is ProjectId:
        return raw
    if type(raw) is str:
        try:
            return ProjectId(raw)
        except ValidationError as exc:
            raise OperationalError(
                f"Invalid expected project_id {_disp(raw)!r}: {_disp(exc)}", code="corrupt_saved_context"
            ) from exc
    raise OperationalError(f"Invalid expected project_id type: {type(raw).__name__}.", code="corrupt_saved_context")


def _resolve_manifest_path(
    manifest_path: str | Path,
    *,
    invocation_cwd: Path,
    env: Mapping[str, str] | None = None,
) -> Path:
    raw = _expand_home(os.fspath(manifest_path), env)
    if not raw or "\x00" in raw:
        raise UsageError("Manifest path must be non-empty without NUL bytes.", code="invalid_manifest_path")
    joined = raw if posixpath.isabs(raw) else posixpath.join(os.fspath(invocation_cwd), raw)
    return lexical_absolute_path(joined)


def _discover_ancestor_project(start_dir: Path) -> Path | None:
    """Walk ``start_dir`` and its lexical ancestors read-only to find the nearest ``.qexp`` entry."""
    current = lexical_absolute_path(start_dir)
    visited: set[Path] = set()
    for _ in range(_MAX_ANCESTOR_DEPTH):
        if current in visited:
            break
        visited.add(current)
        candidate = current if current.name == ".qexp" else current / ".qexp"
        try:
            os.lstat(candidate)
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError as exc:
            raise OperationalError(
                f"Project ancestor discovery failed at {_disp(candidate)}: {_disp(exc)}",
                code="invalid_project_path",
            ) from exc
        else:
            return candidate
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


def machine_not_initialized_error(
    *,
    runtime_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> OperationalError:
    """Construct the standard error when local agent runtime configuration is missing."""
    rt_flag = runtime_root_flag(runtime_root, env=env)
    cmd = f"qexp {rt_flag}agent init --machine <name>"
    return OperationalError(
        f"Local agent runtime is not initialized; run '{cmd}' first.",
        code="machine_not_initialized",
        remediation=(RemediationStep("Initialize local agent runtime", cmd),),
    )


def _verify_local_binding(
    res: ProjectResolution,
    *,
    runtime_root: Path | str | None,
    env: Mapping[str, str],
    allow_volatile_for_test: bool = False,
    for_submission: bool = False,
) -> ProjectResolution:
    if runtime_root is None:
        raise machine_not_initialized_error(runtime_root=runtime_root, env=env)
    paths = MachinePaths.resolve(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    cfg = MachineConfigStore(paths).load_readonly()
    if cfg is None:
        raise machine_not_initialized_error(runtime_root=paths.root, env=env)
    canonical_root = validate_canonical_shared_root(res.shared_root)
    snap = _load_registry_snapshot(runtime_root, env=env, allow_volatile_for_test=allow_volatile_for_test)
    bindings = () if snap is None else snap.bindings
    binding = next(
        (b for b in bindings if b.project_id == res.project_id and b.shared_root == canonical_root),
        None,
    )
    if binding is not None and binding.machine_name != cfg.machine_name:
        raise OperationalError(
            f"Project binding machine name {binding.machine_name.value!r} does not match "
            f"configured local machine name {cfg.machine_name.value!r}.",
            code="name_mismatch",
            details={
                "binding_machine_name": binding.machine_name.value,
                "configured_machine_name": cfg.machine_name.value,
            },
        )
    if binding is None or (not for_submission and not binding.enabled):
        requirement = "a local binding" if for_submission else "an enabled local binding"
        rt_flag = runtime_root_flag(paths.root, env=env)
        raise OperationalError(
            f"Current machine {cfg.machine_name.value!r} does not have {requirement} for project {res.project_root}.",
            code="project_not_bound",
            remediation=(
                RemediationStep(
                    "Register this project locally",
                    f"qexp {rt_flag}project register {shlex.quote(os.fspath(res.project_root))}",
                ),
            ),
        )
    if for_submission and (
        (snap is not None and binding.project_id in snap.active_recoveries)
        or (binding.recovery_operation_id is not None and binding.recovery_confirmed_at is None)
    ):
        raise OperationalError(
            f"Complete local binding recovery for project {res.project_root} before submitting tasks.",
            code="recovery_active",
        )
    return replace(res, machine_name=cfg.machine_name, binding_enabled=binding.enabled)


def resolve_project(
    *,
    project_arg: str | Path | None = None,
    manifest_path: str | Path | None = None,
    runtime_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    invocation_cwd: Path | str | None = None,
    saved_context: SavedContextRecord | Mapping[str, str] | str | Path | None = None,
    storage: DurableStore | None = None,
    allow_volatile_for_test: bool = False,
    allow_project_id: bool = True,
    require_local_binding: bool = False,
    for_submission: bool = False,
) -> ProjectResolution:
    """Resolve one Format-7 project fail-closed: CLI > env > manifest ancestor > cwd ancestor > saved > sole registered."""
    store = storage if storage is not None else DurableStore()
    env_map: Mapping[str, str] = os.environ if env is None else env
    cwd = _cwd_path(invocation_cwd)
    resolved_manifest = (
        None if manifest_path is None else _resolve_manifest_path(manifest_path, invocation_cwd=cwd, env=env_map)
    )

    def _open(
        raw: str | Path,
        src: ProjectSource,
        mach: MachineName | None = None,
        pid: ProjectId | None = None,
        *,
        cli_input: bool = False,
    ) -> ProjectResolution:
        res = _load_schema_and_identity(
            _normalize_shared_root(raw, invocation_cwd=cwd, env=env_map, cli_input=cli_input),
            source=src,
            store=store,
            machine_name=mach,
            expected_project_id=pid,
        )
        if require_local_binding:
            return _verify_local_binding(
                res,
                runtime_root=runtime_root,
                env=env_map,
                for_submission=for_submission,
                allow_volatile_for_test=allow_volatile_for_test,
            )
        return res

    if project_arg is not None:
        raw_arg = os.fspath(project_arg)
        if not raw_arg.strip():
            raise UsageError("Explicit --project value cannot be empty.", code="invalid_project_arg")
        binding: ProjectBinding | None = None
        if allow_project_id and runtime_root is not None and os.sep not in raw_arg:
            try:
                ProjectId(raw_arg)
            except ValidationError:
                pass
            else:
                snap = _load_registry_snapshot(
                    runtime_root, env=env_map, allow_volatile_for_test=allow_volatile_for_test
                )
                binding = (
                    None if snap is None else next((b for b in snap.bindings if b.project_id.value == raw_arg), None)
                )
        return (
            _open(binding.shared_root, "cli", binding.machine_name, binding.project_id)
            if binding is not None
            else _open(raw_arg, "cli", cli_input=True)
        )

    if env_root := env_map.get(SHARED_ROOT_ENV):
        return _open(env_root, "environment", cli_input=True)

    if resolved_manifest is not None:
        if discovered_manifest := _discover_ancestor_project(resolved_manifest.parent):
            return _open(discovered_manifest, "manifest_ancestor", cli_input=True)

    if discovered_cwd := _discover_ancestor_project(cwd):
        return _open(discovered_cwd, "cwd_ancestor", cli_input=True)

    saved_root: str | Path | None = None
    saved_pid: ProjectId | None = None
    if isinstance(saved_context, SavedContextRecord):
        saved_root, saved_pid = saved_context.shared_root, _parse_optional_pid(saved_context.project_id)
    elif isinstance(saved_context, Mapping):
        raw_saved = saved_context.get("shared_root") or saved_context.get("project")
        saved_root = raw_saved if isinstance(raw_saved, (str, Path)) else None
        saved_pid = _parse_optional_pid(saved_context.get("project_id"))
    elif isinstance(saved_context, (str, Path)):
        saved_root = saved_context
    elif (
        runtime_root is not None
        and (loaded := load_saved_context(runtime_root, storage=store, env=env_map)) is not None
    ):
        saved_root, saved_pid = loaded.shared_root, _parse_optional_pid(loaded.project_id)
    if saved_root is not None:
        return _open(saved_root, "saved", pid=saved_pid)

    snapshot = _load_registry_snapshot(runtime_root, env=env_map, allow_volatile_for_test=allow_volatile_for_test)
    enabled = [b for b in snapshot.bindings if b.enabled] if snapshot is not None else []
    if len(enabled) == 1:
        b = enabled[0]
        return _open(b.shared_root, "sole_registered", b.machine_name, b.project_id)
    rem = (
        RemediationStep("Select a default project", "qexp use <project>"),
        RemediationStep("List registered projects", "qexp project list"),
    )
    if len(enabled) > 1:
        options = [f"{b.project_id.value} ({_disp(b.shared_root)})" for b in enabled]
        raise OperationalError(
            f"Multiple enabled projects are registered ({len(enabled)}); select one explicitly.",
            code="ambiguous_project",
            remediation=rem,
            details={"projects": options},
        )
    raise OperationalError(
        "No project could be resolved. Specify --project, set QEXP_SHARED_ROOT, or run 'qexp use <project>'.",
        code="no_project_configured",
        remediation=rem,
    )


def resolve_doctor_project_root(
    *,
    explicit_path: str | Path | None = None,
    cwd: Path | None = None,
    runtime_root: Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_volatile_for_test: bool = False,
) -> tuple[Path, ProjectSource] | None:
    """Resolve diagnostic project root strictly from explicit target or cwd ancestor ``.qexp``.

    Never falls back to ``QEXP_SHARED_ROOT``, saved ``qexp use`` context, or a sole
    registered project, and never pre-requires Format-7 schema validation so legacy
    or corrupt project roots reach ``inspect_project_doctor()``.
    """
    invocation_cwd = Path(os.getcwd()) if cwd is None else cwd
    env_map = os.environ if env is None else env
    if explicit_path is not None:
        raw_arg = os.fspath(explicit_path)
        if runtime_root is not None and os.sep not in raw_arg and (os.altsep is None or os.altsep not in raw_arg):
            try:
                ProjectId(raw_arg)
            except ValidationError:
                pass
            else:
                snap = _load_registry_snapshot(
                    runtime_root, env=env_map, allow_volatile_for_test=allow_volatile_for_test
                )
                if snap is not None:
                    binding = next((b for b in snap.bindings if b.project_id.value == raw_arg), None)
                    if binding is not None:
                        return Path(binding.shared_root), "cli"
        return _normalize_shared_root(raw_arg, invocation_cwd=invocation_cwd, env=env_map, cli_input=True), "cli"

    discovered_cwd = _discover_ancestor_project(invocation_cwd)
    if discovered_cwd is not None:
        return _normalize_shared_root(
            discovered_cwd, invocation_cwd=invocation_cwd, env=env_map, cli_input=True
        ), "cwd_ancestor"
    return None


def _candidate_from_row(row: ObservationRow) -> TargetCandidate:
    return TargetCandidate(TaskId(row.task_id), row.name, row.phase, row.group_name, row.created_at)


def _task_dir_exists(layout: ProjectLayout, task_id: TaskId) -> bool:
    try:
        st = os.lstat(layout.task_dir(task_id))
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)


def _require_verified_coverage(state: CoverageState, selector: str, *, reason_code: str | None = None) -> None:
    if state is not CoverageState.VERIFIED:
        raise OperationalError(
            f"Cannot safely resolve target {_disp(selector)!r} while observation coverage is {state.value}.",
            code="coverage_unverified",
            remediation=(RemediationStep("Verify observation index health", "qexp doctor"),),
            details={"selector": selector, "coverage_state": state.value, "reason": reason_code},
        )


def resolve_target(
    selector: str,
    *,
    shared_root: Path | str | None = None,
    runtime_root: Path | str | None = None,
    project_id: ProjectId | str | None = None,
    query_store: ObservationQueryStore | None = None,
    storage: DurableStore | None = None,
    mode: Literal["read", "write", "plumbing"] = "read",
    allow_phase_handle: bool = False,
    allowed_phase_handles: frozenset[str] | None = None,
    candidate_limit: int = _DEFAULT_CANDIDATE_LIMIT,
    scan_limit: int = _DEFAULT_SCAN_LIMIT,
) -> TargetResolution:
    """Resolve exact ``TaskId``, unique prefix, ``@last``, phase handle, or read-only name/glob."""
    if type(selector) is not str or not selector.strip():
        raise UsageError("Task target cannot be empty.", code="empty_target")
    target = selector.strip()

    if target in PHASE_HANDLES:
        if not allow_phase_handle:
            raise UsageError(
                f"Phase handle {_disp(target)!r} is only valid for bulk commands.", code="phase_handle_not_allowed"
            )
        if allowed_phase_handles is not None and target not in allowed_phase_handles:
            raise UsageError(
                f"Phase handle {_disp(target)!r} is not allowed for this command.", code="phase_handle_not_allowed"
            )
        return TargetResolution(selector=target, kind="phase_handle", phase_handle=target)

    if target == "@last":
        if runtime_root is None or project_id is None:
            raise OperationalError(
                "Cannot resolve @last without runtime_root and project_id.", code="target_unavailable"
            )
        pointer = load_last_pointer(runtime_root, project_id, storage=storage)
        if pointer is None:
            raise OperationalError(
                "No local @last submission is recorded for this project.",
                code="target_unavailable",
                remediation=(RemediationStep("Submit a task first", "qexp run -- <cmd>"),),
            )
        tid = TaskId(pointer.task_id)
        if shared_root is not None and not _task_dir_exists(ProjectLayout(lexical_absolute_path(shared_root)), tid):
            raise OperationalError(
                f"Local @last task {tid.value} no longer exists in this project.", code="target_unavailable"
            )
        return TargetResolution(selector=target, kind="last_pointer", task_id=tid, task_ids=(tid,))

    if target.startswith("@"):
        raise UsageError(f"Unknown target handle {_disp(target)!r}.", code="invalid_target_handle")

    try:
        exact_tid: TaskId | None = TaskId(target)
    except ValidationError:
        exact_tid = None
    if exact_tid is not None and shared_root is not None:
        if _task_dir_exists(ProjectLayout(lexical_absolute_path(shared_root)), exact_tid):
            return TargetResolution(selector=target, kind="exact_id", task_id=exact_tid, task_ids=(exact_tid,))
        if mode == "plumbing":
            return TargetResolution(selector=target, kind="exact_id", task_id=exact_tid, task_ids=(exact_tid,))
        raise OperationalError(
            f"Task {_disp(target)!r} was not found.",
            code="task_not_found",
            remediation=(RemediationStep("List recent tasks", "qexp ps"),),
        )

    is_glob = any(ch in _GLOB_CHARS for ch in target)
    if query_store is not None and not is_glob:
        id_res = query_store.lookup_id_prefix(target, limit=candidate_limit)
        id_reason = None if id_res.coverage.reason is None else id_res.coverage.reason.code
        id_state = CoverageState.UNVERIFIED if id_res.status == "unverified" else id_res.coverage.state
        _require_verified_coverage(id_state, target, reason_code=id_reason)
        if id_res.status == "unique" and id_res.match is not None:
            tid = TaskId(id_res.match.task_id)
            return TargetResolution(
                selector=target, kind="unique_prefix", task_id=tid, task_ids=(tid,), coverage=id_res.coverage
            )
        if id_res.status == "ambiguous":
            raise AmbiguousTargetError(
                target,
                tuple(_candidate_from_row(r) for r in id_res.matches),
                truncated=id_res.truncated,
                remediation=(RemediationStep("Pass a longer TaskId prefix or full TaskId"),),
            )
        if mode == "read":
            name_res = query_store.lookup_exact_name(target, limit=candidate_limit)
            name_reason = None if name_res.coverage.reason is None else name_res.coverage.reason.code
            name_state = CoverageState.UNVERIFIED if name_res.status == "unverified" else name_res.coverage.state
            _require_verified_coverage(name_state, target, reason_code=name_reason)
            if name_res.status == "unique" and name_res.match is not None:
                tid = TaskId(name_res.match.task_id)
                return TargetResolution(
                    selector=target,
                    kind="exact_name",
                    task_id=tid,
                    task_ids=(tid,),
                    candidates=(_candidate_from_row(name_res.match),),
                    coverage=name_res.coverage,
                )
            if name_res.status == "ambiguous":
                raise AmbiguousTargetError(
                    target,
                    tuple(_candidate_from_row(r) for r in name_res.matches),
                    truncated=name_res.truncated,
                    remediation=(RemediationStep("Refine the selector or pass an exact TaskId"),),
                )

    if mode != "read":
        if exact_tid is not None and mode == "plumbing":
            return TargetResolution(selector=target, kind="exact_id", task_id=exact_tid, task_ids=(exact_tid,))
        raise UsageError(
            f"Target {_disp(target)!r} did not match an exact TaskId, proven-unique prefix, or @last.",
            code="invalid_mutation_target",
        )

    if query_store is None:
        raise OperationalError(
            f"Task {_disp(target)!r} was not found (observation query store unavailable).", code="task_not_found"
        )
    page = query_store.list_tasks(page_size=scan_limit)
    _require_verified_coverage(
        page.coverage.state, target, reason_code=None if page.coverage.reason is None else page.coverage.reason.code
    )

    exact_rows = [row for row in page.items if row.name == target]
    if exact_rows:
        matched_rows, kind = exact_rows, "exact_name"
    elif is_glob:
        matched_rows, kind = [row for row in page.items if fnmatchcase(row.name, target)], "glob"
    else:
        needle = target.lower()
        matched_rows, kind = [row for row in page.items if needle in row.name.lower()], "substring"

    if page.has_more and len(matched_rows) <= 1:
        details: dict[str, Any] = {"selector": target, "truncated": True}
        if matched_rows:
            details["candidates"] = [_candidate_from_row(matched_rows[0]).to_dict()]
        raise OperationalError(
            f"Search for {_disp(target)!r} was truncated after {scan_limit} tasks; result is incomplete.",
            code="search_incomplete",
            remediation=(RemediationStep("Pass the full TaskId or narrow the search"),),
            details=details,
        )
    if len(matched_rows) == 1:
        tid = TaskId(matched_rows[0].task_id)
        return TargetResolution(
            selector=target,
            kind=kind,
            task_id=tid,
            task_ids=(tid,),
            candidates=(_candidate_from_row(matched_rows[0]),),
            coverage=page.coverage,
        )
    if len(matched_rows) > 1:
        raise AmbiguousTargetError(
            target,
            tuple(_candidate_from_row(r) for r in matched_rows[:candidate_limit]),
            truncated=page.has_more or len(matched_rows) > candidate_limit,
            remediation=(RemediationStep("Refine the selector or pass an exact TaskId"),),
        )
    raise OperationalError(
        f"Task {_disp(target)!r} was not found.",
        code="task_not_found",
        remediation=(RemediationStep("List recent tasks", "qexp ps"),),
    )


__all__ = (
    "LAST_POINTER_MAX_BYTES",
    "PHASE_HANDLES",
    "SAVED_CONTEXT_MAX_BYTES",
    "SHARED_ROOT_ENV",
    "clear_saved_context",
    "last_pointer_path",
    "load_last_pointer",
    "load_saved_context",
    "resolve_doctor_project_root",
    "resolve_project",
    "resolve_target",
    "save_context",
    "save_last_pointer",
    "saved_context_path",
)
