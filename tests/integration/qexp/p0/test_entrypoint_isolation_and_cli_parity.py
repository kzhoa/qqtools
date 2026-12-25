"""P0 verification invariants: ``python -I`` entrypoint isolation, no-``rich`` CLI parity, and read-only CLI gate.

Covers:
1. Fresh ``python -I`` subprocess import-isolation probes (closes §8.4 ``P0-C8/P6``):
   - Probe 0: Root package lazy PEP 562 ``qqtools.plugins.qexp`` (zero heavy packages loaded)
   - Probe 1: Candidate 3-file pure-stdlib SDK (exhaustive stdlib + builtin allowlist & exact 3-file inventory)
   - Probe 2: ``entry/runner.py`` normal attempt path
   - Probe 3: ``entry/runner.py --guardian`` short path (fail-closed + child exec)
   - Probe 4: ``entry/worker.py`` frozen 12-family ``HandlerRegistry`` + positive ``app.*`` allowlist
   - Probe 5: ``entry/agent.py`` live daemon subprocess on persistent ``/tmp`` overlay (``start_new_session=True`` + ``os.killpg`` cleanup)
   - Probe 6a/6b: ``entry/cli.py`` fast paths + live ``status --json`` exact ``09-app.md:622`` forbidden boundary
2. Full 99-leaf parser/example/handler & 61-``OutputKind`` black-box parity under blocked ``rich``:
   - Frozen 99-leaf inventory, single ``Example:`` line parsing to exact same ``CommandSpec``
   - Frozen 61-``OutputKind`` registry across 8 human contexts & 8 JSON contexts (byte-identical)
   - Fresh ``python -I`` subprocess test installing the ``rich`` blocker BEFORE any ``qexp_v2`` CLI import
   - ``ps --watch``, ``queue --watch``, and ``show --watch`` in both ``append`` and real-terminfo PTY ``AnsiCanvas`` modes
3. Full ``chmod -R a-w`` read-only CLI gate against BOTH ``shared_root`` AND ``runtime_root``:
   - Covers ALL 32 unconditional handlers in ``dispatch._READ_ONLY_HANDLERS`` plus conditional read-only forms
   - Observes storage I/O and lock contention directly to prove zero writes and zero exclusive locks
   - Rejects JSON error envelopes, verifies both active/queued/terminal tasks, attempt identity, and raw log bytes.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.abc
import io
import os
import pty
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import _pkg
from qqtools.plugins.qexp.app.cli import dispatch, handlers_everyday, watch
from qqtools.plugins.qexp.app.cli.output import OUTPUT_CONTRACTS, CliOutput, OutputKind, RenderContext, render
from qqtools.plugins.qexp.app.cli.output.components import strip_ansi
from qqtools.plugins.qexp.app.cli.parser import build_parser
from qqtools.plugins.qexp.app.cli.spec import get_command_spec, iter_leaf_parsers
from qqtools.plugins.qexp.app.commands import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands.admin_ops import UpgradeActionResult
from qqtools.plugins.qexp.app.commands.models import (
    BatchMutationItem,
    BatchMutationResult,
    ConfigUpdateResult,
    DownResult,
    DrainResult,
    MountQualificationCommandResult,
    MultiWaitResult,
    ProjectResolution,
    SavedContextRecord,
    SubmissionCommandResult,
    UpPlan,
    UpResult,
    WaitResult,
)
from qqtools.plugins.qexp.app.queries.models import (
    AgentDiagnosticsView,
    AgentStatusView,
    AttemptDetailView,
    AttemptSummaryView,
    BindingInspectView,
    DoctorCheckItem,
    GroupListView,
    GroupShowView,
    GroupWorkersView,
    HistoryPageView,
    IntegrityVerifyView,
    MachineDetailView,
    MachineDoctorView,
    MachineListView,
    MachineStatusView,
    ObservationMeta,
    OperationInspectView,
    PrelaunchObservationView,
    ProgressView,
    ProjectDoctorView,
    PsSummaryView,
    QueueIdleSummary,
    QueueMachineSummary,
    QueueSharedPoolSummary,
    QueueView,
    ReadyIndexInspectView,
    ReservationsView,
    TaskAttemptsView,
    TaskListView,
    TaskLogRangeView,
    TaskPageView,
    TaskShowView,
    TaskWhyView,
)
from qqtools.plugins.qexp.entry import cli as entry_cli
from qqtools.plugins.qexp.entry.runner import build_runner_argv
from qqtools.plugins.qexp.entry.worker import REGISTRY_FILENAME, REGISTRY_SCHEMA_VERSION
from qqtools.plugins.qexp.execution.evidence import progress_mailbox_path
from qqtools.plugins.qexp.execution.guardian import EX_CONFIG
from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts
from qqtools.plugins.qexp.isolation import OPERATION_CONTRACTS, OperationKind
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AuthorityMode,
    ClockObservation,
    ClockProviderKind,
    Digest,
    Epoch,
    ExpectedRevision,
    Incarnation,
    Lane,
    LaunchId,
    MachineName,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    Revision,
    RuntimeId,
    TaskEnvSpec,
    TaskId,
    TaskPlacement,
    TxId,
    VerifiedActor,
    format_utc_seconds,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    ProjectBinding,
    ProjectRegistry,
)
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CommitClaimRequest,
    MountQualificationRecord,
    ProgressPolicy,
    ProjectLayout,
    ProjectStore,
    RegisterMachineRequest,
    SubmissionItemInput,
    SubmissionRequest,
)
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState
from qqtools.plugins.qexp.storage import DurableStore
from qqtools.plugins.qexp.storage.codec import canonical_json_bytes, decode_strict_json
from qqtools.plugins.qexp.storage.locks import LockKey, LockMode, observe_lock_contention
from qqtools.plugins.qexp.storage.store import observe_storage_io

REPO_ROOT = Path(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
SRC_ROOT = REPO_ROOT / "src"
SDK_CANDIDATE_ROOT = REPO_ROOT / "src"
PKG_NAME = _pkg.PACKAGE_ROOT

_NOW_UTC = "2026-12-22T10:00:00Z"
_JSON_MAX_BYTES = 1_048_576
_JSON_MAX_DEPTH = 64

_STORAGE_WRITE_COUNTERS: frozenset[str] = frozenset(
    {
        "store.mkdir",
        "store.write_bytes",
        "store.fsync",
        "store.link",
        "store.unlink",
        "store.replace",
    }
)

# Positive allowlist of `<pkg>.app*` modules permitted inside `entry.worker`.
_WORKER_APP_ALLOWLIST: frozenset[str] = frozenset(
    {
        f"{PKG_NAME}.app",
        f"{PKG_NAME}.app.formatting",
        f"{PKG_NAME}.app.progress",
        f"{PKG_NAME}.app.progress.projector",
        f"{PKG_NAME}.app.progress.reader",
        f"{PKG_NAME}.app.notifications",
        f"{PKG_NAME}.app.notifications.models",
        f"{PKG_NAME}.app.notifications.store",
        f"{PKG_NAME}.app.notifications.feishu",
        f"{PKG_NAME}.app.notifications.delivery",
    }
)

# Frozen RM-09 §5.2 exact 99 CLI leaf command paths.
_FROZEN_99_LEAVES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("__complete",),
        ("admin", "attempts"),
        ("admin", "binding"),
        ("admin", "check"),
        ("admin", "clean"),
        ("admin", "log"),
        ("admin", "operation"),
        ("admin", "qualify-mount"),
        ("admin", "ready"),
        ("admin", "rebind"),
        ("admin", "repair"),
        ("admin", "retire"),
        ("admin", "unstick"),
        ("admin", "upgrade", "advance"),
        ("admin", "upgrade", "apply"),
        ("admin", "upgrade", "pause"),
        ("admin", "upgrade", "plan"),
        ("admin", "upgrade", "resume"),
        ("admin", "upgrade", "status"),
        ("admin", "upgrade", "validate"),
        ("agent", "config", "idle-job", "set"),
        ("agent", "config", "idle-job", "show"),
        ("agent", "config", "set"),
        ("agent", "config", "show"),
        ("agent", "diagnostics", "active"),
        ("agent", "diagnostics", "history"),
        ("agent", "diagnostics", "repair"),
        ("agent", "init"),
        ("agent", "name"),
        ("agent", "reservations"),
        ("agent", "restart"),
        ("agent", "run"),
        ("agent", "start"),
        ("agent", "status"),
        ("agent", "stop"),
        ("cancel",),
        ("clone",),
        ("completion",),
        ("cpus",),
        ("doctor",),
        ("down",),
        ("gpus",),
        ("group", "cancel"),
        ("group", "create"),
        ("group", "list"),
        ("group", "pause"),
        ("group", "resume"),
        ("group", "retry"),
        ("group", "set"),
        ("group", "show"),
        ("group", "wake"),
        ("group", "worker", "drain"),
        ("group", "worker", "list"),
        ("group", "worker", "remove"),
        ("group", "worker", "resume"),
        ("group", "worker", "set"),
        ("history",),
        ("logs",),
        ("machine", "list"),
        ("machine", "show"),
        ("notify", "disable"),
        ("notify", "enable"),
        ("notify", "reset"),
        ("notify", "set"),
        ("notify", "setup"),
        ("notify", "show"),
        ("notify", "test"),
        ("project", "config", "reset"),
        ("project", "config", "set"),
        ("project", "config", "show"),
        ("project", "disable"),
        ("project", "drain"),
        ("project", "enable"),
        ("project", "init"),
        ("project", "list"),
        ("project", "register"),
        ("project", "remove"),
        ("project", "status"),
        ("ps",),
        ("queue",),
        ("retry",),
        ("run",),
        ("show",),
        ("status",),
        ("task", "dependencies", "add"),
        ("task", "dependencies", "remove"),
        ("task", "dependencies", "replace"),
        ("task", "dependencies", "show"),
        ("task", "gather"),
        ("task", "list"),
        ("task", "move"),
        ("task", "pause"),
        ("task", "placement", "set"),
        ("task", "resume"),
        ("task", "ungather"),
        ("up",),
        ("use",),
        ("wait",),
        ("why",),
    }
)

# Frozen RM-09 §5.3 exact 61 OutputKind wire values.
_FROZEN_61_OUTPUT_KIND_VALUES: frozenset[str] = frozenset(
    {
        "task-list",
        "task-page",
        "task-show",
        "task-watch",
        "task-recover-prelaunch",
        "dependencies",
        "task-queue-control",
        "group-list",
        "group-show",
        "group-state-change",
        "group-retry",
        "group-cancel",
        "group-worker-change",
        "group-machines",
        "group-progress-policy",
        "machines",
        "agent-operation",
        "agent-status",
        "agent-config",
        "agent-readiness",
        "idle-job",
        "scheduler-diagnostics",
        "machine-init",
        "project-operation",
        "project-register",
        "project-list",
        "cpu-lane",
        "gpu-policy",
        "upgrade-registry-status",
        "upgrade-advance",
        "upgrade-project",
        "upgrade-repair",
        "submission",
        "context",
        "doctor-verify",
        "doctor-repair",
        "machine-identity-diagnosis",
        "clean",
        "config",
        "task-wait",
        "status",
        "machine-show",
        "operation",
        "task-attempts",
        "task-attempt-show",
        "task-log-read",
        "agent-reservations",
        "ready-inspect",
        "project-binding",
        "project-up",
        "project-down",
        "machine-status",
        "machine-doctor",
        "project-doctor",
        "summary",
        "history",
        "task-why",
        "batch-mutation",
        "multi-wait",
        "queue",
        "mount-qualification",
    }
)


def _decode_json(text: str) -> Any:
    return decode_strict_json(
        text.encode("utf-8"),
        max_bytes=_JSON_MAX_BYTES,
        record_type="p0_g3_test_output",
        max_depth=_JSON_MAX_DEPTH,
    )


def _matches_prefix(mod_name: str, prefix: str) -> bool:
    return mod_name == prefix or mod_name.startswith(f"{prefix}.")


def _find_forbidden_modules(loaded: Sequence[str], prefixes: Sequence[str]) -> list[str]:
    return sorted({name for name in loaded if any(_matches_prefix(name, p) for p in prefixes)})


def _clean_python_env(*, pythonpath: Path | None = None, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "TERM": "dumb",
        "NO_COLOR": "1",
    }
    if pythonpath is not None:
        env["PYTHONPATH"] = os.fspath(pythonpath)
    if extra:
        env.update(extra)
    return env


def _run_fresh_python_i(
    code: str,
    *,
    args: Sequence[str] = (),
    pythonpath: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-c", code, *args],
        capture_output=True,
        text=True,
        env=_clean_python_env(pythonpath=pythonpath, extra=extra_env),
        timeout=timeout,
        check=False,
    )


class _BlockRichFinder(importlib.abc.MetaPathFinder):
    """Block ``rich`` and ``rich.*`` imports to simulate the minimal no-``rich`` env."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: Any = None,
    ) -> None:
        if fullname == "rich" or fullname.startswith("rich."):
            raise ModuleNotFoundError("No module named 'rich'", name=fullname)
        return None


@contextlib.contextmanager
def _block_rich_imports() -> Iterator[None]:
    finder = _BlockRichFinder()
    saved_modules = {k: v for k, v in sys.modules.items() if k == "rich" or k.startswith("rich.")}
    for key in list(saved_modules):
        sys.modules.pop(key, None)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(finder)
        for key in [k for k in sys.modules if k == "rich" or k.startswith("rich.")]:
            sys.modules.pop(key, None)
        sys.modules.update(saved_modules)


class _SimulatedTtyStream(io.StringIO):
    """In-memory TTY stream backed by a real PTY slave fd for ``curses.setupterm``."""

    def __init__(self, slave_fd: int) -> None:
        super().__init__()
        self._slave_fd = slave_fd

    @property
    def encoding(self) -> str:
        return "utf-8"

    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._slave_fd


class _RecordingLockObserver:
    """In-memory ``LockContentionObserver`` recording every attempted flock acquisition."""

    def __init__(self) -> None:
        self.events: list[tuple[str, LockMode, bool]] = []

    def on_wait_start(self, key: LockKey, mode: LockMode) -> None:
        del key, mode

    def on_wait_end(self, key: LockKey, mode: LockMode, acquired: bool, waited_ns: int) -> None:
        del waited_ns
        self.events.append((str(key.path), mode, acquired))


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int, int, str]]:
    snap: dict[str, tuple[int, int, int, int, str]] = {}
    if not root.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = os.path.relpath(cur, root)
        st_dir = os.lstat(cur)
        snap[f"D:{rel_dir}"] = (st_dir.st_ino, st_dir.st_size, st_dir.st_mtime_ns, stat.S_IMODE(st_dir.st_mode), "")
        for name in filenames:
            fp = cur / name
            rel_fp = os.path.relpath(fp, root)
            st_fp = os.lstat(fp)
            digest = ""
            if stat.S_ISREG(st_fp.st_mode):
                digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            elif stat.S_ISLNK(st_fp.st_mode):
                digest = os.readlink(fp)
            snap[f"F:{rel_fp}"] = (
                st_fp.st_ino,
                st_fp.st_size,
                st_fp.st_mtime_ns,
                stat.S_IMODE(st_fp.st_mode),
                digest,
            )
    return snap


@contextlib.contextmanager
def _chmod_trees_readonly(*roots: Path) -> Iterator[None]:
    """Incrementally remove write bits from ``roots`` and reliably restore original modes."""
    saved: list[tuple[Path, int]] = []
    try:
        for root in roots:
            if not root.exists():
                continue
            for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
                cur_dir = Path(dirpath)
                for name in filenames:
                    fp = cur_dir / name
                    st = os.lstat(fp)
                    if stat.S_ISLNK(st.st_mode):
                        continue
                    orig_mode = stat.S_IMODE(st.st_mode)
                    saved.append((fp, orig_mode))
                    os.chmod(fp, orig_mode & ~0o222)
                st_dir = os.lstat(cur_dir)
                orig_dir_mode = stat.S_IMODE(st_dir.st_mode)
                saved.append((cur_dir, orig_dir_mode))
                os.chmod(cur_dir, orig_dir_mode & ~0o222)
        yield
    finally:
        restore_errors: list[str] = []
        for path, orig_mode in reversed(saved):
            try:
                os.chmod(path, orig_mode)
            except OSError as exc:
                restore_errors.append(f"{path}: {exc}")
        if restore_errors:
            raise RuntimeError(f"Failed to restore permissions on: {'; '.join(restore_errors)}")


def _clock_obs(obs_id: str = "obs-p0-g3") -> ClockObservation:
    _host_id, boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    return ClockObservation(
        observation_id=obs_id,
        provider=ClockProviderKind.CHRONY,
        observed_at=datetime.now(timezone.utc),
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _write_worker_registry(
    runtime_root: Path,
    shared_root: Path,
    *,
    project_id: ProjectId,
    machine_name: MachineName,
    runtime_id: RuntimeId,
    binding_gen: Incarnation,
) -> None:
    runtime_root.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "revision": 1,
        "bindings": [
            {
                "project_id": project_id.value,
                "shared_root": os.fspath(shared_root),
                "machine_name": machine_name.value,
                "enabled": True,
                "binding_generation": binding_gen.value,
                "runtime_id": runtime_id.value,
                "runtime_root": os.fspath(runtime_root),
                "recovery_operation_id": None,
                "recovery_previous_generation": None,
                "recovery_confirmed_at": None,
            }
        ],
        "active_recoveries": {},
    }
    (runtime_root / REGISTRY_FILENAME).write_bytes(canonical_json_bytes(doc, record_type="projects_registry"))


def _seed_authorized_task(
    root: Path,
    *,
    command: tuple[str, ...],
    project_id: ProjectId,
    machine_name: MachineName,
    runtime_id: RuntimeId,
    binding_gen: Incarnation,
    progress_policy: ProgressPolicy | None = None,
) -> dict[str, Any]:
    shared_root = root / "shared"
    runtime_root = root / "runtime"
    workdir = root / "work"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    host_id, _boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    cli_actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=machine_name)
    agent_actor = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=machine_name,
        runtime_id=runtime_id,
        executor_epoch=Epoch(1),
        registration_generation=binding_gen,
    )
    store = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=True)
    store.initialize_project(actor=cli_actor, project_id=project_id)
    store.write_mount_qualification(
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(shared_root),
            qualified_at=_NOW_UTC,
            endpoints=("ep-a", "ep-b"),
            report_digest=Digest("a" * 64),
            checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
        ),
        actor=cli_actor,
    )
    if progress_policy is not None:
        store.save_progress_policy(progress_policy, actor=cli_actor)
    store.register_machine(
        RegisterMachineRequest(
            machine_name=machine_name,
            runtime_id=runtime_id,
            shared_root=shared_root,
            host_id=host_id,
            registration_generation=binding_gen,
        ),
        actor=cli_actor,
    )
    prepared = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=command,
                    working_directory=os.fspath(workdir),
                    lane=Lane.CPU,
                    requested_cpus=1,
                    env=TaskEnvSpec(inherit_mode="none", explicit_env={"P0_G3_OK": "1"}),
                    placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(machine_name,)),
                ),
            ),
            idempotency_key="p0-g3-sub-1",
        ),
        actor=cli_actor,
    )
    submitted = store.continue_submission(
        prepared.operation_id, ExpectedRevision(prepared.prepared_rev), actor=cli_actor
    )
    task_id = submitted.task_ids[0]
    acq_id = AcquisitionId("acq-p0-g3-1")
    launch_id = LaunchId("f" * 32)
    obs = _clock_obs("obs-p0-g3-claim")
    claim = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=TxId("tx-p0-g3-claim-1"),
            machine_name=machine_name,
            acquisition_id=acq_id,
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=TxId("tx-p0-g3-auth-1"),
            attempt_id=claim.active_claim.attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            machine_name=machine_name,
            acquisition_id=acq_id,
            launch_id=launch_id,
            caller_clock=obs,
        ),
        actor=agent_actor,
    )
    assert auth.status == "authorized"
    return {
        "shared_root": shared_root,
        "runtime_root": runtime_root,
        "task_id": task_id,
        "attempt_id": claim.active_claim.attempt_id,
        "attempt_number": claim.active_claim.attempt_number,
        "fencing_token": claim.active_claim.fencing_token,
        "acquisition_id": acq_id,
        "launch_id": launch_id,
    }


def _invoke_cli(
    argv: Sequence[str],
    *,
    runtime_root: Path,
    cwd: Path,
    stdout: io.StringIO | None = None,
    stderr: io.StringIO | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str, str]:
    out = io.StringIO() if stdout is None else stdout
    err = io.StringIO() if stderr is None else stderr
    env_map = {"TERM": "dumb", "NO_COLOR": "1", "QEXP_MACHINE_RUNTIME_ROOT": os.fspath(runtime_root)}
    if env is not None:
        env_map.update(env)
    rc = entry_cli.main(
        list(argv),
        runtime_root=runtime_root,
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        cwd=cwd,
        env=env_map,
    )
    return rc, out.getvalue(), err.getvalue()


def _assert_not_error_envelope(parsed: Any, argv: Sequence[str]) -> dict[str, Any]:
    assert isinstance(parsed, dict) and len(parsed) > 0, f"{argv} returned empty or non-object JSON: {parsed!r}"
    assert parsed.get("ok") is not False, f"{argv} returned error envelope: {parsed!r}"
    assert "error" not in parsed or parsed["error"] is None, f"{argv} returned error field: {parsed!r}"
    return parsed


@pytest.fixture()
def volatile_allowed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    orig_resolve = MachinePaths.resolve

    def _patched_resolve(
        cls: type[MachinePaths],
        root: Path | str | None = None,
        *,
        env: Any = None,
        allow_volatile_for_test: bool = False,
        mountinfo_text: str | None = None,
    ) -> MachinePaths:
        del allow_volatile_for_test
        return orig_resolve(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_patched_resolve))
    yield


@pytest.fixture()
def cli_world(tmp_path: Path, volatile_allowed: None) -> tuple[Path, Path, Path]:
    rt_root = tmp_path / "runtime"
    proj_dir = tmp_path / "project"
    proj_dir.mkdir()
    init_agent_runtime(rt_root, machine_name="host-p0", agent_mode="on_demand", allow_volatile_for_test=True)
    res = init_project(proj_dir, machine_name="host-p0")
    register_project(rt_root, res.shared_root, enabled=True, machine_name="host-p0", allow_volatile_for_test=True)
    actor = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("host-p0"))
    cert = MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=os.fspath(res.shared_root),
        qualified_at=_NOW_UTC,
        endpoints=("host-p0", "host-p1"),
        report_digest=Digest("a" * 64),
        checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
    )
    ProjectStore(res.shared_root, storage=DurableStore()).write_mount_qualification(cert, actor=actor)
    return rt_root, proj_dir, res.shared_root


# ===========================================================================
# 1. Fresh `python -I` Isolation Suite (closes §8.4 P0-C8/P6)
# ===========================================================================


def test_probe0_root_package_fresh_python_I_isolation() -> None:
    """Probe 0: importing root ``qqtools.plugins.qexp`` alone loads zero heavy subpackages."""
    script = (
        f"import sys; sys.path.insert(0, {os.fspath(SRC_ROOT)!r}); "
        f"import {PKG_NAME}; "
        f"from {PKG_NAME}.storage.codec import canonical_json_bytes; "
        "print(canonical_json_bytes({'modules': sorted(sys.modules)}).decode('utf-8'))"
    )
    proc = _run_fresh_python_i(script, pythonpath=SRC_ROOT)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    payload = _decode_json(proc.stdout.strip().splitlines()[-1])
    forbidden = _find_forbidden_modules(
        payload["modules"],
        (
            f"{PKG_NAME}.app",
            f"{PKG_NAME}.entry",
            f"{PKG_NAME}.agent",
            f"{PKG_NAME}.execution",
            f"{PKG_NAME}.projections",
            f"{PKG_NAME}.project",
            f"{PKG_NAME}.machine",
            f"{PKG_NAME}.isolation",
            "qqtools.plugins.qexp_v2",
            "rich",
        ),
    )
    assert forbidden == [], f"root package loaded heavy subpackages: {forbidden}"


def test_probe1_sdk_candidate_fresh_python_I_isolation(tmp_path: Path) -> None:
    """Probe 1: 3-file pure-stdlib SDK obeys exhaustive stdlib/builtin allowlist and exact 3-file inventory."""
    sdk_pkg_dir = SDK_CANDIDATE_ROOT / "qqtools" / "qexp"
    actual_py_files = {p.name for p in sdk_pkg_dir.iterdir() if p.is_file() and p.suffix == ".py"}
    assert actual_py_files == {"__init__.py", "_wire_v3.py", "progress.py"}, actual_py_files

    mailbox = tmp_path / "progress.json"
    allowed_roots = sorted(sys.stdlib_module_names | set(sys.builtin_module_names) | {"__main__", "qqtools"})
    script = f"""
import sys
from pathlib import Path
sys.path.insert(0, {os.fspath(SDK_CANDIDATE_ROOT)!r})
import qqtools.qexp
import qqtools.qexp._wire_v3 as wire_v3
from qqtools.qexp import progress
sdk_dir = Path({os.fspath(sdk_pkg_dir)!r})
for mod in (qqtools.qexp, wire_v3, progress):
    assert Path(mod.__file__).parent == sdk_dir, f"wrong origin for {{mod}}: {{mod.__file__}}"
ok = progress.update(
    stage="train",
    current=3,
    total=10,
    unit="steps",
    message="p0 probe",
    metrics={{"loss": 0.25, "step": 3}},
    overall=progress.Counter(current=1, total=5, unit="epochs", label="overall"),
)
assert ok is True
assert progress.flush(timeout=2.0) is True
loaded = sorted(sys.modules)
allowed = set({allowed_roots!r})
bad_roots = sorted({{m.split(".", 1)[0] for m in loaded if m.split(".", 1)[0] not in allowed}})
bad_plugins = [m for m in loaded if m.startswith("qqtools.plugins")]
assert not bad_roots, f"non-stdlib top-level imports in SDK: {{bad_roots}}"
assert not bad_plugins, f"qqtools.plugins imported by SDK: {{bad_plugins}}"
print("PROBE1_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        capture_output=True,
        text=True,
        env=_clean_python_env(
            pythonpath=SDK_CANDIDATE_ROOT,
            extra={
                "QEXP_PROGRESS_PATH": os.fspath(mailbox),
                "QEXP_PROGRESS_INTERVAL_SECONDS": "1",
                "QEXP_PROGRESS_DETAIL": "1",
            },
        ),
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert "PROBE1_OK" in proc.stdout
    assert mailbox.is_file()
    data = decode_strict_json(mailbox.read_bytes(), max_bytes=16_384, record_type="progress_v3")
    assert data["protocol_version"] == 3
    assert data["activity"] == {"stage": "train", "current": 3, "total": 10, "unit": "steps", "message": "p0 probe"}
    assert data["overall"] == {"current": 1, "total": 5, "unit": "epochs", "label": "overall"}
    assert data["metrics"] == {"loss": 0.25, "step": 3}
    assert data["completeness"] == {"complete": True, "omitted_metrics": 0, "reasons": []}
    assert data["local_seq"] == 1


def test_probe2_entry_runner_normal_path_fresh_python_I_isolation(tmp_path: Path) -> None:
    """Probe 2: ``entry/runner.py`` normal attempt path runs end-to-end with zero upper-layer imports."""
    out_file = tmp_path / "runner_child.txt"
    child_code = (
        "import os, sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(f\"{os.environ.get('P0_G3_OK')}|{os.environ.get('QEXP_PROGRESS_PATH')}\", encoding='utf-8')"
    )
    proj_id = ProjectId("proj-p0-g3-runner")
    machine = MachineName("node-p0-runner")
    runtime_id = RuntimeId("1" * 64)
    binding_gen = Incarnation("bind-p0-1")
    ctx = _seed_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", child_code, os.fspath(out_file)),
        project_id=proj_id,
        machine_name=machine,
        runtime_id=runtime_id,
        binding_gen=binding_gen,
        progress_policy=ProgressPolicy(enabled=True, sample_interval_seconds=2.0, live_progress_mode="auto"),
    )
    runner_argv = build_runner_argv(
        shared_root=ctx["shared_root"],
        runtime_root=ctx["runtime_root"],
        runtime_id=runtime_id.value,
        project_id=proj_id.value,
        binding_gen=binding_gen.value,
        acquisition_id=ctx["acquisition_id"].value,
        task_id=ctx["task_id"].value,
        attempt_id=ctx["attempt_id"].value,
        attempt_number=ctx["attempt_number"],
        fencing_token=ctx["fencing_token"].value,
        launch_id=ctx["launch_id"].value,
    )
    forwarded = runner_argv[4:]
    script = (
        f"import sys; sys.path.insert(0, {os.fspath(SRC_ROOT)!r}); "
        f"from {PKG_NAME}.entry.runner import main; "
        f"from {PKG_NAME}.storage.codec import canonical_json_bytes; "
        "rc = main(sys.argv[1:]); "
        "print(canonical_json_bytes({'rc': rc, 'modules': sorted(sys.modules)}).decode('utf-8'))"
    )
    proc = _run_fresh_python_i(script, args=forwarded, pythonpath=SRC_ROOT)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    payload = _decode_json(proc.stdout.strip().splitlines()[-1])
    assert payload["rc"] == 0, f"runner failed: stderr={proc.stderr!r}"
    forbidden = _find_forbidden_modules(
        payload["modules"],
        (
            f"{PKG_NAME}.app",
            f"{PKG_NAME}.agent",
            f"{PKG_NAME}.machine",
            f"{PKG_NAME}.projections",
            f"{PKG_NAME}.isolation",
            "qqtools.plugins.qexp_v2",
            "rich",
        ),
    )
    assert forbidden == [], f"entry.runner normal path loaded forbidden modules: {forbidden}"
    expected_mailbox = os.fspath(progress_mailbox_path(ctx["runtime_root"], proj_id, ctx["attempt_id"]))
    assert out_file.read_text(encoding="utf-8") == f"1|{expected_mailbox}"


def test_probe3_entry_runner_guardian_short_path_fresh_python_I_isolation(tmp_path: Path) -> None:
    """Probe 3: ``entry/runner.py --guardian`` short path loads zero ``project`` or upper layers."""
    forbidden_prefixes = (
        f"{PKG_NAME}.project",
        f"{PKG_NAME}.app",
        f"{PKG_NAME}.agent",
        f"{PKG_NAME}.machine",
        f"{PKG_NAME}.projections",
        f"{PKG_NAME}.isolation",
        f"{PKG_NAME}.execution.runner",
        f"{PKG_NAME}.execution.launch_gate",
        f"{PKG_NAME}.execution.evidence",
        f"{PKG_NAME}.execution.process_probe",
        f"{PKG_NAME}.execution.runner_port",
        f"{PKG_NAME}.execution.supervisor",
        f"{PKG_NAME}.execution.launcher",
        "qqtools.plugins.qexp_v2",
        "rich",
    )
    script = (
        f"import sys; sys.path.insert(0, {os.fspath(SRC_ROOT)!r}); "
        f"from {PKG_NAME}.entry.runner import main; "
        f"from {PKG_NAME}.storage.codec import canonical_json_bytes; "
        "rc = main(sys.argv[1:]); "
        "print(canonical_json_bytes({'rc': rc, 'modules': sorted(sys.modules)}).decode('utf-8'))"
    )
    proc_fc = _run_fresh_python_i(
        script,
        args=("--guardian", "--expected-runner-pid", str(os.getpid()), "--fail-closed=p0-g3-probe"),
        pythonpath=SRC_ROOT,
    )
    assert proc_fc.returncode == 0, f"stdout={proc_fc.stdout!r}\nstderr={proc_fc.stderr!r}"
    payload_fc = _decode_json(proc_fc.stdout.strip().splitlines()[-1])
    assert payload_fc["rc"] == EX_CONFIG
    assert "fail-closed: p0-g3-probe" in proc_fc.stderr
    assert _find_forbidden_modules(payload_fc["modules"], forbidden_prefixes) == []

    marker = tmp_path / "guardian_ran.txt"
    proc_ok = _run_fresh_python_i(
        script,
        args=(
            "--guardian",
            "--expected-runner-pid",
            str(os.getpid()),
            "--",
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; Path(sys.argv[1]).write_text('ok', encoding='utf-8')",
            os.fspath(marker),
        ),
        pythonpath=SRC_ROOT,
    )
    assert proc_ok.returncode == 0, f"stdout={proc_ok.stdout!r}\nstderr={proc_ok.stderr!r}"
    payload_ok = _decode_json(proc_ok.stdout.strip().splitlines()[-1])
    assert payload_ok["rc"] == 0
    assert marker.read_text(encoding="utf-8") == "ok"
    assert _find_forbidden_modules(payload_ok["modules"], forbidden_prefixes) == []


def test_probe4_entry_worker_fresh_python_I_isolation() -> None:
    """Probe 4: ``entry/worker.py`` builds frozen 12-family registry and enforces positive ``app.*`` allowlist."""
    with tempfile.TemporaryDirectory(prefix="qexp-v2-p0-g3-worker-", dir="/tmp") as raw_dir:
        work_dir = Path(raw_dir)
        proj_id = ProjectId("proj-p0-g3-worker")
        machine = MachineName("node-p0-worker")
        runtime_id = RuntimeId("2" * 64)
        binding_gen = Incarnation("bind-p0-w1")
        ctx = _seed_authorized_task(
            work_dir,
            command=(sys.executable, "-c", "print('ok')"),
            project_id=proj_id,
            machine_name=machine,
            runtime_id=runtime_id,
            binding_gen=binding_gen,
        )
        _write_worker_registry(
            ctx["runtime_root"],
            ctx["shared_root"],
            project_id=proj_id,
            machine_name=machine,
            runtime_id=runtime_id,
            binding_gen=binding_gen,
        )
        forbidden_prefixes = (
            f"{PKG_NAME}.agent",
            f"{PKG_NAME}.machine",
            f"{PKG_NAME}.execution",
            "qqtools.plugins.qexp_v2",
            "rich",
        )
        script = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {os.fspath(SRC_ROOT)!r})
from {PKG_NAME}.entry.worker import StorageBindingAuthorityGuard, build_worker_registry
from {PKG_NAME}.isolation import (
    BindingKey, EpochFenceStore, OPERATION_CONTRACTS, ObserveScopeStateRequestPayload,
    OperationKind, PROTOCOL_VERSION, RequestEnvelope,
)
from {PKG_NAME}.isolation.worker import WorkerMutationFence
from {PKG_NAME}.kernel import (
    Epoch, Incarnation, MachineName, PrincipalKind, ProjectId, RequestId, Revision,
    RuntimeId, TxId, VerifiedActor, WorkBudget, WorkBudgetPolicy, effective_capabilities,
)
from {PKG_NAME}.storage.codec import canonical_json_bytes

rt, shared = Path({os.fspath(ctx["runtime_root"])!r}), {os.fspath(ctx["shared_root"])!r}
guard = StorageBindingAuthorityGuard(rt)
registry = build_worker_registry(rt, authority_guard=guard)
assert len(registry) == 12
assert set(registry.handlers.keys()) == set(OperationKind) == set(OPERATION_CONTRACTS)
bk = BindingKey(RuntimeId({runtime_id.value!r}), ProjectId({proj_id.value!r}), Incarnation({binding_gen.value!r}))
env = RequestEnvelope(
    PROTOCOL_VERSION, RuntimeId({runtime_id.value!r}), Epoch(1), RequestId("req-p0-g3"), TxId("tx-p0-g3"),
    OperationKind.OBSERVE_SCOPE_STATE, bk, shared, Revision(1), PrincipalKind.CLI, True,
    {{}}, 5000, ObserveScopeStateRequestPayload("drain_status"),
)
actor = VerifiedActor.for_principal(
    PrincipalKind.WORKER, machine_name=MachineName({machine.value!r}), delegator=PrincipalKind.CLI,
    capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.CLI),
    runtime_id=RuntimeId({runtime_id.value!r}), executor_epoch=Epoch(1),
    registration_generation=Incarnation({binding_gen.value!r}),
)
fence = WorkerMutationFence(EpochFenceStore(rt), env, authority_guard=guard)
registry.get(OperationKind.OBSERVE_SCOPE_STATE)(
    env, actor, fence, WorkBudget(WorkBudgetPolicy(), clock_ns=time.monotonic_ns)
)
print(canonical_json_bytes({{"handler_count": len(registry), "modules": sorted(sys.modules)}}).decode("utf-8"))
"""
        proc = _run_fresh_python_i(script, pythonpath=SRC_ROOT)
        assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
        payload = _decode_json(proc.stdout.strip().splitlines()[-1])
        assert payload["handler_count"] == 12
        modules: list[str] = payload["modules"]
        forbidden = _find_forbidden_modules(modules, forbidden_prefixes)
        assert forbidden == [], f"entry.worker loaded forbidden modules: {forbidden}"
        loaded_app = {m for m in modules if m == f"{PKG_NAME}.app" or m.startswith(f"{PKG_NAME}.app.")}
        disallowed_app = sorted(loaded_app - _WORKER_APP_ALLOWLIST)
        assert disallowed_app == [], f"entry.worker loaded app.* outside positive allowlist: {disallowed_app}"


def _wait_for_agent_active(
    proc: subprocess.Popen[str],
    instance_file: Path,
    *,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            pytest.fail(f"entry.agent exited prematurely ({proc.returncode}): stdout={out!r} stderr={err!r}")
        if instance_file.is_file():
            try:
                data = decode_strict_json(instance_file.read_bytes(), max_bytes=65_536, record_type="instance")
            except (OSError, ValueError):
                data = {}
            if (
                isinstance(data, dict)
                and data.get("phase") == "active"
                and data.get("ready") is True
                and data.get("process", {}).get("pid") == proc.pid
            ):
                return data
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for ACTIVE/ready=True in {instance_file}")


def test_probe5_entry_agent_live_daemon_fresh_python_I_isolation() -> None:
    """Probe 5 (closes §8.4 P0-C8/P6): live ``entry/agent.py`` reaches ACTIVE/ready=True cleanly isolated."""
    forbidden_prefixes = (
        f"{PKG_NAME}.project",
        f"{PKG_NAME}.projections",
        f"{PKG_NAME}.app.cli",
        f"{PKG_NAME}.app.queries",
        f"{PKG_NAME}.app.commands",
        f"{PKG_NAME}.app.progress",
        f"{PKG_NAME}.app.notifications.delivery",
        "qqtools.plugins.qexp_v2",
        "rich",
    )
    with tempfile.TemporaryDirectory(prefix="qexp-v2-p0-g3-agent-", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        paths = MachinePaths(base / "runtime")
        paths.ensure_layout()
        ident = MachineIdentity(paths)
        ident_rec = ident.load_or_initialize(seed="p0-g3-agent-seed", now_iso=_NOW_UTC)
        AgentLifecycleStore(paths).initialize_fresh(
            runtime_id=ident_rec.runtime_id,
            registry_revision=Revision(0),
            now_iso=_NOW_UTC,
        )
        MachineConfigStore(paths).save_config(
            AgentConfig(
                schema_version=2,
                revision=Revision(1),
                machine_name=MachineName("node-p0-agent"),
                agent_mode="daemon",
                loop_interval_s=0.1,
                updated_at=_NOW_UTC,
            ),
            expected_revision=None,
        )
        shared_root = base / "shared_proj"
        shared_root.mkdir()
        ProjectRegistry(paths).upsert_binding(
            ProjectBinding(
                project_id=ProjectId("proj-p0-agent"),
                shared_root=os.fspath(shared_root),
                machine_name=MachineName("node-p0-agent"),
                enabled=True,
                binding_generation=Incarnation("inc-p0-1"),
                runtime_id=ident_rec.runtime_id,
                runtime_root=os.fspath(paths.root),
            )
        )
        script = f"""
import sys
sys.path.insert(0, {os.fspath(SRC_ROOT)!r})
import {PKG_NAME}.entry.agent as entry_agent
from {PKG_NAME}.storage.codec import canonical_json_bytes

rc = entry_agent.main([
    "--machine-runtime-root", sys.argv[1],
    "--loop-interval", "0.1",
    "--available-gpus", "0",
])
print(canonical_json_bytes({{
    "rc": rc,
    "modules": sorted(sys.modules),
    "cleanup_loaded": "{PKG_NAME}.app.notifications.cleanup" in sys.modules,
}}).decode("utf-8"))
"""
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", script, os.fspath(paths.root)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env=_clean_python_env(pythonpath=SRC_ROOT),
        )
        try:
            active = _wait_for_agent_active(proc, paths.diagnostics_instance_file)
            assert active["ready"] is True
            assert active["phase"] == "active"

            proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=5.0)
            assert proc.returncode == 0, f"stdout={stdout!r}\nstderr={stderr!r}"
            payload = _decode_json(stdout.strip().splitlines()[-1])
            assert payload["rc"] == 0
            assert payload["cleanup_loaded"] is True
            forbidden = _find_forbidden_modules(payload["modules"], forbidden_prefixes)
            assert forbidden == [], f"entry.agent loaded forbidden modules: {forbidden}"

            stopped = decode_strict_json(
                paths.diagnostics_instance_file.read_bytes(), max_bytes=65_536, record_type="instance"
            )
            lifecycle = decode_strict_json(
                paths.agent_lifecycle_file.read_bytes(), max_bytes=65_536, record_type="lifecycle"
            )
            assert stopped["phase"] == "stopped"
            assert stopped["stop_reason"] == "signal_term"
            assert stopped["process"]["pid"] == proc.pid
            assert lifecycle["state"] == "STOPPED"
            assert lifecycle["owner_exited"] is True
            with pytest.raises(ProcessLookupError):
                os.killpg(proc.pid, 0)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            if proc.poll() is None:
                proc.wait(timeout=5.0)


def test_probe6a_entry_cli_fast_paths_fresh_python_I_isolation(tmp_path: Path) -> None:
    """Probe 6a: ``entry/cli.py`` fast paths exit 0 with zero dispatch/domain/rich imports."""
    rt_root = tmp_path / "fast-rt"
    proj_dir = tmp_path / "fast-proj"
    proj_dir.mkdir()
    forbidden_prefixes = (
        f"{PKG_NAME}.app.cli.dispatch",
        f"{PKG_NAME}.app.queries",
        f"{PKG_NAME}.app.commands",
        f"{PKG_NAME}.project",
        f"{PKG_NAME}.machine",
        f"{PKG_NAME}.agent",
        f"{PKG_NAME}.execution",
        f"{PKG_NAME}.projections",
        "qqtools.plugins.qexp_v2",
        "rich",
    )
    cases: tuple[tuple[str, list[str]], ...] = (
        ("help", ["--help"]),
        ("help_all", ["--help-all"]),
        ("help_options", ["help", "options"]),
        ("completion_bash", ["completion", "bash"]),
        ("complete", ["__complete", "--shell", "bash", "--cword", "1", "--", "qexp", "p"]),
        ("use_set", ["use", "--runtime-root", os.fspath(rt_root), os.fspath(proj_dir), "--json"]),
    )
    for label, argv in cases:
        script = (
            f"import sys; sys.path.insert(0, {os.fspath(SRC_ROOT)!r}); "
            f"from {PKG_NAME}.entry import cli; "
            f"rc = cli.main({argv!r}); "
            f"loaded = sorted(sys.modules); "
            f"bad = [m for m in loaded if any(m == p or m.startswith(p + '.') for p in {forbidden_prefixes!r})]; "
            f"assert rc == 0, f'{label} rc={{rc}}'; "
            f"assert not bad, f'{label} forbidden={{bad}}'"
        )
        proc = _run_fresh_python_i(script, pythonpath=SRC_ROOT)
        assert proc.returncode == 0, f"{label} failed:\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
        if label == "use_set":
            parsed = _assert_not_error_envelope(_decode_json(proc.stdout), argv)
            assert parsed["action"] == "set"
            assert parsed["shared_root"] == os.fspath(proj_dir / ".qexp")
        elif label == "completion_bash":
            assert "_qexp" in proc.stdout or "complete " in proc.stdout
        elif label == "complete":
            assert proc.stdout.strip()
        elif label == "help_options":
            assert "Expert Global Options" in proc.stdout
        else:
            assert "usage:" in proc.stdout


def test_probe6b_entry_cli_status_json_fresh_python_I_isolation() -> None:
    """Probe 6b: live ``entry.cli status --json`` on persistent ``/tmp`` enforces the ``09-app.md:622`` forbidden boundary."""
    forbidden_prefixes = (
        "rich",
        "qqtools.plugins.qexp_v2",
        f"{PKG_NAME}.agent.idle_controller",
        f"{PKG_NAME}.agent.local_lanes",
        f"{PKG_NAME}.agent.local_probes",
        f"{PKG_NAME}.agent.daemon",
        f"{PKG_NAME}.agent.reactor",
        f"{PKG_NAME}.agent.dispatch",
        f"{PKG_NAME}.agent.working_set",
        f"{PKG_NAME}.agent.progress_mailbox",
        f"{PKG_NAME}.execution.idle_guardian",
        f"{PKG_NAME}.execution.guardian",
        f"{PKG_NAME}.execution.runner",
    )
    with tempfile.TemporaryDirectory(prefix="qexp-v2-p0-g3-status-", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        rt_root = base / "runtime"
        proj_dir = base / "project"
        proj_dir.mkdir()
        init_agent_runtime(rt_root, machine_name="host-p0", agent_mode="on_demand")
        res = init_project(proj_dir, machine_name="host-p0")
        register_project(rt_root, res.shared_root, enabled=True, machine_name="host-p0")
        script = (
            f"import io, sys; from pathlib import Path; sys.path.insert(0, {os.fspath(SRC_ROOT)!r}); "
            f"from {PKG_NAME}.entry import cli; "
            f"from {PKG_NAME}.storage.codec import canonical_json_bytes; "
            "buf = io.StringIO(); "
            "rc = cli.main(['status', '--json'], runtime_root=Path(sys.argv[1]), stdout=buf, cwd=Path(sys.argv[2]), "
            "env={'TERM': 'dumb', 'NO_COLOR': '1', 'QEXP_MACHINE_RUNTIME_ROOT': sys.argv[1]}); "
            "print(canonical_json_bytes({'rc': rc, 'out': buf.getvalue(), 'modules': sorted(sys.modules)}).decode('utf-8'))"
        )
        proc = _run_fresh_python_i(script, args=(os.fspath(rt_root), os.fspath(proj_dir)), pythonpath=SRC_ROOT)
        assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
        envelope = _decode_json(proc.stdout.strip().splitlines()[-1])
        assert envelope["rc"] == 0, f"status --json failed: {envelope['out']!r} stderr={proc.stderr!r}"
        parsed = _assert_not_error_envelope(_decode_json(envelope["out"]), ("status", "--json"))
        assert parsed["machine_name"] == "host-p0"
        forbidden = _find_forbidden_modules(envelope["modules"], forbidden_prefixes)
        assert forbidden == [], f"entry.cli status --json loaded forbidden modules: {forbidden}"


# ===========================================================================
# 2. Full 99-Leaf & 61-OutputKind No-`rich` Black-Box Parity Suite
# ===========================================================================


def _build_all_61_sample_payloads() -> dict[OutputKind, Any]:
    verified = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)
    meta = ObservationMeta(
        observed_at=_NOW_UTC,
        project_id="proj-p0-g3",
        shared_root="/shared/proj",
        machine_name="g3",
        coverage=verified,
    )
    proj_res = ProjectResolution(
        shared_root=Path("/shared/proj/.qexp"),
        project_root=Path("/shared/proj"),
        project_id=ProjectId("proj-p0-g3"),
        source="cli",
        machine_name=MachineName("g3"),
    )
    long_tid = "p0-g3-experiment-alpha-very-long-copyable-task-id-0123456789abcdef"
    att_id = "att-0001-p0-g3"
    attempt = AttemptDetailView(
        attempt_id=att_id,
        task_id=long_tid,
        attempt_number=1,
        phase="running",
        machine_name="g3",
        lane="gpu",
        started_at="2026-12-22T09:50:00Z",
        gpu_ids=(0,),
        fencing_token=7,
        launch_id="launch-p0-g3",
        log_path="/shared/proj/.qexp/logs/t1.log",
    )
    attempt_sum = AttemptSummaryView(
        attempt_id=att_id,
        task_id=long_tid,
        attempt_number=1,
        phase="failed",
        machine_name="g3",
        exit_code=1,
        reason=ReasonRef("execution", "process_absent"),
    )
    progress = ProgressView(
        status="active",
        source="v3_file",
        protocol_version=3,
        overall={"stage": "train", "current": 2, "total": 4, "unit": "epochs"},
        eta_seconds=90.0,
    )
    idle = QueueIdleSummary(
        configured_enabled=True,
        capability_status="degraded",
        training_admission_impact="may_block",
        lease_phase="held",
        resolved_gpu_ids=(0,),
        blocking_reasons=(ReasonRef("agent", "idle_lease_unverified"),),
        detail="Lease check overdue",
    )
    up_plan = UpPlan(
        project=proj_res,
        runtime_root="/var/lib/qexp/rt",
        register_project=True,
        start_agent=True,
        steps=("register", "start_agent"),
    )
    drain_res = DrainResult(outcome="drained", project=proj_res, drained_attempts=1, remaining_attempts=0)
    upgrade_res = UpgradeActionResult(
        action="status",
        code="NoActiveUpgrade",
        status="no_active_upgrade",
        schema_format=7,
        active_upgrade=False,
        changed=False,
        message="No active upgrade; Format-7 only.",
        guidance="Use external offline migration for legacy Format 5/6.",
        shared_root="/shared/proj/.qexp",
    )
    return {
        OutputKind.SUMMARY: PsSummaryView(
            coverage=verified,
            meta=meta,
            phase_counts={"running": 1, "queued": 1, "blocked": 0, "failed": 0, "succeeded": 2},
            paused_queued_count=0,
            total_tasks=4,
            active_sample=({"task_id": long_tid, "phase": "running", "name": "run-a", "requested_gpus": 1},),
            project_name="proj",
        ),
        OutputKind.HISTORY: HistoryPageView(
            coverage=verified,
            meta=meta,
            items=({"task_id": long_tid, "phase": "succeeded", "name": "done", "ended_at": _NOW_UTC},),
            next_cursor="cur-2",
            has_more=True,
            scanned_count=5,
        ),
        OutputKind.TASK_SHOW: TaskShowView(
            coverage=verified,
            meta=meta,
            task_id=long_tid,
            name="run-a",
            phase="running",
            group_name="grp-a",
            lane="gpu",
            requested_gpus=1,
            current_attempt=attempt,
            attempt_count=1,
            progress=progress,
        ),
        OutputKind.TASK_WATCH: TaskShowView(
            coverage=verified,
            meta=meta,
            task_id=long_tid,
            name="watch-a",
            phase="running",
            requested_gpus=1,
            current_attempt=attempt,
            attempt_count=1,
            progress=progress,
        ),
        OutputKind.TASK_WHY: TaskWhyView(
            coverage=verified,
            meta=meta,
            task_id=long_tid,
            phase="failed",
            ready=False,
            summary="Exited 1",
            reasons=("Process failed",),
            last_attempt=attempt_sum,
        ),
        OutputKind.TASK_LIST: TaskListView(
            coverage=verified,
            meta=meta,
            items=({"task_id": long_tid, "phase": "queued", "name": "list-a", "requested_gpus": 1},),
            total_matched=1,
            scanned_count=1,
        ),
        OutputKind.TASK_PAGE: TaskPageView(
            coverage=verified,
            meta=meta,
            items=({"task_id": long_tid, "phase": "queued", "name": "page-a", "requested_gpus": 1},),
            next_cursor="cur-p",
            has_more=True,
            scanned_count=1,
        ),
        OutputKind.TASK_WAIT: WaitResult(
            task_id=long_tid,
            terminal=True,
            phase="succeeded",
            elapsed_seconds=12.5,
            attempt_id=att_id,
            exit_code=0,
            coverage=verified,
            summary="Done",
        ),
        OutputKind.TASK_QUEUE_CONTROL: {
            "action": "gather",
            "outcome": "accepted",
            "task_id": long_tid,
            "worker": "g3",
            "message": "Accepted",
            "queue_rank": 0,
            "revision": 3,
        },
        OutputKind.TASK_RECOVER_PRELAUNCH: PrelaunchObservationView(
            coverage=verified,
            project_id="proj-p0-g3",
            attempt_id=att_id,
            status="eligible_for_recovery",
            intent_pending=True,
            launch_aborted_status="absent",
            responsibility_state="expired",
        ),
        OutputKind.DEPENDENCIES: {
            "task_id": long_tid,
            "action": "show",
            "status": "ok",
            "dependencies": ("dep-1",),
            "blocking_dependencies": ("dep-1",),
            "satisfied_dependencies": (),
            "revision": 2,
        },
        OutputKind.BATCH_MUTATION: BatchMutationResult(
            operation="retry",
            items=(
                BatchMutationItem(
                    task_id=TaskId("0123456789ab"),
                    status="applied",
                    message="Queued",
                    expected_rev=ExpectedRevision(Revision(1)),
                    new_rev=Revision(2),
                ),
            ),
            requested_count=1,
            applied_count=1,
            skipped_count=0,
            failed_count=0,
        ),
        OutputKind.MULTI_WAIT: MultiWaitResult(
            results=(
                WaitResult(task_id=long_tid, terminal=True, phase="succeeded", elapsed_seconds=3.0, coverage=verified),
            ),
            all_terminal=True,
            succeeded_count=1,
        ),
        OutputKind.SUBMISSION: SubmissionCommandResult(
            mode="command",
            outcome="committed",
            project=proj_res,
            operation_id="op-sub-1",
            idempotency_key="idem-sub-1",
            group_name="grp-a",
            task_ids=(long_tid,),
            prepared_rev=1,
        ),
        OutputKind.QUEUE: QueueView(
            coverage=verified,
            meta=meta,
            machines=(
                QueueMachineSummary(
                    machine_name="g3",
                    registration_status="enabled",
                    capacity_known=True,
                    visible_gpus=(0,),
                    usable_gpus=1,
                    free_cpus=4,
                    candidates=({"task_id": long_tid, "lane": "gpu", "queue_rank": 1, "reason": "waiting_gpus"},),
                ),
            ),
            shared_pools=(
                QueueSharedPoolSummary(
                    scope_key="group:grp-a", owner_key="grp-a", bucket_name="grp-a", lane="gpu", width=1, entry_count=1
                ),
            ),
            idle_summary=idle,
        ),
        OutputKind.GROUP_LIST: GroupListView(
            coverage=verified,
            meta=meta,
            groups=({"group_name": "grp-a", "dispatch_state": "active", "worker_count": 1, "task_count": 2},),
            total_count=1,
        ),
        OutputKind.GROUP_SHOW: GroupShowView(
            coverage=verified,
            meta=meta,
            group_name="grp-a",
            dispatch_state="active",
            worker_count=1,
            workers=({"machine_name": "g3", "state": "active", "usable_gpus": 1, "free_cpus": 4},),
            phase_counts={"running": 1, "queued": 1},
        ),
        OutputKind.GROUP_STATE_CHANGE: {
            "group_name": "grp-a",
            "action": "pause",
            "dispatch_state": "paused",
            "outcome": "accepted",
            "revision": 2,
        },
        OutputKind.GROUP_RETRY: {
            "group_name": "grp-a",
            "applied_count": 1,
            "skipped_count": 0,
            "failed_count": 0,
            "items": ({"task_id": long_tid, "status": "applied", "message": "Retried"},),
        },
        OutputKind.GROUP_CANCEL: {
            "group_name": "grp-a",
            "applied_count": 1,
            "skipped_count": 0,
            "failed_count": 0,
            "items": ({"task_id": long_tid, "status": "applied", "message": "Cancelled"},),
        },
        OutputKind.GROUP_WORKER_CHANGE: {
            "group_name": "grp-a",
            "action": "drain",
            "outcome": "accepted",
            "revision": 3,
            "total_count": 1,
            "workers": ({"machine_name": "g3", "state": "draining", "status": "ok", "message": "Draining"},),
        },
        OutputKind.GROUP_MACHINES: GroupWorkersView(
            coverage=verified,
            group_name="grp-a",
            workers=({"machine_name": "g3", "state": "active", "usable_gpus": 1, "free_cpus": 4},),
            total_count=1,
        ),
        OutputKind.GROUP_PROGRESS_POLICY: {
            "live_progress": True,
            "revision": 1,
            "source": "configured",
            "group_identity": {"name": "grp-a", "created_at": _NOW_UTC, "creation_operation_id": "op-1"},
        },
        OutputKind.MACHINES: MachineListView(
            coverage=verified,
            meta=meta,
            machines=(
                {
                    "machine_name": "g3",
                    "registration_status": "enabled",
                    "visible_gpus": (0,),
                    "usable_gpus": 1,
                    "free_cpus": 4,
                },
            ),
            total_count=1,
        ),
        OutputKind.AGENT_OPERATION: {
            "action": "started",
            "agent_state": "running",
            "pid": 1234,
            "agent_mode": "daemon",
            "message": "Ready",
        },
        OutputKind.AGENT_STATUS: AgentStatusView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="running",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            process_alive=True,
            idle_summary=idle,
        ),
        OutputKind.AGENT_CONFIG: {
            "machine_name": "g3",
            "agent_mode": "daemon",
            "visible_gpus": "0",
            "cpu_slots": 4,
            "revision": 1,
        },
        OutputKind.AGENT_READINESS: {
            "ready": True,
            "runtime_root": "/var/lib/qexp/rt",
            "projects": ({"project_id": "proj-p0-g3", "state": "ready", "reason": None, "write_eligible": True},),
        },
        OutputKind.IDLE_JOB: idle,
        OutputKind.SCHEDULER_DIAGNOSTICS: AgentDiagnosticsView(
            coverage=verified,
            runtime_root="/var/lib/qexp/rt",
            mode="active",
            telemetry_coverage="complete",
            summary_health_state="healthy",
            items=({"scope": "gpu", "state": "ok", "summary": "Nominal"},),
        ),
        OutputKind.CPU_LANE: {"machine_name": "g3", "free_slots": 4, "reserved_slots": 0, "capacity": 4, "revision": 1},
        OutputKind.GPU_POLICY: {
            "machine_name": "g3",
            "visible_gpu_ids": (0,),
            "draining_gpu_ids": (),
            "external_vram_policy": "ignore",
            "revision": 1,
        },
        OutputKind.MACHINE_IDENTITY_DIAGNOSIS: {
            "status": "ok",
            "summary": "Identity matches",
            "runtime_root": "/var/lib/qexp/rt",
            "expected_machine": "g3",
            "observed_machine": "g3",
            "checks": ({"name": "identity", "status": "ok", "summary": "Match"},),
        },
        OutputKind.STATUS: MachineStatusView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="running",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            healthy=True,
            machine_name="g3",
            agent_mode="daemon",
            agent_running=True,
        ),
        OutputKind.MACHINE_SHOW: MachineDetailView(
            coverage=verified,
            meta=meta,
            machine_name="g3",
            registration_status="enabled",
            visible_gpus=(0,),
            usable_gpus=1,
            free_cpus=4,
        ),
        OutputKind.AGENT_RESERVATIONS: ReservationsView(
            coverage=verified,
            runtime_root="/var/lib/qexp/rt",
            held_gpu_ids=(),
            held_cpu_slots=0,
            census_complete=True,
        ),
        OutputKind.MACHINE_STATUS: MachineStatusView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            lifecycle_state="running",
            summary_health_state="healthy",
            telemetry_coverage="complete",
            healthy=True,
            machine_name="g3",
            agent_mode="daemon",
            agent_running=True,
        ),
        OutputKind.MACHINE_DOCTOR: MachineDoctorView(
            coverage=verified,
            meta=meta,
            runtime_root="/var/lib/qexp/rt",
            healthy=True,
            checks=(DoctorCheckItem(name="agent", status="ok", summary="Healthy"),),
        ),
        OutputKind.PROJECT_DOCTOR: ProjectDoctorView(
            coverage=verified,
            meta=meta,
            shared_root="/shared/proj/.qexp",
            project_id="proj-p0-g3",
            schema_format=7,
            healthy=True,
            checks=(DoctorCheckItem(name="schema", status="ok", summary="Format 7 valid"),),
        ),
        OutputKind.MACHINE_INIT: {
            "runtime_root": "/var/lib/qexp/rt",
            "machine_name": "g3",
            "agent_mode": "daemon",
            "binding_count": 0,
        },
        OutputKind.PROJECT_OPERATION: drain_res,
        OutputKind.PROJECT_REGISTER: {
            "shared_root": "/shared/proj/.qexp",
            "project_id": "proj-p0-g3",
            "machine_name": "g3",
            "enabled": True,
            "status": "registered",
        },
        OutputKind.PROJECT_LIST: {
            "projects": (
                {
                    "project_id": "proj-p0-g3",
                    "shared_root": "/shared/proj/.qexp",
                    "machine_name": "g3",
                    "enabled": True,
                },
            ),
        },
        OutputKind.CONTEXT: SavedContextRecord(
            shared_root="/shared/proj/.qexp", project_id="proj-p0-g3", updated_at=_NOW_UTC
        ),
        OutputKind.CONFIG: ConfigUpdateResult(
            scope="machine",
            key="notifications.enabled",
            previous_value=False,
            new_value=True,
            changed=True,
            source_path="/var/lib/qexp/rt/notify.json",
        ),
        OutputKind.PROJECT_UP: UpResult(
            outcome="ready",
            plan=up_plan,
            completed_steps=("register", "start_agent"),
            agent_started=True,
            agent_status="running",
        ),
        OutputKind.PROJECT_DOWN: DownResult(
            outcome="drained",
            project=proj_res,
            agent_stopped=True,
            project_disabled=True,
            drain=drain_res,
        ),
        OutputKind.MOUNT_QUALIFICATION: MountQualificationCommandResult(
            shared_root="/shared/proj/.qexp",
            qualification_class="class_a",
            qualified=True,
            report_path="/shared/proj/.qexp/project/mount-qualification.json",
            checks=({"name": "atomic_rename", "passed": True, "rounds_completed": 8, "detail": "ok"},),
            summary="Qualified",
            report_digest="a" * 64,
            qualified_at=_NOW_UTC,
        ),
        OutputKind.DOCTOR_VERIFY: IntegrityVerifyView(
            shared_root="/shared/proj/.qexp",
            verified=True,
            checks=(DoctorCheckItem(name="schema", status="passed", summary="OK"),),
            coverage=verified,
        ),
        OutputKind.DOCTOR_REPAIR: {
            "shared_root": "/shared/proj/.qexp",
            "rank_repaired": True,
            "obligation_steps": 0,
            "obligations_drained": True,
        },
        OutputKind.CLEAN: {"dry_run": True, "candidates": (), "removed": (), "skipped": {}},
        OutputKind.OPERATION: OperationInspectView(
            operation_id="op-p0-g3", kind="submission", status="completed", phase="done", coverage=verified
        ),
        OutputKind.READY_INSPECT: ReadyIndexInspectView(
            shared_root="/shared/proj/.qexp", owner_count=0, catalog_present=True, coverage=verified
        ),
        OutputKind.PROJECT_BINDING: BindingInspectView(
            runtime_root="/var/lib/qexp/rt",
            project_id="proj-p0-g3",
            shared_root="/shared/proj/.qexp",
            canonical_shared_root="/shared/proj/.qexp",
            binding_gen="inc-1",
            enabled=True,
            consistent=True,
            coverage=verified,
        ),
        OutputKind.TASK_ATTEMPTS: TaskAttemptsView(
            task_id=long_tid, attempts=(attempt_sum,), total_count=1, coverage=verified
        ),
        OutputKind.TASK_ATTEMPT_SHOW: attempt,
        OutputKind.TASK_LOG_READ: TaskLogRangeView(
            task_id=long_tid,
            attempt_id=att_id,
            log_path="/shared/proj/.qexp/logs/t1.log",
            content="epoch 1\n",
            offset=0,
            bytes_read=8,
            total_bytes=8,
            eof=True,
            coverage=verified,
        ),
        OutputKind.UPGRADE_REGISTRY_STATUS: upgrade_res,
        OutputKind.UPGRADE_ADVANCE: upgrade_res,
        OutputKind.UPGRADE_PROJECT: upgrade_res,
        OutputKind.UPGRADE_REPAIR: upgrade_res,
    }


def test_all_99_leaves_examples_and_handlers_parse_without_rich() -> None:
    """All 99 frozen CLI leaves, ``Example:`` lines (matching exact ``CommandSpec``), and handlers pass without ``rich``."""
    with _block_rich_imports():
        with pytest.raises(ModuleNotFoundError):
            __import__("rich")
        parser = build_parser()
        leaves = iter_leaf_parsers(parser)
        assert len(leaves) == 99
        assert set(leaves.keys()) == _FROZEN_99_LEAVES
        expected_handlers: set[str] = set()
        for path, leaf in leaves.items():
            leaf_spec = get_command_spec(leaf)
            assert leaf_spec is not None, f"{' '.join(path)} missing leaf CommandSpec"
            help_text = leaf.format_help()
            example_lines = [
                line.strip() for line in help_text.splitlines() if line.strip().startswith("Example: qexp ")
            ]
            assert len(example_lines) == 1, f"{' '.join(path)} missing single Example line:\n{help_text}"
            tokens = shlex.split(example_lines[0].removeprefix("Example: qexp "))
            try:
                parsed = parser.parse_args(tokens)
            except SystemExit as exc:
                pytest.fail(f"{' '.join(path)} example {example_lines[0]!r} failed to parse (exit {exc.code})")
            assert get_command_spec(parsed) == leaf_spec, f"{' '.join(path)} example resolved to wrong CommandSpec"
            expected_handlers.add(leaf_spec.handler)
        assert len(expected_handlers) == 99
        assert expected_handlers == set(dispatch.HANDLER_REGISTRY)
        assert "rich" not in sys.modules


def test_all_61_output_kinds_render_human_and_json_byte_identical_no_rich() -> None:
    """All 61 ``OutputKind``s render cleanly across all 8 human + 8 JSON contexts with byte-identical JSON and zero ``rich``."""
    with _block_rich_imports():
        assert len(OutputKind) == 61
        assert {kind.value for kind in OutputKind} == _FROZEN_61_OUTPUT_KIND_VALUES
        assert set(OUTPUT_CONTRACTS) == set(OutputKind)

        payloads = _build_all_61_sample_payloads()
        assert set(payloads) == set(OutputKind)

        combos = (
            (False, False, 80, False),
            (False, False, 120, False),
            (True, False, 80, False),
            (True, False, 120, False),
            (False, True, 80, True),
            (False, True, 120, True),
            (True, True, 80, True),
            (True, True, 120, True),
        )
        human_ctxs = tuple(
            RenderContext(format="human", details=d, color=c, unicode=True, terminal_width=w, is_tty=t)
            for d, c, w, t in combos
        )
        json_ctxs = tuple(
            RenderContext(format="json", details=d, color=c, unicode=True, terminal_width=w, is_tty=t)
            for d, c, w, t in combos
        )

        from dataclasses import fields as dc_fields
        from dataclasses import is_dataclass
        from enum import Enum

        from qqtools.plugins.qexp.storage.codec import StrictJsonCodec

        expected_codec = StrictJsonCodec(max_depth=_JSON_MAX_DEPTH)

        def _independent_json_value(val: Any) -> Any:
            if val is None or type(val) in (bool, int, float, str):
                return val
            if isinstance(val, Path):
                return str(val)
            if isinstance(val, ReasonRef):
                return {"namespace": val.namespace, "code": val.code}
            if isinstance(val, CoverageEnvelope):
                return {
                    "state": val.state.value,
                    "verdict": val.verdict.value,
                    "reason": None
                    if val.reason is None
                    else {"namespace": val.reason.namespace, "code": val.reason.code},
                    "dirty_scope_ids": [scope.value for scope in val.dirty_scope_ids],
                    "omitted_count": val.omitted_count,
                    "overflow_count": val.overflow_count,
                    "full_rescan_required": val.full_rescan_required,
                }
            if isinstance(val, Enum):
                return _independent_json_value(val.value)
            if isinstance(val, Mapping):
                return {str(k): _independent_json_value(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [_independent_json_value(item) for item in val]
            if isinstance(val, (set, frozenset)):
                items = [_independent_json_value(item) for item in val]
                return sorted(items, key=lambda x: expected_codec.encode_canonical_bytes(x).decode("utf-8"))
            if is_dataclass(val) and not isinstance(val, type):
                to_dict = getattr(val, "to_dict", None)
                if callable(to_dict):
                    return _independent_json_value(to_dict())
                return {f.name: _independent_json_value(getattr(val, f.name)) for f in dc_fields(val)}
            to_dict = getattr(val, "to_dict", None)
            if callable(to_dict):
                return _independent_json_value(to_dict())
            if hasattr(val, "value") and type(val).__module__.startswith("qqtools."):
                return _independent_json_value(val.value)
            raise TypeError(f"Unexpected test payload type: {type(val).__name__}")

        for kind in sorted(OutputKind, key=lambda k: k.value):
            payload = payloads[kind]
            out = CliOutput(kind=kind, payload=payload)
            for ctx in human_ctxs:
                rendered = render(out, ctx)
                assert isinstance(rendered, str) and rendered.strip(), f"{kind.value} rendered empty for {ctx}"
                if not ctx.color:
                    assert "\x1b[" not in rendered, f"{kind.value} leaked ANSI in plain mode"
                else:
                    assert strip_ansi(rendered).strip(), f"{kind.value} rendered only ANSI codes"

            expected_obj = _independent_json_value(payload)
            assert isinstance(expected_obj, dict) and expected_obj, f"{kind.value}: empty expected JSON object"
            expected_json = (
                expected_codec.encode_pretty_bytes(expected_obj, record_type="cli_output").decode("utf-8").rstrip("\n")
            )
            assert _decode_json(expected_json) == expected_obj
            for ctx in json_ctxs:
                rendered_json = render(out, ctx)
                assert rendered_json == expected_json, f"{kind.value}: JSON mismatch for {ctx}"

        assert "rich" not in sys.modules


def test_no_rich_cli_import_and_parity_fresh_subprocess() -> None:
    """Install ``rich`` blocker BEFORE importing any ``qexp_v2`` CLI module in a fresh ``python -I`` process."""
    script = f"""
import importlib.abc, shlex, sys

class BlockRich(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "rich" or fullname.startswith("rich."):
            raise ModuleNotFoundError("No module named 'rich'", name=fullname)
        return None

sys.meta_path.insert(0, BlockRich())
sys.path.insert(0, {os.fspath(SRC_ROOT)!r})

from {PKG_NAME}.entry import cli
from {PKG_NAME}.app.cli import dispatch
from {PKG_NAME}.app.cli.output import OUTPUT_CONTRACTS, OutputKind
from {PKG_NAME}.app.cli.parser import build_parser
from {PKG_NAME}.app.cli.spec import get_command_spec, iter_leaf_parsers
from {PKG_NAME}.storage.codec import canonical_json_bytes

parser = build_parser()
leaves = iter_leaf_parsers(parser)
assert len(leaves) == 99
for path, leaf in leaves.items():
    spec = get_command_spec(leaf)
    lines = [ln.strip() for ln in leaf.format_help().splitlines() if ln.strip().startswith("Example: qexp ")]
    assert len(lines) == 1, path
    parsed = parser.parse_args(shlex.split(lines[0].removeprefix("Example: qexp ")))
    assert get_command_spec(parsed) == spec, path

assert len(dispatch.HANDLER_REGISTRY) == 99
assert len(OutputKind) == 61
assert set(OUTPUT_CONTRACTS) == set(OutputKind)
assert cli.main(["--help"]) == 0
assert not any(m == "rich" or m.startswith("rich.") for m in sys.modules)
print(canonical_json_bytes({{"leaves": len(leaves), "handlers": len(dispatch.HANDLER_REGISTRY), "output_kinds": len(OutputKind)}}).decode("utf-8"))
"""
    proc = _run_fresh_python_i(script, pythonpath=SRC_ROOT)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    result = _decode_json(proc.stdout.strip().splitlines()[-1])
    assert result == {"leaves": 99, "handlers": 99, "output_kinds": 61}


def test_watch_ps_queue_show_append_and_ansi_tty_no_rich(
    cli_world: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ps --watch``, ``queue --watch``, and ``show --watch`` pass in append and TTY ``AnsiCanvas`` modes without ``rich``."""
    rt_root, proj_dir, _ = cli_world
    rc_run, out_run, err_run = _invoke_cli(
        ["run", "-p", os.fspath(proj_dir), "--no-activate", "--json", "--", "echo", "watch-p0"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_run == 0, f"err={err_run} out={out_run}"
    task_id = _decode_json(out_run)["task_ids"][0]

    commands = (
        ["ps", "-p", os.fspath(proj_dir), "--watch", "--interval", "1"],
        ["queue", "-p", os.fspath(proj_dir), "--watch", "--interval", "1"],
        ["show", "-p", os.fspath(proj_dir), task_id, "--watch", "--interval", "1"],
    )
    orig_watch = watch.WatchLoop

    with _block_rich_imports():

        class _AppendWatch(orig_watch):  # type: ignore[misc,valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["max_iterations"] = 1
                kwargs["sleep"] = lambda _s: None
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(handlers_everyday, "WatchLoop", _AppendWatch)
        for argv in commands:
            rc, out, err = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
            assert rc == 0, f"append {argv} failed: err={err} out={out}"
            assert "UTC]" in out and out.strip(), f"append {argv} missing timestamp frame: {out!r}"
            assert "\x1b[" not in out, f"append {argv} leaked ANSI: {out!r}"

        class _AnsiWatch(orig_watch):  # type: ignore[misc,valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["max_iterations"] = 2
                kwargs["sleep"] = lambda _s: None
                super().__init__(*args, **kwargs)
                assert self.mode == "ansi", f"expected real terminfo ansi mode, got {self.mode!r}"

        monkeypatch.setattr(handlers_everyday, "WatchLoop", _AnsiWatch)
        master_fd, slave_fd = pty.openpty()
        try:
            for argv in commands:
                tty_out = _SimulatedTtyStream(slave_fd)
                rc, out, err = _invoke_cli(
                    argv,
                    runtime_root=rt_root,
                    cwd=proj_dir,
                    stdout=tty_out,
                    env={"TERM": "xterm-256color", "NO_COLOR": ""},
                )
                assert rc == 0, f"ansi {argv} failed: err={err} out={out!r}"
                assert watch.ANSI_HIDE_CURSOR in out, f"ansi {argv} did not hide cursor"
                assert watch.ANSI_RESTORE_CURSOR in out, f"ansi {argv} did not restore cursor"
                assert watch.ANSI_CLEAR_TO_END in out, f"ansi {argv} did not redraw in place"
                assert strip_ansi(out).strip()
        finally:
            os.close(master_fd)
            os.close(slave_fd)

        assert "rich" not in sys.modules


# ===========================================================================
# 3. Full `chmod -R a-w` Read-Only CLI Gate (shared_root + runtime_root)
# ===========================================================================


def test_full_chmod_readonly_cli_gate_all_32_handlers_and_conditionals(
    cli_world: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 32 ``_READ_ONLY_HANDLERS`` plus conditional read-only forms succeed with zero writes/locks on both read-only trees."""
    from qqtools.plugins.qexp.app.commands import admin_ops as _admin_ops

    monkeypatch.setattr(_admin_ops, "observe_local_clock", lambda policy=None: _clock_obs("obs-p0-g3-retire"))
    rt_root, proj_dir, shared_root = cli_world
    proj_arg = os.fspath(proj_dir)

    rc_g, out_g, err_g = _invoke_cli(
        ["group", "create", "-p", proj_arg, "grp-ro", "--workers", "host-p0", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_g == 0, f"group create failed: err={err_g} out={out_g}"

    rc_r1, out_r1, err_r1 = _invoke_cli(
        ["run", "-p", proj_arg, "--group", "grp-ro", "--no-activate", "--json", "--", "echo", "t1"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_r1 == 0, f"run t1 failed: err={err_r1} out={out_r1}"
    r1_data = _assert_not_error_envelope(_decode_json(out_r1), ("run", "t1"))
    tid1_str: str = r1_data["task_ids"][0]
    tid1 = TaskId(tid1_str)
    op1_id: str = r1_data["operation"]["id"]

    rc_r2, out_r2, err_r2 = _invoke_cli(
        ["run", "-p", proj_arg, "--group", "grp-ro", "--no-activate", "--json", "--", "echo", "t2"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_r2 == 0, f"run t2 failed: err={err_r2} out={out_r2}"
    tid2_str: str = _assert_not_error_envelope(_decode_json(out_r2), ("run", "t2"))["task_ids"][0]

    rc_r3, out_r3, err_r3 = _invoke_cli(
        ["run", "-p", proj_arg, "--group", "grp-ro", "--no-activate", "--json", "--", "echo", "t3"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_r3 == 0, f"run t3 failed: err={err_r3} out={out_r3}"
    tid3_str: str = _assert_not_error_envelope(_decode_json(out_r3), ("run", "t3"))["task_ids"][0]
    rc_c3, out_c3, err_c3 = _invoke_cli(
        ["cancel", "-p", proj_arg, tid3_str, "--yes", "--json"],
        runtime_root=rt_root,
        cwd=proj_dir,
    )
    assert rc_c3 == 0, f"cancel t3 failed: err={err_c3} out={out_c3}"

    pstore = ProjectStore(shared_root, storage=DurableStore())
    reg = pstore.reader.read_machine_registration(MachineName("host-p0"))
    assert reg is not None
    agent_actor = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=MachineName("host-p0"),
        runtime_id=reg.runtime_id,
        executor_epoch=Epoch(1),
        registration_generation=reg.registration_generation,
    )
    obs = _clock_obs("obs-p0-g3-ro")
    now_str = format_utc_seconds(datetime.now(timezone.utc))
    claim_res = pstore.commit_claim(
        CommitClaimRequest(
            task_id=tid1,
            tx_id=TxId("tx-p0-g3-ro-claim"),
            machine_name=MachineName("host-p0"),
            acquisition_id=AcquisitionId("acq-p0-g3-ro"),
            assigned_gpus=(0,),
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
            lease_ttl_seconds=600.0,
            updated_at=now_str,
        ),
        actor=agent_actor,
    )
    assert claim_res.status == "committed" and claim_res.active_claim is not None
    aid1 = claim_res.active_claim.attempt_id
    auth_res = pstore.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid1,
            tx_id=TxId("tx-p0-g3-ro-auth"),
            attempt_id=aid1,
            fencing_token=claim_res.active_claim.fencing_token,
            machine_name=MachineName("host-p0"),
            acquisition_id=AcquisitionId("acq-p0-g3-ro"),
            launch_id=LaunchId("e" * 32),
            caller_clock=obs,
            updated_at=now_str,
        ),
        actor=agent_actor,
    )
    assert auth_res.status == "authorized"

    log_bytes = b"epoch 1 loss=0.12\n"
    log_file = ProjectLayout(shared_root).logs_dir / tid1_str / f"{aid1.value}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_bytes(log_bytes)

    rep_data: dict[str, Any] = {}
    for _ in range(16):
        rc_rep, out_rep, err_rep = _invoke_cli(
            ["admin", "repair", "--project", proj_arg, "--json"],
            runtime_root=rt_root,
            cwd=proj_dir,
        )
        assert rc_rep == 0, f"admin repair failed: err={err_rep} out={out_rep}"
        rep_data = _assert_not_error_envelope(_decode_json(out_rep), ("admin", "repair"))
        if rep_data.get("complete"):
            break
    assert rep_data["complete"] is True
    assert rep_data["blocked_count"] == 0
    assert len(rep_data["phases_completed"]) >= 1

    # Complete matrix covering ALL 32 unconditional handlers in dispatch._READ_ONLY_HANDLERS.
    unconditional_matrix: tuple[tuple[str, list[str], tuple[int, ...], str], ...] = (
        ("porcelain_ps", ["ps", "-p", proj_arg, "--json"], (0,), "json"),
        ("porcelain_queue", ["queue", "-p", proj_arg, "--json"], (0,), "json"),
        ("porcelain_history", ["history", "-p", proj_arg, "--json"], (0,), "json"),
        ("porcelain_show", ["show", "-p", proj_arg, tid1_str, "--json"], (0,), "json"),
        ("porcelain_why", ["why", "-p", proj_arg, tid1_str, "--json"], (0,), "json"),
        ("porcelain_logs", ["logs", "-p", proj_arg, tid1_str], (0,), "raw"),
        ("porcelain_wait", ["wait", "-p", proj_arg, tid3_str, "--timeout", "5", "--json"], (1,), "json"),
        ("porcelain_status", ["status", "--json"], (0,), "json"),
        ("status", ["project", "status", "-p", proj_arg, "--json"], (0,), "json"),
        ("project_list", ["project", "list", "--json"], (0,), "json"),
        ("config_show", ["project", "config", "show", "-p", proj_arg, "--json"], (0,), "json"),
        ("task_list", ["task", "list", "-p", proj_arg, "--json"], (0,), "json"),
        ("task_dependencies_show", ["task", "dependencies", "show", "-p", proj_arg, tid1_str, "--json"], (0,), "json"),
        ("group_list", ["group", "list", "-p", proj_arg, "--json"], (0,), "json"),
        ("group_show", ["group", "show", "-p", proj_arg, "grp-ro", "--json"], (0,), "json"),
        ("group_worker_list", ["group", "worker", "list", "-p", proj_arg, "grp-ro", "--json"], (0,), "json"),
        ("machine_list", ["machine", "list", "-p", proj_arg, "--json"], (0,), "json"),
        ("machine_show", ["machine", "show", "-p", proj_arg, "host-p0", "--json"], (0,), "json"),
        ("porcelain_notify_show", ["notify", "show", "--json"], (0,), "json"),
        ("agent_status", ["agent", "status", "--json"], (0,), "json"),
        ("agent_diagnostics_active", ["agent", "diagnostics", "active", "--json"], (0,), "json"),
        ("agent_diagnostics_history", ["agent", "diagnostics", "history", "--json"], (0,), "json"),
        ("agent_reservations", ["agent", "reservations", "--json"], (0,), "json"),
        ("agent_config_show", ["agent", "config", "show", "--json"], (0,), "json"),
        ("agent_config_idle_job_show", ["agent", "config", "idle-job", "show", "--json"], (0,), "json"),
        ("admin_check", ["admin", "check", "--project", proj_arg, "--json"], (0, 1), "json"),
        ("project_binding", ["admin", "binding", "--project", proj_arg, "--json"], (0,), "json"),
        ("admin_ready_inspect", ["admin", "ready", "--project", proj_arg, "--json"], (0,), "json"),
        ("admin_operation_show", ["admin", "operation", op1_id, "--project", proj_arg, "--json"], (0,), "json"),
        ("task_attempts", ["admin", "attempts", tid1_str, "--project", proj_arg, "--json"], (0,), "json"),
        ("task_log_read", ["admin", "log", tid1_str, "--project", proj_arg, "--json"], (0,), "json"),
        ("admin_upgrade_status", ["admin", "upgrade", "status", "--json"], (0,), "json"),
    )
    covered_handlers = [h for h, _, _, _ in unconditional_matrix]
    assert len(covered_handlers) == len(set(covered_handlers)), "duplicate handler in read-only matrix"
    assert set(covered_handlers) == dispatch._READ_ONLY_HANDLERS

    conditional_matrix: tuple[tuple[str, list[str], tuple[int, ...]], ...] = (
        ("porcelain_gpus", ["gpus", "--json"], (0,)),
        ("porcelain_cpus", ["cpus", "--json"], (0,)),
        ("porcelain_doctor", ["doctor", "--json"], (0, 1)),
        ("agent_name", ["agent", "name", "--json"], (0,)),
        ("agent_diagnostics_repair_dry", ["agent", "diagnostics", "repair", "--dry-run", "--json"], (0,)),
        (
            "project_machine_retire_plan",
            ["admin", "retire", proj_arg, "--machine", "host-p0", "--plan", "--json"],
            (0,),
        ),
        ("admin_clean_dry", ["admin", "clean", "-p", proj_arg, "--dry-run", "--json"], (0,)),
        (
            "task_gather_dry",
            ["task", "gather", "-p", proj_arg, tid2_str, "--worker", "host-p0", "--dry-run", "--json"],
            (1,),
        ),
        ("task_ungather_dry", ["task", "ungather", "-p", proj_arg, tid2_str, "--dry-run", "--json"], (1,)),
    )

    shared_before = _snapshot_tree(shared_root)
    rt_before = _snapshot_tree(rt_root)
    io_counts: Counter[str] = Counter()
    lock_observer = _RecordingLockObserver()

    def _on_count(name: str, amount: int) -> None:
        io_counts[name] += amount

    with _chmod_trees_readonly(shared_root, rt_root):
        with observe_storage_io(on_count=_on_count), observe_lock_contention(lock_observer):
            # Human ps check
            rc_ps_h, out_ps_h, err_ps_h = _invoke_cli(["ps", "-p", proj_arg], runtime_root=rt_root, cwd=proj_dir)
            assert rc_ps_h == 0, f"ps human failed: err={err_ps_h} out={out_ps_h}"
            assert out_ps_h.strip()
            assert "read_only_violation" not in out_ps_h and "PermissionError" not in out_ps_h
            assert "read_only_violation" not in err_ps_h and "PermissionError" not in err_ps_h

            for handler_name, argv, allowed_rcs, mode in unconditional_matrix:
                if handler_name in ("porcelain_notify_show", "config_show"):
                    # storage/store.py strictly enforces 0o700 on private dirs (notifications/).
                    # First verify fail-closed rejection at 0o500, then verify read-only success at 0o700.
                    rc_500, out_500, _ = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
                    assert rc_500 == 1
                    err_500 = _decode_json(out_500)
                    assert err_500["ok"] is False
                    assert "0o700" in err_500["error"]["message"]
                    notif_dir = rt_root / "notifications"
                    notif_orig = stat.S_IMODE(os.lstat(notif_dir).st_mode)
                    os.chmod(notif_dir, 0o700)
                    try:
                        rc, out, err = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
                    finally:
                        os.chmod(notif_dir, notif_orig)
                else:
                    rc, out, err = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
                assert rc in allowed_rcs, f"{handler_name} ({argv}) rc={rc} not in {allowed_rcs}:\nout={out}\nerr={err}"
                assert "read_only_violation" not in out and "PermissionError" not in out
                assert "read_only_violation" not in err and "PermissionError" not in err
                if mode == "raw":
                    assert out == log_bytes.decode("utf-8"), f"raw logs mismatch: {out!r}"
                    continue
                parsed = _assert_not_error_envelope(_decode_json(out), argv)
                if handler_name == "porcelain_ps":
                    assert parsed["total_tasks"] == 3
                elif handler_name == "porcelain_queue":
                    assert isinstance(parsed["machines"], list) and len(parsed["machines"]) >= 1
                    assert isinstance(parsed["gather_statuses"], list) and len(parsed["gather_statuses"]) >= 1
                    assert parsed["coverage"]["state"] in {"verified", "incomplete", "partial", "unverified"}
                elif handler_name == "porcelain_history":
                    assert any(item["task_id"] == tid3_str for item in parsed["items"])
                elif handler_name == "porcelain_show":
                    assert parsed["task_id"] == tid1_str
                    assert parsed["current_attempt"]["attempt_id"] == aid1.value
                elif handler_name == "porcelain_why":
                    assert parsed["task_id"] == tid1_str
                    assert parsed["group_name"] == "grp-ro"
                    assert parsed["coverage"]["state"] in {"verified", "incomplete", "partial", "unverified"}
                elif handler_name == "porcelain_wait":
                    assert parsed["task_id"] == tid3_str
                    assert parsed["terminal"] is True and parsed["phase"] == "cancelled"
                    assert parsed["coverage"]["state"] == "verified"
                elif handler_name == "porcelain_status":
                    assert parsed["machine_name"] == "host-p0"
                    assert parsed["runtime_root"] == os.fspath(rt_root)
                elif handler_name == "status":
                    assert parsed["shared_root"] == os.fspath(shared_root)
                    assert parsed["schema_format"] == 7
                    assert parsed["total_tasks"] == 3
                    assert "host-p0" in parsed["registered_machines"]
                elif handler_name == "project_list":
                    assert parsed["count"] >= 1
                    assert any(p["shared_root"] == os.fspath(shared_root) for p in parsed["projects"])
                elif handler_name == "config_show":
                    assert {"launch_handoff", "lease", "progress"}.issubset(parsed)
                elif handler_name == "task_list":
                    listed_ids = {item["task_id"] for item in parsed["items"]}
                    assert {tid1_str, tid2_str}.issubset(listed_ids)
                elif handler_name == "task_dependencies_show":
                    assert parsed["task_id"] == tid1_str
                    assert isinstance(parsed["depends_on"], list)
                elif handler_name == "group_list":
                    assert any(g["group_name"] == "grp-ro" for g in parsed["items"])
                elif handler_name == "group_show":
                    assert parsed["group_name"] == "grp-ro"
                    assert parsed["worker_count"] == 1
                elif handler_name == "group_worker_list":
                    assert parsed["group_name"] == "grp-ro"
                    assert any(w["machine_name"] == "host-p0" for w in parsed["workers"])
                elif handler_name == "machine_list":
                    assert any(m["machine_name"] == "host-p0" for m in parsed["machines"])
                elif handler_name == "machine_show":
                    assert parsed["machine_name"] == "host-p0"
                    assert parsed["coverage"]["state"] in {"verified", "incomplete", "partial", "unverified"}
                elif handler_name == "porcelain_notify_show":
                    assert isinstance(parsed["enabled"], bool)
                    assert "destination" in parsed and "events" in parsed
                elif handler_name == "agent_status":
                    assert parsed["runtime_root"] == os.fspath(rt_root)
                    assert "idle_summary" in parsed and "coverage" in parsed
                elif handler_name == "agent_diagnostics_active":
                    assert parsed["mode"] == "active"
                    assert parsed["runtime_root"] == os.fspath(rt_root)
                elif handler_name == "agent_diagnostics_history":
                    assert parsed["mode"] == "history"
                    assert parsed["runtime_root"] == os.fspath(rt_root)
                elif handler_name == "agent_reservations":
                    assert parsed["runtime_root"] == os.fspath(rt_root)
                    assert "coverage" in parsed and "total_entries" in parsed
                elif handler_name == "agent_config_show":
                    assert isinstance(parsed["config"], dict)
                    assert parsed["config"]["machine_name"] == "host-p0"
                elif handler_name == "agent_config_idle_job_show":
                    assert "config" in parsed
                elif handler_name == "admin_check":
                    assert "checks" in parsed and "coverage" in parsed
                    assert isinstance(parsed["verified"], bool)
                    assert parsed["verified"] is (rc == 0)
                elif handler_name == "project_binding":
                    assert parsed["runtime_root"] == os.fspath(rt_root)
                    assert parsed["shared_root"] == os.fspath(shared_root)
                    assert parsed["canonical_shared_root"] == os.fspath(shared_root)
                    assert parsed["enabled"] is True
                elif handler_name == "admin_ready_inspect":
                    assert parsed["shared_root"] == os.fspath(shared_root)
                    assert isinstance(parsed["owner_count"], int)
                    assert "coverage" in parsed
                elif handler_name == "admin_operation_show":
                    assert parsed["operation_id"] == op1_id
                    assert "status" in parsed and "coverage" in parsed
                elif handler_name == "task_attempts":
                    assert any(a["attempt_id"] == aid1.value for a in parsed["attempts"])
                elif handler_name == "task_log_read":
                    assert parsed["attempt_id"] == aid1.value
                    assert parsed["content"] == log_bytes.decode("utf-8")
                elif handler_name == "admin_upgrade_status":
                    assert parsed["active_upgrade"] is False and parsed["schema_format"] == 7

            for handler_name, argv, allowed_rcs in conditional_matrix:
                rc, out, err = _invoke_cli(argv, runtime_root=rt_root, cwd=proj_dir)
                assert rc in allowed_rcs, f"{handler_name} ({argv}) rc={rc} not in {allowed_rcs}:\nout={out}\nerr={err}"
                assert "read_only_violation" not in out and "PermissionError" not in out
                assert "read_only_violation" not in err and "PermissionError" not in err
                parsed = _assert_not_error_envelope(_decode_json(out), argv)
                if handler_name == "porcelain_gpus":
                    assert "mode" in parsed and "discovery_status" in parsed
                elif handler_name == "porcelain_cpus":
                    assert isinstance(parsed["capacity"], int) and "revision" in parsed
                elif handler_name == "porcelain_doctor":
                    assert "checks" in parsed and "coverage" in parsed
                    assert isinstance(parsed["healthy"], bool)
                    assert parsed["healthy"] is (rc == 0)
                elif handler_name == "agent_name":
                    assert parsed["machine_name"] == "host-p0"
                elif handler_name == "agent_diagnostics_repair_dry":
                    assert parsed["dry_run"] is True and "active" in parsed
                elif handler_name == "project_machine_retire_plan":
                    assert parsed["machine_name"] == "host-p0"
                    assert len(parsed["plan_id"]) == 16
                elif handler_name == "admin_clean_dry":
                    assert parsed["dry_run"] is True and parsed["prepared_obligations"] == []
                    assert parsed["coverage_state"] == "verified"
                elif handler_name in {"task_gather_dry", "task_ungather_dry"}:
                    expected_op = "gather:dry_run" if handler_name == "task_gather_dry" else "ungather:dry_run"
                    assert parsed["operation"] == expected_op
                    assert parsed["applied_count"] == 0
                    assert parsed["skipped_count"] == 1
                    assert parsed["conflict_count"] == 0
                    assert parsed["failed_count"] == 0
                    item0 = parsed["items"][0]
                    assert item0["task_id"] == tid2_str
                    assert item0["status"] == "skipped"
                    assert item0["details"]["dry_run"] is True

    write_events = {k: v for k, v in io_counts.items() if k in _STORAGE_WRITE_COUNTERS and v > 0}
    assert write_events == {}, f"read-only CLI triggered storage write counters: {write_events}"
    exclusive_locks = [ev for ev in lock_observer.events if ev[1] == "exclusive"]
    assert exclusive_locks == [], f"read-only CLI attempted exclusive locks: {exclusive_locks}"

    assert _snapshot_tree(shared_root) == shared_before, "shared .qexp tree mutated during read-only CLI gate"
    assert _snapshot_tree(rt_root) == rt_before, "runtime root mutated during read-only CLI gate"
