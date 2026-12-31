#!/usr/bin/env python3
"""Run the shared qqtools preflight validation commands.

Environment setup is intentionally outside this script:
- local developers use ``./scripts/dev preflight`` (which invokes the shared
  ``unit`` environment's Python directly with ``.[full]``) or ``tox -e preflight``;
- GitHub-hosted CI executes parallel lanes via ``--lane`` across minimal
  no-torch environments (``static``, ``qexp-unit``, ``qexp-rep``) and one
  CPU-only PyTorch environment (``core-ml``).

Both paths execute this exact command manifest so validation semantics cannot
drift. The torch unit subtree runs in its own pytest process because it
exercises PyTorch/DataLoader multiprocessing behavior that should not inherit
process and thread state from the rest of the unit suite.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ci.test_workers import resolve_worker_count, xdist_args  # noqa: E402

PYTHON = sys.executable
THREAD_BOUNDED_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
QPIPELINE_LIVE_PROGRESS_SLOW_NODE = (
    "tests/integration/functional/test_qpipeline/test_qexp_live_progress.py::"
    "test_unchanged_qpipeline_command_reaches_task_show_progress"
)
RELEASE_SLOW_INTEGRATION_NODES = (
    "tests/integration/torch/test_qdataset_process_boundaries.py::test_dataloader_and_file_lock_process_boundaries",
    QPIPELINE_LIVE_PROGRESS_SLOW_NODE,
    "tests/integration/test_lmdb_reader_lifecycle.py::test_child_reopens_parent_readers_without_invalidating_parent",
    "tests/integration/test_lmdb_reader_lifecycle.py::test_gc_finalizer_cannot_deadlock_or_invalidate_inflight_lease",
    "tests/integration/test_local_responsibility_storage.py::test_incomplete_writer_marker_survives_transaction_and_replay_crashes",
    "tests/integration/test_local_responsibility_storage.py::test_process_crash_at_every_storage_boundary",
    "tests/integration/test_local_responsibility_storage.py::test_replay_itself_can_crash_repeatedly",
    "tests/integration/test_local_responsibility_storage.py::test_power_cut_model_restores_last_synced_directory",
    "tests/integration/test_local_responsibility_storage.py::test_redo_recovers_every_mixture_of_persisted_after_images",
    "tests/integration/test_local_responsibility_storage.py::test_initialization_resumes_after_every_process_crash_boundary",
    "tests/integration/test_local_responsibility_storage.py::test_cleanup_process_crashes_preserve_receipt_until_durable_deletion",
    "tests/integration/test_local_responsibility_storage.py::test_stage_build_replays_every_process_crash_without_changing_ownership",
)


VALID_LANES = ("all", "static", "qexp-unit", "qexp-rep", "core-ml")


def _static_commands() -> tuple[tuple[str, ...], ...]:
    return (
        (PYTHON, "-m", "ruff", "check", "src", "tests", "scripts"),
        (PYTHON, "-m", "ruff", "format", "--check", "src", "tests", "scripts"),
        (PYTHON, "scripts/checks/check_repository_governance.py"),
        (PYTHON, "scripts/checks/check_test_lanes.py"),
        (PYTHON, "scripts/checks/check_contract_matrix.py"),
    )


def _release_validate_command(
    release_base: str,
    release_head: str,
    release_actor: str,
) -> tuple[str, ...]:
    return (
        PYTHON,
        "scripts/checks/check_release_commit.py",
        "validate",
        "--base-ref",
        release_base,
        "--head-ref",
        release_head,
        "--actor",
        release_actor,
    )


def _qexp_unit_commands() -> tuple[tuple[str, ...], ...]:
    unit_workers = resolve_worker_count(cap=4)
    return (
        (
            PYTHON,
            "-m",
            "pytest",
            "tests/unit/qexp",
            *xdist_args(unit_workers, dist="loadscope"),
            "-q",
        ),
    )


def _core_ml_commands() -> tuple[tuple[str, ...], ...]:
    unit_workers = resolve_worker_count(cap=4)
    integration_workers = resolve_worker_count(cap=6)
    return (
        (
            PYTHON,
            "-m",
            "pytest",
            "tests/unit",
            "--ignore=tests/unit/torch",
            "--ignore=tests/unit/qexp",
            *xdist_args(unit_workers, dist="loadscope"),
            "-q",
        ),
        (PYTHON, "-m", "pytest", "tests/unit/torch", "-q"),
        (
            PYTHON,
            "-m",
            "pytest",
            "tests/integration",
            "--ignore=tests/integration/qexp",
            "-m",
            "not slow and not gpu and not ddp",
            *xdist_args(integration_workers, dist="loadfile"),
            "-q",
            "--durations=20",
        ),
    )


def _release_slow_integration_command() -> tuple[str, ...]:
    slow_workers = resolve_worker_count(cap=6)
    return (
        PYTHON,
        "-m",
        "pytest",
        *RELEASE_SLOW_INTEGRATION_NODES,
        *xdist_args(slow_workers, dist="load"),
        "-q",
        "--durations=20",
    )


def _common_commands() -> tuple[tuple[str, ...], ...]:
    unit_workers = resolve_worker_count(cap=4)
    integration_workers = resolve_worker_count(cap=6)
    return (
        *_static_commands(),
        (
            PYTHON,
            "-m",
            "pytest",
            "tests/unit",
            "--ignore=tests/unit/torch",
            *xdist_args(unit_workers, dist="loadscope"),
            "-q",
        ),
        (PYTHON, "-m", "pytest", "tests/unit/torch", "-q"),
        (
            PYTHON,
            "-m",
            "pytest",
            "tests/integration",
            "--ignore=tests/integration/qexp",
            "-m",
            "not slow and not gpu and not ddp",
            *xdist_args(integration_workers, dist="loadfile"),
            "-q",
            "--durations=20",
        ),
    )


def _representative_protocol_command() -> tuple[str, ...]:
    return (
        PYTHON,
        "-m",
        "pytest",
        "tests/integration/qexp/test_entrypoint_isolation.py",
        "tests/integration/qexp/protocols/test_storage_cas_and_mount.py",
        "tests/integration/qexp/protocols/test_project_truth_and_protocols.py",
        "tests/integration/qexp/protocols/test_agent_protocols.py",
        "-q",
    )


def _representative_lifecycle_command() -> tuple[str, ...]:
    return (
        PYTHON,
        "-m",
        "pytest",
        "--lifecycle-gate=representative",
        "tests/integration/qexp/test_agent_lifecycle_independence.py",
        "-k",
        "li01 or li02 or li04",
        "-q",
    )


def _feature_tail_commands() -> tuple[tuple[str, ...], ...]:
    return (
        _representative_protocol_command(),
        _representative_lifecycle_command(),
    )


def check_prerequisites() -> str | None:
    if sys.version_info[:2] != (3, 13):
        return (
            f"Preflight requires Python 3.13; got {sys.version_info.major}.{sys.version_info.minor}. "
            "Locally, run: ./scripts/dev preflight. In CI, verify the configured Python interpreter."
        )
    if sys.platform != "linux":
        return "Preflight requires Linux for the real-process lifecycle gate. Use a Linux development host."
    return None


LEGACY_RELEASE_PROFILE_ERROR = (
    "in-process --profile release is closed because qexp integration requires the isolated minimal "
    "no-rich environment; run `./scripts/dev preflight --profile release` instead"
)


def _validate_profile(value: str) -> str:
    if value == "release":
        raise argparse.ArgumentTypeError(LEGACY_RELEASE_PROFILE_ERROR)
    if value not in ("feature", "release-source"):
        raise argparse.ArgumentTypeError(f"invalid choice: {value!r} (choose from 'feature', 'release-source')")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        type=_validate_profile,
        metavar="{feature,release-source}",
        default="feature",
        help=(
            "release-source is partial validation and requires the separate qexp gate; "
            "for full local release preflight run ./scripts/dev preflight --profile release"
        ),
    )
    parser.add_argument(
        "--lane",
        choices=VALID_LANES,
        default="all",
        help="Execution lane subset for parallel CI orchestration (default: all)",
    )
    parser.add_argument("--release-base")
    parser.add_argument("--release-head")
    parser.add_argument("--release-actor")
    parser.add_argument(
        "--include-live-progress-slow",
        action="store_true",
        help="Also execute the qpipeline->qexp live-progress slow integration node under --profile feature",
    )
    parser.add_argument(
        "--include-slow-integration",
        action="store_true",
        help="Execute RELEASE_SLOW_INTEGRATION_NODES instead of the representative qexp subset under --profile feature",
    )
    parser.add_argument(
        "--include-lifecycle-representative",
        action="store_true",
        help="Also execute the 90s-budget representative qexp lifecycle gate under --profile feature --lane qexp-unit",
    )
    return parser


def _commands(
    profile: str,
    release_base: str | None,
    release_head: str | None,
    release_actor: str | None,
    include_live_progress_slow: bool = False,
    include_slow_integration: bool = False,
    lane: str = "all",
    include_lifecycle_representative: bool = False,
) -> tuple[tuple[str, ...], ...]:
    if lane not in VALID_LANES:
        _parser().error(f"invalid --lane choice: {lane!r}")
    if profile == "feature":
        if any(value is not None for value in (release_base, release_head, release_actor)):
            _parser().error("--release-base, --release-head, and --release-actor require --profile release-source")
        if include_lifecycle_representative and lane != "qexp-unit":
            _parser().error(
                "--include-lifecycle-representative is only supported with --profile feature --lane qexp-unit"
            )
        if lane == "all":
            if include_slow_integration and include_live_progress_slow:
                _parser().error("--include-slow-integration already includes --include-live-progress-slow")
            if include_slow_integration:
                return (*_common_commands(), _release_slow_integration_command())
            commands = (*_common_commands(), *_feature_tail_commands())
            if include_live_progress_slow:
                return (*commands, (PYTHON, "-m", "pytest", QPIPELINE_LIVE_PROGRESS_SLOW_NODE, "-q"))
            return commands
        if include_slow_integration:
            _parser().error("--include-slow-integration is only supported with --lane all")
        if include_live_progress_slow and lane != "core-ml":
            _parser().error("--include-live-progress-slow is only supported with --lane all or --lane core-ml")
        if lane == "static":
            return _static_commands()
        if lane == "qexp-unit":
            if include_lifecycle_representative:
                return (*_qexp_unit_commands(), _representative_lifecycle_command())
            return _qexp_unit_commands()
        if lane == "qexp-rep":
            return _feature_tail_commands()
        if lane == "core-ml":
            if include_live_progress_slow:
                return (*_core_ml_commands(), (PYTHON, "-m", "pytest", QPIPELINE_LIVE_PROGRESS_SLOW_NODE, "-q"))
            return _core_ml_commands()
    if profile == "release":
        _parser().error(LEGACY_RELEASE_PROFILE_ERROR)
    if profile != "release-source":
        _parser().error(f"invalid choice: {profile!r} (choose from 'feature', 'release-source')")
    if include_live_progress_slow:
        _parser().error("--include-live-progress-slow is only supported with --profile feature")
    if include_slow_integration:
        _parser().error("--include-slow-integration is only supported with --profile feature")
    if include_lifecycle_representative:
        _parser().error("--include-lifecycle-representative is only supported with --profile feature")
    if lane == "qexp-rep":
        _parser().error("--lane qexp-rep is only supported with --profile feature")
    if lane in ("all", "static"):
        if not all((release_base, release_head, release_actor)):
            _parser().error("--profile release-source requires --release-base, --release-head, and --release-actor")
        assert release_base is not None and release_head is not None and release_actor is not None
        validate_cmd = _release_validate_command(release_base, release_head, release_actor)
        if lane == "static":
            return (validate_cmd, *_static_commands())
        return (validate_cmd, *_common_commands(), _release_slow_integration_command())
    if any(value is not None for value in (release_base, release_head, release_actor)):
        _parser().error(
            "--release-base, --release-head, and --release-actor are only valid with --lane all or --lane static"
        )
    if lane == "qexp-unit":
        return _qexp_unit_commands()
    return (*_core_ml_commands(), _release_slow_integration_command())


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands = _commands(
        args.profile,
        args.release_base,
        args.release_head,
        args.release_actor,
        args.include_live_progress_slow,
        args.include_slow_integration,
        args.lane,
        args.include_lifecycle_representative,
    )
    error = check_prerequisites()
    if error:
        print(error, file=sys.stderr)
        return 1
    env = {**os.environ, **THREAD_BOUNDED_ENV}
    for command in commands:
        print(f"+ {' '.join(command)}", flush=True)
        completed = subprocess.run(command, cwd=REPO_ROOT, env=env, check=False)
        if completed.returncode != 0:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
