#!/usr/bin/env python3
"""Run the shared qqtools preflight validation commands.

Environment setup is intentionally outside this script:
- local developers use ``./scripts/dev preflight`` with ``.[full]``;
- GitHub-hosted CI installs an explicit CPU-only PyTorch environment.

Both paths execute this exact command list so validation semantics cannot drift.
The torch unit subtree runs in its own pytest process because it exercises
PyTorch/DataLoader multiprocessing behavior that should not inherit process and
thread state from the rest of the unit suite.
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


def _common_commands() -> tuple[tuple[str, ...], ...]:
    unit_workers = resolve_worker_count(cap=4)
    integration_workers = resolve_worker_count(cap=6)
    return (
        (PYTHON, "-m", "ruff", "check", "src", "tests", "scripts"),
        (PYTHON, "-m", "ruff", "format", "--check", "src", "tests", "scripts"),
        (PYTHON, "scripts/checks/check_repository_governance.py"),
        (PYTHON, "scripts/checks/check_test_lanes.py"),
        (PYTHON, "scripts/checks/check_contract_matrix.py"),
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


def _feature_tail_commands() -> tuple[tuple[str, ...], ...]:
    return (
        (
            PYTHON,
            "-m",
            "pytest",
            "tests/integration/qexp/test_entrypoint_isolation.py",
            "tests/integration/qexp/p0/test_storage_cas_and_mount.py",
            "tests/integration/qexp/p0/test_project_truth_and_protocols.py",
            "tests/integration/qexp/p0/test_agent_protocols.py",
            "-q",
        ),
        (
            PYTHON,
            "-m",
            "pytest",
            "--lifecycle-gate=representative",
            "tests/integration/qexp/test_agent_lifecycle_independence.py",
            "-k",
            "li01 or li02 or li04",
            "-q",
        ),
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
    return parser


def _commands(
    profile: str,
    release_base: str | None,
    release_head: str | None,
    release_actor: str | None,
    include_live_progress_slow: bool = False,
    include_slow_integration: bool = False,
) -> tuple[tuple[str, ...], ...]:
    if profile == "feature":
        if any(value is not None for value in (release_base, release_head, release_actor)):
            _parser().error("--release-base, --release-head, and --release-actor require --profile release-source")
        if include_slow_integration and include_live_progress_slow:
            _parser().error("--include-slow-integration already includes --include-live-progress-slow")
        if include_slow_integration:
            slow_workers = resolve_worker_count(cap=6)
            return (
                *_common_commands(),
                (
                    PYTHON,
                    "-m",
                    "pytest",
                    *RELEASE_SLOW_INTEGRATION_NODES,
                    *xdist_args(slow_workers, dist="load"),
                    "-q",
                    "--durations=20",
                ),
            )
        commands = (*_common_commands(), *_feature_tail_commands())
        if include_live_progress_slow:
            return (*commands, (PYTHON, "-m", "pytest", QPIPELINE_LIVE_PROGRESS_SLOW_NODE, "-q"))
        return commands
    if profile == "release":
        _parser().error(LEGACY_RELEASE_PROFILE_ERROR)
    if profile != "release-source":
        _parser().error(f"invalid choice: {profile!r} (choose from 'feature', 'release-source')")
    if include_live_progress_slow:
        _parser().error("--include-live-progress-slow is only supported with --profile feature")
    if include_slow_integration:
        _parser().error("--include-slow-integration is only supported with --profile feature")
    if not all((release_base, release_head, release_actor)):
        _parser().error("--profile release-source requires --release-base, --release-head, and --release-actor")
    slow_workers = resolve_worker_count(cap=6)
    return (
        (
            PYTHON,
            "scripts/checks/check_release_commit.py",
            "validate",
            "--base-ref",
            release_base,
            "--head-ref",
            release_head,
            "--actor",
            release_actor,
        ),
        *_common_commands(),
        (
            PYTHON,
            "-m",
            "pytest",
            *RELEASE_SLOW_INTEGRATION_NODES,
            *xdist_args(slow_workers, dist="load"),
            "-q",
            "--durations=20",
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    commands = _commands(
        args.profile,
        args.release_base,
        args.release_head,
        args.release_actor,
        args.include_live_progress_slow,
        args.include_slow_integration,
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
