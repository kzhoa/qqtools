"""Integration tests for ``storage/mount_qual.py`` (ST-08) and sealed ``storage.__all__`` exports."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import pytest

from qqtools.plugins.qexp import storage
from qqtools.plugins.qexp.storage import cas_cell, mount_qual
from qqtools.plugins.qexp.storage.errors import MountQualificationError, SymlinkRejectedError
from qqtools.plugins.qexp.storage.mount_qual import (
    FaultInjectedMountHooks,
    MountQualificationReport,
    run_single_host_qualification_sim,
    run_two_endpoint_probe_side,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

EXPECTED_CHECK_NAMES: tuple[str, ...] = (
    "atomic_link_excl",
    "fsync_durability_path",
    "flock_cross_endpoint_mutex",
    "flock_handoff_visibility",
    "class_a_exclusive_isolation",
)

EXPECTED_STORAGE_EXPORTS: frozenset[str] = frozenset(
    {
        # errors (22)
        "AlreadyExistsError",
        "AtomicReplaceError",
        "AtomicReplaceOutcome",
        "AtomicReplaceStage",
        "BlobCorruptionError",
        "CausalVerificationIndeterminateError",
        "CellDurabilityError",
        "InvalidFileTypeError",
        "IoBoundaryViolationError",
        "JournalCorruptionError",
        "LockFileReplacedError",
        "LockOrderViolationError",
        "MountQualificationError",
        "MutationFenceError",
        "OsProbeError",
        "ReadOnlyViolationError",
        "RecordSizeError",
        "StorageConfigurationError",
        "StorageError",
        "StrictJsonError",
        "StrictJsonErrorReason",
        "SymlinkRejectedError",
        # codec (15)
        "DEFAULT_MAX_JSON_DEPTH",
        "MappingKeyDiff",
        "StrictJsonCodec",
        "canonical_json_bytes",
        "canonical_json_digest",
        "decode_strict_json",
        "decode_strict_json_object",
        "encoded_json_size",
        "freeze_json_value",
        "inspect_mapping_keys",
        "require_mapping_exact_keys",
        "require_strict_bool",
        "require_strict_int",
        "require_strict_str",
        "thaw_json_value",
        # store (25)
        "DirectorySyncBatch",
        "DurableStore",
        "MutationFence",
        "assert_writable",
        "atomic_replace_advisory",
        "atomic_replace_bytes",
        "atomic_replace_json",
        "check_io_boundary",
        "check_mutation_fence",
        "create_if_absent_bytes",
        "create_if_absent_json",
        "ensure_directory",
        "ensure_file_and_parent_durable",
        "fenced_mutations",
        "forbid_root_io_guard",
        "fsync_directory",
        "observe_storage_io",
        "open_directory_nofollow",
        "read_bytes_limited",
        "read_bytes_limited_at",
        "read_json_limited",
        "read_json_limited_at",
        "read_only_guard",
        "sha256_bytes",
        "unlink_if_same_inode",
        # blobs (2)
        "BlobRef",
        "BlobStore",
        # locks (13)
        "LockAcquisition",
        "LockContentionObserver",
        "LockDomain",
        "LockHierarchy",
        "LockKey",
        "LockMode",
        "LockProbeState",
        "OccupiedSlotInfo",
        "SlotLeasePool",
        "assert_lock_stack_empty",
        "ensure_lock_file",
        "observe_lock_contention",
        "probe_lock_held",
        # cas_cell (13)
        "CasOutcome",
        "CellReadEmpty",
        "CellReadIndeterminate",
        "CellReadPresent",
        "CellReadResult",
        "CellSnapshot",
        "CompactionResult",
        "Lost",
        "StagingArea",
        "Unknown",
        "VersionedCasCell",
        "WinnerProof",
        "Won",
        # journal (22)
        "DecodedFrame",
        "DirectoryPage",
        "DirectoryScanner",
        "DirectoryStamp",
        "FrameDecodeResult",
        "FramedJournal",
        "JournalPosition",
        "LexPage",
        "PageBudget",
        "PageDigestRef",
        "PageSlice",
        "ResumableDirectoryPage",
        "decode_frames",
        "directory_stamp",
        "encode_frame",
        "is_path_present",
        "pack_pages",
        "read_immutable_page",
        "scan_directory_lex_page",
        "scan_directory_resumable_page",
        "validate_regular_within_root",
        "write_immutable_page",
        # os_env (31)
        "ClockProbeResult",
        "ExactProcessState",
        "ExactProcessStatus",
        "FilesystemLocality",
        "MountClassification",
        "ProcessIdentityResult",
        "ProcessPresence",
        "ProcessScope",
        "ProcessStatSnapshot",
        "RawClockSample",
        "SignalOutcome",
        "arm_parent_death_signal",
        "classify_filesystem_mount",
        "current_process_scope",
        "observe_exact_process",
        "observe_exact_process_group",
        "observe_process_group_presence",
        "observe_process_identity",
        "open_verified_pidfd",
        "pidfd_supported",
        "probe_adjtimex",
        "probe_chrony",
        "probe_clock_providers",
        "read_boot_id",
        "read_host_machine_id",
        "read_pid_namespace_inode",
        "require_linux_proc",
        "require_persistent_local_fs",
        "set_child_subreaper",
        "signal_exact_process",
        "signal_process_group",
        # mount_qual (5)
        "FaultInjectedMountHooks",
        "MountQualificationReport",
        "QualificationCheckResult",
        "run_single_host_qualification_sim",
        "run_two_endpoint_probe_side",
    }
)

FORBIDDEN_BUSINESS_LOCK_NAMES: frozenset[str] = frozenset(
    {
        "SCHEMA",
        "IDEMPOTENCY",
        "DEPENDENCY_GRAPH",
        "GROUP",
        "TASK",
        "GATHER",
        "RANK_AUTHORITY",
        "REGISTRATIONS",
        "MACHINE",
        "LEASE_POLICY",
        "PROJECT_CONFIG",
        "OBLIGATIONS",
        "OBLIGATION_ITEM",
        "OBLIGATION_OUTBOX",
        "PROGRESS_PROJECTION",
        "SCOPE_ROOT",
        "SCOPE_SHARD",
        "SCOPE_CATALOG",
        "SCOPE_READY",
        "SCOPE_OBSERVATION",
        "SCOPE_DEPENDENCY_GRAPH",
        "SCOPE_DEPENDENCY_SHARD",
        "PROJECTION_LEAF",
        "PROJECTION_LEAF_READY",
        "PROJECTION_LEAF_OBS",
        "PROJECTION_LEAF_DEP",
        "JOURNAL_STREAM",
        "SCHEDULER_AUTHORITY",
        "AGENT_LIFECYCLE",
        "IDLE_INSTANCE",
        "CONFIG",
        "REGISTRY",
        "LOCAL_ADMISSION",
        "LAUNCH_GATE",
        "ATTEMPT_CONTROL",
        "NOTIFICATION_POLICY",
        "MAINTENANCE_LOCAL_ELIGIBILITY",
        "LOCAL_CACHE",
    }
)


class _RecordingNoopHooks:
    def __init__(self) -> None:
        self.before_link_calls: list[tuple[int, str]] = []
        self.handoff_calls: list[tuple[int, str, int]] = []
        self._lock = threading.Lock()

    def on_before_link(self, round_idx: int, role: Literal["alpha", "beta"]) -> None:
        with self._lock:
            self.before_link_calls.append((round_idx, role))

    def on_lock_handoff_inject(self, round_idx: int, role: Literal["alpha", "beta"]) -> None:
        with self._lock:
            self.handoff_calls.append((round_idx, role, time.monotonic_ns()))


class _LocalLockFailureHooks(_RecordingNoopHooks):
    def simulate_local_lock_failure(self, round_idx: int, role: Literal["alpha", "beta"]) -> bool:
        return role == "beta" and round_idx == 1


class _StaleNegativeDentryHooks(_RecordingNoopHooks):
    def simulate_stale_negative_dentry(self, round_idx: int, role: Literal["alpha", "beta"]) -> bool:
        return role == "beta" and round_idx == 2


class _DelayedWriteAfterLockLossHooks(_RecordingNoopHooks):
    def simulate_delayed_write_after_lock_loss(self, round_idx: int, role: Literal["alpha", "beta"]) -> bool:
        return role == "alpha" and round_idx == 0


class _NonExclusiveLinkHooks(_RecordingNoopHooks):
    def simulate_non_exclusive_link(self, round_idx: int, role: Literal["alpha", "beta"]) -> bool:
        return round_idx == 0


def _checks_by_name(report: MountQualificationReport) -> dict[str, storage.QualificationCheckResult]:
    return {check.name: check for check in report.checks}


def _run_pair(
    shared_root: Path,
    probe_run_id: str,
    *,
    rounds: int,
    host_by_role: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    barrier_timeout_seconds: float = 15.0,
    fault_hooks: FaultInjectedMountHooks | None = None,
    tls: threading.local | None = None,
) -> tuple[MountQualificationReport, MountQualificationReport]:
    role_tls = tls if tls is not None else threading.local()
    original_read_host = mount_qual.read_boot_id

    def _mock_read_boot_id() -> str:
        role = getattr(role_tls, "role", None)
        if role is None:
            return original_read_host()
        return host_by_role[role]

    monkeypatch.setattr(mount_qual, "read_boot_id", _mock_read_boot_id)

    reports: dict[str, MountQualificationReport] = {}
    errors: dict[str, BaseException] = {}

    def _worker(role: Literal["alpha", "beta"]) -> None:
        role_tls.role = role
        try:
            reports[role] = run_two_endpoint_probe_side(
                role,
                shared_root,
                probe_run_id,
                rounds=rounds,
                barrier_timeout_seconds=barrier_timeout_seconds,
                fault_hooks=fault_hooks,
            )
        except BaseException as exc:
            errors[role] = exc

    t_a = threading.Thread(target=_worker, args=("alpha",))
    t_b = threading.Thread(target=_worker, args=("beta",))
    t_a.start()
    t_b.start()
    t_a.join()
    t_b.join()

    if errors:
        raise errors.get("alpha") or errors["beta"]
    return reports["alpha"], reports["beta"]


def test_probe_round_schedule_matches_production_spec() -> None:
    assert mount_qual._probe_round_schedule(32) == (64, 1, 16, 32, 32)
    assert mount_qual._probe_round_schedule(4) == (8, 1, 2, 4, 4)
    assert mount_qual._probe_round_schedule(1) == (2, 1, 1, 1, 1)
    for bad_rounds in (0, -1, True, False):
        with pytest.raises(ValueError, match="rounds"):
            run_single_host_qualification_sim(Path("/tmp"), rounds=bad_rounds)  # type: ignore[arg-type]


def test_st08_single_host_sim_all_probes_pass_never_certifies(tmp_path: Path) -> None:
    hooks = _RecordingNoopHooks()
    report = run_single_host_qualification_sim(tmp_path, rounds=8, fault_hooks=hooks)

    assert tuple(check.name for check in report.checks) == EXPECTED_CHECK_NAMES
    assert tuple(check.rounds_completed for check in report.checks) == (16, 1, 4, 8, 8)
    assert all(check.passed is True for check in report.checks), report.checks
    assert report.single_host_simulation is True
    assert report.class_a_qualified is False
    assert report.link_is_server_durable is False
    assert "single_host_simulation_cannot_certify_cross_host" in report.failure_reasons
    assert report.endpoint_a_host == report.endpoint_b_host
    assert len(hooks.before_link_calls) == 32
    assert len(hooks.handoff_calls) > 0
    assert not (tmp_path / ".tmp").exists()


@pytest.mark.parametrize(
    ("hooks_factory", "expected_failed_check"),
    [
        (_LocalLockFailureHooks, "flock_cross_endpoint_mutex"),
        (_StaleNegativeDentryHooks, "flock_handoff_visibility"),
        (_DelayedWriteAfterLockLossHooks, "class_a_exclusive_isolation"),
        (_NonExclusiveLinkHooks, "atomic_link_excl"),
    ],
)
def test_st08_weak_mount_fault_injections_disqualify(
    tmp_path: Path,
    hooks_factory: type[_RecordingNoopHooks],
    expected_failed_check: str,
) -> None:
    report = run_single_host_qualification_sim(tmp_path, rounds=4, fault_hooks=hooks_factory())
    by_name = _checks_by_name(report)

    assert by_name[expected_failed_check].passed is False
    for name, check in by_name.items():
        if name != expected_failed_check:
            assert check.passed is True, f"unexpected failure in {name}: {check}"
    assert report.class_a_qualified is False
    assert report.single_host_simulation is True
    assert any(reason.startswith(f"{expected_failed_check}:") for reason in report.failure_reasons)
    assert not (tmp_path / ".tmp").exists()


@pytest.mark.parametrize(
    ("hooks_factory", "expected_failed_check"),
    [
        (_LocalLockFailureHooks, "flock_cross_endpoint_mutex"),
        (_StaleNegativeDentryHooks, "flock_handoff_visibility"),
        (_DelayedWriteAfterLockLossHooks, "class_a_exclusive_isolation"),
        (_NonExclusiveLinkHooks, "atomic_link_excl"),
    ],
)
def test_st08_distinct_host_fault_injections_deny_both_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hooks_factory: type[_RecordingNoopHooks],
    expected_failed_check: str,
) -> None:
    report_a, report_b = _run_pair(
        tmp_path,
        f"fault-{expected_failed_check}",
        rounds=4,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        fault_hooks=hooks_factory(),
    )
    for report in (report_a, report_b):
        by_name = _checks_by_name(report)
        assert report.single_host_simulation is False
        assert report.endpoint_a_host == "host-alpha"
        assert report.endpoint_b_host == "host-beta"
        assert by_name[expected_failed_check].passed is False
        assert report.class_a_qualified is False
        assert any(reason.startswith(f"{expected_failed_check}:") for reason in report.failure_reasons)
    assert not (tmp_path / ".tmp").exists()


def test_st08_distinct_host_probe5_stale_read_disqualifies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_read_json = mount_qual.read_json_limited

    def _stale_iso_read(
        path: Path,
        *,
        max_bytes: int,
        record_type: str = "json_record",
        require_private: bool = False,
    ) -> dict[str, object]:
        if path.name == "agg_a.json":
            return {"round": 0, "paused": False}
        if path.name == "agg_b.json":
            return {"round": 0, "authorized": False}
        return orig_read_json(
            path,
            max_bytes=max_bytes,
            record_type=record_type,
            require_private=require_private,
        )

    monkeypatch.setattr(mount_qual, "read_json_limited", _stale_iso_read)

    report_a, report_b = _run_pair(
        tmp_path,
        "stale-iso-1",
        rounds=2,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
    )
    for report in (report_a, report_b):
        by_name = _checks_by_name(report)
        assert by_name["class_a_exclusive_isolation"].passed is False
        assert report.class_a_qualified is False
        assert any(reason.startswith("class_a_exclusive_isolation:") for reason in report.failure_reasons)
    assert not (tmp_path / ".tmp").exists()


def test_st08_distinct_host_probe4_single_enoent_fails_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tls = threading.local()
    orig_read_at = cas_cell.read_bytes_limited_at
    injected = False
    inject_lock = threading.Lock()

    def _single_enoent_read_at(
        dir_fd: int,
        name: str,
        *,
        max_bytes: int,
        record_type: str = "record",
        require_private: bool = False,
    ) -> bytes:
        nonlocal injected
        data = orig_read_at(
            dir_fd,
            name,
            max_bytes=max_bytes,
            record_type=record_type,
            require_private=require_private,
        )
        if getattr(tls, "role", None) == "beta" and name == "v0000000001.json":
            with inject_lock:
                if not injected:
                    injected = True
                    raise FileNotFoundError(errno.ENOENT, "injected single transient miss", name)
        return data

    monkeypatch.setattr(cas_cell, "read_bytes_limited_at", _single_enoent_read_at)

    report_a, report_b = _run_pair(
        tmp_path,
        "single-enoent-1",
        rounds=2,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        tls=tls,
    )
    assert injected is True
    for report in (report_a, report_b):
        by_name = _checks_by_name(report)
        assert by_name["flock_handoff_visibility"].passed is False
        assert report.class_a_qualified is False
        assert any(reason.startswith("flock_handoff_visibility:") for reason in report.failure_reasons)
    assert not (tmp_path / ".tmp").exists()


def test_st08_cleanup_nofollow_rejects_symlinks_and_preserves_tmp_siblings(tmp_path: Path) -> None:
    # (a) Symlink at .tmp is rejected on startup and never followed by _remove_tree_nofollow.
    root_sym_tmp = tmp_path / "root_sym_tmp"
    root_sym_tmp.mkdir()
    external_tmp = tmp_path / "external_tmp"
    external_run = external_tmp / "qual-x"
    external_run.mkdir(parents=True)
    external_sentinel = external_run / "sentinel"
    external_sentinel.write_text("do-not-delete", encoding="utf-8")

    os.symlink(external_tmp, root_sym_tmp / ".tmp")
    with pytest.raises(SymlinkRejectedError):
        run_two_endpoint_probe_side("alpha", root_sym_tmp, "x", rounds=1, barrier_timeout_seconds=0.5)
    with pytest.raises(MountQualificationError, match="symlink rejected"):
        run_two_endpoint_probe_side("beta", root_sym_tmp, "x", rounds=1, barrier_timeout_seconds=0.5)
    assert external_sentinel.read_text(encoding="utf-8") == "do-not-delete"

    # (b) Symlinked ancestor .tmp swap after creation does not touch external target.
    root_a = tmp_path / "root_a"
    root_a.mkdir()
    run_a = mount_qual._create_exclusive_run_dir(root_a, "qual-x", "x")
    (root_a / ".tmp").rename(root_a / ".tmp.orig")
    os.symlink(external_tmp, root_a / ".tmp")
    try:
        assert mount_qual._remove_tree_nofollow(run_a.root_fd, ".tmp", run_a.tmp_dev, run_a.tmp_ino) is False
        mount_qual._cleanup_run_dir(run_a)
    finally:
        run_a.close()
    assert external_sentinel.read_text(encoding="utf-8") == "do-not-delete"
    assert not (root_a / ".tmp.orig" / "qual-x").exists()

    # (c) File and directory symlinks inside qual-<run_id> are unlinked without following targets,
    #     while unrelated siblings in .tmp/ survive untouched.
    root_b = tmp_path / "root_b"
    root_b.mkdir()
    external_file = tmp_path / "external_file.txt"
    external_file.write_text("preserve-file", encoding="utf-8")
    external_dir = tmp_path / "external_dir"
    external_dir.mkdir()
    external_dir_sentinel = external_dir / "keep.txt"
    external_dir_sentinel.write_text("preserve-dir", encoding="utf-8")

    run_b = mount_qual._create_exclusive_run_dir(root_b, "qual-y", "y")
    sibling_file = root_b / ".tmp" / "unrelated.txt"
    sibling_file.write_text("keep-sibling", encoding="utf-8")
    sibling_dir = root_b / ".tmp" / "other-run"
    sibling_dir.mkdir()
    (sibling_dir / "data").write_text("keep-sibling-dir", encoding="utf-8")

    file_link = root_b / ".tmp" / "qual-y" / "dur_alpha" / "symlink.bin"
    os.symlink(external_file, file_link)
    dir_link = root_b / ".tmp" / "qual-y" / "escape_dir_link"
    os.symlink(external_dir, dir_link)
    try:
        mount_qual._cleanup_run_dir(run_b)
    finally:
        run_b.close()

    assert not (root_b / ".tmp" / "qual-y").exists()
    assert external_file.read_text(encoding="utf-8") == "preserve-file"
    assert external_dir_sentinel.read_text(encoding="utf-8") == "preserve-dir"
    assert sibling_file.read_text(encoding="utf-8") == "keep-sibling"
    assert (sibling_dir / "data").read_text(encoding="utf-8") == "keep-sibling-dir"

    # (d) Symlink at qual-<run_id> leaf fails closed on _remove_tree_nofollow without deleting target.
    root_c = tmp_path / "root_c"
    (root_c / ".tmp").mkdir(parents=True)
    os.symlink(external_run, root_c / ".tmp" / "qual-z")
    with mount_qual.open_directory_nofollow(root_c / ".tmp") as tmp_fd:
        assert mount_qual._remove_tree_nofollow(tmp_fd, "qual-z", 0, 0) is False
    assert external_sentinel.read_text(encoding="utf-8") == "do-not-delete"


def test_st08_rejects_preexisting_run_dir_without_deleting_contents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) Alpha starts first against pre-existing .tmp/qual-existing/unrelated.
    root_a = tmp_path / "alpha_first"
    sentinel_a = root_a / ".tmp" / "qual-existing" / "unrelated"
    sentinel_a.parent.mkdir(parents=True)
    sentinel_a.write_text("keep-alpha", encoding="utf-8")

    with pytest.raises(MountQualificationError, match="already exists"):
        run_two_endpoint_probe_side("alpha", root_a, "existing", rounds=1, barrier_timeout_seconds=0.5)
    assert sentinel_a.read_text(encoding="utf-8") == "keep-alpha"

    # (b) Beta starts first against pre-existing .tmp/qual-existing/unrelated, then Alpha runs.
    root_b = tmp_path / "beta_first"
    sentinel_b = root_b / ".tmp" / "qual-existing" / "unrelated"
    sentinel_b.parent.mkdir(parents=True)
    sentinel_b.write_text("keep-beta", encoding="utf-8")

    beta_errors: list[BaseException] = []
    alpha_errors: list[BaseException] = []

    def _run_beta() -> None:
        try:
            run_two_endpoint_probe_side("beta", root_b, "existing", rounds=1, barrier_timeout_seconds=0.4)
        except BaseException as exc:
            beta_errors.append(exc)

    def _run_alpha() -> None:
        try:
            run_two_endpoint_probe_side("alpha", root_b, "existing", rounds=1, barrier_timeout_seconds=0.4)
        except BaseException as exc:
            alpha_errors.append(exc)

    t_b = threading.Thread(target=_run_beta)
    t_b.start()
    time.sleep(0.05)
    t_a = threading.Thread(target=_run_alpha)
    t_a.start()
    t_a.join()
    t_b.join()

    assert len(alpha_errors) == 1 and isinstance(alpha_errors[0], MountQualificationError)
    assert "already exists" in str(alpha_errors[0])
    assert len(beta_errors) == 1 and isinstance(beta_errors[0], MountQualificationError)
    assert sentinel_b.read_text(encoding="utf-8") == "keep-beta"

    # (c) run_single_host_qualification_sim collision refuses without deleting pre-existing contents.
    root_c = tmp_path / "sim_collision"
    fixed_hex = "deadbeef01234567"
    sentinel_c = root_c / ".tmp" / f"qual-sim-{fixed_hex}" / "unrelated"
    sentinel_c.parent.mkdir(parents=True)
    sentinel_c.write_text("keep-sim", encoding="utf-8")
    monkeypatch.setattr(mount_qual.secrets, "token_hex", lambda _n: fixed_hex)

    with pytest.raises(MountQualificationError, match="already exists"):
        run_single_host_qualification_sim(root_c, rounds=1)
    assert sentinel_c.read_text(encoding="utf-8") == "keep-sim"


def test_st08_delayed_beta_final_ack_handoff_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tls = threading.local()
    orig_wait = mount_qual._wait_barrier_json
    delayed_beta = False

    def _delayed_wait(barriers_dir: Path, name: str, *, timeout_seconds: float) -> dict[str, object]:
        nonlocal delayed_beta
        if getattr(tls, "role", None) == "beta" and name == "ack.alpha":
            delayed_beta = True
            time.sleep(0.15)
        return orig_wait(barriers_dir, name, timeout_seconds=timeout_seconds)

    monkeypatch.setattr(mount_qual, "_wait_barrier_json", _delayed_wait)

    report_a, report_b = _run_pair(
        tmp_path,
        "delayed-ack-1",
        rounds=2,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        barrier_timeout_seconds=0.8,
        tls=tls,
    )
    assert delayed_beta is True
    for report in (report_a, report_b):
        assert all(check.passed is True for check in report.checks)
        assert report.class_a_qualified is False
        assert report.failure_reasons == ("below_production_minimum_rounds",)
    assert not (tmp_path / ".tmp").exists()


def test_st08_probe3_waits_while_alpha_holds_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_encode = mount_qual.canonical_json_bytes
    alpha_release_ns: list[int] = []
    beta_acquire_ns: list[int] = []

    def _spy_encode(
        value: object,
        *,
        max_bytes: int | None = None,
        record_type: str = "json_record",
    ) -> bytes:
        if record_type == "state.json" and isinstance(value, dict):
            if value.get("holder") == "none" and type(value.get("alpha_release_ns")) is int:
                alpha_release_ns.append(value["alpha_release_ns"])
            elif value.get("holder") == "beta" and type(value.get("beta_acquire_ns")) is int:
                beta_acquire_ns.append(value["beta_acquire_ns"])
        return orig_encode(value, max_bytes=max_bytes, record_type=record_type)

    monkeypatch.setattr(mount_qual, "canonical_json_bytes", _spy_encode)
    hooks = _RecordingNoopHooks()
    report = run_single_host_qualification_sim(tmp_path, rounds=4, fault_hooks=hooks)
    by_name = _checks_by_name(report)

    assert by_name["flock_cross_endpoint_mutex"].passed is True
    assert by_name["flock_cross_endpoint_mutex"].rounds_completed == 2
    assert len(alpha_release_ns) == 2
    assert len(beta_acquire_ns) == 2
    for rel_ns, acq_ns in zip(alpha_release_ns, beta_acquire_ns, strict=True):
        assert rel_ns <= acq_ns
    assert not (tmp_path / ".tmp").exists()


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "   ",
        "host alpha",
        "bad/host",
        "a..b",
        "uninitialized",
        "UNINITIALIZED",
        "0",
        "0" * 32,
    ],
)
def test_st08_rejects_invalid_peer_host_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_host: str,
) -> None:
    orig_wait = mount_qual._wait_barrier_json

    def _mock_wait(barriers_dir: Path, name: str, *, timeout_seconds: float) -> dict[str, object]:
        if name == "hello.beta":
            return {"boot_id": bad_host, "rounds": 2}
        return orig_wait(barriers_dir, name, timeout_seconds=timeout_seconds)

    monkeypatch.setattr(mount_qual, "read_boot_id", lambda: "host-alpha")
    monkeypatch.setattr(mount_qual, "_wait_barrier_json", _mock_wait)

    with pytest.raises(MountQualificationError, match="invalid_peer_host_id"):
        run_two_endpoint_probe_side(
            "alpha",
            tmp_path,
            f"bad-host-{abs(hash(bad_host))}",
            rounds=2,
            barrier_timeout_seconds=1.0,
        )


def test_cloned_image_distinct_boot_clocks_do_not_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    tls = threading.local()
    boots = {"alpha": "3701ee83-d81e-454d-86bc-28bd77f45229", "beta": "556d7290-96a1-4729-8c68-6f69fa4ea737"}
    clocks = {"alpha": 32513896385134527, "beta": 23700892022734864}
    monkeypatch.setattr(storage.os_env, "read_host_machine_id", lambda: "a" * 32)
    monkeypatch.setattr(
        mount_qual,
        "time",
        SimpleNamespace(
            monotonic=time.monotonic,
            sleep=time.sleep,
            monotonic_ns=lambda: clocks[tls.role],
        ),
    )
    for report in _run_pair(tmp_path, "cloned-image", rounds=32, host_by_role=boots, monkeypatch=monkeypatch, tls=tls):
        assert (report.endpoint_a_host, report.endpoint_b_host) == (boots["alpha"], boots["beta"])
        assert _checks_by_name(report)["flock_cross_endpoint_mutex"].passed
        assert report.class_a_qualified, report.failure_reasons


def test_st08_two_endpoint_short_run_and_same_host_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_short = tmp_path / "short_distinct"
    root_short.mkdir()
    short_a, short_b = _run_pair(
        root_short,
        "short-distinct-1",
        rounds=4,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
    )
    for report in (short_a, short_b):
        assert tuple(check.name for check in report.checks) == EXPECTED_CHECK_NAMES
        assert tuple(check.rounds_completed for check in report.checks) == (8, 1, 2, 4, 4)
        assert all(check.passed is True for check in report.checks)
        assert report.single_host_simulation is False
        assert report.endpoint_a_host == "host-alpha"
        assert report.endpoint_b_host == "host-beta"
        assert report.class_a_qualified is False
        assert report.link_is_server_durable is False
        assert report.failure_reasons == ("below_production_minimum_rounds",)
    assert not (root_short / ".tmp").exists()

    root_same = tmp_path / "same"
    root_same.mkdir()
    same_a, same_b = _run_pair(
        root_same,
        "same-run-1",
        rounds=4,
        host_by_role={"alpha": "host-shared", "beta": "host-shared"},
        monkeypatch=monkeypatch,
    )
    for report in (same_a, same_b):
        assert all(check.passed is True for check in report.checks)
        assert report.single_host_simulation is False
        assert report.endpoint_a_host == "host-shared"
        assert report.endpoint_b_host == "host-shared"
        assert report.class_a_qualified is False
        assert "below_production_minimum_rounds" in report.failure_reasons
        assert "same_host_endpoints_cannot_certify_cross_host_class_a" in report.failure_reasons
    assert not (root_same / ".tmp").exists()


def test_st08_real_two_process_local_posix_run_denies_same_host_certification(tmp_path: Path) -> None:
    child_code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "from qqtools.plugins.qexp.storage.mount_qual import run_two_endpoint_probe_side; "
        "role, root, run_id, rounds = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]); "
        "r = run_two_endpoint_probe_side(role, root, run_id, rounds=rounds, barrier_timeout_seconds=15.0); "
        "print(json.dumps({"
        "'checks': [(c.name, c.passed, c.rounds_completed) for c in r.checks], "
        "'single_host_simulation': r.single_host_simulation, "
        "'endpoint_a_host': r.endpoint_a_host, "
        "'endpoint_b_host': r.endpoint_b_host, "
        "'class_a_qualified': r.class_a_qualified, "
        "'link_is_server_durable': r.link_is_server_durable, "
        "'failure_reasons': list(r.failure_reasons)"
        "}))"
    )
    proc_a = subprocess.Popen(
        [sys.executable, "-I", "-c", child_code, "alpha", str(tmp_path), "twoproc-1", "4"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc_b = subprocess.Popen(
        [sys.executable, "-I", "-c", child_code, "beta", str(tmp_path), "twoproc-1", "4"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out_a, err_a = proc_a.communicate(timeout=30)
    out_b, err_b = proc_b.communicate(timeout=30)
    assert proc_a.returncode == 0, err_a or out_a
    assert proc_b.returncode == 0, err_b or out_b

    for payload in (json.loads(out_a), json.loads(out_b)):
        assert [c[0] for c in payload["checks"]] == list(EXPECTED_CHECK_NAMES)
        assert [c[2] for c in payload["checks"]] == [8, 1, 2, 4, 4]
        assert all(c[1] is True for c in payload["checks"]), payload["checks"]
        assert payload["single_host_simulation"] is False
        assert payload["endpoint_a_host"] == payload["endpoint_b_host"]
        assert payload["class_a_qualified"] is False
        assert payload["link_is_server_durable"] is False
        assert "same_host_endpoints_cannot_certify_cross_host_class_a" in payload["failure_reasons"]
    assert not (tmp_path / ".tmp").exists()


def test_st08_cross_client_distinct_st_dev_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Distinct host-local st_dev values across NFS clients succeed and clean up completely,
    # and run_owner.json / ack.beta carry zero host-local st_dev or inode-ledger fields.
    real_fstat = os.fstat
    real_lstat = os.lstat
    base_dev = os.lstat(tmp_path).st_dev
    tls = threading.local()

    def _shift_dev(st: os.stat_result) -> os.stat_result:
        if getattr(tls, "role", None) == "beta" and st.st_dev == base_dev:
            return os.stat_result(
                (
                    st.st_mode,
                    st.st_ino,
                    st.st_dev + 1,
                    st.st_nlink,
                    st.st_uid,
                    st.st_gid,
                    st.st_size,
                    st.st_atime,
                    st.st_mtime,
                    st.st_ctime,
                )
            )
        return st

    def _wrapped_fstat(fd: int) -> os.stat_result:
        return _shift_dev(real_fstat(fd))

    def _wrapped_lstat(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> os.stat_result:
        return _shift_dev(real_lstat(path, dir_fd=dir_fd))

    monkeypatch.setattr(mount_qual.os, "fstat", _wrapped_fstat)
    monkeypatch.setattr(mount_qual.os, "lstat", _wrapped_lstat)

    observed_owner: list[dict[str, object]] = []
    observed_ack: list[dict[str, object]] = []
    orig_encode = mount_qual.canonical_json_bytes

    def _spy_encode(
        payload: object,
        *,
        max_bytes: int | None = None,
        record_type: str = "json_record",
    ) -> bytes:
        if record_type == "run_owner.json" and isinstance(payload, dict):
            observed_owner.append(dict(payload))
        elif record_type == "ack.beta" and isinstance(payload, dict):
            observed_ack.append(dict(payload))
        return orig_encode(payload, max_bytes=max_bytes, record_type=record_type)

    monkeypatch.setattr(mount_qual, "canonical_json_bytes", _spy_encode)

    root_pos = tmp_path / "distinct_dev_pos"
    root_pos.mkdir()
    report_a, report_b = _run_pair(
        root_pos,
        "r6dev-pos",
        rounds=2,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        tls=tls,
    )
    assert observed_owner == [{"owner": "alpha", "probe_run_id": "r6dev-pos"}]
    assert observed_ack == [{"ok": True}]
    for report in (report_a, report_b):
        assert all(check.passed is True for check in report.checks)
        assert report.class_a_qualified is False
        assert report.failure_reasons == ("below_production_minimum_rounds",)
    assert not (root_pos / ".tmp").exists()


def test_st08_check3_beta_only_abort_multi_round_converges_without_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With rounds=4 (2 mutex rounds), replace state.json with a symlink right after Beta's
    # first real read of Alpha's released state. atomic_replace_bytes rejects the symlink via
    # O_NOFOLLOW; Beta sends aborted=True so both endpoints converge promptly with zero round-1
    # barriers and the external symlink target stays untouched.
    state_path = tmp_path / ".tmp" / "qual-r8abt" / "mutex" / "state.json"
    external_sentinel = tmp_path / "external_state_sentinel"
    sentinel_bytes = b'{"external":true}'
    external_sentinel.write_bytes(sentinel_bytes)

    tls = threading.local()
    real_read_json = mount_qual.read_json_limited
    real_write_barrier = mount_qual._write_barrier_json
    written_barriers: list[str] = []
    barrier_lock = threading.Lock()
    replaced = False

    def _spy_read_json(
        path: Path,
        *,
        max_bytes: int,
        record_type: str = "record",
        require_private: bool = False,
    ) -> dict[str, Any]:
        nonlocal replaced
        result = real_read_json(
            path,
            max_bytes=max_bytes,
            record_type=record_type,
            require_private=require_private,
        )
        if getattr(tls, "role", None) == "beta" and path == state_path and not replaced:
            replaced = True
            state_path.unlink()
            os.symlink(external_sentinel, state_path)
        return result

    def _spy_write_barrier(
        barriers_dir: Path,
        name: str,
        payload: Mapping[str, Any],
        *,
        max_bytes: int = mount_qual._MAX_BARRIER_BYTES,
    ) -> None:
        with barrier_lock:
            written_barriers.append(name)
        real_write_barrier(barriers_dir, name, payload, max_bytes=max_bytes)

    monkeypatch.setattr(mount_qual, "read_json_limited", _spy_read_json)
    monkeypatch.setattr(mount_qual, "_write_barrier_json", _spy_write_barrier)

    started = time.monotonic()
    report_a, report_b = _run_pair(
        tmp_path,
        "r8abt",
        rounds=4,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        barrier_timeout_seconds=0.8,
        tls=tls,
    )
    elapsed = time.monotonic() - started

    assert replaced is True
    assert elapsed < 2.0
    assert not any(name.startswith("mutex_r1_") for name in written_barriers)
    for report in (report_a, report_b):
        mutex_check = _checks_by_name(report)["flock_cross_endpoint_mutex"]
        assert mutex_check.passed is False
        assert "symlink" in mutex_check.detail.lower()
        assert report.class_a_qualified is False
    assert external_sentinel.read_bytes() == sentinel_bytes
    assert not (tmp_path / ".tmp").exists()


def test_st08_final_ack_beta_survives_alpha_cleanup_after_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pause Beta immediately after os.link publishes ack.beta until Alpha has observed
    # ack.beta and completely deleted qual-<run_id> and .tmp/. Both sides must succeed.
    real_link = os.link
    paused_after_ack = False
    alpha_cleaned_before_beta_resumed = False

    def _pause_after_ack_link(
        src: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        dst: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        nonlocal paused_after_ack, alpha_cleaned_before_beta_resumed
        real_link(
            src,
            dst,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )
        if dst == "ack.beta":
            paused_after_ack = True
            deadline = time.monotonic() + 5.0
            while (tmp_path / ".tmp").exists() and time.monotonic() < deadline:
                time.sleep(0.005)
            alpha_cleaned_before_beta_resumed = not (tmp_path / ".tmp").exists()

    monkeypatch.setattr(mount_qual.os, "link", _pause_after_ack_link)

    report_a, report_b = _run_pair(
        tmp_path,
        "ack-cleanup-race",
        rounds=1,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        barrier_timeout_seconds=5.0,
    )
    assert paused_after_ack is True
    assert alpha_cleaned_before_beta_resumed is True
    for report in (report_a, report_b):
        assert all(check.passed is True for check in report.checks)
        assert report.class_a_qualified is False
        assert report.failure_reasons == ("below_production_minimum_rounds",)
    assert not (tmp_path / ".tmp").exists()


def test_st08_check1_pre_ready_abort_with_peer_unlink_error_converges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Alpha fails before publishing link_r0_ready.alpha; Beta observes peer_ready_aborted
    # and hits an OSError while unlinking its staging file. Neither endpoint may fall into
    # post-ready done/read barrier waits or time out.
    real_open = os.open
    real_unlink = os.unlink
    real_write_barrier = mount_qual._write_barrier_json
    written_barriers: list[str] = []
    barrier_lock = threading.Lock()
    alpha_open_failed = False
    beta_unlink_failed = False

    def _fail_alpha_stage_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal alpha_open_failed
        if isinstance(path, str) and path.startswith("r000000.alpha."):
            alpha_open_failed = True
            raise OSError(errno.EIO, "injected alpha pre-ready stage failure")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def _fail_beta_stage_unlink(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal beta_unlink_failed
        if not beta_unlink_failed and isinstance(path, str) and path.startswith("r000000.beta."):
            beta_unlink_failed = True
            raise OSError(errno.EIO, "injected beta staging unlink error")
        real_unlink(path, dir_fd=dir_fd)

    def _spy_write_barrier(
        barriers_dir: Path,
        name: str,
        payload: Mapping[str, Any],
        *,
        max_bytes: int = mount_qual._MAX_BARRIER_BYTES,
    ) -> None:
        with barrier_lock:
            written_barriers.append(name)
        real_write_barrier(barriers_dir, name, payload, max_bytes=max_bytes)

    monkeypatch.setattr(mount_qual.os, "open", _fail_alpha_stage_open)
    monkeypatch.setattr(mount_qual.os, "unlink", _fail_beta_stage_unlink)
    monkeypatch.setattr(mount_qual, "_write_barrier_json", _spy_write_barrier)

    started = time.monotonic()
    report_a, report_b = _run_pair(
        tmp_path,
        "pre-ready-unlink-err",
        rounds=2,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        barrier_timeout_seconds=0.8,
    )
    elapsed = time.monotonic() - started

    assert alpha_open_failed is True
    assert beta_unlink_failed is True
    assert elapsed < 2.0
    assert not any(name.startswith(("link_r0_done.", "link_r0_read.", "link_r1_")) for name in written_barriers)
    for report in (report_a, report_b):
        link_check = _checks_by_name(report)["atomic_link_excl"]
        assert link_check.passed is False
        assert "injected alpha pre-ready stage failure" in link_check.detail
        assert report.class_a_qualified is False
    assert not (tmp_path / ".tmp").exists()


def test_st08_strict_json_and_record_size_errors_classified_and_converge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) Corrupt JSON in Check 3 mutex state triggers clean Beta abort convergence (no round 1).
    root_mtx = tmp_path / "mtx_corrupt"
    root_mtx.mkdir()
    state_path = root_mtx / ".tmp" / "qual-json-mtx" / "mutex" / "state.json"
    tls = threading.local()
    real_read_json = mount_qual.read_json_limited
    real_write_barrier = mount_qual._write_barrier_json
    written_barriers: list[str] = []
    barrier_lock = threading.Lock()
    injected_mtx = False

    def _corrupt_mtx_read(
        path: Path,
        *,
        max_bytes: int,
        record_type: str = "record",
        require_private: bool = False,
    ) -> dict[str, Any]:
        nonlocal injected_mtx
        if getattr(tls, "role", None) == "beta" and path == state_path and not injected_mtx:
            injected_mtx = True
            raise storage.StrictJsonError("syntax_error", "mount_qual_mutex", "corrupt mutex state")
        return real_read_json(path, max_bytes=max_bytes, record_type=record_type, require_private=require_private)

    def _spy_write_barrier(
        barriers_dir: Path,
        name: str,
        payload: Mapping[str, Any],
        *,
        max_bytes: int = mount_qual._MAX_BARRIER_BYTES,
    ) -> None:
        with barrier_lock:
            written_barriers.append(name)
        real_write_barrier(barriers_dir, name, payload, max_bytes=max_bytes)

    monkeypatch.setattr(mount_qual, "read_json_limited", _corrupt_mtx_read)
    monkeypatch.setattr(mount_qual, "_write_barrier_json", _spy_write_barrier)

    started = time.monotonic()
    report_a, report_b = _run_pair(
        root_mtx,
        "json-mtx",
        rounds=4,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        barrier_timeout_seconds=0.8,
        tls=tls,
    )
    assert injected_mtx is True
    assert time.monotonic() - started < 2.0
    assert not any(name.startswith("mutex_r1_") for name in written_barriers)
    for report in (report_a, report_b):
        mtx_check = _checks_by_name(report)["flock_cross_endpoint_mutex"]
        assert mtx_check.passed is False
        assert "corrupt mutex state" in mtx_check.detail
        assert report.class_a_qualified is False
    assert not (root_mtx / ".tmp").exists()

    # (b) Oversized RecordSizeError in Check 5 agg_a.json classifies cleanly as failure.
    root_iso = tmp_path / "iso_oversized"
    root_iso.mkdir()
    monkeypatch.setattr(mount_qual, "_write_barrier_json", real_write_barrier)

    def _oversized_iso_read(
        path: Path,
        *,
        max_bytes: int,
        record_type: str = "record",
        require_private: bool = False,
    ) -> dict[str, Any]:
        if path.name == "agg_a.json":
            raise storage.RecordSizeError("mount_qual_iso", max_bytes + 1, max_bytes)
        return real_read_json(path, max_bytes=max_bytes, record_type=record_type, require_private=require_private)

    monkeypatch.setattr(mount_qual, "read_json_limited", _oversized_iso_read)
    iso_a, iso_b = _run_pair(
        root_iso,
        "size-iso",
        rounds=1,
        host_by_role={"alpha": "host-alpha", "beta": "host-beta"},
        monkeypatch=monkeypatch,
        barrier_timeout_seconds=2.0,
    )
    for report in (iso_a, iso_b):
        iso_check = _checks_by_name(report)["class_a_exclusive_isolation"]
        assert iso_check.passed is False
        assert "unreadable paused record" in iso_check.detail
        assert report.class_a_qualified is False
    assert not (root_iso / ".tmp").exists()

    # (c) Corrupt barrier JSON and oversized owner marker raise MountQualificationError.
    barriers_dir = tmp_path / "barriers_corrupt"
    barriers_dir.mkdir()
    (barriers_dir / "bad.json").write_text("{not-json", encoding="utf-8")
    monkeypatch.setattr(mount_qual, "read_json_limited", real_read_json)
    with pytest.raises(MountQualificationError, match="corrupt barrier bad.json"):
        mount_qual._wait_barrier_json(barriers_dir, "bad.json", timeout_seconds=0.5)

    root_owner = tmp_path / "owner_corrupt"
    owner_file = root_owner / ".tmp" / "qual-badown" / "run_owner.json"
    owner_file.parent.mkdir(parents=True)
    owner_file.write_text("{bad-owner", encoding="utf-8")
    with pytest.raises(MountQualificationError, match="corrupt probe run owner marker"):
        run_two_endpoint_probe_side("beta", root_owner, "badown", rounds=1, barrier_timeout_seconds=0.5)


def test_st08_alpha_final_ack_propagates_dir_fsync_estale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Alpha owns cleanup and must propagate genuine ESTALE during ack.alpha directory fsync."""
    import errno as errno_mod
    import stat as stat_mod

    root = tmp_path / "alpha_estale"
    root.mkdir()
    run_dir = mount_qual._create_exclusive_run_dir(root, "qual-alpha-estale", "alpha-estale")
    try:
        barriers_dir = root / ".tmp" / "qual-alpha-estale" / "barriers"
        real_fsync = mount_qual.os.fsync

        def _fail_dir_fsync_estale(fd: int) -> None:
            if stat_mod.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno_mod.ESTALE, "Stale file handle")
            real_fsync(fd)

        monkeypatch.setattr(mount_qual.os, "fsync", _fail_dir_fsync_estale)
        with pytest.raises(MountQualificationError, match="failed writing barrier ack.alpha"):
            mount_qual._publish_final_ack(run_dir, barriers_dir, "ack.alpha", {"ok": True}, allow_peer_cleanup=False)
    finally:
        run_dir.close()


def test_storage_sealed_exports_and_zero_kernel_import() -> None:
    actual_exports = list(storage.__all__)
    assert len(actual_exports) == len(set(actual_exports)), "duplicate entries in storage.__all__"
    assert set(actual_exports) == EXPECTED_STORAGE_EXPORTS
    assert not any(name.startswith("_") for name in actual_exports)
    assert FORBIDDEN_BUSINESS_LOCK_NAMES.isdisjoint(actual_exports)
    for name in actual_exports:
        assert hasattr(storage, name), f"storage missing exported symbol {name}"

    env = os.environ.copy()
    script = (
        f"import sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "import qqtools.plugins.qexp.storage as s; "
        "bad = [m for m in sys.modules if '.qexp.kernel' in m or m.startswith('qqtools.plugins.qexp_v2.')]; "
        "assert not bad, f'forbidden imports: {bad}'; "
        "print(len(s.__all__))"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert int(completed.stdout.strip()) == len(EXPECTED_STORAGE_EXPORTS)
