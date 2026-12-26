"""Integration tests for ``qexp_v2.agent`` lazy facade and pure L0 ``agent.telemetry``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import agent
from qqtools.plugins.qexp.agent.telemetry import (
    ACTIVE_FAULTS_LIMIT,
    AGENT_REASON_NAMESPACE,
    CLOCK_DOMAIN_MONOTONIC,
    DIAGNOSTICS_DIR_NAME,
    FAULTS_MAX_BYTES,
    HISTORY_RING_LIMIT,
    INSTANCE_FILENAME,
    INSTANCE_MAX_BYTES,
    TELEMETRY_FILENAME,
    TELEMETRY_MAX_BYTES,
    AgentReasonCode,
    FaultStore,
    RosterCursor,
    TelemetryReader,
    VerifiedProcessIdentity,
    agent_reason,
    build_instance_payload,
    classify_lane_health,
    verify_private_log_dir,
)
from qqtools.plugins.qexp.agent.telemetry.faults import ROSTER_CURSOR_MAX_BYTES
from qqtools.plugins.qexp.kernel import BootId, InstanceId, ReasonRef, RuntimeId, ValidationError
from qqtools.plugins.qexp.storage.codec import canonical_json_bytes
from qqtools.plugins.qexp.storage.errors import InvalidFileTypeError, RecordSizeError, SymlinkRejectedError
from qqtools.plugins.qexp.storage.store import atomic_replace_json, read_only_guard

_RUNTIME_ID = RuntimeId("0" * 64)
_INSTANCE_ID = InstanceId("a" * 32)
_OTHER_INSTANCE_ID = InstanceId("b" * 32)
_BOOT_ID = BootId("550e8400-e29b-41d4-a716-446655440000")
_OTHER_BOOT_ID = BootId("660e8400-e29b-41d4-a716-446655440001")
_NOW_ISO = "2026-12-20T14:05:00.000000Z"


def _make_health_payload(
    *,
    sample_seq: int = 10,
    instance_id: InstanceId = _INSTANCE_ID,
    boot_id: BootId = _BOOT_ID,
    pid: int = 41290,
    start_ticks: int = 9823412,
    state: str = "healthy",
    interval_seconds: float = 5.0,
    effective_stale_after_seconds: float = 15.0,
    last_completed_mono: float = 100.0,
) -> dict[str, Any]:
    return {
        "runtime_id": _RUNTIME_ID.value,
        "instance_id": instance_id.value,
        "sample_seq": sample_seq,
        "process": {
            "boot_id": boot_id.value,
            "pid": pid,
            "start_ticks": start_ticks,
            "clock_domain": CLOCK_DOMAIN_MONOTONIC,
        },
        "state": state,
        "interval_seconds": interval_seconds,
        "effective_stale_after_seconds": effective_stale_after_seconds,
        "heartbeat": {"state": "healthy", "cycle_sequence": 1, "consecutive_failures": 0},
        "authority": {"state": "healthy", "cycle_sequence": 1, "consecutive_failures": 0},
        "reactor": {"state": "healthy", "tick_sequence": 1, "last_completed_mono": last_completed_mono},
        "persisted_at": _NOW_ISO,
    }


def _make_instance_payload(
    *,
    sample_seq: int = 10,
    instance_id: InstanceId = _INSTANCE_ID,
    cleanup_steps: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return build_instance_payload(
        runtime_id=_RUNTIME_ID,
        instance_id=instance_id,
        sample_seq=sample_seq,
        startup_sequence=1,
        agent_version="2.0.0",
        boot_id=_BOOT_ID,
        pid=41290,
        start_ticks=9823412,
        started_at=_NOW_ISO,
        phase="active",
        admitted=True,
        configured_agent_mode="on_demand",
        observed_agent_mode="on_demand",
        policy_revision_requested=1,
        policy_revision_acknowledged=1,
        registry_revision=2,
        ready=True,
        waiting_for_first_registration=False,
        cleanup_steps=cleanup_steps,
        persisted_at=_NOW_ISO,
    )


def _write_telemetry_files(
    runtime_root: Path,
    *,
    instance: dict[str, Any] | None = None,
    health: dict[str, Any] | None = None,
    faults: dict[str, Any] | None = None,
) -> Path:
    diag = runtime_root / DIAGNOSTICS_DIR_NAME
    diag.mkdir(parents=True, exist_ok=True)
    if instance is not None:
        atomic_replace_json(diag / INSTANCE_FILENAME, instance, max_bytes=INSTANCE_MAX_BYTES)
    if health is not None:
        sample = {k: health.pop(k) for k in ("instance_id", "runtime_id", "sample_seq", "persisted_at")}
        sample.update(schema_version=1, kind="agent_telemetry", health=health, faults=faults)
        atomic_replace_json(diag / TELEMETRY_FILENAME, sample, max_bytes=TELEMETRY_MAX_BYTES)
    return diag


def test_agent_reason_codes_and_namespace() -> None:
    assert len(AgentReasonCode) == 9
    for code in AgentReasonCode:
        ref = agent_reason(code)
        assert isinstance(ref, ReasonRef)
        assert ref.namespace == AGENT_REASON_NAMESPACE == "agent"
        assert ref.code == code.value


def test_fault_store_exact_four_tuple_and_stale_revision_rejection() -> None:
    store = FaultStore()
    rec = store.record(
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        source_revision=5,
        observed_at=_NOW_ISO,
        details={"publication_sequence": 5},
    )
    assert rec is not None
    assert len(store.active) == 1

    # Wrong episode_id -> rejected.
    assert not store.resolve(
        episode_id="f" * 32,
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        expected_observation_rev=rec.observation_rev,
        source_revision=6,
    )
    # Wrong code -> rejected.
    assert not store.resolve(
        episode_id=rec.episode_id,
        code=AgentReasonCode.LOCAL_COMMIT_LANE_STALLED,
        subject_key="proj-A:binding-1",
        expected_observation_rev=rec.observation_rev,
        source_revision=6,
    )
    # Wrong subject_key -> rejected.
    assert not store.resolve(
        episode_id=rec.episode_id,
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-B:binding-1",
        expected_observation_rev=rec.observation_rev,
        source_revision=6,
    )
    # Stale old success (4 <= 5) -> MUST NOT resolve.
    assert not store.resolve(
        episode_id=rec.episode_id,
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        expected_observation_rev=rec.observation_rev,
        source_revision=4,
    )
    # Equal revision (5 <= 5) -> MUST NOT resolve.
    assert not store.resolve(
        episode_id=rec.episode_id,
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        expected_observation_rev=rec.observation_rev,
        source_revision=5,
    )
    assert len(store.active) == 1

    # Record a second observation in the same episode (observation_rev 1 -> 2).
    rec2 = store.record(
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        source_revision=5,
        observed_at=_NOW_ISO,
        details={"publication_sequence": 5},
    )
    assert rec2 is not None
    assert rec2.episode_id == rec.episode_id
    assert rec.observation_rev == 1
    assert rec2.observation_rev == 2

    # Late success for observation 1 with newer source revision (6 > 5) -> MUST NOT resolve observation 2.
    assert not store.resolve(
        episode_id=rec.episode_id,
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        expected_observation_rev=1,
        source_revision=6,
    )
    assert len(store.active) == 1
    assert store.active[0].observation_rev == 2

    # Matching observation 2 with insufficient source revision (5 <= 5) -> MUST NOT resolve.
    assert not store.resolve(
        episode_id=rec.episode_id,
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        expected_observation_rev=2,
        source_revision=5,
    )
    assert len(store.active) == 1
    assert store.active[0].observation_rev == 2

    # Exact 4-tuple (including expected_observation_rev=2) with strictly newer revision (6 > 5) -> resolves.
    assert store.resolve(
        episode_id=rec.episode_id,
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-A:binding-1",
        expected_observation_rev=2,
        source_revision=6,
        resolved_at=_NOW_ISO,
    )
    assert len(store.active) == 0
    assert len(store.history_ring) == 1
    assert store.history_ring[0].episode_id == rec.episode_id
    assert store.history_ring[0].observation_rev == 2
    assert store.history_ring[0].covered_source_revision == 6

    # Invalid expected_observation_rev values are rejected.
    with pytest.raises(ValidationError):
        store.resolve(
            episode_id=rec.episode_id,
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key="proj-A:binding-1",
            expected_observation_rev=0,
            source_revision=7,
        )
    with pytest.raises(ValidationError):
        store.resolve(
            episode_id=rec.episode_id,
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key="proj-A:binding-1",
            expected_observation_rev=True,  # type: ignore[arg-type]
            source_revision=7,
        )


def test_fault_store_history_ring_cap() -> None:
    store = FaultStore()
    for i in range(HISTORY_RING_LIMIT + 5):
        rec = store.record(
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"proj-{i}",
            source_revision=1,
            observed_at=_NOW_ISO,
        )
        assert rec is not None
        assert store.resolve(
            episode_id=rec.episode_id,
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"proj-{i}",
            expected_observation_rev=rec.observation_rev,
            source_revision=2,
            resolved_at=_NOW_ISO,
        )
    assert len(store.history_ring) == HISTORY_RING_LIMIT
    assert store.history_evicted_count == 5


def test_fault_store_129th_fault_overflow_and_wait_eviction() -> None:
    store = FaultStore()
    for i in range(ACTIVE_FAULTS_LIMIT):
        rec = store.record(
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"proj-{i:04d}",
            source_revision=1,
            severity="fault",
            observed_at=_NOW_ISO,
        )
        assert rec is not None
    assert len(store.active) == ACTIVE_FAULTS_LIMIT
    assert store.overflow_count == 0
    assert store.coverage == "complete"

    # 129th distinct fault must NOT overwrite existing fault-level entries.
    dropped = store.record(
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="proj-overflow",
        source_revision=1,
        severity="fault",
        observed_at=_NOW_ISO,
    )
    assert dropped is None
    assert len(store.active) == ACTIVE_FAULTS_LIMIT
    assert store.overflow_count == 1
    assert store.coverage == "full_rescan_required"

    # A 'fault' may evict the oldest 'wait' entry while marking overflow.
    store2 = FaultStore()
    first_wait = store2.record(
        code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key="wait-0",
        source_revision=1,
        severity="wait",
        observed_at=_NOW_ISO,
    )
    assert first_wait is not None
    for i in range(1, ACTIVE_FAULTS_LIMIT):
        assert (
            store2.record(
                code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
                subject_key=f"fault-{i:04d}",
                source_revision=1,
                severity="fault",
                observed_at=_NOW_ISO,
            )
            is not None
        )
    urgent = store2.record(
        code=AgentReasonCode.LOCAL_COMMIT_LANE_STALLED,
        subject_key="urgent-fault",
        source_revision=1,
        severity="fault",
        observed_at=_NOW_ISO,
    )
    assert urgent is not None
    assert len(store2.active) == ACTIVE_FAULTS_LIMIT
    assert store2.overflow_count == 1
    assert store2.coverage == "full_rescan_required"
    assert all(r.subject_key != "wait-0" for r in store2.active)


def test_fault_store_5000_binding_roster_cursor_and_byte_budget() -> None:
    cursor = RosterCursor(
        registry_revision=42,
        next_project_id_cursor="proj-0065",
        scanned_in_pass=64,
        total_enabled=5_000,
    )
    cursor_bytes = canonical_json_bytes(cursor.to_dict())
    assert len(cursor_bytes) < 256

    store = FaultStore(roster_cursor=cursor)
    # Seed history ring.
    for i in range(HISTORY_RING_LIMIT):
        rec = store.record(
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"hist-{i}",
            source_revision=1,
            observed_at=_NOW_ISO,
            details={"note": "x" * 200},
        )
        assert rec is not None
        assert store.resolve(
            episode_id=rec.episode_id,
            code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
            subject_key=f"hist-{i}",
            expected_observation_rev=rec.observation_rev,
            source_revision=2,
            resolved_at=_NOW_ISO,
        )

    # Fill 128 active entries with massive details (> 300 KiB total raw).
    for i in range(ACTIVE_FAULTS_LIMIT):
        sev = "wait" if i < 16 else "fault"
        assert (
            store.record(
                code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
                subject_key=f"proj-{i:04d}",
                source_revision=i,
                severity=sev,
                observed_at=_NOW_ISO,
                details={"blob": "d" * 2_500},
            )
            is not None
        )

    payload = store.to_payload()
    encoded = canonical_json_bytes(payload)
    assert len(encoded) <= FAULTS_MAX_BYTES
    assert payload["roster_cursor"]["total_enabled"] == 5_000
    assert payload["history_ring"] == []
    assert payload["history_evicted_count"] > 0
    assert any(item["details_omitted"] for item in payload["active"])

    # Push even larger immutable subject_keys to force Step 3 active eviction.
    evict_store = FaultStore(roster_cursor=cursor)
    for i in range(ACTIVE_FAULTS_LIMIT):
        sev = "wait" if i < 10 else "fault"
        assert (
            evict_store.record(
                code=AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
                subject_key=f"p{i:04d}-" + ("k" * 1_400),
                source_revision=i,
                severity=sev,
                observed_at=_NOW_ISO,
            )
            is not None
        )
    evicted_payload = evict_store.to_payload()
    evicted_encoded = canonical_json_bytes(evicted_payload)
    assert len(evicted_encoded) <= FAULTS_MAX_BYTES
    assert evicted_payload["overflow_count"] > 0
    assert evicted_payload["coverage"] == "full_rescan_required"
    assert len(evicted_payload["active"]) < ACTIVE_FAULTS_LIMIT


def test_roster_cursor_utf8_byte_bound_and_empty_store_record_size_error(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ROSTER_CURSOR_MAX_BYTES == 256

    # Exact UTF-8 256-byte multibyte cursor is accepted ("é" is 2 UTF-8 bytes).
    exact_mb = "é" * (ROSTER_CURSOR_MAX_BYTES // 2)
    assert len(exact_mb.encode("utf-8")) == 256
    assert RosterCursor(1, exact_mb, 1, 1).next_project_id_cursor == exact_mb

    # 257 UTF-8 bytes (multibyte and ASCII) and NUL bytes are rejected.
    over_mb = exact_mb + "a"
    assert len(over_mb.encode("utf-8")) == 257
    with pytest.raises(ValidationError):
        RosterCursor(1, over_mb, 1, 1)
    with pytest.raises(ValidationError):
        RosterCursor(1, "x" * (ROSTER_CURSOR_MAX_BYTES + 1), 1, 1)
    with pytest.raises(ValidationError):
        RosterCursor(1, "proj\x00bad", 1, 1)

    # Irreducibly oversized fixed metadata on an empty store raises RecordSizeError.
    empty_store = FaultStore(roster_cursor=RosterCursor(1, exact_mb, 1, 1))
    monkeypatch.setattr("qqtools.plugins.qexp.agent.telemetry.faults.FAULTS_MAX_BYTES", 64)
    with pytest.raises(RecordSizeError):
        empty_store.to_payload()


def test_instance_payload_and_private_log_dir(tmp_path: Path) -> None:
    payload = _make_instance_payload()
    assert payload["schema_version"] == 2
    assert payload["kind"] == "agent_instance"
    assert len(canonical_json_bytes(payload)) <= INSTANCE_MAX_BYTES

    with pytest.raises(RecordSizeError):
        _make_instance_payload(cleanup_steps={"oversized": "x" * INSTANCE_MAX_BYTES})

    good_dir = tmp_path / "private_logs"
    good_dir.mkdir(mode=0o700)
    os.chmod(good_dir, 0o700)
    verify_private_log_dir(good_dir)

    bad_mode_dir = tmp_path / "public_logs"
    bad_mode_dir.mkdir(mode=0o755)
    os.chmod(bad_mode_dir, 0o755)
    with pytest.raises(InvalidFileTypeError):
        verify_private_log_dir(bad_mode_dir)

    link_dir = tmp_path / "symlink_logs"
    link_dir.symlink_to(good_dir)
    with pytest.raises(SymlinkRejectedError):
        verify_private_log_dir(link_dir)

    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("hi", encoding="utf-8")
    with pytest.raises(InvalidFileTypeError):
        verify_private_log_dir(reg_file)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # stopped when process_alive is False
        (
            {
                "cycle_sequence": 5,
                "consecutive_failures": 0,
                "now_mono": 100.0,
                "stale_after_seconds": 15.0,
                "last_completed_mono": 99.0,
                "last_success_mono": 99.0,
                "process_alive": False,
            },
            "stopped",
        ),
        # unknown before any cycle completes
        (
            {
                "cycle_sequence": 0,
                "consecutive_failures": 0,
                "now_mono": 100.0,
                "stale_after_seconds": 15.0,
            },
            "unknown",
        ),
        # healthy when recent cycle succeeded with 0 failures
        (
            {
                "cycle_sequence": 3,
                "consecutive_failures": 0,
                "now_mono": 100.0,
                "stale_after_seconds": 15.0,
                "last_completed_mono": 95.0,
                "last_success_mono": 95.0,
                "process_alive": True,
            },
            "healthy",
        ),
        # retrying on fresh failure within stale window
        (
            {
                "cycle_sequence": 3,
                "consecutive_failures": 1,
                "now_mono": 100.0,
                "stale_after_seconds": 15.0,
                "last_completed_mono": 98.0,
                "last_success_mono": 92.0,
                "failure_started_mono": 98.0,
            },
            "retrying",
        ),
        # degraded when failure persists past stale_after_seconds
        (
            {
                "cycle_sequence": 5,
                "consecutive_failures": 4,
                "now_mono": 100.0,
                "stale_after_seconds": 15.0,
                "last_completed_mono": 98.0,
                "last_success_mono": 70.0,
                "failure_started_mono": 80.0,
            },
            "degraded",
        ),
        # stalled when active cycle exceeded stale_after_seconds
        (
            {
                "cycle_sequence": 5,
                "consecutive_failures": 0,
                "now_mono": 100.0,
                "stale_after_seconds": 15.0,
                "active_started_mono": 80.0,
                "last_completed_mono": 95.0,
                "last_success_mono": 95.0,
            },
            "stalled",
        ),
        # stalled when last_completed_mono exceeded stale_after_seconds
        (
            {
                "cycle_sequence": 5,
                "consecutive_failures": 0,
                "now_mono": 100.0,
                "stale_after_seconds": 15.0,
                "last_completed_mono": 80.0,
                "last_success_mono": 80.0,
            },
            "stalled",
        ),
    ],
)
def test_classify_lane_health_matrix(kwargs: dict[str, Any], expected: str) -> None:
    assert classify_lane_health(**kwargs) == expected


def test_classify_lane_health_validation() -> None:
    with pytest.raises(ValidationError):
        classify_lane_health(
            cycle_sequence=True,  # type: ignore[arg-type]
            consecutive_failures=0,
            now_mono=10.0,
            stale_after_seconds=5.0,
        )
    with pytest.raises(ValidationError):
        classify_lane_health(
            cycle_sequence=1,
            consecutive_failures=0,
            now_mono=10.0,
            stale_after_seconds=0.0,
        )


def test_telemetry_reader_readonly_complete_partial_overflow_and_stale(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    reader = TelemetryReader(runtime_root)
    verified = VerifiedProcessIdentity(boot_id=_BOOT_ID, pid=41290, start_ticks=9823412)

    # Missing diagnostics dir under read_only_guard -> unavailable, zero mkdir.
    with read_only_guard("telemetry_test"):
        missing = reader.read_snapshot(
            verified_process=verified,
            expected_instance_id=_INSTANCE_ID,
            now_mono=105.0,
        )
    assert not (runtime_root / DIAGNOSTICS_DIR_NAME).exists()
    assert missing.telemetry_coverage == "unavailable"
    assert missing.summary_health_state == "unknown"
    assert missing.progress_evidence_stale is False

    # Complete, healthy snapshot.
    fault_store = FaultStore()
    _write_telemetry_files(
        runtime_root,
        instance=_make_instance_payload(sample_seq=10),
        health=_make_health_payload(sample_seq=10, last_completed_mono=100.0),
        faults=fault_store.to_payload(),
    )
    with read_only_guard("telemetry_test"):
        complete = reader.read_snapshot(
            verified_process=verified,
            expected_instance_id=_INSTANCE_ID,
            now_mono=110.0,
        )
    assert complete.telemetry_coverage == "complete"
    assert complete.progress_evidence_stale is False
    assert complete.summary_health_state == "healthy"
    assert complete.reasons == ()

    # Stale progress evidence when process identity matches and elapsed > 15s.
    with read_only_guard("telemetry_test"):
        stale = reader.read_snapshot(
            verified_process=verified,
            expected_instance_id=_INSTANCE_ID,
            now_mono=120.0,
        )
    assert stale.progress_evidence_stale is True
    assert agent_reason(AgentReasonCode.PROGRESS_EVIDENCE_STALE) in stale.reasons
    assert stale.summary_health_state != "healthy"

    # Mismatched process identity does NOT assert progress_evidence_stale.
    other_proc = VerifiedProcessIdentity(boot_id=_OTHER_BOOT_ID, pid=41290, start_ticks=9823412)
    with read_only_guard("telemetry_test"):
        unmatched = reader.read_snapshot(
            verified_process=other_proc,
            expected_instance_id=_INSTANCE_ID,
            now_mono=120.0,
        )
    assert unmatched.progress_evidence_stale is False

    # No faults section cannot certify health.
    _write_telemetry_files(runtime_root, health=_make_health_payload(sample_seq=12))
    with read_only_guard("telemetry_test"):
        partial = reader.read_snapshot(
            verified_process=verified,
            expected_instance_id=_INSTANCE_ID,
            now_mono=110.0,
        )
    assert partial.telemetry_coverage == "partial"
    assert partial.summary_health_state != "healthy"

    # Overflow > 0 or coverage != complete -> NEVER "healthy".
    overflow_faults = fault_store.to_payload()
    overflow_faults["overflow_count"] = 1
    overflow_faults["coverage"] = "full_rescan_required"
    _write_telemetry_files(runtime_root, health=_make_health_payload(sample_seq=12), faults=overflow_faults)
    with read_only_guard("telemetry_test"):
        overflowed = reader.read_snapshot(
            verified_process=verified,
            expected_instance_id=_INSTANCE_ID,
            now_mono=110.0,
        )
    assert overflowed.telemetry_coverage == "complete"
    assert overflowed.summary_health_state != "healthy"
    assert overflowed.summary_health_state == "incomplete"


def test_telemetry_sample_identity_and_damage(tmp_path: Path) -> None:
    tmp_path = tmp_path / "runtime"
    faults = FaultStore()
    faults.record(code="dispatch_error", subject_key="proj:x", source_revision=1, observed_at=_NOW_ISO)
    diag = _write_telemetry_files(
        tmp_path,
        instance=_make_instance_payload(sample_seq=30),
        health=_make_health_payload(sample_seq=12),
        faults=faults.to_payload(),
    )
    path = diag / TELEMETRY_FILENAME
    reader = TelemetryReader(tmp_path)

    def read():
        return reader.read_snapshot(
            verified_process=None, expected_instance_id=_INSTANCE_ID, expected_runtime_id=_RUNTIME_ID
        )

    assert read().sample_seq == 12
    assert read().telemetry_coverage == "complete"
    import json

    valid = json.loads(path.read_bytes())
    for change in (
        {"schema_version": 2},
        {"sample_seq": True},
        {"runtime_id": "1" * 64},
        {"instance_id": _OTHER_INSTANCE_ID.value},
    ):
        atomic_replace_json(path, dict(valid, **change))
        invalid = read()
        assert invalid.sample_seq is None and invalid.health is None and invalid.faults is None
        assert invalid.telemetry_coverage == "partial"
    for malformed in (
        None,
        {"coverage": "complete", "overflow_count": 0, "history_ring": []},
        dict(valid["faults"], active=[None]),
    ):
        atomic_replace_json(path, dict(valid, faults=malformed))
        damaged = read()
        assert damaged.telemetry_coverage == "partial" and damaged.health and damaged.faults is None
        assert damaged.summary_health_state != "healthy"
    path.write_bytes(b"{")
    assert read().sample_seq is None
    assert read().telemetry_coverage == "partial"


def test_telemetry_reader_rejects_symlinks(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime"
    diag = _write_telemetry_files(
        runtime_root,
        health=_make_health_payload(sample_seq=1),
        faults=FaultStore().to_payload(),
    )
    decoy = tmp_path / "decoy.json"
    decoy.write_text("{}", encoding="utf-8")

    health_path = diag / TELEMETRY_FILENAME
    health_path.unlink()
    health_path.symlink_to(decoy)

    reader = TelemetryReader(runtime_root)
    with read_only_guard("telemetry_symlink_test"):
        with pytest.raises(SymlinkRejectedError):
            reader.read_snapshot(verified_process=None, expected_instance_id=None)

    # Also reject symlinked diagnostics/ directory itself.
    symlink_root = tmp_path / "symlink_runtime"
    symlink_root.mkdir()
    real_diag = tmp_path / "real_diag"
    real_diag.mkdir()
    (symlink_root / DIAGNOSTICS_DIR_NAME).symlink_to(real_diag)
    with read_only_guard("telemetry_symlink_dir_test"):
        with pytest.raises(SymlinkRejectedError):
            TelemetryReader(symlink_root).read_snapshot(verified_process=None, expected_instance_id=None)


def test_lazy_agent_import_loads_no_heavy_subsystems() -> None:
    assert "TelemetryReader" in dir(agent)
    src_root = Path(__file__).resolve().parents[4] / "src"
    code = (
        f"import sys\nsys.path.insert(0, {str(src_root)!r})\n"
        "from qqtools.plugins.qexp import agent\n"
        "_ = agent.telemetry\n"
        "_ = agent.TelemetryReader\n"
        "_ = agent.FaultStore\n"
        "_ = agent.classify_lane_health\n"
        "loaded = sorted(sys.modules)\n"
        "forbidden_prefixes = (\n"
        "    'qqtools.plugins.qexp.machine',\n"
        "    'qqtools.plugins.qexp.isolation',\n"
        "    'qqtools.plugins.qexp.execution',\n"
        "    'qqtools.plugins.qexp.project',\n"
        "    'qqtools.plugins.qexp.projections',\n"
        "    'qqtools.plugins.qexp.app',\n"
        "    'qqtools.plugins.qexp.entry',\n"
        "    'qqtools.plugins.qexp.agent.state',\n"
        "    'qqtools.plugins.qexp.agent.local_lanes',\n"
        "    'qqtools.plugins.qexp.agent.reactor',\n"
        "    'qqtools.plugins.qexp.agent.daemon',\n"
        "    'qqtools.plugins.qexp_v2.',\n"
        ")\n"
        "bad = [m for m in loaded if any(m == p.rstrip('.') or m.startswith(p) for p in forbidden_prefixes)]\n"
        "assert not bad, f'forbidden modules loaded: {bad}'\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"


def test_agent_all_exports_resolve_and_guardian_module_uses_pkg() -> None:
    from qqtools.plugins.qexp import _pkg
    from qqtools.plugins.qexp.agent import idle_controller

    assert "ROSTER_CURSOR_MAX_BYTES" in agent.__all__
    for name in agent.__all__:
        resolved = getattr(agent, name)
        assert resolved is not None, f"agent.{name} resolved to None"

    assert agent.ROSTER_CURSOR_MAX_BYTES == 256
    assert idle_controller._GUARDIAN_MOD == _pkg.module_path("execution.idle_guardian")  # noqa: SLF001


def test_fault_store_details_preserves_strenum_values() -> None:
    store = FaultStore()
    rec = store.record(
        code=AgentReasonCode.LOCAL_COMMIT_LANE_STALLED,
        subject_key="local_commit_lane",
        source_revision=1,
        observed_at="2026-04-20T00:00:00Z",
        details={
            "reason": AgentReasonCode.LOCAL_COMMIT_LANE_STALLED,
            "nested": (AgentReasonCode.PROGRESS_SEQ_OVERFLOW,),
        },
    )
    assert rec is not None
    serialized = rec.to_dict()
    assert serialized["details"]["reason"] == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value
    assert serialized["details"]["nested"] == [AgentReasonCode.PROGRESS_SEQ_OVERFLOW.value]
    payload = store.to_payload()
    assert payload["active"][0]["details"]["reason"] == AgentReasonCode.LOCAL_COMMIT_LANE_STALLED.value
