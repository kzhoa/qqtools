"""P0 fault-injection invariants: storage CAS dual-threshold, codec, and mount qualification.

Covers:
1. Dual-threshold ``VersionedCasCell`` stale-link resurrection (``RM-06`` + ``ST-01``):
   - Mode A: ``no_compact_depth=2`` (``v20 -> v21(B) -> v22 -> v23``)
   - Mode B: production default ``no_compact_depth=128`` (``v130 -> v131(B) -> v132 -> v133``)
   - Mode C: real child subprocess ``SIGKILL`` at ``before_phantom_unlink`` + recovery sweep
2. ``CausalVerificationIndeterminateError`` / ``OSError(EIO)`` strictly 0 version unlinks
   and visibility-before-durability (``ST-02``, ``ST-04``)
3. Cross-primitive ``StrictJsonCodec`` bit-level consistency across ``VersionedCasCell``,
   ``BlobStore`` (including ``EEXIST`` timestamp refresh), ``FramedJournal``, and
   ``pack_pages`` / ``write_immutable_page`` (plus ``StrictJsonCodec(max_depth=16)``)
4. Combined ``mount_qual`` P0-L0 end-to-end regression (``ST-08``)
"""

from __future__ import annotations

import errno
import json
import os
import re
import signal
import stat
import subprocess
import sys
import textwrap
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Literal

import pytest

from qqtools.plugins.qexp.kernel import (
    AttemptId,
    Digest,
    GroupName,
    HostId,
    MachineName,
    Nonce,
    ProjectId,
    Revision,
    TaskId,
    TxId,
)
from qqtools.plugins.qexp.storage import (
    BlobStore,
    CausalVerificationIndeterminateError,
    CellReadIndeterminate,
    CellReadPresent,
    FaultInjectedMountHooks,
    FramedJournal,
    JournalPosition,
    Lost,
    MountQualificationReport,
    PageBudget,
    QualificationCheckResult,
    StagingArea,
    StrictJsonCodec,
    Unknown,
    VersionedCasCell,
    Won,
    canonical_json_bytes,
    canonical_json_digest,
    decode_strict_json_object,
    mount_qual,
    pack_pages,
    read_immutable_page,
    run_two_endpoint_probe_side,
    sha256_bytes,
    write_immutable_page,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_VERSION_FILE_RE = re.compile(r"^v[0-9]{10}\.json$")
_EXPECTED_CHECK_NAMES: tuple[str, ...] = (
    "atomic_link_excl",
    "fsync_durability_path",
    "flock_cross_endpoint_mutex",
    "flock_handoff_visibility",
    "class_a_exclusive_isolation",
)


def _version_path(cell_dir: Path, rev: int) -> Path:
    return cell_dir / f"v{rev:010d}.json"


def _advance_versions(
    cell: VersionedCasCell,
    target_rev: int,
    *,
    start_rev: int = 0,
    tx_prefix: str = "tx",
    nonce_prefix: str = "nonce",
    committed_log: set[tuple[str, str]] | None = None,
) -> None:
    for rev in range(start_rev + 1, target_rev + 1):
        tx_id = f"{tx_prefix}-{rev}"
        nonce = f"{nonce_prefix}-{rev}"
        outcome = cell.cas_publish(
            rev - 1,
            {"seq": rev, "tx_id": tx_id},
            tx_id=tx_id,
            commit_nonce=nonce,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert isinstance(outcome, Won), f"expected Won at rev {rev}, got {outcome!r}"
        assert outcome.proof.rev == rev
        assert outcome.proof.tx_id == tx_id
        assert outcome.proof.head_advanced is False
        if committed_log is not None:
            committed_log.add((tx_id, nonce))


def _wait_for_path(
    path: Path,
    *,
    timeout_seconds: float = 15.0,
    proc: subprocess.Popen[str] | None = None,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not path.exists():
        if proc is not None and proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr is not None else ""
            stdout = proc.stdout.read() if proc.stdout is not None else ""
            raise AssertionError(f"child exited with code {proc.returncode} before creating {path}: {stderr or stdout}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for marker file {path}")
        time.sleep(0.005)


def _write_marker_atomic(path: Path, content: bytes = b"ready") -> None:
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def _target_basename(target: Any) -> str:
    return os.path.basename(os.fsdecode(target))


def _extract_version_unlinks(unlink_calls: list[str]) -> list[str]:
    return [name for name in unlink_calls if _VERSION_FILE_RE.fullmatch(name) is not None]


# ---------------------------------------------------------------------------
# Scenario 1: Dual-Threshold VersionedCasCell Stale-Link Resurrection + SIGKILL
# ---------------------------------------------------------------------------


class TestP0L0CasDualThresholdAndSigkill:
    def test_mode_a_low_threshold_phantom_win_resurrected_and_self_cleaned(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cell_dir = tmp_path / "cell"
        staging_root = tmp_path / ".tmp"
        cell_a = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=staging_root, runtime_id="rt-a", build_gen="g1"),
            no_compact_depth=2,
        )
        cell_b = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=staging_root, runtime_id="rt-b", build_gen="g1"),
            no_compact_depth=2,
        )
        committed: set[tuple[str, str]] = set()
        _advance_versions(cell_a, 20, committed_log=committed)

        base_res = cell_a.read_version(20)
        assert isinstance(base_res, CellReadPresent)
        base_v20 = base_res.snapshot

        real_link = os.link
        in_stale_phase = False
        stale_link_succeeded: list[str] = []
        v21_absent_before_release = False
        v21_resurrected_after_link = False
        verifier_calls: list[tuple[int, str, str]] = []
        events: list[str] = []

        def _spy_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
            real_link(src, dst, *args, **kwargs)
            if in_stale_phase:
                stale_link_succeeded.append(_target_basename(dst))

        def _observer(stage: str) -> None:
            nonlocal in_stale_phase, v21_absent_before_release, v21_resurrected_after_link
            events.append(stage)
            if stage == "before_link":
                _advance_versions(cell_b, 23, start_rev=20, committed_log=committed)
                compacted = cell_b.compact(max_unlink=64)
                assert compacted.head_rev == 23
                assert 21 in compacted.swept_revs
                assert compacted.remaining_eligible == 0
                # Hard-assert v21(B) is physically gone BEFORE releasing stale writer A.
                assert _version_path(cell_dir, 21).exists() is False
                v21_absent_before_release = True
                in_stale_phase = True
            elif stage == "after_link":
                v21_resurrected_after_link = _version_path(cell_dir, 21).exists()

        def _verifier(head_rev: int, tx_id: str, commit_nonce: str) -> bool:
            verifier_calls.append((head_rev, tx_id, commit_nonce))
            return (tx_id, commit_nonce) in committed

        monkeypatch.setattr(os, "link", _spy_link)
        outcome = cell_a.cas_publish(
            20,
            {"seq": 21, "writer": "stale-a"},
            tx_id="txA-stale-21",
            commit_nonce="nonceA-stale-21",
            base_snapshot=base_v20,
            causal_chain_verifier=_verifier,
            io_step_observer=_observer,
        )

        assert v21_absent_before_release is True
        assert stale_link_succeeded == ["v0000000021.json"]
        assert v21_resurrected_after_link is True
        assert verifier_calls == [(23, "txA-stale-21", "nonceA-stale-21")]
        assert "before_phantom_unlink" in events
        assert not isinstance(outcome, Won)
        assert outcome == Lost(winner_rev=23, winner_tx_id="tx-23", winner_commit_nonce="nonce-23")
        assert _version_path(cell_dir, 21).exists() is False

        head = cell_b.read_latest(ensure_durable=True)
        assert isinstance(head, CellReadPresent)
        assert head.snapshot.rev == 23
        assert head.snapshot.tx_id == "tx-23"

    def test_mode_b_default_threshold_128_phantom_win_resurrected_and_self_cleaned(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cell_dir = tmp_path / "cell"
        staging_root = tmp_path / ".tmp"
        # Intentionally omit no_compact_depth to exercise the production default (128).
        cell_a = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=staging_root, runtime_id="rt-a", build_gen="g1"),
        )
        cell_b = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=staging_root, runtime_id="rt-b", build_gen="g1"),
        )
        committed: set[tuple[str, str]] = set()
        _advance_versions(cell_a, 128, committed_log=committed)

        # Confirm production default no_compact_depth == 128 performs zero unlinks at rev 128.
        at_limit = cell_a.compact(max_unlink=200)
        assert at_limit.head_rev == 128
        assert at_limit.swept_revs == ()
        assert at_limit.remaining_eligible == 0

        _advance_versions(cell_a, 130, start_rev=128, committed_log=committed)
        base_res = cell_a.read_version(130)
        assert isinstance(base_res, CellReadPresent)
        base_v130 = base_res.snapshot

        real_link = os.link
        in_stale_phase = False
        stale_link_succeeded: list[str] = []
        v131_absent_before_release = False
        v131_resurrected_after_link = False
        verifier_calls: list[tuple[int, str, str]] = []
        events: list[str] = []

        def _spy_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
            real_link(src, dst, *args, **kwargs)
            if in_stale_phase:
                stale_link_succeeded.append(_target_basename(dst))

        def _observer(stage: str) -> None:
            nonlocal in_stale_phase, v131_absent_before_release, v131_resurrected_after_link
            events.append(stage)
            if stage == "before_link":
                _advance_versions(cell_b, 133, start_rev=130, committed_log=committed)
                compacted = cell_b.compact(max_unlink=200)
                assert compacted.head_rev == 133
                assert 131 in compacted.swept_revs
                assert compacted.remaining_eligible == 0
                # Hard-assert v131(B) is physically gone BEFORE releasing stale writer A.
                assert _version_path(cell_dir, 131).exists() is False
                v131_absent_before_release = True
                in_stale_phase = True
            elif stage == "after_link":
                v131_resurrected_after_link = _version_path(cell_dir, 131).exists()

        def _verifier(head_rev: int, tx_id: str, commit_nonce: str) -> bool:
            verifier_calls.append((head_rev, tx_id, commit_nonce))
            return (tx_id, commit_nonce) in committed

        monkeypatch.setattr(os, "link", _spy_link)
        outcome = cell_a.cas_publish(
            130,
            {"seq": 131, "writer": "stale-a"},
            tx_id="txA-stale-131",
            commit_nonce="nonceA-stale-131",
            base_snapshot=base_v130,
            causal_chain_verifier=_verifier,
            io_step_observer=_observer,
        )

        assert v131_absent_before_release is True
        assert stale_link_succeeded == ["v0000000131.json"]
        assert v131_resurrected_after_link is True
        assert verifier_calls == [(133, "txA-stale-131", "nonceA-stale-131")]
        assert "before_phantom_unlink" in events
        assert not isinstance(outcome, Won)
        assert outcome == Lost(winner_rev=133, winner_tx_id="tx-133", winner_commit_nonce="nonce-133")
        assert _version_path(cell_dir, 131).exists() is False

        head = cell_b.read_latest(ensure_durable=True)
        assert isinstance(head, CellReadPresent)
        assert head.snapshot.rev == 133
        assert head.snapshot.tx_id == "tx-133"

    def test_mode_c_real_sigkill_before_phantom_cleanup_recovers_via_compact(self, tmp_path: Path) -> None:
        cell_dir = tmp_path / "cell"
        staging_root = tmp_path / ".tmp"
        coord_dir = tmp_path / "coord"
        coord_dir.mkdir()
        ready_before_link = coord_dir / "ready_before_link"
        go_link = coord_dir / "go_link"
        ready_before_cleanup = coord_dir / "ready_before_cleanup"

        cell_b = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=staging_root, runtime_id="rt-b", build_gen="g1"),
            no_compact_depth=2,
        )
        _advance_versions(cell_b, 20)

        child_script = textwrap.dedent(
            f"""\
            import os
            import sys
            import time
            from pathlib import Path

            sys.path.insert(0, {str(SRC_ROOT)!r})
            from qqtools.plugins.qexp.storage import CellReadPresent, StagingArea, VersionedCasCell

            cell_dir = Path(sys.argv[1])
            staging_root = Path(sys.argv[2])
            ready_before_link = Path(sys.argv[3])
            go_link = Path(sys.argv[4])
            ready_before_cleanup = Path(sys.argv[5])

            cell = VersionedCasCell(
                cell_dir=cell_dir,
                staging=StagingArea(staging_root, "rt-a", "g1"),
                no_compact_depth=2,
            )
            base = cell.read_version(20)
            assert isinstance(base, CellReadPresent)

            def _wait_file(path: Path) -> None:
                deadline = time.monotonic() + 15.0
                while not path.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError(str(path))
                    time.sleep(0.005)

            def _signal(path: Path) -> None:
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(b"1")
                os.replace(tmp, path)

            def _obs(stage: str) -> None:
                if stage == "before_link":
                    _signal(ready_before_link)
                    _wait_file(go_link)
                elif stage == "before_phantom_unlink":
                    _signal(ready_before_cleanup)
                    time.sleep(60.0)

            cell.cas_publish(
                20,
                {{"seq": 21, "writer": "zombie-a"}},
                tx_id="txA-zombie",
                commit_nonce="nonceA-zombie",
                base_snapshot=base.snapshot,
                causal_chain_verifier=lambda _h, _t, _n: False,
                io_step_observer=_obs,
            )
            """
        )

        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-c",
                child_script,
                str(cell_dir),
                str(staging_root),
                str(ready_before_link),
                str(go_link),
                str(ready_before_cleanup),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_path(ready_before_link, proc=proc)
            assert proc.poll() is None

            _advance_versions(cell_b, 23, start_rev=20)
            compacted = cell_b.compact(max_unlink=64)
            assert compacted.head_rev == 23
            assert 21 in compacted.swept_revs
            assert _version_path(cell_dir, 21).exists() is False

            _write_marker_atomic(go_link)
            _wait_for_path(ready_before_cleanup, proc=proc)
            assert proc.poll() is None
            assert _version_path(cell_dir, 21).exists() is True

            os.kill(proc.pid, signal.SIGKILL)
            returncode = proc.wait(timeout=10)
            assert returncode == -signal.SIGKILL
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

        # (i) Resurrected zombie v21 remains on disk and belongs to killed writer A.
        v21_path = _version_path(cell_dir, 21)
        assert v21_path.exists() is True
        zombie_res = cell_b.read_version(21)
        assert isinstance(zombie_res, CellReadPresent)
        assert zombie_res.snapshot.tx_id == "txA-zombie"
        assert zombie_res.snapshot.commit_nonce == "nonceA-zombie"

        # (ii) Durable latest read still cleanly returns v23, ignoring zombie v21.
        head = cell_b.read_latest(ensure_durable=True)
        assert isinstance(head, CellReadPresent)
        assert head.snapshot.rev == 23
        assert head.snapshot.tx_id == "tx-23"

        # (iii) Advancing to v24 and compacting sweeps both zombie v21 and obsolete v22.
        _advance_versions(cell_b, 24, start_rev=23)
        swept = cell_b.compact(max_unlink=64)
        assert swept.head_rev == 24
        assert swept.swept_revs == (21, 22)
        assert swept.remaining_eligible == 0
        assert _version_path(cell_dir, 21).exists() is False
        assert _version_path(cell_dir, 22).exists() is False
        assert _version_path(cell_dir, 23).exists() is True
        assert _version_path(cell_dir, 24).exists() is True


# ---------------------------------------------------------------------------
# Scenario 2: Verifier Indeterminate (0 Unlinks) & Visibility-Before-Durability
# ---------------------------------------------------------------------------


class TestP0L0VerifierZeroUnlinkAndDurability:
    @pytest.mark.parametrize(
        "verifier_error",
        [
            CausalVerificationIndeterminateError("cold archive unreadable"),
            OSError(errno.EIO, "cold archive EIO"),
        ],
    )
    def test_verifier_fault_performs_strictly_zero_version_unlinks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verifier_error: Exception,
    ) -> None:
        cell_dir = tmp_path / "cell"
        cell = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-a", build_gen="g1"),
        )
        _advance_versions(cell, 20)

        real_unlink = os.unlink
        unlink_calls: list[str] = []
        observed_stages: list[str] = []

        def _spy_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
            unlink_calls.append(_target_basename(path))
            real_unlink(path, *args, **kwargs)

        def _observer(stage: str) -> None:
            observed_stages.append(stage)
            if stage == "before_rescan":
                res = cell.cas_publish(
                    21,
                    {"seq": 22, "writer": "b"},
                    tx_id="tx-22",
                    commit_nonce="nonce-22",
                    causal_chain_verifier=lambda _h, _t, _n: False,
                )
                assert isinstance(res, Won)

        def _failing_verifier(_head: int, _tx: str, _nonce: str) -> bool:
            raise verifier_error

        monkeypatch.setattr(os, "unlink", _spy_unlink)
        outcome = cell.cas_publish(
            20,
            {"seq": 21, "writer": "a"},
            tx_id="tx-21-a",
            commit_nonce="nonce-21-a",
            causal_chain_verifier=_failing_verifier,
            io_step_observer=_observer,
        )

        assert isinstance(outcome, Unknown)
        assert outcome.stage == "verify_unknown"
        assert "before_phantom_unlink" not in observed_stages
        assert _extract_version_unlinks(unlink_calls) == []
        assert _version_path(cell_dir, 21).exists() is True
        assert _version_path(cell_dir, 22).exists() is True

    def test_after_link_dir_fsync_failure_and_estale_successor_recovery(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cell_dir = tmp_path / "cell"
        cell = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-a", build_gen="g1"),
        )
        _advance_versions(cell, 20)

        real_fsync = os.fsync
        real_unlink = os.unlink
        unlink_calls: list[str] = []
        fail_dir_fsync_errno: int | None = None
        dir_fsync_calls = 0

        def _spy_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
            unlink_calls.append(_target_basename(path))
            real_unlink(path, *args, **kwargs)

        def _spy_fsync(fd: int) -> None:
            nonlocal dir_fsync_calls
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                dir_fsync_calls += 1
                if fail_dir_fsync_errno is not None:
                    raise OSError(fail_dir_fsync_errno, os.strerror(fail_dir_fsync_errno))
            real_fsync(fd)

        def _arm_fsync_failure_after_link(stage: str) -> None:
            nonlocal fail_dir_fsync_errno
            if stage == "after_link":
                fail_dir_fsync_errno = errno.EIO

        monkeypatch.setattr(os, "unlink", _spy_unlink)
        monkeypatch.setattr(os, "fsync", _spy_fsync)

        outcome = cell.cas_publish(
            20,
            {"seq": 21, "writer": "a"},
            tx_id="tx-21",
            commit_nonce="nonce-21",
            causal_chain_verifier=lambda _h, _t, _n: False,
            io_step_observer=_arm_fsync_failure_after_link,
        )
        assert outcome == Unknown("dir_fsync_failed", stage="post_link")
        assert _extract_version_unlinks(unlink_calls) == []
        assert _version_path(cell_dir, 21).exists() is True

        # Successor durable read hitting ESTALE on dir fsync fails closed in 1 call without retry.
        dir_fsync_calls = 0
        fail_dir_fsync_errno = errno.ESTALE
        ind_res = cell.read_latest(ensure_durable=True)
        assert dir_fsync_calls == 1
        assert isinstance(ind_res, CellReadIndeterminate)
        assert ind_res.reason == "dir_fsync_failed"

        # Once dir fsync is healthy, successor read completes the barrier and returns v21.
        dir_fsync_calls = 0
        fail_dir_fsync_errno = None
        present_res = cell.read_latest(ensure_durable=True)
        assert dir_fsync_calls >= 1
        assert isinstance(present_res, CellReadPresent)
        assert present_res.snapshot.rev == 21
        assert present_res.snapshot.tx_id == "tx-21"


# ---------------------------------------------------------------------------
# Scenario 3: Cross-Primitive StrictJsonCodec Bit-Level Consistency
# ---------------------------------------------------------------------------


class TestP0L0CrossPrimitiveStrictJsonCodec:
    def test_cross_primitive_canonical_json_bytes_and_digest_identical(self, tmp_path: Path) -> None:
        project_id = ProjectId("proj-alpha")
        task_id = TaskId.from_entropy(b"\x01\x23\x45\x67\x89\xab\xcd\xef")
        attempt_id = AttemptId(task_id, 1)
        group_name = GroupName("train-main")
        machine_name = MachineName("gpu-node-01")
        tx_id = TxId("tx-codec-001")
        host_id = HostId("host-node-01")
        nonce = Nonce("0123456789abcdef0123456789abcdef")
        rev = Revision(7)
        digest = Digest("a" * 64)

        # Unsorted nested TaskRecord-shaped envelope with Unicode, bool, int, float, None, arrays.
        payload: dict[str, Any] = {
            "schema_format": 7,
            "kind": "task_record",
            "zeta_note": "训练任务-αβγ-🚀",
            "task_id": task_id.value,
            "project_id": project_id.value,
            "group": group_name.value,
            "revision": rev.value,
            "active": True,
            "paused": False,
            "error": None,
            "placement": {
                "machine": machine_name.value,
                "host_id": host_id.value,
                "gpu_ids": [0, 1, 2],
                "metrics": {
                    "loss": 0.25,
                    "pi_approx": 3.14159,
                    "neg_int": -7,
                    "zero": 0,
                    "converged": False,
                    "labels": {"日本語キー": "値-✓"},
                },
            },
            "active_claim": {
                "attempt_id": attempt_id.value,
                "tx_id": tx_id.value,
                "nonce": nonce.value,
                "expected_digest": digest.value,
                "bounded": True,
            },
            "items": [
                {"step": 1, "flag": True, "score": 1.5, "tags": ["α", "β"]},
                {"step": 2, "flag": False, "score": -0.5, "tags": []},
            ],
        }

        expected_bytes = canonical_json_bytes(payload)
        expected_digest = canonical_json_digest(payload)
        assert expected_digest == sha256_bytes(expected_bytes)

        # Match isolation/SchemaCodec depth (16).
        schema_codec = StrictJsonCodec(max_depth=16)
        assert schema_codec.encode_canonical_bytes(payload) == expected_bytes
        assert schema_codec.digest(payload) == expected_digest
        schema_decoded = decode_strict_json_object(expected_bytes, max_bytes=16_384, max_depth=16)
        assert schema_decoded == payload
        assert type(schema_decoded["active"]) is bool
        assert type(schema_decoded["paused"]) is bool

        # 1. VersionedCasCell
        cell_dir = tmp_path / "cell"
        cell = VersionedCasCell(
            cell_dir=cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-codec", build_gen="g1"),
        )
        outcome = cell.cas_publish(
            0,
            payload,
            tx_id=tx_id.value,
            commit_nonce=nonce.value,
            causal_chain_verifier=lambda _h, _t, _n: False,
        )
        assert isinstance(outcome, Won)
        cas_res = cell.read_latest(ensure_durable=True)
        assert isinstance(cas_res, CellReadPresent)
        assert cas_res.snapshot.payload_sha256 == expected_digest
        raw_envelope = _version_path(cell_dir, 1).read_bytes()
        assert b'"payload":' + expected_bytes in raw_envelope

        # 2. BlobStore (plus EEXIST reuse mtime_ns/ctime_ns advance)
        blobs = BlobStore(tmp_path / "blobs")
        blob_ref = blobs.put_json(payload)
        assert blob_ref.sha256 == expected_digest
        assert blob_ref.size_bytes == len(expected_bytes)
        assert blob_ref.path.read_bytes() == expected_bytes
        assert blobs.get_json(blob_ref.sha256) == payload

        old_epoch = 1_600_000_000
        os.utime(blob_ref.path, (old_epoch, old_epoch), follow_symlinks=False)
        before_stat = os.lstat(blob_ref.path)
        time.sleep(0.01)
        reused_ref = blobs.put_json(payload)
        after_stat = os.lstat(blob_ref.path)
        assert reused_ref == blob_ref
        assert after_stat.st_ino == before_stat.st_ino
        assert after_stat.st_mtime_ns > before_stat.st_mtime_ns
        assert after_stat.st_ctime_ns > before_stat.st_ctime_ns

        # 3. FramedJournal (verify exact wire JSON bytes after "<len> <crc32> ")
        journal = FramedJournal(tmp_path / "journal")
        end_pos = journal.append([payload])
        assert end_pos.segment_seq == 1
        raw_segment = (tmp_path / "journal" / "00000001.jsonl").read_bytes()
        assert raw_segment.endswith(b"\n")
        len_tok, crc_tok, wire_json = raw_segment[:-1].split(b" ", 2)
        assert int(len_tok.decode("ascii")) == len(wire_json)
        assert crc_tok.decode("ascii") == f"{zlib.crc32(wire_json) & 0xFFFFFFFF:08x}"
        assert wire_json == expected_bytes
        assert sha256_bytes(wire_json) == expected_digest
        decoded_journal = journal.read_from(JournalPosition(1, 0))
        assert len(decoded_journal.frames) == 1
        assert decoded_journal.frames[0].payload == payload
        assert type(decoded_journal.frames[0].payload["active"]) is bool
        assert type(decoded_journal.frames[0].payload["paused"]) is bool

        # 4. pack_pages + write_immutable_page / PageDigestRef
        budget = PageBudget(max_items=64, max_bytes=16_384)
        slices = pack_pages([payload], budget=budget, header_overhead_bytes=256)
        assert len(slices) == 1
        assert slices[0].estimated_bytes == 256 + len(expected_bytes)
        assert canonical_json_bytes(slices[0].items[0]) == expected_bytes

        page_path = tmp_path / "pages" / "page-0001.json"
        page_ref = write_immutable_page(page_path, payload, budget=budget)
        assert page_ref.sha256 == expected_digest
        assert page_ref.byte_size == len(expected_bytes)
        assert page_ref.item_count == 2
        assert page_path.read_bytes() == expected_bytes
        decoded_page = read_immutable_page(page_path, max_bytes=16_384, expected_sha256=expected_digest)
        assert decoded_page == payload
        assert type(decoded_page["active"]) is bool
        assert type(decoded_page["paused"]) is bool


# ---------------------------------------------------------------------------
# Scenario 4: Combined mount_qual P0-L0 End-to-End Regression (ST-08)
# ---------------------------------------------------------------------------


class _NoopHooks:
    def on_before_link(self, round_idx: int, role: Literal["alpha", "beta"]) -> None:
        return None

    def on_lock_handoff_inject(self, round_idx: int, role: Literal["alpha", "beta"]) -> None:
        return None


class _LocalLockFailureHooks(_NoopHooks):
    def simulate_local_lock_failure(self, round_idx: int, role: Literal["alpha", "beta"]) -> bool:
        return role == "beta" and round_idx == 1


class _StaleNegativeDentryHooks(_NoopHooks):
    def simulate_stale_negative_dentry(self, round_idx: int, role: Literal["alpha", "beta"]) -> bool:
        return role == "beta" and round_idx == 2


class _DelayedWriteAfterLockLossHooks(_NoopHooks):
    def simulate_delayed_write_after_lock_loss(self, round_idx: int, role: Literal["alpha", "beta"]) -> bool:
        return role == "alpha" and round_idx == 0


def _checks_by_name(report: MountQualificationReport) -> dict[str, QualificationCheckResult]:
    return {check.name: check for check in report.checks}


def _run_distinct_host_pair(
    shared_root: Path,
    probe_run_id: str,
    *,
    rounds: int,
    monkeypatch: pytest.MonkeyPatch,
    fault_hooks: FaultInjectedMountHooks | None = None,
) -> tuple[MountQualificationReport, MountQualificationReport]:
    role_tls = threading.local()
    original_read_host = mount_qual.read_host_machine_id
    host_by_role = {"alpha": "host-alpha", "beta": "host-beta"}

    def _mock_host_id() -> str:
        role = getattr(role_tls, "role", None)
        if role is None:
            return original_read_host()
        return host_by_role[role]

    monkeypatch.setattr(mount_qual, "read_host_machine_id", _mock_host_id)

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
                barrier_timeout_seconds=15.0,
                fault_hooks=fault_hooks,
            )
        except BaseException as exc:
            errors[role] = exc

    thread_a = threading.Thread(target=_worker, args=("alpha",))
    thread_b = threading.Thread(target=_worker, args=("beta",))
    thread_a.start()
    thread_b.start()
    thread_a.join()
    thread_b.join()

    if errors:
        raise errors.get("alpha") or errors["beta"]
    return reports["alpha"], reports["beta"]


class TestP0L0MountQualification:
    def test_two_process_local_posix_passes_five_checks_and_denies_same_host(self, tmp_path: Path) -> None:
        child_code = (
            "import json, sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
            "from qqtools.plugins.qexp.storage import run_two_endpoint_probe_side; "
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
            [sys.executable, "-I", "-c", child_code, "alpha", str(tmp_path), "p0-twoproc", "4"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        proc_b = subprocess.Popen(
            [sys.executable, "-I", "-c", child_code, "beta", str(tmp_path), "p0-twoproc", "4"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out_a, err_a = proc_a.communicate(timeout=30)
            out_b, err_b = proc_b.communicate(timeout=30)
        finally:
            for proc in (proc_a, proc_b):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
        assert proc_a.returncode == 0, err_a or out_a
        assert proc_b.returncode == 0, err_b or out_b

        for payload in (json.loads(out_a), json.loads(out_b)):
            assert [c[0] for c in payload["checks"]] == list(_EXPECTED_CHECK_NAMES)
            assert all(c[1] is True for c in payload["checks"]), payload["checks"]
            assert payload["single_host_simulation"] is False
            assert payload["endpoint_a_host"] == payload["endpoint_b_host"]
            assert payload["class_a_qualified"] is False
            assert payload["link_is_server_durable"] is False
            assert "same_host_endpoints_cannot_certify_cross_host_class_a" in payload["failure_reasons"]
        assert not (tmp_path / ".tmp").exists()

    def test_distinct_host_short_run_denied_and_production_strength_certifies(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        short_root = tmp_path / "short"
        short_root.mkdir()
        short_a, short_b = _run_distinct_host_pair(
            short_root,
            "p0-short-distinct",
            rounds=4,
            monkeypatch=monkeypatch,
        )
        for report in (short_a, short_b):
            assert tuple(check.name for check in report.checks) == _EXPECTED_CHECK_NAMES
            assert tuple(check.rounds_completed for check in report.checks) == (8, 1, 2, 4, 4)
            assert all(check.passed is True for check in report.checks), report.checks
            assert report.single_host_simulation is False
            assert report.endpoint_a_host == "host-alpha"
            assert report.endpoint_b_host == "host-beta"
            assert report.class_a_qualified is False
            assert report.link_is_server_durable is False
            assert report.failure_reasons == ("below_production_minimum_rounds",)
        assert not (short_root / ".tmp").exists()

        prod_root = tmp_path / "prod"
        prod_root.mkdir()
        started = time.monotonic()
        prod_a, prod_b = _run_distinct_host_pair(
            prod_root,
            "p0-prod-distinct",
            rounds=mount_qual.MIN_PRODUCTION_ROUNDS,
            monkeypatch=monkeypatch,
        )
        elapsed = time.monotonic() - started
        assert elapsed >= 16 * 0.5
        for report in (prod_a, prod_b):
            assert tuple(check.name for check in report.checks) == _EXPECTED_CHECK_NAMES
            assert tuple(check.rounds_completed for check in report.checks) == (64, 1, 16, 32, 32)
            assert all(check.passed is True for check in report.checks), report.checks
            assert report.single_host_simulation is False
            assert report.endpoint_a_host == "host-alpha"
            assert report.endpoint_b_host == "host-beta"
            assert report.class_a_qualified is True
            assert report.link_is_server_durable is False
            assert report.failure_reasons == ()
        assert not (prod_root / ".tmp").exists()

    @pytest.mark.parametrize(
        ("hooks_factory", "expected_failed_check"),
        [
            (_LocalLockFailureHooks, "flock_cross_endpoint_mutex"),
            (_StaleNegativeDentryHooks, "flock_handoff_visibility"),
            (_DelayedWriteAfterLockLossHooks, "class_a_exclusive_isolation"),
        ],
    )
    def test_distinct_host_weak_mount_injections_fail_closed_on_both_endpoints(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        hooks_factory: type[_NoopHooks],
        expected_failed_check: str,
    ) -> None:
        report_a, report_b = _run_distinct_host_pair(
            tmp_path,
            f"p0-weak-{expected_failed_check}",
            rounds=4,
            monkeypatch=monkeypatch,
            fault_hooks=hooks_factory(),
        )
        for report in (report_a, report_b):
            by_name = _checks_by_name(report)
            assert report.single_host_simulation is False
            assert report.class_a_qualified is False
            assert by_name[expected_failed_check].passed is False
            for name, check in by_name.items():
                if name != expected_failed_check:
                    assert check.passed is True, f"unexpected failure in {name}: {check}"
            assert any(reason.startswith(f"{expected_failed_check}:") for reason in report.failure_reasons)
        assert not (tmp_path / ".tmp").exists()

    def test_distinct_host_probe5_stale_read_fails_closed_on_both_endpoints(
        self,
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
        ) -> dict[str, Any]:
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
        report_a, report_b = _run_distinct_host_pair(
            tmp_path,
            "p0-stale-probe5",
            rounds=2,
            monkeypatch=monkeypatch,
        )
        for report in (report_a, report_b):
            by_name = _checks_by_name(report)
            assert report.single_host_simulation is False
            assert report.class_a_qualified is False
            assert by_name["class_a_exclusive_isolation"].passed is False
            assert any(reason.startswith("class_a_exclusive_isolation:") for reason in report.failure_reasons)
        assert not (tmp_path / ".tmp").exists()
