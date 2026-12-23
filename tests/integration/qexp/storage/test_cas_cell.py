"""Integration tests for ``storage.cas_cell`` non-overwriting hard-link CAS engine (ST-01..ST-06)."""

from __future__ import annotations

import errno
import os
import select
import stat
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from qqtools.plugins.qexp.storage import (
    CausalVerificationIndeterminateError,
    CellDurabilityError,
    InvalidFileTypeError,
    IoBoundaryViolationError,
    LockOrderViolationError,
    MutationFenceError,
    ReadOnlyViolationError,
    RecordSizeError,
    StorageConfigurationError,
    StorageError,
)
from qqtools.plugins.qexp.storage import cas_cell as cas_mod
from qqtools.plugins.qexp.storage.cas_cell import (
    CellReadEmpty,
    CellReadIndeterminate,
    CellReadPresent,
    CompactionResult,
    Lost,
    StagingArea,
    Unknown,
    VersionedCasCell,
    WinnerProof,
    Won,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_bytes, canonical_json_digest, decode_strict_json_object
from qqtools.plugins.qexp.storage.locks import LockHierarchy, LockKey
from qqtools.plugins.qexp.storage.store import (
    MutationFence,
    fenced_mutations,
    forbid_root_io_guard,
    read_only_guard,
    sha256_bytes,
)


def _version_path(cell_dir: Path, rev: int) -> Path:
    return cell_dir / f"v{rev:010d}.json"


def _make_cell(
    tmp_path: Path,
    *,
    runtime_id: str = "rt-a",
    build_gen: str = "gen-1",
    no_compact_depth: int = 128,
    max_bytes: int = 65_536,
    link_is_server_durable: bool = False,
    lock_key: LockKey | None = None,
) -> tuple[VersionedCasCell, StagingArea]:
    cell_dir = tmp_path / "cell"
    staging = StagingArea(root=tmp_path / ".tmp", runtime_id=runtime_id, build_gen=build_gen)
    cell = VersionedCasCell(
        cell_dir=cell_dir,
        staging=staging,
        max_bytes=max_bytes,
        no_compact_depth=no_compact_depth,
        link_is_server_durable=link_is_server_durable,
        lock_key=lock_key,
    )
    return cell, staging


def _advance_to(
    cell: VersionedCasCell,
    target_rev: int,
    *,
    start_rev: int = 0,
    tx_prefix: str = "tx",
    nonce_prefix: str = "nonce",
    committed_log: set[tuple[str, str]] | None = None,
) -> dict[int, tuple[str, str]]:
    """Publish consecutive versions from ``start_rev + 1`` through ``target_rev``."""
    published: dict[int, tuple[str, str]] = {}
    for rev in range(start_rev + 1, target_rev + 1):
        tx_id = f"{tx_prefix}-{rev}"
        nonce = f"{nonce_prefix}-{rev}"
        outcome = cell.cas_publish(
            rev - 1,
            {"seq": rev, "label": f"item-{rev}"},
            tx_id=tx_id,
            commit_nonce=nonce,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert isinstance(outcome, Won), f"unexpected outcome at rev {rev}: {outcome!r}"
        assert outcome.proof.rev == rev
        assert outcome.proof.head_advanced is False
        published[rev] = (tx_id, nonce)
        if committed_log is not None:
            committed_log.add((tx_id, nonce))
    return published


class TestSt01PhantomWin:
    def test_st01a_low_threshold_phantom_win_blocked_and_self_cleaned(self, tmp_path: Path) -> None:
        cell_a, _ = _make_cell(tmp_path, runtime_id="rt-a", no_compact_depth=2)
        cell_b = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-b", build_gen="gen-1"),
            no_compact_depth=2,
        )
        committed: set[tuple[str, str]] = set()
        _advance_to(cell_a, 20, committed_log=committed)

        base_res = cell_a.read_version(20)
        assert isinstance(base_res, CellReadPresent)
        base_v20 = base_res.snapshot

        observer_events: list[str] = []
        v21_existed_before_stale_link = True

        real_link = os.link
        stale_link_events: list[tuple[str, str]] = []
        in_stale_phase = False

        def pause_before_link(stage: str) -> None:
            nonlocal v21_existed_before_stale_link, in_stale_phase
            observer_events.append(stage)
            if stage == "before_link":
                _advance_to(cell_b, 23, start_rev=20, tx_prefix="txB", nonce_prefix="nonceB", committed_log=committed)
                compacted = cell_b.compact(max_unlink=64)
                assert compacted.head_rev == 23
                assert 21 in compacted.swept_revs
                assert not _version_path(cell_a.cell_dir, 21).exists()
                v21_existed_before_stale_link = _version_path(cell_a.cell_dir, 21).exists()
                in_stale_phase = True

        def spy_link(*args: Any, **kwargs: Any) -> None:
            real_link(*args, **kwargs)
            if in_stale_phase:
                stale_link_events.append((str(args[1]), "linked_ok"))

        outcome = None
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "link", spy_link)
            outcome = cell_a.cas_publish(
                20,
                {"seq": 21, "writer": "stale-a"},
                tx_id="txA-stale",
                commit_nonce="nonceA-stale",
                base_snapshot=base_v20,
                causal_chain_verifier=lambda _head, tx_id, nonce: (tx_id, nonce) in committed,
                io_step_observer=pause_before_link,
            )

        assert v21_existed_before_stale_link is False
        assert stale_link_events == [("v0000000021.json", "linked_ok")]
        assert "before_phantom_unlink" in observer_events
        assert outcome == Lost(winner_rev=23, winner_tx_id="txB-23", winner_commit_nonce="nonceB-23")
        assert not _version_path(cell_a.cell_dir, 21).exists()

        head = cell_a.read_latest()
        assert isinstance(head, CellReadPresent)
        assert head.snapshot.rev == 23
        assert head.snapshot.tx_id == "txB-23"

    def test_st01b_default_threshold_128_shifted_phantom_win(self, tmp_path: Path) -> None:
        cell_a, _ = _make_cell(tmp_path, runtime_id="rt-a")
        cell_b = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-b", build_gen="gen-1"),
        )
        committed: set[tuple[str, str]] = set()
        _advance_to(cell_a, 130, committed_log=committed)

        base_res = cell_a.read_version(130)
        assert isinstance(base_res, CellReadPresent)
        base_v130 = base_res.snapshot

        events: list[str] = []
        stale_link_events: list[tuple[str, str]] = []
        in_stale_phase = False

        def pause_before_link(stage: str) -> None:
            nonlocal in_stale_phase
            events.append(stage)
            if stage == "before_link":
                _advance_to(cell_b, 133, start_rev=130, tx_prefix="txB", nonce_prefix="nonceB", committed_log=committed)
                compacted = cell_b.compact(max_unlink=200)
                assert compacted.head_rev == 133
                assert 131 in compacted.swept_revs
                assert compacted.remaining_eligible == 0
                assert not _version_path(cell_a.cell_dir, 131).exists()
                in_stale_phase = True

        real_link = os.link

        def spy_link(*args: Any, **kwargs: Any) -> None:
            real_link(*args, **kwargs)
            if in_stale_phase:
                stale_link_events.append((str(args[1]), "linked_ok"))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "link", spy_link)
            outcome = cell_a.cas_publish(
                130,
                {"seq": 131, "writer": "stale-a"},
                tx_id="txA-131",
                commit_nonce="nonceA-131",
                base_snapshot=base_v130,
                causal_chain_verifier=lambda _head, tx_id, nonce: (tx_id, nonce) in committed,
                io_step_observer=pause_before_link,
            )

        assert stale_link_events == [("v0000000131.json", "linked_ok")]
        assert "before_phantom_unlink" in events
        assert outcome == Lost(winner_rev=133, winner_tx_id="txB-133", winner_commit_nonce="nonceB-133")
        assert not _version_path(cell_a.cell_dir, 131).exists()

        head = cell_a.read_latest()
        assert isinstance(head, CellReadPresent)
        assert head.snapshot.rev == 133

    def test_st01c_double_fault_crash_before_phantom_unlink_recovered_by_compact(self, tmp_path: Path) -> None:
        cell_a, _ = _make_cell(tmp_path, runtime_id="rt-a", no_compact_depth=2)
        cell_b = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-b", build_gen="gen-1"),
            no_compact_depth=2,
        )
        committed: set[tuple[str, str]] = set()
        _advance_to(cell_a, 20, committed_log=committed)

        base_res = cell_a.read_version(20)
        assert isinstance(base_res, CellReadPresent)
        base_v20 = base_res.snapshot

        class SimulatedCrashError(BaseException):
            pass

        def crash_before_phantom_unlink(stage: str) -> None:
            if stage == "before_link":
                _advance_to(cell_b, 23, start_rev=20, tx_prefix="txB", nonce_prefix="nonceB", committed_log=committed)
                compacted = cell_b.compact(max_unlink=64)
                assert 21 in compacted.swept_revs
                assert not _version_path(cell_a.cell_dir, 21).exists()
            elif stage == "before_phantom_unlink":
                raise SimulatedCrashError("killed before zombie cleanup")

        with pytest.raises(SimulatedCrashError):
            cell_a.cas_publish(
                20,
                {"seq": 21, "writer": "zombie-a"},
                tx_id="txA-zombie",
                commit_nonce="nonceA-zombie",
                base_snapshot=base_v20,
                causal_chain_verifier=lambda _head, tx_id, nonce: (tx_id, nonce) in committed,
                io_step_observer=crash_before_phantom_unlink,
            )

        # Zombie v21 remains on disk, yet readers still strictly observe v23.
        assert _version_path(cell_a.cell_dir, 21).exists()
        head = cell_b.read_latest()
        assert isinstance(head, CellReadPresent)
        assert head.snapshot.rev == 23
        assert head.snapshot.tx_id == "txB-23"

        # Advancing to v24 and compacting sweeps both zombie v21 and v22.
        _advance_to(cell_b, 24, start_rev=23, tx_prefix="txB", nonce_prefix="nonceB", committed_log=committed)
        swept = cell_b.compact(max_unlink=64)
        assert swept.head_rev == 24
        assert swept.swept_revs == (21, 22)
        assert swept.remaining_eligible == 0
        assert not _version_path(cell_a.cell_dir, 21).exists()
        assert not _version_path(cell_a.cell_dir, 22).exists()
        assert _version_path(cell_a.cell_dir, 23).exists()
        assert _version_path(cell_a.cell_dir, 24).exists()


class TestSt02VisibilityBeforeDurability:
    def test_st02_after_link_eio_and_successor_ensure_durable(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 20)

        def fail_after_link(stage: str) -> None:
            if stage == "after_link":
                raise OSError(errno.EIO, "simulated crash before dir fsync")

        outcome = cell.cas_publish(
            20,
            {"seq": 21},
            tx_id="tx-21",
            commit_nonce="nonce-21",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
            io_step_observer=fail_after_link,
        )
        assert isinstance(outcome, Unknown)
        assert outcome.stage == "post_link"
        # v21 MUST remain on disk (never unlinked after os.link returned 0).
        assert _version_path(cell.cell_dir, 21).exists()

        # Track dir fsync calls during successor read_latest(ensure_durable=True).
        fsync_targets: list[int] = []
        real_fsync = os.fsync

        def spy_fsync(fd: int) -> None:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                fsync_targets.append(fd)
            real_fsync(fd)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "fsync", spy_fsync)
            durable_res = cell.read_latest(ensure_durable=True)

        assert isinstance(durable_res, CellReadPresent)
        assert durable_res.snapshot.rev == 21
        assert len(fsync_targets) >= 1

        # Inject EIO on parent directory fsync -> MUST return CellReadIndeterminate, NEVER raise CellDurabilityError.
        def fail_dir_fsync(fd: int) -> None:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno.EIO, "dir fsync EIO")
            real_fsync(fd)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "fsync", fail_dir_fsync)
            ind_latest = cell.read_latest(ensure_durable=True)
            ind_ver = cell.read_version(21, ensure_durable=True)

        assert isinstance(ind_latest, CellReadIndeterminate)
        assert ind_latest.reason == "dir_fsync_failed"
        assert isinstance(ind_ver, CellReadIndeterminate)
        assert ind_ver.reason == "dir_fsync_failed"

    def test_st02_link_unknown_error_never_unlinks_target(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 1)
        real_link = os.link

        def link_creates_then_estale(*args: Any, **kwargs: Any) -> None:
            real_link(*args, **kwargs)
            raise OSError(errno.ESTALE, "stale reply")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "link", link_creates_then_estale)
            outcome = cell.cas_publish(
                1,
                {"seq": 2},
                tx_id="tx-2",
                commit_nonce="nonce-2",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )

        assert isinstance(outcome, Unknown)
        assert outcome.stage == "link_unknown"
        assert _version_path(cell.cell_dir, 2).exists()

    @pytest.mark.parametrize("api", ["read_latest", "read_version"])
    def test_st02_single_estale_on_dir_fsync_fails_closed_without_retry(self, tmp_path: Path, api: str) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 2)

        real_fsync = os.fsync
        dir_fsync_calls = 0

        def fail_first_dir_fsync_estale(fd: int) -> None:
            nonlocal dir_fsync_calls
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                dir_fsync_calls += 1
                if dir_fsync_calls == 1:
                    raise OSError(errno.ESTALE, "single transient ESTALE on dir fsync")
            real_fsync(fd)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "fsync", fail_first_dir_fsync_estale)
            res = (
                cell.read_latest(ensure_durable=True)
                if api == "read_latest"
                else cell.read_version(2, ensure_durable=True)
            )

        assert dir_fsync_calls == 1
        assert isinstance(res, CellReadIndeterminate)
        assert res.reason == "dir_fsync_failed"

    def test_st02_foreign_and_recreated_base_snapshot_rejected_pre_link(self, tmp_path: Path) -> None:
        cell_a = VersionedCasCell(
            cell_dir=tmp_path / "cell_a",
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-a", build_gen="gen-1"),
        )
        cell_b = VersionedCasCell(
            cell_dir=tmp_path / "cell_b",
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-b", build_gen="gen-1"),
        )
        _advance_to(cell_a, 1, tx_prefix="txA", nonce_prefix="nonceA")
        _advance_to(cell_b, 1, tx_prefix="txB", nonce_prefix="nonceB")
        snap_a_v1 = cell_a.read_version(1)
        assert isinstance(snap_a_v1, CellReadPresent)

        # Foreign base_snapshot from Cell A must be rejected on Cell B without publishing v2.
        foreign_outcome = cell_b.cas_publish(
            1,
            {"seq": 2, "bad": "foreign"},
            tx_id="tx-foreign",
            commit_nonce="nonce-foreign",
            base_snapshot=snap_a_v1.snapshot,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert foreign_outcome == Unknown("base_snapshot_mismatch", stage="pre_link")
        assert not _version_path(cell_b.cell_dir, 2).exists()

        # Recreated cell with a new incarnation must reject the old snapshot.
        old_snap_a = snap_a_v1.snapshot
        _version_path(cell_a.cell_dir, 1).unlink()
        _advance_to(cell_a, 1, tx_prefix="txA-new", nonce_prefix="nonceA-new")
        recreated_outcome = cell_a.cas_publish(
            1,
            {"seq": 2, "bad": "recreated"},
            tx_id="tx-recreated",
            commit_nonce="nonce-recreated",
            base_snapshot=old_snap_a,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert recreated_outcome == Unknown("base_snapshot_mismatch", stage="pre_link")
        assert not _version_path(cell_a.cell_dir, 2).exists()

        # Missing base version with base_snapshot supplied must also fail closed without publishing v2.
        cell_empty = VersionedCasCell(
            cell_dir=tmp_path / "cell_empty",
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-c", build_gen="gen-1"),
        )
        missing_outcome = cell_empty.cas_publish(
            1,
            {"seq": 2},
            tx_id="tx-missing",
            commit_nonce="nonce-missing",
            base_snapshot=old_snap_a,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert missing_outcome == Unknown("base_snapshot_missing:1", stage="pre_link")
        assert not _version_path(cell_empty.cell_dir, 2).exists()

        # Foreign base_snapshot when destination already advanced past exp_rev yields Lost without writing.
        _advance_to(cell_b, 2, start_rev=1, tx_prefix="txB", nonce_prefix="nonceB")
        stale_outcome = cell_b.cas_publish(
            1,
            {"seq": 2, "bad": "stale"},
            tx_id="tx-stale",
            commit_nonce="nonce-stale",
            base_snapshot=snap_a_v1.snapshot,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert stale_outcome == Lost(winner_rev=2, winner_tx_id="txB-2", winner_commit_nonce="nonceB-2")

    def test_st02_direct_win_requires_matching_prev_digest(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 1)

        real_read_latest = cell.read_latest

        def tamper_prev_digest_on_rescan(*args: Any, **kwargs: Any) -> Any:
            res = real_read_latest(*args, **kwargs)
            assert isinstance(res, CellReadPresent)
            snap = res.snapshot
            spoofed = type(snap)(
                cell_incarnation=snap.cell_incarnation,
                rev=snap.rev,
                prev_rev=snap.prev_rev,
                prev_digest="f" * 64,
                tx_id=snap.tx_id,
                commit_nonce=snap.commit_nonce,
                payload_sha256=snap.payload_sha256,
                payload=snap.payload,
                envelope_sha256=snap.envelope_sha256,
            )
            return CellReadPresent(snapshot=spoofed)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cell, "read_latest", tamper_prev_digest_on_rescan)
            outcome = cell.cas_publish(
                1,
                {"seq": 2},
                tx_id="tx-2",
                commit_nonce="nonce-2",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )

        assert isinstance(outcome, Lost)

    @pytest.mark.parametrize("use_base_snapshot", [False, True])
    def test_st02_predecessor_replaced_during_publish_rejects_direct_win_and_preserves_head(
        self,
        tmp_path: Path,
        use_base_snapshot: bool,
    ) -> None:
        cell_a, _ = _make_cell(tmp_path, runtime_id="rt-a")
        cell_b = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-b", build_gen="gen-1"),
        )
        cell_c = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-c", build_gen="gen-1"),
        )

        # Publish v1 with tx "a".
        win_a = cell_a.cas_publish(
            0,
            {"seq": 1, "owner": "a"},
            tx_id="a",
            commit_nonce="nonce-a",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert isinstance(win_a, Won)
        snap_a_res = cell_a.read_version(1)
        assert isinstance(snap_a_res, CellReadPresent)
        base_snap = snap_a_res.snapshot if use_base_snapshot else None

        recreated_incarnation: list[str] = []

        def replace_v1_before_link(stage: str) -> None:
            if stage == "before_link":
                _version_path(cell_a.cell_dir, 1).unlink()
                win_b = cell_b.cas_publish(
                    0,
                    {"seq": 1, "owner": "b"},
                    tx_id="b",
                    commit_nonce="nonce-b",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )
                assert isinstance(win_b, Won)
                assert win_b.proof.cell_incarnation != win_a.proof.cell_incarnation
                recreated_incarnation.append(win_b.proof.cell_incarnation)

        outcome = cell_c.cas_publish(
            1,
            {"seq": 2, "owner": "c"},
            tx_id="c",
            commit_nonce="nonce-c",
            base_snapshot=base_snap,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
            io_step_observer=replace_v1_before_link,
        )

        assert len(recreated_incarnation) == 1
        assert outcome == Unknown("predecessor_replaced_during_publish:prev_digest_mismatch", stage="verify_unknown")
        # Direct-win head MUST be preserved (zero unlink), and durable read fails closed.
        assert _version_path(cell_a.cell_dir, 2).exists()
        v1_now = cell_a.read_version(1)
        assert isinstance(v1_now, CellReadPresent)
        assert v1_now.snapshot.tx_id == "b"
        assert v1_now.snapshot.cell_incarnation == recreated_incarnation[0]
        latest = cell_a.read_latest(ensure_durable=True)
        assert latest == CellReadIndeterminate("prev_digest_mismatch")

    def test_st02_predecessor_removed_during_publish_preserves_head_and_estale_preserves(self, tmp_path: Path) -> None:
        # Removed predecessor (ENOENT) -> return Unknown(verify_unknown) and preserve v2.
        cell_rm, _ = _make_cell(tmp_path / "removed")
        _advance_to(cell_rm, 1, tx_prefix="txA", nonce_prefix="nonceA")

        def remove_v1_before_link(stage: str) -> None:
            if stage == "before_link":
                _version_path(cell_rm.cell_dir, 1).unlink()

        rm_outcome = cell_rm.cas_publish(
            1,
            {"seq": 2},
            tx_id="txC",
            commit_nonce="nonceC",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
            io_step_observer=remove_v1_before_link,
        )
        assert rm_outcome == Unknown(
            "predecessor_replaced_during_publish:estale_or_vanished_prev",
            stage="verify_unknown",
        )
        assert _version_path(cell_rm.cell_dir, 2).exists()
        assert cell_rm.read_latest(ensure_durable=True) == CellReadIndeterminate("estale_or_vanished_prev")

        # Transient ESTALE during direct-win predecessor check -> fail closed WITHOUT unlinking v2.
        cell_estale, _ = _make_cell(tmp_path / "estale")
        _advance_to(cell_estale, 1, tx_prefix="txA", nonce_prefix="nonceA")
        real_read_at = cas_mod.read_bytes_limited_at
        estale_injected = {"done": False}

        def estale_on_prev_check(dir_fd: int, name: str, **kwargs: Any) -> bytes:
            if (
                name == "v0000000001.json"
                and _version_path(cell_estale.cell_dir, 2).exists()
                and not estale_injected["done"]
            ):
                estale_injected["done"] = True
                raise OSError(errno.ESTALE, "transient estale reading predecessor")
            return real_read_at(dir_fd, name, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cas_mod, "read_bytes_limited_at", estale_on_prev_check)
            estale_outcome = cell_estale.cas_publish(
                1,
                {"seq": 2},
                tx_id="txC",
                commit_nonce="nonceC",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )

        assert estale_injected["done"] is True
        assert estale_outcome == Unknown(
            "predecessor_check_indeterminate:estale_or_vanished_prev",
            stage="verify_unknown",
        )
        assert _version_path(cell_estale.cell_dir, 2).exists()

    def test_st02_successor_rejected_while_v2_preserved_on_recreated_v1(self, tmp_path: Path) -> None:
        cell_a, _ = _make_cell(tmp_path, runtime_id="rt-a")
        cell_b = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-b", build_gen="gen-1"),
        )
        cell_c = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-c", build_gen="gen-1"),
        )
        cell_d = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / ".tmp", runtime_id="rt-d", build_gen="gen-1"),
        )

        win_a = cell_a.cas_publish(
            0,
            {"seq": 1, "owner": "a"},
            tx_id="a",
            commit_nonce="nonce-a",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert isinstance(win_a, Won)

        def fail_if_called(_head: int, _tx: str, _nonce: str) -> bool:
            raise AssertionError("causal_chain_verifier must not be called")

        recreated_inc: list[str] = []
        d_outcomes: list[Any] = []
        real_verify = cell_c._verify_direct_win_predecessor

        def observer_c(stage: str) -> None:
            if stage == "before_link":
                _version_path(cell_a.cell_dir, 1).unlink()
                win_b = cell_b.cas_publish(
                    0,
                    {"seq": 1, "owner": "b"},
                    tx_id="b",
                    commit_nonce="nonce-b",
                    causal_chain_verifier=fail_if_called,
                )
                assert isinstance(win_b, Won)
                assert win_b.proof.cell_incarnation != win_a.proof.cell_incarnation
                recreated_inc.append(win_b.proof.cell_incarnation)

        def spy_verify(head: Any, target_rev: int) -> Any:
            result = real_verify(head, target_rev)
            d_outcomes.append(
                cell_d.cas_publish(
                    2,
                    {"seq": 3, "owner": "d"},
                    tx_id="d",
                    commit_nonce="nonce-d",
                    causal_chain_verifier=fail_if_called,
                )
            )
            return result

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cell_c, "_verify_direct_win_predecessor", spy_verify)
            outcome_c = cell_c.cas_publish(
                1,
                {"seq": 2, "owner": "c"},
                tx_id="c",
                commit_nonce="nonce-c",
                causal_chain_verifier=fail_if_called,
                io_step_observer=observer_c,
            )

        assert len(recreated_inc) == 1
        assert d_outcomes == [Unknown("base_predecessor_invalid:prev_digest_mismatch", stage="pre_link")]
        assert not _version_path(cell_a.cell_dir, 3).exists()
        assert outcome_c == Unknown("predecessor_replaced_during_publish:prev_digest_mismatch", stage="verify_unknown")
        assert _version_path(cell_a.cell_dir, 2).exists()
        assert cell_a.read_latest(ensure_durable=True) == CellReadIndeterminate("prev_digest_mismatch")

    def test_st02_locked_recheck_blocks_v3_after_base_corrupted_and_phantom_cleanup_refuses_head(
        self,
        tmp_path: Path,
    ) -> None:
        # Case 1: d passed pre-link while v1(a) was intact, then v1(a) is replaced by v1(b) before d links v3.
        cell_lock, _ = _make_cell(tmp_path / "lock_prelink", runtime_id="rt-a")
        _advance_to(cell_lock, 2, tx_prefix="txA", nonce_prefix="nonceA")

        def replace_v1_before_d_link(stage: str) -> None:
            if stage == "before_link":
                payload_b = {"seq": 1, "owner": "b"}
                env_b = {
                    "cell": {
                        "format": 1,
                        "cell_incarnation": "f" * 32,
                        "rev": 1,
                        "prev_rev": 0,
                        "prev_digest": None,
                        "tx_id": "b",
                        "commit_nonce": "nonce-b",
                        "payload_sha256": canonical_json_digest(payload_b),
                    },
                    "payload": payload_b,
                }
                _version_path(cell_lock.cell_dir, 1).write_bytes(canonical_json_bytes(env_b))

        d_res = cell_lock.cas_publish(
            2,
            {"seq": 3, "owner": "d"},
            tx_id="d",
            commit_nonce="nonce-d",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
            io_step_observer=replace_v1_before_d_link,
        )
        assert d_res == Unknown("base_predecessor_invalid:prev_digest_mismatch", stage="pre_link")
        assert not _version_path(cell_lock.cell_dir, 3).exists()

        # Case 2: _self_clean_phantom structurally refuses to unlink the current head (max_rev == target_rev).
        cell_head, _ = _make_cell(tmp_path / "refuse_head", runtime_id="rt-a")
        _advance_to(cell_head, 2, tx_prefix="txA", nonce_prefix="nonceA")
        v2_res = cell_head.read_version(2)
        assert isinstance(v2_res, CellReadPresent)
        v2 = v2_res.snapshot
        cleaned = cell_head._self_clean_phantom(
            "v0000000002.json",
            2,
            cell_incarnation=v2.cell_incarnation,
            tx_id=v2.tx_id,
            commit_nonce=v2.commit_nonce,
            io_step_observer=None,
        )
        assert cleaned is False
        assert _version_path(cell_head.cell_dir, 2).exists()

    def test_st02_two_process_v3_rejected_when_v1_replaced_after_v2_link(self, tmp_path: Path) -> None:
        src_root = Path(__file__).resolve().parents[4] / "src"
        cell_a, _ = _make_cell(tmp_path / "main", runtime_id="rt-a")
        cell_c = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / "main" / ".tmp", runtime_id="rt-c", build_gen="gen-1"),
        )
        cell_repl, _ = _make_cell(tmp_path / "replacement", runtime_id="rt-b")

        win_a = cell_a.cas_publish(
            0,
            {"seq": 1, "owner": "a"},
            tx_id="a",
            commit_nonce="nonce-a",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        win_b = cell_repl.cas_publish(
            0,
            {"seq": 1, "owner": "b"},
            tx_id="b",
            commit_nonce="nonce-b",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert isinstance(win_a, Won)
        assert isinstance(win_b, Won)
        assert win_b.proof.cell_incarnation != win_a.proof.cell_incarnation
        replacement_v1 = _version_path(cell_repl.cell_dir, 1)

        def fail_if_called(_head: int, _tx: str, _nonce: str) -> bool:
            raise AssertionError("causal_chain_verifier must not be called")

        ready_r, ready_w = os.pipe()
        go_r, go_w = os.pipe()
        child_code = (
            "import os, select, sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(src_root)!r})\n"
            "from qqtools.plugins.qexp.storage.cas_cell import StagingArea, Unknown, VersionedCasCell, Won\n"
            "from qqtools.plugins.qexp.storage.codec import canonical_json_bytes\n"
            f"cell_dir = Path({str(cell_a.cell_dir)!r})\n"
            f"staging_root = Path({str(tmp_path / 'main' / '.tmp')!r})\n"
            f"ready_w = {ready_w}\n"
            f"go_r = {go_r}\n"
            "real_link = os.link\n"
            "def gated_link(*args, **kwargs):\n"
            "    if len(args) > 1 and str(args[1]) == 'v0000000003.json':\n"
            "        os.write(ready_w, b'READY\\n')\n"
            "        readable, _, _ = select.select([go_r], [], [], 15.0)\n"
            "        if not readable:\n"
            "            raise TimeoutError('parent did not release child writer d')\n"
            "        data = os.read(go_r, 64)\n"
            "        if not data:\n"
            "            raise RuntimeError('go pipe closed early')\n"
            "    return real_link(*args, **kwargs)\n"
            "os.link = gated_link\n"
            "def fail_verifier(_head, _tx, _nonce):\n"
            "    raise AssertionError('child causal verifier must not be called')\n"
            "cell_d = VersionedCasCell(cell_dir=cell_dir, staging=StagingArea(staging_root, 'rt-d', 'gen-1'))\n"
            "outcome = cell_d.cas_publish(2, {'seq': 3, 'owner': 'd'}, tx_id='d', commit_nonce='nonce-d', "
            "causal_chain_verifier=fail_verifier)\n"
            "os.close(ready_w)\n"
            "os.close(go_r)\n"
            "if isinstance(outcome, Won):\n"
            "    payload = {'type': 'Won', 'rev': outcome.proof.rev, 'head_advanced': outcome.proof.head_advanced}\n"
            "elif isinstance(outcome, Unknown):\n"
            "    payload = {'type': 'Unknown', 'reason': outcome.reason, 'stage': outcome.stage}\n"
            "else:\n"
            "    payload = {'type': type(outcome).__name__, 'repr': repr(outcome)}\n"
            "sys.stdout.buffer.write(canonical_json_bytes(payload))\n"
        )

        child: subprocess.Popen[bytes] | None = None
        child_result: dict[str, Any] | None = None
        child_stdout = b""
        child_stderr = b""
        real_verify = cell_c._verify_direct_win_predecessor
        released_child = False
        unlinked_versions: list[str] = []
        real_unlink = os.unlink

        def spy_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
            name = os.path.basename(os.fsdecode(path))
            if name.startswith("v") and name.endswith(".json"):
                unlinked_versions.append(name)
            real_unlink(path, *args, **kwargs)

        def obs_c(stage: str) -> None:
            nonlocal child
            if stage == "after_link":
                child = subprocess.Popen(
                    [sys.executable, "-I", "-c", child_code],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    pass_fds=(ready_w, go_r),
                )
                readable, _, _ = select.select([ready_r], [], [], 15.0)
                assert readable, "child writer d did not reach os.link(v3) within timeout"
                ready_msg = os.read(ready_r, 64)
                assert ready_msg == b"READY\n"
                os.replace(replacement_v1, _version_path(cell_a.cell_dir, 1))

        def spy_verify(head: Any, target_rev: int) -> Any:
            nonlocal released_child, child_stdout, child_stderr, child_result
            result = real_verify(head, target_rev)
            if not released_child:
                assert child is not None
                released_child = True
                os.write(go_w, b"GO\n")
                os.close(go_w)
                child_stdout, child_stderr = child.communicate(timeout=15.0)
                assert child.returncode == 0, f"child failed: rc={child.returncode} stderr={child_stderr!r}"
                child_result = decode_strict_json_object(child_stdout, max_bytes=4096)
            return result

        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(os, "unlink", spy_unlink)
                mp.setattr(cell_c, "_verify_direct_win_predecessor", spy_verify)
                outcome_c = cell_c.cas_publish(
                    1,
                    {"seq": 2, "owner": "c"},
                    tx_id="c",
                    commit_nonce="nonce-c",
                    causal_chain_verifier=fail_if_called,
                    io_step_observer=obs_c,
                )
        finally:
            if child is not None and child.poll() is None:
                child.kill()
                child.wait(timeout=5.0)
            for fd in (ready_r, ready_w, go_r):
                try:
                    os.close(fd)
                except OSError:
                    pass
            if not released_child:
                try:
                    os.close(go_w)
                except OSError:
                    pass

        assert released_child is True
        assert unlinked_versions == []
        assert child_result == {
            "type": "Unknown",
            "reason": "predecessor_chain_invalid:prev_digest_mismatch",
            "stage": "verify_unknown",
        }
        assert outcome_c == Unknown("predecessor_replaced_during_publish:prev_digest_mismatch", stage="verify_unknown")
        # Both potentially referenced versions remain preserved on disk.
        assert _version_path(cell_a.cell_dir, 2).exists()
        assert _version_path(cell_a.cell_dir, 3).exists()

    def test_st02_two_process_v4_retains_v3_when_v1_replaced_after_v3_link(self, tmp_path: Path) -> None:
        src_root = Path(__file__).resolve().parents[4] / "src"
        cell_a, _ = _make_cell(tmp_path / "main", runtime_id="rt-a")
        cell_c = VersionedCasCell(
            cell_dir=cell_a.cell_dir,
            staging=StagingArea(root=tmp_path / "main" / ".tmp", runtime_id="rt-c", build_gen="gen-1"),
        )
        cell_repl, _ = _make_cell(tmp_path / "replacement", runtime_id="rt-b")

        _advance_to(cell_a, 2, tx_prefix="a", nonce_prefix="nonce-a")
        win_b = cell_repl.cas_publish(
            0,
            {"seq": 1, "owner": "b"},
            tx_id="b",
            commit_nonce="nonce-b",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert isinstance(win_b, Won)
        replacement_v1 = _version_path(cell_repl.cell_dir, 1)

        def fail_if_called(_head: int, _tx: str, _nonce: str) -> bool:
            raise AssertionError("causal_chain_verifier must not be called")

        child_code = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(src_root)!r})\n"
            "from qqtools.plugins.qexp.storage.cas_cell import (\n"
            "    CellReadPresent, StagingArea, Unknown, VersionedCasCell, Won\n"
            ")\n"
            "from qqtools.plugins.qexp.storage.codec import canonical_json_bytes\n"
            f"cell_dir = Path({str(cell_a.cell_dir)!r})\n"
            f"staging_root = Path({str(tmp_path / 'main' / '.tmp')!r})\n"
            "def fail_verifier(_head, _tx, _nonce):\n"
            "    raise AssertionError('child causal verifier must not be called')\n"
            "cell_d = VersionedCasCell(cell_dir=cell_dir, staging=StagingArea(staging_root, 'rt-d', 'gen-2'))\n"
            "outcome = cell_d.cas_publish(3, {'seq': 4, 'owner': 'd'}, tx_id='d', commit_nonce='nonce-d', "
            "causal_chain_verifier=fail_verifier)\n"
            "latest = cell_d.read_latest(ensure_durable=True)\n"
            "if isinstance(outcome, Won):\n"
            "    out = {'type': 'Won', 'rev': outcome.proof.rev, 'head_advanced': outcome.proof.head_advanced}\n"
            "elif isinstance(outcome, Unknown):\n"
            "    out = {'type': 'Unknown', 'reason': outcome.reason, 'stage': outcome.stage}\n"
            "else:\n"
            "    out = {'type': type(outcome).__name__, 'repr': repr(outcome)}\n"
            "if isinstance(latest, CellReadPresent):\n"
            "    lat = {'type': 'Present', 'rev': latest.snapshot.rev, 'tx_id': latest.snapshot.tx_id}\n"
            "else:\n"
            "    lat = {'type': type(latest).__name__, 'repr': repr(latest)}\n"
            "sys.stdout.buffer.write(canonical_json_bytes({'outcome': out, 'latest': lat}))\n"
        )

        unlinked_versions: list[str] = []
        real_unlink = os.unlink
        real_verify = cell_c._verify_direct_win_predecessor
        child_result: dict[str, Any] | None = None

        def spy_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
            name = os.path.basename(os.fsdecode(path))
            if name.startswith("v") and name.endswith(".json"):
                unlinked_versions.append(name)
            real_unlink(path, *args, **kwargs)

        def obs_c(stage: str) -> None:
            if stage == "after_link":
                os.replace(replacement_v1, _version_path(cell_a.cell_dir, 1))

        def spy_verify(head: Any, target_rev: int) -> Any:
            nonlocal child_result
            result = real_verify(head, target_rev)
            assert result == Unknown("predecessor_chain_invalid:prev_digest_mismatch", stage="verify_unknown")
            proc = subprocess.run(
                [sys.executable, "-I", "-c", child_code],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15.0,
                check=False,
            )
            assert proc.returncode == 0, f"child failed: rc={proc.returncode} stderr={proc.stderr!r}"
            child_result = decode_strict_json_object(proc.stdout, max_bytes=4096)
            return result

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "unlink", spy_unlink)
            mp.setattr(cell_c, "_verify_direct_win_predecessor", spy_verify)
            outcome_c = cell_c.cas_publish(
                2,
                {"seq": 3, "owner": "c"},
                tx_id="c",
                commit_nonce="nonce-c",
                causal_chain_verifier=fail_if_called,
                io_step_observer=obs_c,
            )

        assert unlinked_versions == []
        assert outcome_c == Unknown("predecessor_chain_invalid:prev_digest_mismatch", stage="verify_unknown")
        assert child_result == {
            "outcome": {"type": "Won", "rev": 4, "head_advanced": False},
            "latest": {"type": "Present", "rev": 4, "tx_id": "d"},
        }
        # Winner v4 MUST retain its immediate predecessor v3 on disk after both writers finish.
        assert _version_path(cell_a.cell_dir, 3).exists()
        assert _version_path(cell_a.cell_dir, 4).exists()
        final_latest = cell_a.read_latest(ensure_durable=True)
        assert isinstance(final_latest, CellReadPresent)
        assert final_latest.snapshot.rev == 4
        assert final_latest.snapshot.tx_id == "d"

    @pytest.mark.parametrize("replace_timing", ["before_link_wrapper", "after_link"])
    def test_st02_two_chain_v2_swap_between_checks_never_returns_won(
        self,
        tmp_path: Path,
        replace_timing: str,
    ) -> None:
        cell_a, _ = _make_cell(tmp_path / "chain_a", runtime_id="rt-a")
        cell_b, _ = _make_cell(tmp_path / "chain_b", runtime_id="rt-b")
        _advance_to(cell_a, 2, tx_prefix="A", nonce_prefix="nonce-A")
        _advance_to(cell_b, 2, tx_prefix="B", nonce_prefix="nonce-B")

        b1_path = _version_path(cell_b.cell_dir, 1)
        b2_path = _version_path(cell_b.cell_dir, 2)
        v1_path = _version_path(cell_a.cell_dir, 1)
        v2_path = _version_path(cell_a.cell_dir, 2)
        v3_path = _version_path(cell_a.cell_dir, 3)

        def fail_if_called(_head: int, _tx: str, _nonce: str) -> bool:
            raise AssertionError("causal_chain_verifier must not be called")

        real_link = os.link
        real_read_at = cas_mod.read_bytes_limited_at
        real_unlink = os.unlink
        unlinked_versions: list[str] = []
        v2_post_link_reads = 0
        replaced_v1 = False
        replaced_v2 = False

        def spy_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
            name = os.path.basename(os.fsdecode(path))
            if name.startswith("v") and name.endswith(".json"):
                unlinked_versions.append(name)
            real_unlink(path, *args, **kwargs)

        def wrapped_link(*args: Any, **kwargs: Any) -> None:
            nonlocal replaced_v1
            if (
                replace_timing == "before_link_wrapper"
                and not replaced_v1
                and len(args) > 1
                and str(args[1]) == "v0000000003.json"
            ):
                replaced_v1 = True
                os.replace(b1_path, v1_path)
            real_link(*args, **kwargs)

        def obs(stage: str) -> None:
            nonlocal replaced_v1
            if replace_timing == "after_link" and stage == "after_link" and not replaced_v1:
                replaced_v1 = True
                os.replace(b1_path, v1_path)

        def swapped_read_at(dir_fd: int, name: str, **kwargs: Any) -> bytes:
            nonlocal v2_post_link_reads, replaced_v2
            data = real_read_at(dir_fd, name, **kwargs)
            if v3_path.exists() and name == "v0000000002.json":
                v2_post_link_reads += 1
                if not replaced_v2:
                    replaced_v2 = True
                    os.replace(b2_path, v2_path)
            return data

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "link", wrapped_link)
            mp.setattr(os, "unlink", spy_unlink)
            mp.setattr(cas_mod, "read_bytes_limited_at", swapped_read_at)
            outcome = cell_a.cas_publish(
                2,
                {"seq": 3, "owner": "A"},
                tx_id="A-3",
                commit_nonce="nonce-A-3",
                causal_chain_verifier=fail_if_called,
                io_step_observer=obs,
            )

        assert replaced_v1 is True
        assert replaced_v2 is True
        assert v2_post_link_reads == 1
        assert unlinked_versions == []
        assert outcome == Unknown("predecessor_chain_invalid:prev_digest_mismatch", stage="verify_unknown")
        assert v3_path.exists()

    def test_st02_lock_key_enforces_exclusive_lock_and_ancestor_compaction_boundary(self, tmp_path: Path) -> None:
        # lock_key must be held exclusively on the current thread during cas_publish.
        lock_key = LockKey("shared", 50, tmp_path / "locked" / "cell.lock")
        locked_cell, _ = _make_cell(tmp_path / "locked", lock_key=lock_key)
        hierarchy = LockHierarchy()

        with pytest.raises(LockOrderViolationError):
            locked_cell.cas_publish(
                0,
                {"seq": 1},
                tx_id="tx-1",
                commit_nonce="nonce-1",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )

        with hierarchy.shared(lock_key, create=True):
            with pytest.raises(LockOrderViolationError):
                locked_cell.cas_publish(
                    0,
                    {"seq": 1},
                    tx_id="tx-1",
                    commit_nonce="nonce-1",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )

        with hierarchy.exclusive(lock_key, create=True):
            res = locked_cell.cas_publish(
                0,
                {"seq": 1},
                tx_id="tx-1",
                commit_nonce="nonce-1",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )
            assert isinstance(res, Won)

        # Within no_compact_depth, missing v1 when linking v3 must fail closed and preserve v3.
        cell_low, _ = _make_cell(tmp_path / "low_depth", no_compact_depth=128)
        _advance_to(cell_low, 2)

        def remove_v1_after_link(stage: str) -> None:
            if stage == "after_link":
                _version_path(cell_low.cell_dir, 1).unlink()

        low_res = cell_low.cas_publish(
            2,
            {"seq": 3},
            tx_id="tx-3",
            commit_nonce="nonce-3",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
            io_step_observer=remove_v1_after_link,
        )
        assert low_res == Unknown("predecessor_chain_invalid:estale_or_vanished_prev", stage="verify_unknown")
        assert _version_path(cell_low.cell_dir, 3).exists()

        # Above no_compact_depth, legitimately absent v1 (compacted) when linking v3 is tolerated.
        cell_high, _ = _make_cell(tmp_path / "high_depth", no_compact_depth=2)
        _advance_to(cell_high, 2)

        def remove_v1_after_link_compacted(stage: str) -> None:
            if stage == "after_link":
                _version_path(cell_high.cell_dir, 1).unlink()

        high_res = cell_high.cas_publish(
            2,
            {"seq": 3},
            tx_id="tx-3",
            commit_nonce="nonce-3",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
            io_step_observer=remove_v1_after_link_compacted,
        )
        assert isinstance(high_res, Won)
        assert high_res.proof.rev == 3
        assert high_res.proof.head_advanced is False


class TestSt03DrcRetransmit:
    def test_st03_drc_eexist_matches_nonce_completes_dir_fsync_and_wins(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 20)

        real_link = os.link
        real_fsync_dir = cas_mod.fsync_directory
        synced_dirs: list[Path] = []

        def drc_link(*args: Any, **kwargs: Any) -> None:
            real_link(*args, **kwargs)
            raise OSError(errno.EEXIST, os.strerror(errno.EEXIST))

        def spy_fsync_dir(path: Path, **kwargs: Any) -> None:
            synced_dirs.append(Path(path))
            real_fsync_dir(path, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "link", drc_link)
            mp.setattr(cas_mod, "fsync_directory", spy_fsync_dir)
            outcome = cell.cas_publish(
                20,
                {"seq": 21, "op": "drc"},
                tx_id="tx-21-drc",
                commit_nonce="nonce-21-drc",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )

        assert isinstance(outcome, Won)
        assert outcome.proof.rev == 21
        assert outcome.proof.tx_id == "tx-21-drc"
        assert outcome.proof.commit_nonce == "nonce-21-drc"
        assert outcome.proof.head_advanced is False
        assert cell.cell_dir in synced_dirs

        # If DRC recovery dir fsync fails, outcome must be Unknown(stage="post_link").
        def failing_fsync_dir(path: Path, **kwargs: Any) -> None:
            raise OSError(errno.EIO, "drc fsync failed")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "link", drc_link)
            mp.setattr(cas_mod, "fsync_directory", failing_fsync_dir)
            ind_outcome = cell.cas_publish(
                21,
                {"seq": 22, "op": "drc-fail"},
                tx_id="tx-22-drc",
                commit_nonce="nonce-22-drc",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )

        assert isinstance(ind_outcome, Unknown)
        assert ind_outcome.stage == "post_link"
        assert _version_path(cell.cell_dir, 22).exists()

    def test_st03_eexist_by_other_writer_returns_lost(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 20)
        base_res = cell.read_version(20)
        assert isinstance(base_res, CellReadPresent)

        def competitor_wins(stage: str) -> None:
            if stage == "before_link":
                res = cell.cas_publish(
                    20,
                    {"seq": 21, "winner": "b"},
                    tx_id="tx-21-b",
                    commit_nonce="nonce-21-b",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )
                assert isinstance(res, Won)

        outcome = cell.cas_publish(
            20,
            {"seq": 21, "winner": "a"},
            tx_id="tx-21-a",
            commit_nonce="nonce-21-a",
            base_snapshot=base_res.snapshot,
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
            io_step_observer=competitor_wins,
        )
        assert outcome == Lost(winner_rev=21, winner_tx_id="tx-21-b", winner_commit_nonce="nonce-21-b")


class TestSt04HeadAdvancedAndVerifier:
    def test_st04_true_win_with_head_already_advanced(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 20)

        def b_advances_before_rescan(stage: str) -> None:
            if stage == "before_rescan":
                res = cell.cas_publish(
                    21,
                    {"seq": 22, "writer": "b"},
                    tx_id="tx-22-b",
                    commit_nonce="nonce-22-b",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )
                assert isinstance(res, Won)

        outcome = cell.cas_publish(
            20,
            {"seq": 21, "writer": "a"},
            tx_id="tx-21-a",
            commit_nonce="nonce-21-a",
            causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(head_rev, 21, nonce),
            io_step_observer=b_advances_before_rescan,
        )
        assert isinstance(outcome, Won)
        assert isinstance(outcome.proof, WinnerProof)
        assert outcome.proof.rev == 21
        assert outcome.proof.tx_id == "tx-21-a"
        assert outcome.proof.commit_nonce == "nonce-21-a"
        assert outcome.proof.head_advanced is True

    def test_st04_verifier_indeterminate_returns_unknown_and_keeps_v21(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 20)

        def b_advances_before_rescan(stage: str) -> None:
            if stage == "before_rescan":
                res = cell.cas_publish(
                    21,
                    {"seq": 22},
                    tx_id="tx-22",
                    commit_nonce="nonce-22",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )
                assert isinstance(res, Won)

        def indeterminate_verifier(_head: int, _tx: str, _nonce: str) -> bool:
            raise CausalVerificationIndeterminateError("cold archive unreadable")

        outcome = cell.cas_publish(
            20,
            {"seq": 21},
            tx_id="tx-21-a",
            commit_nonce="nonce-21-a",
            causal_chain_verifier=indeterminate_verifier,
            io_step_observer=b_advances_before_rescan,
        )
        assert isinstance(outcome, Unknown)
        assert outcome.stage == "verify_unknown"
        assert _version_path(cell.cell_dir, 21).exists()
        assert _version_path(cell.cell_dir, 22).exists()

    def test_st04_verify_hash_chain_membership_errors_on_compacted_history(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path, no_compact_depth=2)
        _advance_to(cell, 23)
        assert cell.verify_hash_chain_membership(23, 21, "nonce-21") is True
        assert cell.verify_hash_chain_membership(23, 21, "wrong-nonce") is False
        assert cell.verify_hash_chain_membership(20, 21, "nonce-21") is False

        cell.compact(max_unlink=64)
        with pytest.raises(CausalVerificationIndeterminateError):
            cell.verify_hash_chain_membership(23, 21, "nonce-21")


class TestSt05ConcurrentReadAndCorruption:
    def test_st05_read_latest_retries_on_enoent_and_estale_to_converge(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path, no_compact_depth=2)
        _advance_to(cell, 130)

        real_read_at = cas_mod.read_bytes_limited_at
        injected = {"count": 0}

        def race_read_at(dir_fd: int, name: str, **kwargs: Any) -> bytes:
            if name == "v0000000130.json" and injected["count"] == 0:
                injected["count"] += 1
                _advance_to(cell, 132, start_rev=130)
                compacted = cell.compact(max_unlink=200)
                assert 130 in compacted.swept_revs
                raise OSError(errno.ESTALE, "stale handle after compaction")
            return real_read_at(dir_fd, name, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cas_mod, "read_bytes_limited_at", race_read_at)
            res = cell.read_latest()

        assert injected["count"] == 1
        assert isinstance(res, CellReadPresent)
        assert res.snapshot.rev == 132

        # Exhausting ESTALE retries returns CellReadIndeterminate (never falls back to v131).
        def always_estale(dir_fd: int, name: str, **kwargs: Any) -> bytes:
            raise OSError(errno.ESTALE, "permanent estale")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cas_mod, "read_bytes_limited_at", always_estale)
            res_estale = cell.read_latest(max_estale_retries=2)

        assert isinstance(res_estale, CellReadIndeterminate)
        assert res_estale.reason == "estale_or_vanished_head"

    @pytest.mark.parametrize("corruption_kind", ["truncated", "tampered_payload", "symlink", "zero_rev"])
    def test_st05_corrupt_head_never_falls_back_to_prev(self, tmp_path: Path, corruption_kind: str) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 132)
        head_path = _version_path(cell.cell_dir, 132)

        if corruption_kind == "truncated":
            head_path.write_bytes(head_path.read_bytes()[:20])
        elif corruption_kind == "tampered_payload":
            raw = head_path.read_bytes()
            head_path.write_bytes(raw.replace(b"item-132", b"item-999"))
        elif corruption_kind == "symlink":
            decoy = tmp_path / "decoy.json"
            decoy.write_bytes(head_path.read_bytes())
            head_path.unlink()
            head_path.symlink_to(decoy)
        elif corruption_kind == "zero_rev":
            (cell.cell_dir / "v0000000000.json").write_bytes(b"{}")

        res = cell.read_latest()
        assert isinstance(res, CellReadIndeterminate)

    def test_st05_read_latest_never_regresses_to_older_head_after_v2_disappears(self, tmp_path: Path) -> None:
        for ensure_durable in (False, True):
            case_dir = tmp_path / f"durable_{ensure_durable}"
            cell, _ = _make_cell(case_dir)
            _advance_to(cell, 2)
            v2_path = _version_path(cell.cell_dir, 2)

            real_read_at = cas_mod.read_bytes_limited_at
            removed = {"done": False}

            def vanish_v2(dir_fd: int, name: str, **kwargs: Any) -> bytes:
                if name == "v0000000002.json" and not removed["done"]:
                    removed["done"] = True
                    v2_path.unlink()
                    raise FileNotFoundError(errno.ENOENT, "v2 vanished")
                return real_read_at(dir_fd, name, **kwargs)

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(cas_mod, "read_bytes_limited_at", vanish_v2)
                res = cell.read_latest(ensure_durable=ensure_durable)

            assert removed["done"] is True
            assert isinstance(res, CellReadIndeterminate)
            assert res.reason == "head_regressed_or_vanished"

    @pytest.mark.parametrize("api", ["read_latest", "read_version"])
    @pytest.mark.parametrize(
        "pred_case",
        [
            "replaced_empty_obj",
            "missing_predecessor",
            "malformed_predecessor_with_matching_digest",
            "wrong_incarnation_prev",
            "wrong_incarnation_head",
        ],
    )
    def test_st05_durable_reads_enforce_shared_predecessor_continuity(
        self,
        tmp_path: Path,
        api: str,
        pred_case: str,
    ) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 2)
        v1_path = _version_path(cell.cell_dir, 1)
        v2_path = _version_path(cell.cell_dir, 2)

        def _rewrite_v2(env2: dict[str, Any]) -> None:
            v2_path.write_bytes(canonical_json_bytes(env2))

        if pred_case == "replaced_empty_obj":
            v1_path.write_bytes(b"{}")
            expected_reason = "prev_digest_mismatch"
        elif pred_case == "missing_predecessor":
            v1_path.unlink()
            expected_reason = "estale_or_vanished_prev"
        elif pred_case == "malformed_predecessor_with_matching_digest":
            bad_prev = b"{}"
            v1_path.write_bytes(bad_prev)
            env2 = decode_strict_json_object(v2_path.read_bytes(), max_bytes=65_536)
            env2["cell"]["prev_digest"] = sha256_bytes(bad_prev)
            _rewrite_v2(env2)
            expected_reason = "corrupt_prev_version"
        elif pred_case == "wrong_incarnation_prev":
            env1 = decode_strict_json_object(v1_path.read_bytes(), max_bytes=65_536)
            env1["cell"]["cell_incarnation"] = "a" * 32 if env1["cell"]["cell_incarnation"] != "a" * 32 else "b" * 32
            new_v1_raw = canonical_json_bytes(env1)
            v1_path.write_bytes(new_v1_raw)
            env2 = decode_strict_json_object(v2_path.read_bytes(), max_bytes=65_536)
            env2["cell"]["prev_digest"] = sha256_bytes(new_v1_raw)
            _rewrite_v2(env2)
            expected_reason = "incarnation_mismatch"
        else:
            env2 = decode_strict_json_object(v2_path.read_bytes(), max_bytes=65_536)
            env2["cell"]["cell_incarnation"] = "c" * 32 if env2["cell"]["cell_incarnation"] != "c" * 32 else "d" * 32
            _rewrite_v2(env2)
            expected_reason = "incarnation_mismatch"

        if api == "read_latest":
            res = cell.read_latest(ensure_durable=True)
        else:
            res = cell.read_version(2, ensure_durable=True)

        assert isinstance(res, CellReadIndeterminate)
        assert res.reason == expected_reason

    def test_st05_ignores_non_version_sibling_entries_and_deep_freezes_payload(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 2)
        items = [{"nested": [1, 2]}]
        outcome = cell.cas_publish(
            2,
            {"seq": 3, "label": "item-3", "items": items},
            tx_id="tx-3",
            commit_nonce="nonce-3",
            causal_chain_verifier=lambda _head, _tx, _nonce: False,
        )
        assert isinstance(outcome, Won)
        items.append({"nested": [99]})

        (cell.cell_dir / "lease.tok1.json").write_bytes(b"{}")
        (cell.cell_dir / "decisions").mkdir()
        (cell.cell_dir / "detached").mkdir()
        (cell.cell_dir / "releases").mkdir()

        res = cell.read_latest(ensure_durable=True)
        assert isinstance(res, CellReadPresent)
        assert res.snapshot.rev == 3
        assert isinstance(res.snapshot.payload, MappingProxyType)
        assert isinstance(res.snapshot.payload["items"], tuple)
        assert isinstance(res.snapshot.payload["items"][0], MappingProxyType)
        assert isinstance(res.snapshot.payload["items"][0]["nested"], tuple)
        assert res.snapshot.payload["items"] == (MappingProxyType({"nested": (1, 2)}),)
        assert canonical_json_bytes(res.snapshot.payload) == canonical_json_bytes(
            {"seq": 3, "label": "item-3", "items": [{"nested": [1, 2]}]}
        )
        with pytest.raises(TypeError):
            res.snapshot.payload["seq"] = 999  # type: ignore[index]
        with pytest.raises(AttributeError):
            res.snapshot.payload["items"].append("x")  # type: ignore[attr-defined]


class TestSt06ThresholdsStagingEnvelopeAndGuards:
    def test_st06_no_compact_depth_128_performs_zero_unlinks(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 128)
        result = cell.compact(max_unlink=200)
        assert result == CompactionResult(head_rev=128, swept_revs=(), remaining_eligible=0)
        assert len([p for p in cell.cell_dir.iterdir() if p.name.startswith("v")]) == 128

        # At rev 129, only rev <= 127 becomes eligible (128 and 129 are retained).
        _advance_to(cell, 129, start_rev=128)
        first_batch = cell.compact(max_unlink=64)
        assert first_batch.head_rev == 129
        assert first_batch.swept_revs == tuple(range(1, 65))
        assert first_batch.remaining_eligible == 63
        second_batch = cell.compact(max_unlink=100)
        assert second_batch.swept_revs == tuple(range(65, 128))
        assert second_batch.remaining_eligible == 0
        assert _version_path(cell.cell_dir, 128).exists()
        assert _version_path(cell.cell_dir, 129).exists()

    def test_st06_staging_isolation_and_sweep_budget(self, tmp_path: Path) -> None:
        cell, staging = _make_cell(tmp_path, runtime_id="rt-active", build_gen="gen-active")
        _advance_to(cell, 2)
        assert not any(p.name.endswith(".tmp") for p in cell.cell_dir.iterdir())

        closed_gen_dir = staging.root / "rt-old" / "gen-closed"
        closed_gen_dir.mkdir(parents=True)
        for idx in range(5):
            (closed_gen_dir / f"orphan-{idx}.tmp").write_bytes(b"tmp")
        (closed_gen_dir / "keep.txt").write_bytes(b"keep")

        removed_first = staging.sweep_closed_generation("rt-old", "gen-closed", max_unlink=2)
        assert removed_first == 2
        assert closed_gen_dir.exists()
        removed_rest = staging.sweep_closed_generation("rt-old", "gen-closed", max_unlink=10)
        assert removed_rest == 3
        assert (closed_gen_dir / "keep.txt").exists()

        # Empty closed generation dir is removed after sweeping all .tmp files.
        empty_gen_dir = staging.root / "rt-old" / "gen-empty"
        empty_gen_dir.mkdir(parents=True)
        (empty_gen_dir / "one.tmp").write_bytes(b"x")
        assert staging.sweep_closed_generation("rt-old", "gen-empty", max_unlink=10) == 1
        assert not empty_gen_dir.exists()

    def test_st06_exdev_raises_storage_configuration_error(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)

        def fail_exdev(*args: Any, **kwargs: Any) -> None:
            raise OSError(errno.EXDEV, "cross-device link")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "link", fail_exdev)
            with pytest.raises(StorageConfigurationError):
                cell.cas_publish(
                    0,
                    {"seq": 1},
                    tx_id="tx-1",
                    commit_nonce="nonce-1",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )

    def test_st06_exact_disk_envelope_schema_uses_cell_incarnation(self, tmp_path: Path) -> None:
        cell, _ = _make_cell(tmp_path)
        _advance_to(cell, 2)

        raw_v1 = _version_path(cell.cell_dir, 1).read_bytes()
        raw_v2 = _version_path(cell.cell_dir, 2).read_bytes()
        env1 = decode_strict_json_object(raw_v1, max_bytes=65_536)
        env2 = decode_strict_json_object(raw_v2, max_bytes=65_536)

        assert set(env1.keys()) == {"cell", "payload"}
        meta1 = env1["cell"]
        meta2 = env2["cell"]
        assert set(meta1.keys()) == {
            "format",
            "cell_incarnation",
            "rev",
            "prev_rev",
            "prev_digest",
            "tx_id",
            "commit_nonce",
            "payload_sha256",
        }
        assert "incarnation" not in meta1
        assert meta1["format"] == 1
        assert meta1["rev"] == 1
        assert meta1["prev_rev"] == 0
        assert meta1["prev_digest"] is None
        assert meta1["payload_sha256"] == canonical_json_digest(env1["payload"])
        assert meta2["cell_incarnation"] == meta1["cell_incarnation"]
        assert meta2["prev_digest"] == sha256_bytes(raw_v1)

    def test_st06_guards_and_size_errors_propagate(self, tmp_path: Path) -> None:
        cell, staging = _make_cell(tmp_path, max_bytes=320)
        assert isinstance(cell.read_latest(), CellReadEmpty)

        with pytest.raises(RecordSizeError):
            cell.cas_publish(
                0,
                {"blob": "x" * 512},
                tx_id="tx-big",
                commit_nonce="nonce-big",
                causal_chain_verifier=lambda _head, _tx, _nonce: False,
            )

        with read_only_guard("ro"):
            with pytest.raises(ReadOnlyViolationError):
                cell.cas_publish(
                    0,
                    {"ok": 1},
                    tx_id="tx-1",
                    commit_nonce="nonce-1",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )

        with forbid_root_io_guard([tmp_path], reason="no_shared_io"):
            with pytest.raises(IoBoundaryViolationError):
                cell.read_latest()
            with pytest.raises(IoBoundaryViolationError):
                cell.read_version(1)
            with pytest.raises(IoBoundaryViolationError):
                staging.sweep_closed_generation("rt-a", "gen-1")

        def deny_write() -> None:
            raise MutationFenceError("fenced")

        with fenced_mutations(MutationFence(root=tmp_path, before_write=deny_write)):
            with pytest.raises(MutationFenceError):
                cell.cas_publish(
                    0,
                    {"ok": 1},
                    tx_id="tx-1",
                    commit_nonce="nonce-1",
                    causal_chain_verifier=lambda _head, _tx, _nonce: False,
                )

        with pytest.raises(ValueError):
            StagingArea(root=tmp_path / ".tmp", runtime_id="bad/id", build_gen="gen-1")
        with pytest.raises(ValueError):
            StagingArea(root=tmp_path / ".tmp", runtime_id="rt", build_gen="..")
        with pytest.raises(ValueError):
            VersionedCasCell(tmp_path / "cell", staging, no_compact_depth=0)
        _advance_to(cell, 1)
        _version_path(cell.cell_dir, 1).write_bytes(b"corrupt")
        with pytest.raises(StorageError) as exc_info:
            cell.compact()
        assert not isinstance(exc_info.value, CellDurabilityError)

    def test_st06_compact_refuses_corrupt_and_nonregular_without_unlinking(self, tmp_path: Path) -> None:
        # Case 1: indeterminate head -> StorageError (never CellDurabilityError), 0 unlinks.
        cell1, _ = _make_cell(tmp_path / "c1", no_compact_depth=2)
        _advance_to(cell1, 5)
        _version_path(cell1.cell_dir, 5).write_bytes(b"corrupt")
        with pytest.raises(StorageError) as exc1:
            cell1.compact(max_unlink=64)
        assert not isinstance(exc1.value, CellDurabilityError)
        assert all(_version_path(cell1.cell_dir, rev).exists() for rev in range(1, 6))

        # Case 2: zero-rev entry -> StorageError (never CellDurabilityError), 0 unlinks.
        cell2, _ = _make_cell(tmp_path / "c2", no_compact_depth=2)
        _advance_to(cell2, 5)
        zero_path = cell2.cell_dir / "v0000000000.json"
        zero_path.write_bytes(b"{}")
        with pytest.raises(StorageError) as exc2:
            cell2.compact(max_unlink=64, verify_head_durable=False)
        assert not isinstance(exc2.value, CellDurabilityError)
        assert zero_path.exists()
        assert all(_version_path(cell2.cell_dir, rev).exists() for rev in range(1, 6))

        # Case 3: non-regular/symlink low-rev entry swapped after read_latest -> InvalidFileTypeError, 0 unlinks.
        cell3, _ = _make_cell(tmp_path / "c3", no_compact_depth=2)
        _advance_to(cell3, 5)
        decoy = tmp_path / "c3" / "decoy.json"
        decoy.write_bytes(b"{}")
        low_path = _version_path(cell3.cell_dir, 1)
        real_read_latest = cell3.read_latest

        def inject_symlink_after_head_read(*args: Any, **kwargs: Any) -> Any:
            res = real_read_latest(*args, **kwargs)
            low_path.unlink()
            low_path.symlink_to(decoy)
            return res

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(cell3, "read_latest", inject_symlink_after_head_read)
            with pytest.raises(InvalidFileTypeError) as exc3:
                cell3.compact(max_unlink=64, verify_head_durable=False)
        assert not isinstance(exc3.value, CellDurabilityError)
        assert all(
            _version_path(cell3.cell_dir, rev).is_symlink() if rev == 1 else _version_path(cell3.cell_dir, rev).exists()
            for rev in range(1, 6)
        )
