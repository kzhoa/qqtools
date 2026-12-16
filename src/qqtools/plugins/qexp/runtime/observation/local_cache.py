"""Local SQLite WAL cache for Task observation queries backed by shared event logs."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ...infrastructure.cache_path import LOCAL_FS_TYPES, is_local_fs, iter_cache_db_candidates, resolve_cache_db_path
from ...infrastructure.cache_path import ensure_secure_dir as _ensure_secure_dir
from ..locks import shared
from ..records import TASK_PHASES
from .event_log import (
    CommittedTailError,
    compaction_lock_path,
    compute_stream_watermark,
    machine_stream_dir,
    read_latest_snapshot,
    read_segment_frames,
    verify_stream_tail,
)

_CACHE_SCHEMA_VERSION = 2
_LOGGER = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cache_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stream_offsets (
    machine_name TEXT PRIMARY KEY,
    segment_seq INTEGER NOT NULL,
    byte_offset INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS rolled_back_submissions (
    task_id TEXT NOT NULL,
    submission_operation_id TEXT NOT NULL,
    PRIMARY KEY (task_id, submission_operation_id)
);
CREATE TABLE IF NOT EXISTS task_submission_rows (
    task_id TEXT NOT NULL,
    submission_operation_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    task_revision INTEGER NOT NULL DEFAULT 0,
    group_name TEXT,
    name TEXT,
    phase TEXT,
    phase_changed_at TEXT,
    stream_machine TEXT NOT NULL DEFAULT '',
    stream_segment INTEGER NOT NULL DEFAULT 0,
    stream_offset INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (task_id, submission_operation_id)
);
CREATE TABLE IF NOT EXISTS task_obs (
    task_id TEXT PRIMARY KEY,
    submission_operation_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    task_revision INTEGER NOT NULL DEFAULT 0,
    deleted INTEGER NOT NULL DEFAULT 0,
    permanent INTEGER NOT NULL DEFAULT 0,
    group_name TEXT,
    name TEXT,
    phase TEXT,
    phase_changed_at TEXT,
    stream_machine TEXT NOT NULL DEFAULT '',
    stream_segment INTEGER NOT NULL DEFAULT 0,
    stream_offset INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_task_obs_phase ON task_obs(deleted, phase, task_id);
CREATE INDEX IF NOT EXISTS idx_task_obs_group ON task_obs(deleted, group_name, task_id);
CREATE INDEX IF NOT EXISTS idx_task_obs_phase_group ON task_obs(deleted, phase, group_name, task_id);
CREATE INDEX IF NOT EXISTS idx_task_obs_name ON task_obs(deleted, name, task_id);
CREATE INDEX IF NOT EXISTS idx_task_obs_recency ON task_obs(deleted, phase, phase_changed_at DESC, task_id ASC);
CREATE TABLE IF NOT EXISTS closed_segment_sizes (
    epoch TEXT NOT NULL,
    machine_name TEXT NOT NULL,
    segment_seq INTEGER NOT NULL,
    byte_size INTEGER NOT NULL,
    PRIMARY KEY (epoch, machine_name, segment_seq)
);
"""


def _connect(db_path: Path | None) -> sqlite3.Connection:
    target = ":memory:" if db_path is None else str(db_path)
    conn = sqlite3.connect(target, timeout=5.0, isolation_level=None)
    try:
        if db_path is not None:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        version_row = conn.execute("PRAGMA user_version").fetchone()
        current_version = int(version_row[0]) if version_row is not None else 0
        if current_version != _CACHE_SCHEMA_VERSION:
            conn.executescript(_SCHEMA_SQL)
            conn.execute(f"PRAGMA user_version = {_CACHE_SCHEMA_VERSION}")
    except Exception:
        conn.close()
        raise
    return conn


def _get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM cache_meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row is not None else None


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO cache_meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _upsert_task_obs_row(conn: sqlite3.Connection, row: tuple[Any, ...]) -> None:
    conn.execute(
        "INSERT INTO task_obs("
        "task_id, submission_operation_id, created_at, task_revision, deleted, permanent, "
        "group_name, name, phase, phase_changed_at, stream_machine, stream_segment, stream_offset"
        ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(task_id) DO UPDATE SET "
        "submission_operation_id=excluded.submission_operation_id, "
        "created_at=excluded.created_at, "
        "task_revision=excluded.task_revision, "
        "deleted=excluded.deleted, "
        "permanent=excluded.permanent, "
        "group_name=excluded.group_name, "
        "name=excluded.name, "
        "phase=excluded.phase, "
        "phase_changed_at=excluded.phase_changed_at, "
        "stream_machine=excluded.stream_machine, "
        "stream_segment=excluded.stream_segment, "
        "stream_offset=excluded.stream_offset",
        row,
    )


def _select_live_winner(conn: sqlite3.Connection, task_id: str) -> tuple[Any, ...] | None:
    winner = conn.execute(
        "SELECT task_id, submission_operation_id, created_at, task_revision, "
        "group_name, name, phase, phase_changed_at, stream_machine, stream_segment, stream_offset "
        "FROM task_submission_rows WHERE task_id = ? "
        "ORDER BY created_at DESC, submission_operation_id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if winner is None:
        return None
    return (
        winner[0],
        winner[1],
        winner[2],
        winner[3],
        0,
        0,
        winner[4],
        winner[5],
        winner[6],
        winner[7],
        winner[8],
        winner[9],
        winner[10],
    )


def _apply_event(
    conn: sqlite3.Connection,
    event: dict[str, Any],
    *,
    stream_machine: str,
    stream_segment: int,
    stream_offset: int,
) -> None:
    task_id = event["task_id"]
    ev_op = event["op"]
    ev_deleted = 1 if ev_op == "delete" else 0
    ev_permanent = 1 if (ev_op == "delete" and event["permanent"]) else 0
    ev_sub = event.get("submission_operation_id") or ""
    ev_created = event.get("created_at") or ""
    ev_rev = int(event.get("task_revision", 0))

    existing = conn.execute(
        "SELECT submission_operation_id, created_at, task_revision, deleted, permanent, "
        "stream_machine, stream_segment, stream_offset "
        "FROM task_obs WHERE task_id = ?",
        (task_id,),
    ).fetchone()

    if existing is not None and existing[4]:
        return
    if ev_permanent:
        conn.execute("DELETE FROM task_submission_rows WHERE task_id = ?", (task_id,))
        _upsert_task_obs_row(
            conn,
            (
                task_id,
                ev_sub,
                ev_created,
                ev_rev,
                1,
                1,
                event.get("group_name"),
                event.get("name"),
                event.get("phase"),
                event.get("phase_changed_at"),
                stream_machine,
                stream_segment,
                stream_offset,
            ),
        )
        return

    if ev_deleted:
        conn.execute(
            "INSERT OR IGNORE INTO rolled_back_submissions(task_id, submission_operation_id) VALUES(?, ?)",
            (task_id, ev_sub),
        )
        conn.execute(
            "DELETE FROM task_submission_rows WHERE task_id = ? AND submission_operation_id = ?",
            (task_id, ev_sub),
        )
        winner = _select_live_winner(conn, task_id)
        if winner is not None:
            _upsert_task_obs_row(conn, winner)
        else:
            _upsert_task_obs_row(
                conn,
                (
                    task_id,
                    ev_sub,
                    ev_created,
                    ev_rev,
                    1,
                    0,
                    event.get("group_name"),
                    event.get("name"),
                    event.get("phase"),
                    event.get("phase_changed_at"),
                    stream_machine,
                    stream_segment,
                    stream_offset,
                ),
            )
        return

    # ev_op == "upsert"
    same_stream_recreate = (
        existing is not None
        and existing[3] == 1
        and existing[4] == 0
        and existing[0] == ev_sub
        and bool(stream_machine)
        and stream_machine == existing[5]
        and (stream_segment, stream_offset) > (existing[6], existing[7])
    )
    rolled = conn.execute(
        "SELECT 1 FROM rolled_back_submissions WHERE task_id = ? AND submission_operation_id = ?",
        (task_id, ev_sub),
    ).fetchone()
    if rolled is not None:
        if same_stream_recreate:
            conn.execute(
                "DELETE FROM rolled_back_submissions WHERE task_id = ? AND submission_operation_id = ?",
                (task_id, ev_sub),
            )
        else:
            return

    prev_sub = conn.execute(
        "SELECT task_revision, stream_machine, stream_segment, stream_offset "
        "FROM task_submission_rows WHERE task_id = ? AND submission_operation_id = ?",
        (task_id, ev_sub),
    ).fetchone()
    should_update_sub = prev_sub is None
    if prev_sub is not None:
        prev_rev, prev_mach, prev_seg, prev_off = prev_sub
        same_stream_newer = (
            bool(stream_machine)
            and stream_machine == prev_mach
            and (stream_segment, stream_offset) > (prev_seg, prev_off)
        )
        should_update_sub = ev_rev > prev_rev or (ev_rev == prev_rev and same_stream_newer)
    if should_update_sub:
        conn.execute(
            "INSERT INTO task_submission_rows("
            "task_id, submission_operation_id, created_at, task_revision, "
            "group_name, name, phase, phase_changed_at, stream_machine, stream_segment, stream_offset"
            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(task_id, submission_operation_id) DO UPDATE SET "
            "created_at=excluded.created_at, "
            "task_revision=excluded.task_revision, "
            "group_name=excluded.group_name, "
            "name=excluded.name, "
            "phase=excluded.phase, "
            "phase_changed_at=excluded.phase_changed_at, "
            "stream_machine=excluded.stream_machine, "
            "stream_segment=excluded.stream_segment, "
            "stream_offset=excluded.stream_offset",
            (
                task_id,
                ev_sub,
                ev_created,
                ev_rev,
                event.get("group_name"),
                event.get("name"),
                event.get("phase"),
                event.get("phase_changed_at"),
                stream_machine,
                stream_segment,
                stream_offset,
            ),
        )
    winner = _select_live_winner(conn, task_id)
    if winner is not None:
        _upsert_task_obs_row(conn, winner)


def _prefix_upper_bound(prefix: str) -> str:
    return prefix[:-1] + chr(ord(prefix[-1]) + 1)


class CacheViewChanged(RuntimeError):
    """A peer synchronized the same cache between sync and the read transaction."""


class LocalObservationCache:
    """Incremental local SQLite WAL projection over a shared task-events epoch."""

    def __init__(
        self,
        cfg: object,
        *,
        db_path: Path | None = None,
        cache_root: str | Path | None = None,
        mountinfo_text: str | None = None,
    ) -> None:
        self._cfg = cfg
        if db_path is not None:
            self._db_path: Path | None = db_path
            self._conn = _connect(self._db_path)
            return
        candidates = iter_cache_db_candidates(
            cfg,
            cache_root=cache_root,
            mountinfo_text=mountinfo_text,
        )
        tried_any = False
        last_error: BaseException | None = None
        previous_candidate: Path | None = None
        for candidate in candidates:
            if previous_candidate is not None:
                _LOGGER.warning(
                    "Observation cache DB at %s failed to open or verify (%s); "
                    "falling back to next local candidate without unlinking.",
                    previous_candidate,
                    last_error,
                )
            tried_any = True
            try:
                self._conn = _connect(candidate)
                self._db_path = candidate
                return
            except (OSError, sqlite3.Error) as exc:
                last_error = exc
                previous_candidate = candidate

        if not tried_any:
            _LOGGER.warning(
                "No verified local filesystem candidate is available for the qexp observation cache "
                "(checked runtime_root, cache_root/QEXP_CACHE_ROOT, XDG_RUNTIME_DIR, and /tmp); "
                "falling back to ':memory:', which replays event segments on each call while holding "
                "shared(compaction_lock). Configure an explicit local cache_root (e.g., QEXP_CACHE_ROOT) "
                "to enable persistent local caching."
            )
            self._db_path = None
            self._conn = _connect(None)
            return

        _LOGGER.warning(
            "Observation cache DB at %s failed to open or verify (%s); no remaining local file candidates.",
            previous_candidate,
            last_error,
        )
        assert last_error is not None
        raise last_error

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> LocalObservationCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @contextmanager
    def _transaction(self, begin: str) -> Iterator[None]:
        self._conn.execute(begin)
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.rollback()
            raise

    @contextmanager
    def read_view(self, epoch: str) -> Iterator[int]:
        """Keep all SELECTs on the exact revision returned by sync."""
        watermark = self.sync(epoch)
        with self._transaction("BEGIN"):
            if _get_meta(self._conn, "epoch") != epoch:
                raise RuntimeError("Observation cache generation changed during synchronization.")
            if _get_meta(self._conn, "watermark") not in (
                str(watermark),
                f"partial:{watermark}",
            ):
                raise CacheViewChanged("Observation cache changed during synchronization.")
            yield watermark

    def sync(self, epoch: str) -> int:
        """Incrementally sync from the shared event-log epoch and return its watermark."""
        cached_epoch = _get_meta(self._conn, "epoch")
        cached_watermark = _get_meta(self._conn, "watermark")
        if cached_epoch == epoch and cached_watermark is not None:
            closed_sizes = {
                (row[0], int(row[1])): int(row[2])
                for row in self._conn.execute(
                    "SELECT machine_name, segment_seq, byte_size FROM closed_segment_sizes WHERE epoch = ?",
                    (epoch,),
                )
            }
            try:
                optimistic_watermark, _streams, _obs = compute_stream_watermark(
                    self._cfg,
                    epoch,
                    closed_segment_sizes=closed_sizes,
                )
            except FileNotFoundError:
                pass
            else:
                if cached_watermark == str(optimistic_watermark):
                    return optimistic_watermark

        with shared(compaction_lock_path(self._cfg, epoch)), self._transaction("BEGIN IMMEDIATE"):
            watermark, streams, observed_closed = compute_stream_watermark(self._cfg, epoch)
            cached_epoch = _get_meta(self._conn, "epoch")
            cached_watermark = _get_meta(self._conn, "watermark")
            if cached_epoch == epoch and cached_watermark == str(watermark):
                return watermark

            latest_snapshot = read_latest_snapshot(self._cfg, epoch)
            latest_snap_seq = latest_snapshot["snapshot_seq"] if latest_snapshot is not None else 0

            existing_offsets = {
                row[0]: (row[1], row[2])
                for row in self._conn.execute("SELECT machine_name, segment_seq, byte_offset FROM stream_offsets")
            }

            needs_full_reload = cached_epoch != epoch
            if not needs_full_reload:
                stream_map = dict(streams)
                if latest_snapshot is not None:
                    for hwm_machine, pos in latest_snapshot["high_water_marks"].items():
                        hwm_pair = (int(pos["segment_seq"]), int(pos["byte_offset"]))
                        tracked = existing_offsets.get(hwm_machine, (0, 0))
                        if hwm_pair > tracked:
                            seqs = stream_map.get(hwm_machine, [])
                            required_min_seq = tracked[0] if tracked[0] > 0 else 1
                            if not seqs or seqs[0] > required_min_seq:
                                needs_full_reload = True
                                break
                if not needs_full_reload:
                    for machine_name, seqs in streams:
                        tracked = existing_offsets.get(machine_name)
                        required_min_seq = tracked[0] if tracked is not None and tracked[0] > 0 else 1
                        if not seqs or seqs[0] > required_min_seq:
                            needs_full_reload = True
                            break

            self._conn.execute("DELETE FROM closed_segment_sizes WHERE epoch != ?", (epoch,))
            if needs_full_reload:
                self._conn.execute("DELETE FROM closed_segment_sizes WHERE epoch = ?", (epoch,))
                self._conn.execute("DELETE FROM task_obs")
                self._conn.execute("DELETE FROM stream_offsets")
                self._conn.execute("DELETE FROM rolled_back_submissions")
                self._conn.execute("DELETE FROM task_submission_rows")
                existing_offsets = {}
                if latest_snapshot is not None:
                    rows = []
                    rb_rows = []
                    sub_rows = []
                    for task_id, row in latest_snapshot["tasks"].items():
                        sub_id = row.get("submission_operation_id") or ""
                        is_deleted = 1 if row.get("deleted") else 0
                        is_perm = 1 if row.get("permanent") else 0
                        if is_deleted and not is_perm:
                            rb_rows.append((task_id, sub_id))
                        elif not is_deleted:
                            sub_rows.append(
                                (
                                    task_id,
                                    sub_id,
                                    row.get("created_at") or "",
                                    int(row.get("task_revision", 0)),
                                    row.get("group_name"),
                                    row.get("name"),
                                    row.get("phase"),
                                    row.get("phase_changed_at"),
                                    row.get("stream_machine") or "",
                                    int(row.get("stream_segment", 0)),
                                    int(row.get("stream_offset", 0)),
                                )
                            )
                        rows.append(
                            (
                                task_id,
                                sub_id,
                                row.get("created_at") or "",
                                int(row.get("task_revision", 0)),
                                is_deleted,
                                is_perm,
                                row.get("group_name"),
                                row.get("name"),
                                row.get("phase"),
                                row.get("phase_changed_at"),
                                row.get("stream_machine") or "",
                                int(row.get("stream_segment", 0)),
                                int(row.get("stream_offset", 0)),
                            )
                        )
                    if rows:
                        self._conn.executemany(
                            "INSERT INTO task_obs("
                            "task_id, submission_operation_id, created_at, task_revision, deleted, permanent, "
                            "group_name, name, phase, phase_changed_at, stream_machine, stream_segment, stream_offset"
                            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            rows,
                        )
                    if rb_rows:
                        self._conn.executemany(
                            "INSERT OR IGNORE INTO rolled_back_submissions(task_id, submission_operation_id) "
                            "VALUES(?, ?)",
                            rb_rows,
                        )
                    if sub_rows:
                        self._conn.executemany(
                            "INSERT OR REPLACE INTO task_submission_rows("
                            "task_id, submission_operation_id, created_at, task_revision, "
                            "group_name, name, phase, phase_changed_at, stream_machine, stream_segment, stream_offset"
                            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            sub_rows,
                        )
                    for machine_name, pos in latest_snapshot["high_water_marks"].items():
                        seg_seq = int(pos["segment_seq"])
                        byte_off = int(pos["byte_offset"])
                        existing_offsets[machine_name] = (seg_seq, byte_off)
                        self._conn.execute(
                            "INSERT INTO stream_offsets(machine_name, segment_seq, byte_offset) VALUES(?, ?, ?)",
                            (machine_name, seg_seq, byte_off),
                        )
                _set_meta(self._conn, "epoch", epoch)
                _set_meta(self._conn, "snapshot_seq", str(latest_snap_seq))

            any_truncated = False
            for machine_name, seqs in streams:
                if not seqs:
                    continue
                stream_dir = machine_stream_dir(self._cfg, epoch, machine_name)
                tracked_seq, tracked_off = existing_offsets.get(machine_name, (0, 0))
                new_seq, new_off = tracked_seq, tracked_off
                for seq in seqs:
                    if seq < tracked_seq:
                        continue
                    start_off = tracked_off if seq == tracked_seq else 0
                    seg_file = stream_dir / f"{seq:08d}.jsonl"
                    frames, end_off, truncated = read_segment_frames(seg_file, start_offset=start_off)
                    if truncated:
                        floor_seq, minimum = verify_stream_tail(self._cfg, epoch, machine_name)
                        if seq == floor_seq and end_off < minimum:
                            raise CommittedTailError("Incomplete published Task event frame.")
                        any_truncated = True
                    for frame_end, event in frames:
                        _apply_event(
                            self._conn,
                            event,
                            stream_machine=machine_name,
                            stream_segment=seq,
                            stream_offset=frame_end,
                        )
                    new_seq, new_off = seq, end_off
                if (new_seq, new_off) != (tracked_seq, tracked_off):
                    self._conn.execute(
                        "INSERT INTO stream_offsets(machine_name, segment_seq, byte_offset) VALUES(?, ?, ?) "
                        "ON CONFLICT(machine_name) DO UPDATE SET "
                        "segment_seq=excluded.segment_seq, byte_offset=excluded.byte_offset",
                        (machine_name, new_seq, new_off),
                    )
            if any_truncated:
                _set_meta(self._conn, "watermark", f"partial:{watermark}")
            else:
                if observed_closed:
                    self._conn.executemany(
                        "INSERT INTO closed_segment_sizes(epoch, machine_name, segment_seq, byte_size) "
                        "VALUES(?, ?, ?, ?) "
                        "ON CONFLICT(epoch, machine_name, segment_seq) "
                        "DO UPDATE SET byte_size = excluded.byte_size",
                        [(epoch, m, s, sz) for (m, s), sz in observed_closed.items()],
                    )
                _set_meta(self._conn, "watermark", str(watermark))
            return watermark

    def phase_counts(self, *, group: str | None = None) -> dict[str, int]:
        counts = dict.fromkeys(TASK_PHASES, 0)
        if group is None:
            rows = self._conn.execute("SELECT phase, COUNT(*) FROM task_obs WHERE deleted = 0 GROUP BY phase")
        else:
            rows = self._conn.execute(
                "SELECT phase, COUNT(*) FROM task_obs WHERE deleted = 0 AND group_name = ? GROUP BY phase",
                (group,),
            )
        for phase, count in rows:
            if phase in counts:
                counts[phase] = int(count)
        return counts

    def query_candidates(
        self,
        *,
        phase: str | None = None,
        group: str | None = None,
        name: str | None = None,
        after: str | None = None,
        limit: int = 256,
    ) -> tuple[tuple[str, ...], bool]:
        clauses = ["deleted = 0"]
        params: list[Any] = []
        if phase is not None:
            clauses.append("phase = ?")
            params.append(phase)
        if group is not None:
            clauses.append("group_name = ?")
            params.append(group)
        if name is not None:
            clauses.append("name = ?")
            params.append(name)
        if after is not None:
            clauses.append("task_id > ?")
            params.append(after)
        sql = f"SELECT task_id FROM task_obs WHERE {' AND '.join(clauses)} ORDER BY task_id ASC LIMIT ?"
        params.append(limit + 1)
        rows = [row[0] for row in self._conn.execute(sql, params)]
        exhausted = len(rows) <= limit
        return tuple(rows[:limit]), exhausted

    def query_prefix_candidates(
        self,
        prefix: str,
        *,
        phase: str | None = None,
        group: str | None = None,
        limit: int = 20,
    ) -> tuple[tuple[str, ...], bool]:
        clauses = ["deleted = 0", "task_id >= ?", "task_id < ?"]
        params: list[Any] = [prefix, _prefix_upper_bound(prefix)]
        if phase is not None:
            clauses.append("phase = ?")
            params.append(phase)
        if group is not None:
            clauses.append("group_name = ?")
            params.append(group)
        sql = f"SELECT task_id FROM task_obs WHERE {' AND '.join(clauses)} ORDER BY task_id ASC LIMIT ?"
        params.append(limit + 1)
        rows = [row[0] for row in self._conn.execute(sql, params)]
        exhausted = len(rows) <= limit
        return tuple(rows[:limit]), exhausted

    def count_phase_since(
        self,
        phase: str,
        since_phase_changed_at: str,
        *,
        group: str | None = None,
    ) -> int:
        if group is None:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM task_obs WHERE deleted = 0 AND phase = ? AND phase_changed_at >= ?",
                (phase, since_phase_changed_at),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM task_obs "
                "WHERE deleted = 0 AND phase = ? AND group_name = ? AND phase_changed_at >= ?",
                (phase, group, since_phase_changed_at),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def query_recency_candidates(
        self,
        phases: tuple[str, ...],
        *,
        group: str | None = None,
        since_phase_changed_at: str | None = None,
        after_phase_changed_at: str | None = None,
        after_task_id: str | None = None,
        limit: int = 50,
    ) -> tuple[tuple[tuple[str, str, str], ...], bool]:
        """Return `(task_id, phase, phase_changed_at)` ordered by `phase_changed_at DESC, task_id ASC`."""
        if not phases or limit <= 0:
            return (), True
        placeholders = ",".join("?" for _ in phases)
        clauses = ["deleted = 0", f"phase IN ({placeholders})"]
        params: list[Any] = list(phases)
        if group is not None:
            clauses.append("group_name = ?")
            params.append(group)
        if since_phase_changed_at is not None:
            clauses.append("phase_changed_at >= ?")
            params.append(since_phase_changed_at)
        if after_phase_changed_at is not None and after_task_id is not None:
            clauses.append("(phase_changed_at < ? OR (phase_changed_at = ? AND task_id > ?))")
            params.extend([after_phase_changed_at, after_phase_changed_at, after_task_id])
        sql = (
            f"SELECT task_id, phase, phase_changed_at FROM task_obs "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY phase_changed_at DESC, task_id ASC LIMIT ?"
        )
        params.append(limit + 1)
        rows = [(row[0], row[1], row[2]) for row in self._conn.execute(sql, params)]
        exhausted = len(rows) <= limit
        return tuple(rows[:limit]), exhausted


__all__ = [
    "LOCAL_FS_TYPES",
    "LocalObservationCache",
    "is_local_fs",
    "resolve_cache_db_path",
]
