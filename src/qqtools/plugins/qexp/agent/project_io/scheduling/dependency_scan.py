"""Machine-local continuation for advisory ready-marker dependency scans."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from ....config_types import RootConfig
from ....runtime.dependencies import DependencyGate, _dependency_edge
from ....runtime.records import TaskRecord
from ....runtime.work_budget import SliceBudget

_MAX_EDGES_PER_VISIT = 8
_CURSOR_RETENTION_SECONDS = 24 * 60 * 60


class _CursorStore:
    """Expire abandoned scans incrementally as new progress is saved."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / "cursors.sqlite3"

    def load(self, signature: str, edge_count: int) -> tuple[int, int | None]:
        if not self.path.exists():
            return 0, None
        with closing(sqlite3.connect(self.path)) as db:
            # A competing worker may have created the file before creating the table.
            self._initialize(db)
            row = db.execute(
                "SELECT offset, witness FROM cursors WHERE signature = ? AND touched >= ?",
                (signature, int(time.time()) - _CURSOR_RETENTION_SECONDS),
            ).fetchone()
        if row is not None:
            offset, witness = row
            if type(offset) is int and 0 < offset <= edge_count:
                if witness is None and offset < edge_count or type(witness) is int and 0 <= witness < offset:
                    return offset, witness
        return 0, None

    @staticmethod
    def _initialize(db: sqlite3.Connection) -> None:
        db.execute(
            "CREATE TABLE IF NOT EXISTS cursors (signature TEXT PRIMARY KEY, offset INTEGER, witness INTEGER, touched INTEGER)"
        )
        db.execute("CREATE INDEX IF NOT EXISTS cursor_age ON cursors(touched)")

    def save(self, signature: str, offset: int, witness: int | None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = int(time.time())
        with closing(sqlite3.connect(self.path)) as db, db:
            self._initialize(db)
            db.execute(
                "DELETE FROM cursors WHERE rowid IN (SELECT rowid FROM cursors WHERE touched < ? ORDER BY touched LIMIT 8)",
                (now - _CURSOR_RETENTION_SECONDS,),
            )
            db.execute("INSERT OR REPLACE INTO cursors VALUES (?, ?, ?, ?)", (signature, offset, witness, now))

    def discard(self, signature: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM cursors WHERE signature = ?", (signature,))


class DependencyScan:
    def __init__(self, cfg: RootConfig, directory: Path, binding: str, budget: SliceBudget) -> None:
        self.cfg = cfg
        self.cursors = _CursorStore(directory)
        self.binding = binding
        self.budget = budget
        self._has_started_dependency = False
        self.pending_position: tuple[str, int, int] | None = None

    def __call__(self, task: TaskRecord) -> DependencyGate:
        self.pending_position = None
        ids = task.depends_on_task_ids
        if not ids:
            return DependencyGate("ready")
        # Charge both the Task read and its potential cleanup lookup.
        if not self.budget.can_start_record(operations=2, check_deadline=self._has_started_dependency):
            self.pending_position = (task.task_id, task.meta["revision"], 0)
            return DependencyGate("pending")
        self._has_started_dependency = True
        self.budget.consume_record(operations=2)
        if len(ids) == 1:
            return _dependency_edge(self.cfg, ids[0])
        signature = hashlib.sha256(
            json.dumps([self.binding, task.task_id, task.meta["revision"], task.ready_generation, ids]).encode()
        ).hexdigest()
        offset, witness = self.cursors.load(signature, len(ids))
        has_saved_progress = offset > 0
        for visited in range(1, _MAX_EDGES_PER_VISIT + 1):
            if offset == len(ids):
                # The prefix contains a negative witness. Only fresh negative
                # evidence can close a demand census.
                gate = _dependency_edge(self.cfg, ids[witness])
                if gate.is_ready:
                    gate = DependencyGate("pending")
                break
            gate = _dependency_edge(self.cfg, ids[offset])
            offset += 1
            if gate.state == "invalid" or (offset == len(ids) and not gate.is_ready):
                break
            if not gate.is_ready:
                witness = offset - 1
            if offset == len(ids) and witness is None:
                break
            if visited == _MAX_EDGES_PER_VISIT or not self.budget.can_start_record(operations=2):
                self.cursors.save(signature, offset, witness)
                self.pending_position = (task.task_id, task.meta["revision"], offset)
                return DependencyGate("pending")
            self.budget.consume_record(operations=2)

        if has_saved_progress:
            self.cursors.discard(signature)
        return gate
