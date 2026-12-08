"""Read-only check results and progress for the offline converter."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, Thread
from time import monotonic

RECORD_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, IndexError)
CURRENT = ContextVar("migration_inspection", default=None)
CATEGORIES = (
    "admission",
    "storage",
    "migration_directory",
    "local_drain",
    "registrations",
    "bridge_layout",
    "schema6_upgrade",
    "group_ready_members_upgrade",
    "bridge_upgrade",
    "attempt_logs",
    "group_mutations",
    "maintenance",
    "tasks",
    "claims",
    "operations",
    "submissions",
    "groups",
    "membership",
    "attempts",
    "progress",
    "rebuild_verification",
)


class MigrationInspection:
    def __init__(self, progress=None):
        self.checks = {}
        self.failure = None
        self.phase = None
        self.activity = "admission"
        self.processed = 0
        self.progress = progress
        self.started = monotonic()

    def report_progress(self):
        if self.progress:
            self.progress(
                f"migration {self.activity} elapsed={monotonic() - self.started:.1f}s records={self.processed}"
            )

    def start(self, activity):
        if self.activity != activity:
            self.activity = activity
            self.report_progress()

    @contextmanager
    def observing(self):
        token = CURRENT.set(self)
        stop = Event()

        def heartbeat():
            while not stop.wait(2):
                self.report_progress()

        thread = Thread(target=heartbeat, daemon=True) if self.progress else None
        try:
            self.report_progress()
            if thread:
                thread.start()
            yield
        finally:
            stop.set()
            if thread and thread.ident is not None:
                thread.join()
            CURRENT.reset(token)

    def check(self, category):
        return self.checks.setdefault(
            category,
            {
                "category": category,
                "scope": "machine" if category == "local_drain" else "project",
                "status": "passed",
                "reason": "completed",
                "details": {"count": 0, "examples": []},
            },
        )

    def blocked(self, category, error, path=None):
        if self.failure is None:
            self.failure = error
        check = self.check(category)
        if check["status"] != "blocked":
            check.update(status="blocked", reason=str(error))
        details = check["details"]
        details["count"] += 1
        if len(details["examples"]) < 5:
            details["examples"].append({"path": str(path) if path else None, "reason": str(error)})

    def warn(self, category, reason, path, *, detail):
        check = self.check(category)
        if check["status"] == "passed":
            check.update(status="warning", reason=reason)
        warnings = check["details"].setdefault("warnings", {"reason": reason, "count": 0, "examples": []})
        warnings["count"] += 1
        if len(warnings["examples"]) < 5:
            warnings["examples"].append({"path": str(path), "reason": detail})

    @contextmanager
    def inspect(self, category, path=None):
        self.check(category)
        try:
            yield
        except RECORD_ERRORS as exc:
            self.blocked(category, exc, path)

    def require_passed(self):
        if self.failure is not None:
            raise self.failure

    def results(self, reason):
        return [
            self.checks.get(
                category,
                {
                    "category": category,
                    "scope": "machine" if category == "local_drain" else "project",
                    "status": "not_checked",
                    "reason": reason,
                    "details": {},
                },
            )
            for category in dict.fromkeys((*CATEGORIES, *self.checks))
        ]
