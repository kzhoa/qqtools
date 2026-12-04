"""Final bridge inventory of historical Attempt log references."""

from __future__ import annotations

import json
import stat
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from threading import Lock

from qqtools.version import __version__

from ..attempt_logs import (
    attempt_may_have_output,
    inventory_generation,
    log_readiness,
    new_generation,
    shared_log_blocker,
)
from ..directory_capture import directory_stream, read_directory_entry
from ..locks import exclusive
from ..protocol_compatibility import (
    GROUP_READY_MEMBERS_CAPABILITY,
    STANDARD_ATTEMPT_LOGS_CAPABILITY,
    meets_writer_floor,
)
from ..registration_protocol import BRIDGE_REGISTRATION_PROTOCOL, validate_registration
from .contracts import MigrationPlugin, MigrationSpec, PhaseResult, UpgradeContext

_FLOOR = "1.3.35"
_RECORD_LIMIT = 8 * 1024 * 1024


def _directory_revision(path: Path) -> list[int]:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Attempt inventory requires a directory: {path}")
    return [info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns]


# Reopening a directory cookie requires its original directory revision. While
# an agent stays alive, keep the actual readdir stream: POSIX permits added or
# removed entries to be missed, but all surviving untouched entries are visited.
# Post-fence writers check every replacement and invalidate on unsafe changes.
_streams = OrderedDict()
_stream_lock = Lock()


def _inventory_entry(path, epoch, position):
    revision = _directory_revision(path)
    key = (path, epoch)
    with _stream_lock:
        live = _streams.pop(key, None)
        if live and (live[0] != position or live[0]["revision"][:2] != revision[:2]):
            live[1].__exit__(None, None, None)
            live = None
        if live:
            _, handle, advance = live
        else:
            offset = position["offset"] if position and position["revision"] == revision else 0
            handle = directory_stream(path, offset)
            advance = handle.__enter__()
        try:
            name, offset = advance()
        except BaseException:
            handle.__exit__(None, None, None)
            raise
        updated = {"offset": offset, "revision": revision}
        if name is None:
            handle.__exit__(None, None, None)
        else:
            _streams[key] = updated, handle, advance
            while len(_streams) > 32:
                _, (_, old, _) = _streams.popitem(last=False)
                old.__exit__(None, None, None)
        return name, updated


class StandardAttemptLogsMigration(MigrationPlugin):
    # QQTOOLS-COMPAT-0028: released legacy Attempt inventory.
    spec = MigrationSpec(
        name=STANDARD_ATTEMPT_LOGS_CAPABILITY,
        source_protocol="schema-6",
        target_protocol="metadata:standard-attempt-logs-v1",
        compatible_readers=("schema-6",),
        compatible_writers=("schema-6",),
        phases=("audit", "activation"),
        work_budget=1,
        max_records_per_slice=1,
        max_metadata_ops_per_slice=32,
        max_io_bytes_per_slice=2 * _RECORD_LIMIT,
        normal_level="L1",
        recovery_level="L1",
    )

    def is_applicable_with_storage(self, cfg, storage):
        if not meets_writer_floor(__version__, _FLOOR):
            return False

        def read(path):
            return storage.read_json_limited(path, max_bytes=65536)

        schema = read(cfg.shared_root / "schema/version.json")["schema"]
        caps = schema.get("required_capabilities", [])
        if GROUP_READY_MEMBERS_CAPABILITY not in caps:
            return False
        if STANDARD_ATTEMPT_LOGS_CAPABILITY not in caps:
            return True
        return log_readiness(cfg.shared_root, read=read)["state"] != "ready"

    def is_applicable_for_status(self, cfg, storage):
        # Ordinary status reads only fixed metadata.
        return False

    def validate_terminal_invariant(self, context):
        def read(path):
            return context.storage.read_json_limited(path, max_bytes=65536)

        return log_readiness(context.cfg.shared_root, read=read)["state"] == "ready"

    def can_retry_historical_failure(self, context):
        item = context.journal["upgrade"]["migrations"][self.spec.name]
        if item.get("error") != "completed migration invariant no longer holds" or item.get("phase") != "activation":
            return False
        return not self.validate_terminal_invariant(context)

    def activation(self, context: UpgradeContext) -> PhaseResult:
        root = context.cfg.shared_root
        result = {}

        def read(path):
            return context.storage.read_json_limited(path, max_bytes=_RECORD_LIMIT)

        with exclusive(root / "locks/attempt-log-generation.lock", blocking=False) as acquired:
            if not acquired:
                return PhaseResult("waiting", blocker="attempt_log_writer_busy")
            schema_path = root / "schema/version.json"
            schema = read(schema_path)
            record = schema["schema"]
            caps = record["required_capabilities"]
            if STANDARD_ATTEMPT_LOGS_CAPABILITY not in caps:
                result = self._advance_writer_floor(context, schema)
            else:
                result = self._inventory(context, read)
        usage = context.slice_budget.used(
            max_records=1,
            max_metadata_ops=self.spec.max_metadata_ops_per_slice,
            max_io_bytes=self.spec.max_io_bytes_per_slice,
        )
        return PhaseResult(
            **result, work_items=usage["records"], metadata_ops=usage["metadata_ops"], io_bytes=usage["io_bytes"]
        )

    def _advance_writer_floor(self, context, schema):
        root = context.cfg.shared_root
        machines = root / "machines"
        raw = context.journal["upgrade"]["migrations"][self.spec.name]["cursor"]
        position = json.loads(raw) if raw else {}
        unchanged = {"cursor": raw}
        with exclusive(root / "locks/registrations.lock", blocking=False) as acquired:
            if not acquired:
                return {"state": "waiting", "blocker": "registration_lock_busy", **unchanged}
            context.storage.account_metadata_ops(9)
            enrollment = root / "schema/attempt-log-enrollment.json"
            if not enrollment.exists():
                context.storage.atomic_replace(enrollment, {"project_id": context.journal["upgrade"]["project_id"]})
            stamp = _directory_revision(machines)
            offset = position.get("offset", 0) if position.get("roster") == stamp else 0
            name, end = read_directory_entry(machines, offset)
            if name is None:
                # All surviving names already have an irreversible writer fence.
                # Insertion/removal changes the roster stamp. Replacing an owner
                # under the same name preserves its on-disk protocol discriminator.
                if stamp != _directory_revision(machines):
                    return {"state": "progressed"}
                context.storage.atomic_replace(root / "schema/attempt-log-generation.json", new_generation())
                schema["schema"]["required_capabilities"].append(STANDARD_ATTEMPT_LOGS_CAPABILITY)
                context.storage.atomic_replace(root / "schema/version.json", schema)
                return {"state": "progressed"}
            cfg = replace(context.cfg, machine_name=name)
            path = machines / name / "registration.json"
            detail = {"machine": name}
            try:
                _directory_revision(path.parent)
                document = context.storage.read_json_limited(path, max_bytes=65536)
                registration = document["registration"]
                validate_registration(registration, context.journal["upgrade"]["project_id"], cfg)
            except (OSError, KeyError, RuntimeError, ValueError) as exc:
                return {
                    "state": "waiting",
                    "blocker": "unverified_registration",
                    "detail": {**detail, "reason": str(exc)},
                    **unchanged,
                }
            context.slice_budget.consume_records()
            if registration["registration_protocol"] != BRIDGE_REGISTRATION_PROTOCOL:
                if registration["state"] != "superseded":
                    return {"state": "waiting", "blocker": "writer_floor", "detail": detail, **unchanged}
                # A retired slot has no current writer to enroll it. Pin its
                # tombstone under the same fence that serializes name reuse.
                registration["registration_protocol"] = BRIDGE_REGISTRATION_PROTOCOL
                context.storage.atomic_replace(path, document)
            return {
                "state": "progressed",
                "cursor": json.dumps({"roster": stamp, "offset": end}),
                "meaningful_progress": True,
                "detail": detail,
            }

    def _inventory(self, context, read):
        root = context.cfg.shared_root
        marker = root / "schema/attempt-log-readiness.json"
        try:
            epoch = inventory_generation(root, read)
        except FileNotFoundError:
            context.storage.atomic_replace(root / "schema/attempt-log-generation.json", new_generation())
            epoch = inventory_generation(root, read)
        attempts = root / "attempts"
        context.storage.account_metadata_ops(12)
        raw = context.journal["upgrade"]["migrations"][self.spec.name]["cursor"]
        cursor = json.loads(raw) if raw else {}
        if cursor.get("epoch") != epoch:
            cursor = {"epoch": epoch}
        task = cursor.get("task")
        if task is None:
            task, cursor["outer"] = _inventory_entry(attempts, epoch, cursor.get("outer"))
            if task is None:
                identity = read(root / "project/identity.json")["project"]
                if (
                    identity.get("shared_root") != str(root)
                    or identity.get("project_id") != context.journal["upgrade"]["project_id"]
                ):
                    raise ValueError("Project identity changed during Attempt inventory")
                context.storage.atomic_replace(
                    marker,
                    {
                        "attempt_logs": {
                            "state": "ready",
                            "project_id": identity["project_id"],
                            "generation": epoch,
                        }
                    },
                )
                return {"state": "complete"}
            cursor.update(task=task, inner=None)
        directory = attempts / task
        try:
            name, position = _inventory_entry(directory, epoch, cursor.get("inner"))
        except FileNotFoundError:
            # Cleanup retired this Task; recreations pass through the writer guard.
            name = None
        if name is None:
            cursor.pop("task")
        next_cursor = cursor if name is None else {**cursor, "inner": position}
        progress = {"state": "progressed", "cursor": json.dumps(next_cursor), "meaningful_progress": True}
        if name is None or not name.endswith(".json"):
            return progress
        try:
            attempt = read(directory / name)["attempt"]
        except FileNotFoundError:
            # Cleanup can unlink an entry already buffered by the directory stream.
            return progress
        context.slice_budget.consume_records()
        if task != attempt["task_id"] or name != f"{attempt['attempt_number']}.json":
            raise ValueError(f"Attempt identity does not match {task}/{name}")
        blocker = shared_log_blocker(
            root,
            task,
            attempt["attempt_id"],
            attempt["process"].get("log_references"),
            was_executed=attempt_may_have_output(attempt["phase"], attempt["timestamps"], attempt["process"]),
        )
        if blocker:
            return {
                "state": "waiting",
                "blocker": blocker,
                "cursor": json.dumps(cursor),
                "detail": {
                    "task_id": task,
                    "attempt_id": attempt["attempt_id"],
                    "machine": attempt["machine_name"],
                },
            }
        return progress
