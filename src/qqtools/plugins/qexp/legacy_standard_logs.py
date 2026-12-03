"""Recover an authorized standard 1.2.30–1.2.32 runner log during drained cutover."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from .infrastructure.host import host_instance_id
from .runtime.attempt_logs import attempt_may_have_output, shared_log_blocker
from .runtime.records import validate_identifier
from .runtime.store import read_json

# QQTOOLS-COMPAT-0028: the released runner's machine-local output format.
_GRANT_LIMIT = 16384
_BLOCK_SIZE = 256 * 1024


@contextmanager
def _directory(directory: Path):
    """Pin every path component without following links."""
    if not directory.is_absolute() or ".." in directory.parts:
        raise ValueError("invalid absolute directory")
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in directory.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _regular_file(directory: Path, name: str, *, private: bool = False):
    with _directory(directory) as fd:
        if private:
            parent = os.fstat(fd)
            if parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
                raise ValueError("the log publication grant directory must be private")
        source = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(source, "rb") as stream:
            info = os.fstat(source)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or (private and info.st_mode & 0o077):
                raise ValueError("the log or its publication grant has invalid type or ownership")
            yield stream


def _source_identity(info) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns]


def convert_staged_standard_log(cfg, stage: Path, attempt: dict) -> None:
    """Publish only bytes independently witnessed and authorized on the execution machine."""
    attempt_id = validate_identifier(attempt["attempt_id"], "attempt_id")
    task_id = validate_identifier(attempt["task_id"], "task_id")
    if attempt_id in {".", ".."} or task_id in {".", ".."}:
        raise ValueError("invalid Attempt log identity")
    refs = attempt["process"].get("log_references")
    relative = Path(task_id) / f"{attempt_id}.log"
    canonical = cfg.shared_root / "logs" / relative
    issue = shared_log_blocker(
        stage,
        task_id,
        attempt_id,
        [str(relative)] if refs == [str(canonical)] else refs,
        was_executed=attempt_may_have_output(attempt["phase"], attempt["timestamps"], attempt["process"]),
    )
    if issue is None:
        return
    if issue != "nonstandard_or_machine_local_log_reference" and (refs or issue != "standard_shared_log_missing"):
        raise RuntimeError(f"Attempt {attempt_id} on {attempt['machine_name']}: {issue}")
    name = f"{task_id}-{attempt_id}.log"
    source = cfg.runtime_root / "logs" / name
    try:
        if refs and refs != [str(source)]:
            raise ValueError("custom reference or different owner's runtime")
        if cfg.machine_name != attempt["machine_name"]:
            raise ValueError("the execution machine must supply this log")
        project = read_json(cfg.shared_root / "project/identity.json")["project"]
        project_id = validate_identifier(project["project_id"], "project_id")
        if project_id in {".", ".."} or project["shared_root"] != str(cfg.shared_root):
            raise ValueError("Project identity mismatch")
        grant_base = Path(os.environ.get("QEXP_LOG_PUBLICATION_ROOT", Path.home() / ".qqtools/qexp-log-publications"))
        if not grant_base.is_absolute() or ".." in grant_base.parts:
            raise ValueError("the machine-local publication grant root must be absolute")
        if grant_base.is_relative_to(cfg.shared_root):
            raise ValueError("publication grants must be stored outside the shared Project")
        grant_dir = grant_base / project_id
        with _regular_file(grant_dir, f"{attempt_id}.json", private=True) as stream:
            data = stream.read(_GRANT_LIMIT + 1)
            if len(data) > _GRANT_LIMIT:
                raise ValueError("oversized log publication grant")
            grant = json.loads(data)
        required = {
            "version": 1,
            "authorization": "publish_standard_stdout_stderr",
            "project_id": project_id,
            "shared_root": str(cfg.shared_root),
            "task_id": task_id,
            "attempt_id": attempt_id,
            "machine": cfg.machine_name,
            "host_id": host_instance_id(),
            "source": str(source),
        }
        if (
            not isinstance(grant, dict)
            or type(grant.get("version")) is not int
            or any(grant.get(k) != v for k, v in required.items())
        ):
            raise ValueError("execution witness or Project publication authorization does not match")
        # Hash into a machine-private anonymous snapshot. Shared bytes are staged
        # only after the opened file and all content match the trusted execution witness.
        with tempfile.TemporaryFile() as snapshot, _regular_file(source.parent, source.name) as stream:
            identity = _source_identity(os.fstat(stream.fileno()))
            witness = grant.get("file_identity")
            if not isinstance(witness, list) or any(type(i) is not int for i in witness) or identity != witness:
                raise ValueError("opened log does not match the witnessed execution file")
            digest = hashlib.sha256()
            while block := stream.read(_BLOCK_SIZE):
                digest.update(block)
                snapshot.write(block)
            if _source_identity(os.fstat(stream.fileno())) != identity or digest.hexdigest() != grant.get("sha256"):
                raise ValueError("log changed since the authorized capture")
            with _directory(stage) as root_fd:
                try:
                    os.mkdir("logs", dir_fd=root_fd)
                    os.fsync(root_fd)
                except FileExistsError:
                    pass
            with _directory(stage / "logs") as logs:
                try:
                    os.mkdir(task_id, dir_fd=logs)
                    os.fsync(logs)
                except FileExistsError:
                    pass
            destination = stage / "logs" / relative
            with _directory(destination.parent) as parent:
                temporary = f".{attempt_id}.{uuid.uuid4().hex}.tmp"
                descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=parent)
                try:
                    with os.fdopen(descriptor, "wb") as shared:
                        snapshot.seek(0)
                        shutil.copyfileobj(snapshot, shared, _BLOCK_SIZE)
                        shared.flush()
                        os.fsync(shared.fileno())
                    try:
                        os.link(temporary, destination.name, src_dir_fd=parent, dst_dir_fd=parent)
                    except FileExistsError:
                        with _regular_file(destination.parent, destination.name) as previous:
                            if hashlib.file_digest(previous, "sha256").digest() != digest.digest():
                                raise ValueError("canonical shared log contains different bytes") from None
                    os.fsync(parent)
                finally:
                    os.unlink(temporary, dir_fd=parent)
            attempt["process"]["log_references"] = [str(canonical)]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Attempt {attempt_id} on {attempt['machine_name']} requires verified standard log publication: {exc}"
        ) from exc


def migrate_terminal_standard_log(cfg, task_id: str, number: int) -> dict:
    """Let each owner publish a terminal Attempt before the Project-wide inventory retries."""
    from copy import deepcopy

    from .runtime.locks import exclusive, schema_writer_lock, task_lock
    from .runtime.paths import attempt_path
    from .runtime.store import cas_update

    validate_identifier(task_id, "task_id")
    if task_id in {".", ".."} or number < 1:
        raise ValueError("invalid Task or Attempt number")
    root = cfg.shared_root
    # The schema-5 converter renames whole roots and uses this same external lock.
    with exclusive(root.parent / f".{root.name}.schema6-migration.lock"):
        schema = read_json(root / "schema/version.json")["schema"]["version"]
        if schema not in {5, 6}:
            raise ValueError("unsupported source schema")
        path = attempt_path(root, task_id, number)
        original = read_json(path)
        updated = deepcopy(original)
        attempt = updated["attempt"]
        if (
            attempt["task_id"] != task_id
            or attempt["attempt_number"] != number
            or attempt["machine_name"] != cfg.machine_name
        ):
            raise ValueError("Attempt does not belong to this machine or Task")
        if attempt["phase"] not in {"succeeded", "failed", "cancelled"}:
            raise ValueError(f"Attempt {attempt['attempt_id']} has no terminal outcome")
        # Historical schema 5 requires drained writers. On schema 6 the
        # immutable authorized file can be installed before taking writer locks.
        convert_staged_standard_log(cfg, root, attempt)
        if original != updated:
            from .runtime.locks import schema_lock

            fence = schema_lock(root) if schema == 5 else schema_writer_lock(cfg)
            with fence, task_lock(root, task_id):
                if (
                    original != read_json(path)
                    or read_json(root / "schema/version.json")["schema"]["version"] != schema
                ):
                    raise RuntimeError("Attempt or schema changed during standard log publication; retry")
                cas_update(path, original["meta"]["revision"], updated)
    return {"phase": "completed", "action": "migrate_log", "attempt_id": attempt["attempt_id"], "task_id": task_id}
