"""Isolated worker for the closed Project I/O operation set."""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import stat
import time
from array import array
from contextlib import contextmanager, suppress
from contextvars import Context
from pathlib import Path
from typing import Any, Iterator

from ...runtime.records import utc_now
from ...runtime.store import atomic_replace, read_json_limited, require_json_size
from ..recovery_worker import RecoveryExecutorEpochFenced
from .fence import (
    MAX_SHARED_RECORD_BYTES,
    AuthorityReplayBlocked,
    BindingAuthorityChanged,
    ExecutorEpochFenced,
    MutationFence,
    read_epoch,
    read_process,
    read_request,
    validate_binding,
)
from .handlers.authority_ops import _authority_replay_blocked_evidence
from .operations import OPERATION_SPECS, OperationSpec
from .protocol import (
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIOEpoch,
    ProjectIOProcess,
    ProjectIORequest,
    ProjectIOResult,
)
from .scheduling.stalls import SCAN_YIELD_REQUEST_ENV
from .transport import ProjectIOProtocolError, _process_start_time_ticks, _resolve_runtime_id

_REQUEST_ID = re.compile(r"^[0-9a-f]{32}$")
_POOL_REQUEST_MAX_BYTES = 4096
_DESCRIPTOR_SIZE = array("i").itemsize
_RECONCILE_FLAGS = (
    "reconcile_fenced_claim",
    "reconcile_authority_orphan_recovery",
    "reconcile_authority_termination_commit",
    "reconcile_authority_terminal_publish",
)
_HANDSHAKE_SECONDS = 2.0
_HANDSHAKE_POLL_SECONDS = 0.025

_ExecutorEpochFenced = ExecutorEpochFenced
_BindingAuthorityChanged = BindingAuthorityChanged
_AuthorityReplayBlocked = AuthorityReplayBlocked
_read_request = read_request
_read_process = read_process
_read_epoch = read_epoch


@contextmanager
def _bounded_project_reads(shared_root: Path) -> Iterator[None]:
    """Reject oversized Project records before any legacy JSON reader parses them."""
    original_open = Path.open

    def bounded_open(path: Path, mode: str = "r", *args: Any, **kwargs: Any):
        handle = original_open(path, mode, *args, **kwargs)
        if "r" not in mode or any(flag in mode for flag in ("w", "a", "+")):
            return handle
        try:
            path.relative_to(shared_root)
        except ValueError:
            return handle
        try:
            size = os.fstat(handle.fileno()).st_size
        except Exception:
            handle.close()
            raise
        if size > MAX_SHARED_RECORD_BYTES:
            handle.close()
            raise ValueError("Project JSON record exceeds the isolated worker read limit.")
        return handle

    Path.open = bounded_open
    try:
        yield
    finally:
        Path.open = original_open


def _validate_worker_record_paths(paths: dict[str, Path], request_id: str) -> None:
    root = paths["project_io_root"]
    for directory in (
        root,
        paths["project_io_requests"],
        paths["project_io_processes"],
    ):
        metadata = directory.stat(follow_symlinks=False)
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
            raise ProjectIOProtocolError("executor handshake directory is not locally owned.")
    for lane in ("project_io_requests", "project_io_processes"):
        path = paths[lane] / f"{request_id}.json"
        metadata = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid() or metadata.st_nlink != 1:
            raise ProjectIOProtocolError("executor handshake record is not locally owned.")


def _matching_handshake(
    paths: dict[str, Path], request_id: str, runtime_id: str, pid: int, ticks: int
) -> tuple[ProjectIORequest, ProjectIOProcess, ProjectIOEpoch] | None:
    request = read_request(paths, request_id)
    process = read_process(paths, request_id)
    epoch = read_epoch(paths)
    if (
        request.request_id != request_id
        or request.runtime_id != runtime_id
        or request.protocol_version != PROJECT_IO_PROTOCOL_VERSION
        or process.request != request
        or process.pid != pid
        or process.start_time_ticks != ticks
        or process.state != "running"
        or epoch.runtime_id != runtime_id
    ):
        return None
    return request, process, epoch


def _wait_for_handshake(
    paths: dict[str, Path], request_id: str, runtime_id: str, pid: int, ticks: int
) -> tuple[ProjectIORequest, ProjectIOProcess, ProjectIOEpoch] | None:
    deadline = time.monotonic() + _HANDSHAKE_SECONDS
    while time.monotonic() < deadline:
        try:
            _validate_worker_record_paths(paths, request_id)
            result = _matching_handshake(paths, request_id, runtime_id, pid, ticks)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
            result = None
        if result is not None:
            return result
        time.sleep(min(_HANDSHAKE_POLL_SECONDS, max(0.0, deadline - time.monotonic())))
    return None


def _safe_exception_type(exc: Exception) -> str:
    value = type(exc).__name__
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,95}", value):
        return "Exception"
    return value


def _publish_result(
    root: Path,
    paths: dict[str, Path],
    request: ProjectIORequest,
    process: ProjectIOProcess,
    status: str,
    reason_code: str | None,
    evidence: dict[str, Any],
    *,
    reconcile_fenced_claim: bool = False,
    reconcile_authority_orphan_recovery: bool = False,
    reconcile_authority_termination_commit: bool = False,
    reconcile_authority_terminal_publish: bool = False,
    reconciliation_epoch: str | None = None,
    shared_write_possible: bool = False,
    fence_substage: str | None = None,
) -> bool:
    from ...runtime.locks import exclusive

    result_path = paths["project_io_results"] / f"{request.request_id}.json"
    spec = OPERATION_SPECS.get(request.operation_kind)
    with exclusive(paths["project_io_lock"]):
        current_request = read_request(paths, request.request_id)
        current_process = read_process(paths, request.request_id)
        epoch = read_epoch(paths)
        if (
            current_request != request
            or current_process.request != request
            or current_process.pid != process.pid
            or current_process.start_time_ticks != process.start_time_ticks
            or current_process.state not in {"running", "stop_targeted", "exit_unverified"}
            or epoch.runtime_id != request.runtime_id
        ):
            return False
        claim_replay = bool(
            reconcile_fenced_claim
            and epoch.active
            and spec is not None
            and spec.epoch_fence_policy == "reconcile_completed_claim"
            and epoch.runtime_id == request.runtime_id
        )
        replay_supersedes = bool(
            spec is not None
            and spec.supersedes_outcome_unknown
            and epoch.active
            and epoch.runtime_id == request.runtime_id
            and epoch.executor_epoch == reconciliation_epoch
            and (
                (reconcile_authority_orphan_recovery and request.operation_kind == "authority_orphan_recovery")
                or (reconcile_authority_termination_commit and request.operation_kind == "authority_termination_commit")
                or (reconcile_authority_terminal_publish and request.operation_kind == "authority_terminal_publish")
            )
        )
        if (
            (not epoch.active or epoch.executor_epoch != request.executor_epoch)
            and status != "outcome_unknown"
            and not claim_replay
            and not replay_supersedes
        ):
            if (
                shared_write_possible
                and spec is not None
                and spec.mutating
                and not (
                    spec.epoch_fence_policy == "reconcile_completed_claim" and fence_substage != "cursor_commit_started"
                )
            ):
                status = "outcome_unknown"
                reason_code = spec.outcome_unknown_reason
            else:
                status = "fenced"
                reason_code = "project_io_executor_epoch_fenced"
            evidence = {}
        elif status == "fenced":
            reason_code = "project_io_executor_epoch_fenced"
            evidence = {}
        try:
            existing = read_json_limited(
                result_path,
                max_bytes=PROJECT_IO_MAX_RECORD_BYTES,
                record_type="project_io_result",
            )
        except FileNotFoundError:
            existing = None
        if existing is not None:
            parsed = ProjectIOResult.from_dict(existing)
            if parsed.request != request:
                return False
            if not (
                (
                    reconcile_authority_orphan_recovery
                    or reconcile_authority_termination_commit
                    or reconcile_authority_terminal_publish
                )
                and parsed.status in {"outcome_unknown", "retryable_error"}
            ):
                return True
        scan_yield = evidence.pop("_scan_yield", None)
        result = ProjectIOResult(
            request=request,
            status=status,
            reason_code=reason_code,
            completed_at=utc_now(),
            scan_yield=scan_yield if os.environ.get(SCAN_YIELD_REQUEST_ENV) == request.request_id else None,
            evidence=evidence,
        )
        record = result.to_dict()
        require_json_size(record, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type="project_io_result")
        return atomic_replace(result_path, record) is not None


def _authority_replay_kwargs(spec: OperationSpec, replay_active: bool, epoch: ProjectIOEpoch) -> dict[str, Any]:
    if not (replay_active and spec.supersedes_outcome_unknown and spec.reconcile_flag):
        return {}
    return {
        spec.reconcile_flag: True,
        "reconciliation_epoch": epoch.executor_epoch,
    }


def _run(
    root: Path,
    request_id: str,
    *,
    reconcile_fenced_claim: bool = False,
    reconcile_authority_orphan_recovery: bool = False,
    reconcile_authority_termination_commit: bool = False,
    reconcile_authority_terminal_publish: bool = False,
    idle_guard_fd: int | None = None,
) -> int:
    """Run one durable request, taking ownership of any supplied guard descriptor."""
    channel = None
    if idle_guard_fd is not None:
        try:
            channel = socket.socket(fileno=idle_guard_fd)
        except OSError:
            with suppress(OSError):
                os.close(idle_guard_fd)
            return 1
    try:
        return _run_request(
            root,
            request_id,
            reconcile_fenced_claim=reconcile_fenced_claim,
            reconcile_authority_orphan_recovery=reconcile_authority_orphan_recovery,
            reconcile_authority_termination_commit=reconcile_authority_termination_commit,
            reconcile_authority_terminal_publish=reconcile_authority_terminal_publish,
            idle_guard_channel=channel,
        )
    finally:
        # A refused handshake or fenced request can return before the guard serves.
        if channel is not None and channel.fileno() != -1:
            channel.close()


def _run_request(
    root: Path,
    request_id: str,
    *,
    reconcile_fenced_claim: bool,
    reconcile_authority_orphan_recovery: bool,
    reconcile_authority_termination_commit: bool,
    reconcile_authority_terminal_publish: bool,
    idle_guard_channel: socket.socket | None,
) -> int:
    from ...runtime.paths import machine_runtime_paths

    paths = machine_runtime_paths(root)
    runtime_id = _resolve_runtime_id(root)
    pid = os.getpid()
    deadline = time.monotonic() + _HANDSHAKE_SECONDS
    ticks = _process_start_time_ticks(pid)
    while ticks is None and time.monotonic() < deadline:
        time.sleep(_HANDSHAKE_POLL_SECONDS)
        ticks = _process_start_time_ticks(pid)
    if ticks is None:
        return 1
    handshake = _wait_for_handshake(paths, request_id, runtime_id, pid, ticks)
    if handshake is None:
        return 1
    request, process, epoch = handshake
    spec = OPERATION_SPECS.get(request.operation_kind)
    if spec is None:
        raise ProjectIOProtocolError("worker operation is not implemented by this version.")
    if idle_guard_channel is not None and not spec.is_idle_decision_guard:
        return 1

    reconcile_flags = {
        "reconcile_fenced_claim": reconcile_fenced_claim,
        "reconcile_authority_orphan_recovery": reconcile_authority_orphan_recovery,
        "reconcile_authority_termination_commit": reconcile_authority_termination_commit,
        "reconcile_authority_terminal_publish": reconcile_authority_terminal_publish,
    }
    for flag_name, enabled in reconcile_flags.items():
        if enabled and (spec.reconcile_flag != flag_name or not epoch.active or epoch.runtime_id != request.runtime_id):
            return 1

    if reconcile_fenced_claim and spec.epoch_fence_policy == "reconcile_completed_claim":
        assert spec.replay_reconciler is not None
        with _bounded_project_reads(Path(request.canonical_shared_root)):
            return spec.replay_reconciler(
                request,
                root,
                paths,
                process,
                epoch,
                publish_result=_publish_result,
            )

    replay_authority_mutation = any(
        reconcile_flags[flag]
        for flag in (
            "reconcile_authority_orphan_recovery",
            "reconcile_authority_termination_commit",
            "reconcile_authority_terminal_publish",
        )
    )
    if not epoch.active or (epoch.executor_epoch != request.executor_epoch and not replay_authority_mutation):
        return (
            0
            if _publish_result(
                root,
                paths,
                request,
                process,
                "fenced",
                "project_io_executor_epoch_fenced",
                {},
            )
            else 1
        )
    if spec.is_idle_decision_guard:
        assert spec.idle_guard_runner is not None
        return spec.idle_guard_runner(
            root,
            paths,
            request,
            process,
            idle_guard_channel,
            matching_handshake=_matching_handshake,
            publish_result=_publish_result,
        )

    fence = MutationFence(request=request, runtime_root=root, paths=paths)
    replay_kwargs = _authority_replay_kwargs(spec, replay_authority_mutation, epoch)
    try:
        from ...runtime.worker_lock_wait import observe_worker_locks

        with observe_worker_locks(paths, request, process), _bounded_project_reads(Path(request.canonical_shared_root)):
            binding_evidence: dict[str, Any] = {}
            if spec.validate_binding:
                binding_evidence = validate_binding(
                    request,
                    root,
                    validate_registration=spec.validate_registration and not replay_authority_mutation,
                )
            evidence = spec.invoke(
                request,
                root,
                paths,
                fence,
                binding_evidence=binding_evidence,
                replay_active=replay_authority_mutation,
                active_executor_epoch=epoch.executor_epoch,
            )
    except (ExecutorEpochFenced, RecoveryExecutorEpochFenced):
        if spec.epoch_fence_policy == "reconcile_completed_claim":
            if fence.substage == "cursor_commit_started":
                published = _publish_result(
                    root,
                    paths,
                    request,
                    process,
                    "outcome_unknown",
                    spec.outcome_unknown_reason,
                    {},
                    shared_write_possible=True,
                    fence_substage=fence.substage,
                )
                return 0 if published else 1
        elif fence.write_possible and spec.mutating:
            published = _publish_result(
                root,
                paths,
                request,
                process,
                "outcome_unknown",
                spec.outcome_unknown_reason,
                {},
                shared_write_possible=True,
                **replay_kwargs,
            )
            return 0 if published else 1
        published = _publish_result(
            root,
            paths,
            request,
            process,
            "fenced",
            "project_io_executor_epoch_fenced",
            {},
            fence_substage=fence.substage,
            **replay_kwargs,
        )
        return 0 if published else 1
    except AuthorityReplayBlocked:
        if fence.write_possible:
            published = _publish_result(
                root,
                paths,
                request,
                process,
                "outcome_unknown",
                spec.outcome_unknown_reason,
                {},
                shared_write_possible=True,
                **replay_kwargs,
            )
        else:
            published = _publish_result(
                root,
                paths,
                request,
                process,
                "completed",
                None,
                _authority_replay_blocked_evidence(request),
                **replay_kwargs,
            )
        return 0 if published else 1
    except Exception as exc:
        if spec.error_status == "outcome_unknown" or (spec.mutating and fence.write_possible):
            published = _publish_result(
                root,
                paths,
                request,
                process,
                "outcome_unknown",
                spec.outcome_unknown_reason,
                {},
                shared_write_possible=fence.write_possible,
                fence_substage=fence.substage,
                **replay_kwargs,
            )
            return 0 if published else 1
        published = _publish_result(
            root,
            paths,
            request,
            process,
            "retryable_error",
            spec.retryable_error_reason,
            {"exception_type": _safe_exception_type(exc)},
            **replay_kwargs,
        )
        return 0 if published else 1
    else:
        published = _publish_result(
            root,
            paths,
            request,
            process,
            "completed",
            None,
            evidence,
            shared_write_possible=fence.write_possible,
            fence_substage=fence.substage,
            **replay_kwargs,
        )
        return 0 if published else 1


def _unique_pool_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, field in pairs:
        if key in value:
            raise ValueError("duplicate Project I/O pool request field")
        value[key] = field
    return value


def _receive_pool_request(channel: socket.socket) -> tuple[str, dict[str, bool], int | None] | None:
    packet, ancillary, flags, _address = channel.recvmsg(
        _POOL_REQUEST_MAX_BYTES, socket.CMSG_SPACE(_DESCRIPTOR_SIZE), socket.MSG_CMSG_CLOEXEC
    )
    descriptors: list[int] = []
    try:
        valid = not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
        for level, message_type, data in ancillary:
            if level != socket.SOL_SOCKET or message_type != socket.SCM_RIGHTS:
                valid = False
                continue
            complete_size = len(data) - len(data) % _DESCRIPTOR_SIZE
            received = array("i")
            received.frombytes(data[:complete_size])
            descriptors.extend(received)
            if not complete_size or complete_size != len(data):
                valid = False
        if not valid or len(descriptors) > 1:
            raise ValueError("invalid Project I/O pool request packet")
        if not packet and not descriptors:
            return None
        value = json.loads(packet.decode("utf-8"), object_pairs_hook=_unique_pool_fields)
        if not isinstance(value, dict) or set(value) != {"request_id", "flags"}:
            raise ValueError("invalid Project I/O pool request fields")
        request_id = value["request_id"]
        reconcile_flags = value["flags"]
        if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id):
            raise ValueError("invalid Project I/O pool request ID")
        if (
            not isinstance(reconcile_flags, list)
            or any(not isinstance(flag, str) or flag not in _RECONCILE_FLAGS for flag in reconcile_flags)
            or len(reconcile_flags) != len(set(reconcile_flags))
        ):
            raise ValueError("invalid Project I/O pool request flags")
        return request_id, dict.fromkeys(reconcile_flags, True), descriptors.pop() if descriptors else None
    finally:
        for descriptor in descriptors:
            with suppress(OSError):
                os.close(descriptor)


def _serve_pool(root: Path, channel: socket.socket) -> int:
    if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_SEQPACKET:
        return 2
    channel.set_inheritable(False)
    channel.setblocking(True)
    os.environ.pop(SCAN_YIELD_REQUEST_ENV, None)
    while (received := _receive_pool_request(channel)) is not None:
        request_id, reconcile_flags, guard_fd = received
        os.environ[SCAN_YIELD_REQUEST_ENV] = request_id
        try:
            code = Context().run(_run, root, request_id, idle_guard_fd=guard_fd, **reconcile_flags)
        finally:
            os.environ.pop(SCAN_YIELD_REQUEST_ENV, None)
        if code != 0:
            return code
        acknowledgement = request_id.encode("ascii")
        if channel.send(acknowledgement, socket.MSG_DONTWAIT) != len(acknowledgement):
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--runtime-root", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pool-fd", type=int)
    # QQTOOLS-COMPAT-0030: outgoing controllers can still launch this worker.
    mode.add_argument("--request-id")
    for flag in _RECONCILE_FLAGS:
        parser.add_argument("--" + flag.replace("_", "-"), action="store_true")
    parser.add_argument("--idle-guard-fd", type=int)
    parser.add_argument("--slot-fd", type=int)
    args = parser.parse_args(argv)
    try:
        root = Path(args.runtime_root).expanduser().resolve()
        if not root.is_absolute() or str(root) != args.runtime_root:
            return 2
        reconcile_flags = {flag: getattr(args, flag) for flag in _RECONCILE_FLAGS}
        if args.pool_fd is not None:
            if args.pool_fd < 3 or args.idle_guard_fd is not None or any(reconcile_flags.values()):
                return 2
            if args.slot_fd is None or args.slot_fd < 3 or args.slot_fd == args.pool_fd:
                return 2
            # Keep the slot through worker exit, including a stuck import. Do
            # not transfer it to subprocesses launched by a request.
            os.set_inheritable(args.slot_fd, False)
            with socket.socket(fileno=args.pool_fd) as channel:
                return _serve_pool(root, channel)
        if args.slot_fd is not None or not _REQUEST_ID.fullmatch(args.request_id):
            return 2
        return _run(
            root,
            args.request_id,
            idle_guard_fd=args.idle_guard_fd,
            **reconcile_flags,
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, OverflowError):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
