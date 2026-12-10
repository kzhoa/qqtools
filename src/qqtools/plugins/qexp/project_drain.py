"""Bounded terminal responsibility cleanup and explicit local Project drain."""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .agent.drain_advisory import retire_advisory_membership
from .agent.drain_inspection import inspect_local_drain
from .migration_inspection import RECORD_ERRORS
from .runtime.authority_scan import is_path_present, validate_evidence_path
from .runtime.directory_capture import directory_stream
from .runtime.locks import exclusive, schema_writer_lock
from .runtime.paths import local_paths
from .runtime.responsibility import responsibility_root
from .runtime.responsibility_cleanup import FLAT_EVIDENCE, FencedCleanupIO, complete_cleanup
from .runtime.responsibility_evidence import RECORD_KEYS, is_advisory_control_plane_file
from .runtime.responsibility_store import BUCKETS, MAX_COUNTER, Ledger
from .runtime.store import atomic_replace, fenced_mutations, read_json, read_json_limited

if TYPE_CHECKING:
    from .agent.bindings import ProjectBinding
    from .agent.context import MachineRuntime

_LOG = logging.getLogger(__name__)
DRAIN_DIAGNOSTIC = "terminal-cleanup-warning.json"
DRAIN_DIAGNOSTIC_BYTES = 8192
_CURSOR_BYTES = 8192
_EVIDENCE_SLICE_SIZE = 4
_EVIDENCE_LANES = (*FLAT_EVIDENCE, "termination_decisions")
_BUCKET_KEYS = frozenset(str(bucket) for bucket in range(BUCKETS))
_MAX_CLEANUP_ERRORS = 5


def _record_cleanup_error(errors: list[str], message: str) -> None:
    message = message[:1024]
    if len(errors) < _MAX_CLEANUP_ERRORS and message not in errors:
        errors.append(message)


def local_state(runtime: MachineRuntime, binding: ProjectBinding) -> dict[str, Any]:
    return inspect_local_drain(runtime, binding.project_id, binding.shared_root, binding)


def binding_label(observation: dict[str, Any]) -> str:
    state = observation["state"]
    return "disabled" if state == "drained" else state


def _project_root(path: str | Path) -> Path:
    root = Path(path).expanduser().absolute()
    return root if root.name == ".qexp" else root / ".qexp"


def _select_binding(runtime: MachineRuntime, root: Path) -> tuple[int, ProjectBinding]:
    revision, bindings = runtime.load_registry_uncached()
    matches = [item for item in bindings if item.shared_root == root]
    if len(matches) != 1:
        raise ValueError(f"Expected one existing local binding for {root}")
    return revision, matches[0]


def _binding(runtime: MachineRuntime, path: str | Path) -> ProjectBinding:
    return _select_binding(runtime, _project_root(path))[1]


def has_cleanup_debt(local_root: Path) -> bool:
    """Check machine-local ledger headers and directory presence."""
    root = responsibility_root(local_root)
    try:
        if is_path_present(root) and Ledger(root, is_observation=True).has_members(read_only=True):
            return True
        paths = local_paths(local_root)
        for lane in _EVIDENCE_LANES:
            try:
                with directory_stream(paths[lane]) as advance:
                    name, _ = advance()
                    if name is None:
                        continue
                    if is_advisory_control_plane_file(local_root, paths[lane] / name) and advance()[0] is None:
                        continue
                    return True
            except FileNotFoundError:
                continue
        return False
    except RECORD_ERRORS:
        return True


def _load_cursor(path: Path, instance: str, progress: dict[str, Any]) -> tuple[dict, dict]:
    try:
        if not validate_evidence_path(path, path.parent):
            return {}, {}
        saved = read_json_limited(path, max_bytes=_CURSOR_BYTES, record_type="Project drain cursor")
        if (
            not isinstance(saved.get("instance"), str)
            or re.fullmatch(r"[0-9a-f]{32}", saved["instance"]) is None
            or not isinstance(saved.get("positions"), dict)
        ):
            raise ValueError("invalid cursor record")
        if saved["instance"] != instance:
            return {}, {}
        positions = saved["positions"]
        for key, position in positions.items():
            if key not in _BUCKET_KEYS or (
                position is not None
                and (
                    not isinstance(position, dict)
                    or position.get("instance") != instance
                    or type(position.get("bucket")) is not int
                    or position["bucket"] != int(key)
                    or position.get("stage") is not None
                    or type(position.get("before")) is not int
                    or not 0 < position["before"] <= MAX_COUNTER
                )
            ):
                raise ValueError(f"invalid position for bucket {key!r}")
        evidence = saved.get("evidence", {})
        if not isinstance(evidence, dict) or any(
            key not in _EVIDENCE_LANES
            or not isinstance(position, list)
            or len(position) != 3
            or any(type(value) is not int or value < 0 for value in position)
            or position[2] > (1 << 63) - 1
            for key, position in evidence.items()
        ):
            raise ValueError("invalid evidence cursor")
        return positions, evidence
    except FileNotFoundError:
        return {}, {}
    except RECORD_ERRORS as exc:
        warning = f"Rebuilding Project drain cursor {path}: {exc}"
        progress["warning"] = warning
        _LOG.warning("%s", warning)
        return {}, {}


def _unindexed_entries(
    local_root: Path, ledger: Ledger, cursors: dict, errors: list[str], sweep: dict[str, Any] | None
):
    paths = local_paths(local_root)
    for lane in _EVIDENCE_LANES:
        if sweep is not None and lane not in sweep:
            continue
        directory = paths[lane]
        try:
            metadata = directory.lstat()
            identity = [metadata.st_dev, metadata.st_ino]
            saved = (cursors.get(lane) if sweep is None else sweep[lane]) or []
            offset = saved[2] if saved[:2] == identity else 0
            with directory_stream(directory, offset) as advance:
                for _ in range(_EVIDENCE_SLICE_SIZE):
                    name, next_offset = advance()
                    if name is None:
                        cursors.pop(lane, None)
                        break
                    cursors[lane] = [*identity, next_offset]
                    path = directory / name
                    try:
                        if lane == "termination_decisions":
                            if not stat.S_ISDIR(path.lstat().st_mode):
                                continue
                            attempt_id, record = name, {}
                        elif lane == "authority_diagnostics" and is_advisory_control_plane_file(local_root, path):
                            continue
                        elif path.suffix == ".json" and validate_evidence_path(path, local_root):
                            attempt_id = path.stem
                            if ledger.find(attempt_id) is not None:
                                continue
                            record = read_json_limited(path, max_bytes=64 * 1024, record_type="local Attempt evidence")[
                                RECORD_KEYS[lane]
                            ]
                        else:
                            continue
                        if lane == "termination_decisions" and ledger.find(attempt_id) is not None:
                            continue
                        yield {"stage": "active", "identity": attempt_id, "payload": record}
                    except FileNotFoundError:
                        continue
                    except RECORD_ERRORS as exc:
                        _record_cleanup_error(errors, f"Evidence {path}: {exc}")
        except FileNotFoundError:
            cursors.pop(lane, None)
        except RECORD_ERRORS as exc:
            _record_cleanup_error(errors, f"Evidence directory {directory}: {exc}")
            cursors.pop(lane, None)
        if sweep is not None:
            if lane in cursors:
                sweep[lane] = cursors[lane]
            else:
                sweep.pop(lane)


def cleanup_pass(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    *,
    before_mutation: Callable[[], None] | None = None,
    allow_enabled: bool = False,
    registry_revision: int | None = None,
    sweep: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Service one reverse ledger slice per bucket under the exact binding fence."""
    local_root = runtime.project_paths(binding.project_id)["root"]
    errors: list[str] = []
    progress = {"examined": 0, "retired": 0, "remaining": "unexamined", "errors": errors}

    def check_current() -> None:
        revision, bindings = runtime.load_registry_snapshot()
        if (
            (registry_revision is not None and revision != registry_revision)
            or binding not in bindings
            or (binding.enabled and not allow_enabled)
        ):
            raise ValueError("Project binding changed during drain")
        if before_mutation is not None:
            before_mutation()

    with runtime.binding_commit_guard(binding, blocking=False) as acquired:
        if not acquired:
            return progress
        check_current()
        if not binding.enabled:
            try:
                with runtime.migration_read_guard(blocking=False) as can_inspect:
                    retired = retire_advisory_membership(runtime, binding, check_current) if can_inspect else None
            except RECORD_ERRORS as exc:
                check_current()
                _record_cleanup_error(errors, f"Advisory membership: {exc}")
            else:
                if retired is None:
                    return progress
                progress["examined"] = progress["retired"] = retired
                if retired:
                    # Observe the exact remaining debt on the next turn, before
                    # consulting shared authority or entering an Attempt scan.
                    progress["remaining"] = "known"
                    return progress
        if not has_cleanup_debt(local_root):
            return progress
        try:
            _cleanup_attempt_slice(runtime, binding, local_root, check_current, progress, sweep)
        except RECORD_ERRORS as exc:
            if not errors:
                raise
            check_current()
            _record_cleanup_error(errors, str(exc))
    return progress


def _cleanup_attempt_slice(
    runtime: MachineRuntime,
    binding: ProjectBinding,
    local_root: Path,
    check_current: Callable[[], None],
    progress: dict[str, Any],
    sweep: dict[str, Any] | None,
) -> None:
    from .authority import AuthoritySupervisor

    errors = progress["errors"]
    ledger_root = responsibility_root(local_root)
    cfg = replace(binding.root_config(), runtime_root=local_root)
    if cfg.shared_root != binding.shared_root:
        raise ValueError("Project root changed")
    with schema_writer_lock(cfg), runtime._registration_guard(cfg), fenced_mutations(local_root, check_current):
        check_current()
        identity = read_json(cfg.shared_root / "project/identity.json")["project"]
        if identity.get("project_id") != binding.project_id or identity.get("shared_root") != str(cfg.shared_root):
            raise ValueError("Project identity changed")
        ownership = runtime.registration_status(binding)
        if ownership["state"] not in {"eligible", "expired"}:
            raise ValueError(
                f"Registration ownership is {ownership['state']}; inspect the current owner before recovery"
            )
        if not ownership["write_eligible"]:
            raise ValueError(
                "Current registration cannot publish. Inspect the local binding with "
                + shlex.join(
                    [
                        "qexp",
                        "--machine-runtime-root",
                        str(runtime.root),
                        "project",
                        "binding",
                        str(binding.shared_root),
                    ]
                )
            )

        if not is_path_present(ledger_root):
            with exclusive(local_root / "locks/responsibility-initialize.lock"):
                check_current()
                Ledger.open_or_create(ledger_root)
        ledger = Ledger(ledger_root, io=FencedCleanupIO(check_current))
        cursor_path = local_root / "bridge-drain-cursor.json"
        positions, evidence = _load_cursor(cursor_path, ledger.instance, progress)
        supervisor = AuthoritySupervisor(cfg, reservation_runtime_root=runtime.root)
        try:
            for bucket in range(BUCKETS):
                key = str(bucket)
                if sweep is not None and key not in sweep:
                    continue
                check_current()
                try:
                    cursor = positions.get(key) if sweep is None else sweep[key]
                    entries, following = ledger.service_page(bucket, cursor, limit=1)
                except RECORD_ERRORS as exc:
                    _record_cleanup_error(errors, f"Ledger bucket {bucket}: {exc}")
                    if sweep is not None:
                        sweep.pop(key)
                    continue
                positions[key] = following
                if sweep is not None:
                    if following is None:
                        sweep.pop(key)
                    else:
                        sweep[key] = following
                try:
                    for entry in entries:
                        progress["examined"] += 1
                        request = supervisor.drain_cleanup_request(entry)
                        if request is not None and complete_cleanup(ledger, local_root, request):
                            progress["retired"] += 1
                except RECORD_ERRORS as exc:
                    _record_cleanup_error(errors, f"Ledger bucket {bucket}: {exc}")
            for entry in _unindexed_entries(local_root, ledger, evidence, errors, sweep):
                check_current()
                progress["examined"] += 1
                try:
                    request = supervisor.drain_cleanup_request(entry)
                    if request is not None and complete_cleanup(ledger, local_root, request):
                        progress["retired"] += 1
                except RECORD_ERRORS as exc:
                    _record_cleanup_error(errors, f"Attempt {entry['identity']}: {exc}")
        finally:
            supervisor.close()
        atomic_replace(cursor_path, {"instance": ledger.instance, "positions": positions, "evidence": evidence})
        progress["remaining"] = "known"


def _initial_result(runtime: MachineRuntime, root: Path) -> dict[str, Any]:
    return {
        "action": "project_drain",
        "runtime_root": str(runtime.root),
        "shared_root": str(root),
        "inspection_complete": False,
        "cleanup": {"examined": 0, "retired": 0, "remaining": "unexamined"},
    }


def drain(runtime: MachineRuntime, path: str | Path, wait: bool, timeout: float) -> tuple[dict[str, Any], int]:
    """Bound the complete local inspection and terminal cleanup in an isolated process."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("--timeout must be positive and finite")
    root = _project_root(path)
    deadline = time.monotonic() + timeout
    command = [
        sys.executable,
        "-m",
        __package__ + ".project_drain",
        str(runtime.root),
        str(root),
        "wait" if wait else "once",
        str(deadline),
    ]
    worker = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = worker.communicate(timeout=max(0, deadline - time.monotonic()))
    except BaseException as exc:
        # Killed children stuck in storage can take an unbounded time to exit.
        worker.kill()
        worker.poll()
        if isinstance(exc, subprocess.TimeoutExpired):
            result = _initial_result(runtime, root)
            result.update(state="unavailable", reason="Timed out inspecting or cleaning local drain evidence")
            return result, 2
        raise
    finally:
        worker.stdout.close()
        worker.stderr.close()
    if worker.returncode:
        raise ValueError(stderr.strip() or "Drain worker failed")
    result, code = json.loads(stdout)
    return result, code


def _drain_local(runtime: MachineRuntime, root: Path, wait: bool, deadline: float) -> tuple[dict[str, Any], int]:
    result = _initial_result(runtime, root)
    progress = result["cleanup"]
    errors: list[str] = []
    sweep: dict[str, Any] | None = None
    try:
        revision, binding = _select_binding(runtime, root)

        def observe() -> str:
            observation = local_state(runtime, binding)
            if _select_binding(runtime, root) != (revision, binding):
                raise ValueError("Project binding changed during drain")
            result.update(observation)
            return observation["state"]

        should_service = True
        sweep_retired = 0
        while True:
            if sweep is None:
                state = observe()
                if binding.enabled:
                    result["reason"] = "Close admission first with " + shlex.join(
                        ["qexp", "--machine-runtime-root", str(runtime.root), "project", "disable", str(root)]
                    )
                    return result, 1
                if state == "drained":
                    progress["remaining"] = "none"
                    return result, 0
                if state == "unavailable" and not has_cleanup_debt(runtime.project_paths(binding.project_id)["root"]):
                    return result, 1
            if not should_service or time.monotonic() >= deadline:
                break
            counts = cleanup_pass(runtime, binding, registry_revision=revision, sweep=sweep)
            for key in ("examined", "retired"):
                progress[key] += counts[key]
            if warning := counts.get("warning"):
                progress["warning"] = warning
            for error in counts["errors"]:
                _record_cleanup_error(errors, error)
            if errors:
                if sweep is None:
                    # Start one full sweep so an earlier cursor or a slice of
                    # retained entries cannot hide later reclaimable work.
                    sweep = dict.fromkeys((*_BUCKET_KEYS, *_EVIDENCE_LANES))
                    sweep_retired = 0
                elif counts["remaining"] == "unexamined":
                    observe()
                    break
                else:
                    sweep_retired += counts["retired"]
                    if not sweep:
                        if sweep_retired > 0:
                            # Filesystems whose directory offsets shift on unlink
                            # (e.g. tmpfs) can skip entries during a deleting pass;
                            # re-sweep from offset 0 while retirement still makes progress.
                            sweep = dict.fromkeys((*_BUCKET_KEYS, *_EVIDENCE_LANES))
                            sweep_retired = 0
                        else:
                            observe()
                            break
                continue
            should_service = wait
            if wait and not counts["retired"]:
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    except RECORD_ERRORS as exc:
        _record_cleanup_error(errors, str(exc))
    if errors:
        result.update(state="unavailable", inspection_complete=False, reason="\n".join(errors))
        progress["remaining"] = "blocked"
        return result, 1
    if result["state"] == "unavailable":
        return result, 1
    progress["remaining"] = "known"
    result["reason"] = "Drain pending. Keep the agent supervising owned work."
    return result, 2


def main() -> int:
    from .agent.context import MachineRuntime

    try:
        runtime_arg, path, mode, deadline = sys.argv[1:]
        if mode not in {"wait", "once"}:
            raise ValueError("Invalid Project drain mode")
        runtime = MachineRuntime(Path(runtime_arg))
        print(json.dumps(_drain_local(runtime, _project_root(path), mode == "wait", float(deadline))))
    except RECORD_ERRORS as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
