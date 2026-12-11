"""Isolation primitives shared by qexp tests.

These helpers deliberately live in the test tree: production qexp must not expose a
configuration switch that weakens its machine-authority semantics.
"""

from __future__ import annotations

import json
import os
import re
import signal
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

TEST_SOURCE_ROOT_ENV = "QQTOOLS_TEST_SOURCE_ROOT"


def _safe_node_name(nodeid: str) -> str:
    """Return a filesystem-safe, bounded test identifier."""
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid).strip("._")
    return (value or "qexp-test")[:48]


@dataclass(frozen=True, slots=True)
class TestResourceScope:
    """Per-test qexp resource namespace with no production configuration surface."""

    __test__ = False

    run_id: str
    root: Path
    runtime_root: Path
    shared_root: Path
    local_temp_root: Path
    authority_root: Path
    home_root: Path
    xdg_root: Path
    resource_ledger_root: Path
    diagnostics_root: Path

    @classmethod
    def create(cls, base_root: Path, nodeid: str) -> "TestResourceScope":
        run_id = f"{_safe_node_name(nodeid)}-{uuid.uuid4().hex[:12]}"
        root = base_root / run_id
        runtime_root = root / "runtime"
        shared_root = root / "shared"
        local_temp_root = root / "local-tmp"
        authority_root = local_temp_root / "authority"
        home_root = root / "home"
        xdg_root = root / "xdg"
        resource_ledger_root = root / "resource-ledger"
        diagnostics_root = root / "diagnostics"
        for path in (
            runtime_root,
            shared_root,
            local_temp_root,
            authority_root,
            home_root,
            xdg_root,
            resource_ledger_root,
            diagnostics_root,
        ):
            path.mkdir(parents=True, exist_ok=True)
        return cls(
            run_id=run_id,
            root=root,
            runtime_root=runtime_root,
            shared_root=shared_root,
            local_temp_root=local_temp_root,
            authority_root=authority_root,
            home_root=home_root,
            xdg_root=xdg_root,
            resource_ledger_root=resource_ledger_root,
            diagnostics_root=diagnostics_root,
        )

    def child_environment(self, base: dict[str, str] | None = None) -> dict[str, str]:
        """Build an environment frozen before a participant imports qexp."""
        environment = dict(os.environ if base is None else base)
        environment.pop("TMUX", None)
        environment.pop("TMUX_PANE", None)
        source_root = environment.get(TEST_SOURCE_ROOT_ENV)
        if source_root:
            python_path = environment.get("PYTHONPATH")
            environment["PYTHONPATH"] = os.pathsep.join((source_root, python_path)) if python_path else source_root
        environment.update(
            {
                "TMPDIR": str(self.local_temp_root),
                "TMP": str(self.local_temp_root),
                "TEMP": str(self.local_temp_root),
                "HOME": str(self.home_root),
                "XDG_CACHE_HOME": str(self.xdg_root / "cache"),
                "XDG_CONFIG_HOME": str(self.xdg_root / "config"),
                "XDG_DATA_HOME": str(self.xdg_root / "data"),
                "QEXP_MACHINE_RUNTIME_ROOT": str(self.runtime_root),
            }
        )
        return environment

    def record_resource(self, kind: str, identity: dict[str, object]) -> Path:
        """Persist a test-owned external resource before cleanup can be attempted."""
        if not kind or any(character in kind for character in "/\\"):
            raise ValueError("resource kind must be a non-empty path component")
        path = self.resource_ledger_root / f"{uuid.uuid4().hex[:12]}-{kind}.json"
        path.write_text(
            json.dumps({"resource": {"kind": kind, "identity": identity}}, sort_keys=True),
            encoding="utf-8",
        )
        return path

    def record_cleanup_diagnostic(self, kind: str, details: dict[str, object]) -> Path:
        """Persist cleanup diagnostics without touching non-test resources."""
        if not kind or any(character in kind for character in "/\\"):
            raise ValueError("diagnostic kind must be a non-empty path component")
        path = self.diagnostics_root / f"{uuid.uuid4().hex[:12]}-{kind}.json"
        path.write_text(
            json.dumps({"consumed": False, "diagnostic": details}, sort_keys=True),
            encoding="utf-8",
        )
        return path

    def consume_cleanup_diagnostic(self, path: Path) -> None:
        """Mark one expected cleanup diagnostic as asserted by its owning test."""
        if path.parent != self.diagnostics_root:
            raise ValueError("cleanup diagnostic must belong to this resource scope")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "diagnostic" not in payload:
            raise ValueError(f"invalid cleanup diagnostic: {path}")
        payload["consumed"] = True
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    @staticmethod
    def cleanup_violations(
        test_root: Path,
        *,
        runtime_root: Path | None = None,
        proc_root: Path = Path("/proc"),
        grace_seconds: float = 1.0,
    ) -> list[str]:
        """Return owned-resource cleanup failures below one test's temporary root."""
        violations: list[str] = []
        if test_root.exists():
            for ledger_path in sorted(test_root.rglob("resource-ledger/*.json")):
                try:
                    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
                    resource = payload["resource"]
                    kind = resource["kind"]
                    identity = resource["identity"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    violations.append(f"invalid resource ledger {ledger_path}: {exc}")
                    continue
                if kind != "participant":
                    continue
                pid = identity.get("pid") if isinstance(identity, dict) else None
                pgid = identity.get("process_group_id") if isinstance(identity, dict) else None
                if not isinstance(pid, int) or pid <= 0:
                    violations.append(f"participant ledger has invalid pid: {ledger_path}")
                elif _is_process_alive(pid):
                    violations.append(f"participant pid {pid} remains alive: {ledger_path}")
                if not isinstance(pgid, int) or pgid <= 0:
                    violations.append(f"participant ledger has invalid process group: {ledger_path}")
                elif _is_process_group_alive(pgid):
                    violations.append(f"participant process group {pgid} remains alive: {ledger_path}")

            for diagnostic_path in sorted(_iter_scope_diagnostic_paths(test_root)):
                try:
                    payload = json.loads(diagnostic_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    violations.append(f"invalid cleanup diagnostic {diagnostic_path}: {exc}")
                    continue
                if not payload.get("consumed", False):
                    violations.append(f"unconsumed cleanup diagnostic: {diagnostic_path}")

        leaked = _find_and_reap_leaked_runtime_processes(
            test_root,
            runtime_root=runtime_root,
            proc_root=proc_root,
            grace_seconds=grace_seconds,
        )
        for pid, env_root in leaked:
            violations.append(f"leaked process pid {pid} with QEXP_MACHINE_RUNTIME_ROOT={env_root}")

        return violations


def _iter_scope_diagnostic_paths(test_root: Path) -> set[Path]:
    paths: set[Path] = set()
    direct_dir = test_root / "diagnostics"
    if direct_dir.is_dir() and test_root.name != "runtime":
        paths.update(direct_dir.glob("*.json"))
    for ledger_dir in test_root.rglob("resource-ledger"):
        if not ledger_dir.is_dir():
            continue
        diag_dir = ledger_dir.parent / "diagnostics"
        if diag_dir.is_dir():
            paths.update(diag_dir.glob("*.json"))
    return paths


def _matches_runtime_scope(
    env_root: str,
    resolved_test_root: Path,
    target_runtime_str: str | None,
    resolved_target_runtime: Path | None,
) -> bool:
    if not env_root:
        return False
    if target_runtime_str is not None and env_root == target_runtime_str:
        return True
    try:
        resolved_env = Path(os.path.realpath(env_root))
    except OSError:
        return False
    if resolved_target_runtime is not None and resolved_env == resolved_target_runtime:
        return True
    return resolved_env == resolved_test_root or resolved_test_root in resolved_env.parents


def _read_proc_file_bytes(path: Path) -> bytes | None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            chunks: list[bytes] = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(fd)
    except OSError:
        return None


def _is_python_runtime_helper(entry: Path) -> bool:
    cmdline = _read_proc_file_bytes(entry / "cmdline")
    if not cmdline:
        return False
    return b"multiprocessing.resource_tracker" in cmdline or b"multiprocessing.forkserver" in cmdline


def _scan_leaked_runtime_processes(
    test_root: Path,
    *,
    runtime_root: Path | None,
    proc_root: Path,
) -> list[tuple[int, str]]:
    if not proc_root.is_dir():
        return []
    current_pid = os.getpid()
    resolved_test_root = Path(os.path.realpath(test_root))
    target_runtime_str = str(runtime_root) if runtime_root is not None else None
    resolved_target_runtime = Path(os.path.realpath(runtime_root)) if runtime_root is not None else None
    matches: list[tuple[int, str]] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name, 10)
        if pid == current_pid or pid <= 0:
            continue
        raw = _read_proc_file_bytes(entry / "environ")
        if not raw or b"QEXP_MACHINE_RUNTIME_ROOT=" not in raw:
            continue
        for item in raw.split(b"\x00"):
            if item.startswith(b"QEXP_MACHINE_RUNTIME_ROOT="):
                env_root = item[len(b"QEXP_MACHINE_RUNTIME_ROOT=") :].decode("utf-8", errors="surrogateescape")
                if _matches_runtime_scope(env_root, resolved_test_root, target_runtime_str, resolved_target_runtime):
                    if not _is_python_runtime_helper(entry):
                        matches.append((pid, env_root))
                break
    return sorted(matches)


def _find_and_reap_leaked_runtime_processes(
    test_root: Path,
    *,
    runtime_root: Path | None,
    proc_root: Path,
    grace_seconds: float,
) -> list[tuple[int, str]]:
    matches = _scan_leaked_runtime_processes(test_root, runtime_root=runtime_root, proc_root=proc_root)
    if not matches:
        return []
    if grace_seconds > 0:
        deadline = time.monotonic() + grace_seconds
        while matches and time.monotonic() < deadline:
            time.sleep(0.05)
            matches = _scan_leaked_runtime_processes(test_root, runtime_root=runtime_root, proc_root=proc_root)
        if not matches:
            return []
    for pid, _ in matches:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    term_deadline = time.monotonic() + 0.5
    while time.monotonic() < term_deadline:
        remaining = _scan_leaked_runtime_processes(test_root, runtime_root=runtime_root, proc_root=proc_root)
        if not remaining:
            break
        time.sleep(0.05)
    for pid, _ in _scan_leaked_runtime_processes(test_root, runtime_root=runtime_root, proc_root=proc_root):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return matches


def _is_process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _is_process_group_alive(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _iter_executor_children(executor: object) -> list[object]:
    children: list[object] = []
    seen_ids: set[int] = set()
    pool = getattr(executor, "_pool", None)
    for worker in list(getattr(pool, "workers", ())):
        child = getattr(worker, "child", None)
        if child is not None and id(child) not in seen_ids:
            seen_ids.add(id(child))
            children.append(child)
    for child in list(getattr(executor, "_children", {}).values()):
        if child is not None and id(child) not in seen_ids:
            seen_ids.add(id(child))
            children.append(child)
    return children


def _terminate_child_process(child: object) -> None:
    poll = getattr(child, "poll", None)
    if not callable(poll) or poll() is not None:
        return
    pid = getattr(child, "pid", None)
    if pid == os.getpid():
        return
    try:
        terminate = getattr(child, "terminate", None)
        if callable(terminate):
            terminate()
        wait = getattr(child, "wait", None)
        if callable(wait):
            wait(timeout=0.5)
    except Exception:
        pass
    if poll() is None:
        try:
            kill = getattr(child, "kill", None)
            if callable(kill):
                kill()
            wait = getattr(child, "wait", None)
            if callable(wait):
                wait(timeout=0.5)
        except Exception:
            pass


def _force_shutdown_project_io_executor(executor: object) -> None:
    pool = getattr(executor, "_pool", None)
    for worker in list(getattr(pool, "workers", ())):
        channel = getattr(worker, "channel", None)
        if channel is not None:
            try:
                channel.close()
            except Exception:
                pass
    children = _iter_executor_children(executor)
    if not children:
        return
    deadline = time.monotonic() + 0.3
    for child in children:
        poll = getattr(child, "poll", None)
        wait = getattr(child, "wait", None)
        if not callable(poll) or poll() is not None:
            continue
        remaining = max(0.0, deadline - time.monotonic())
        if callable(wait) and remaining > 0:
            try:
                wait(timeout=remaining)
            except Exception:
                pass
    for child in children:
        _terminate_child_process(child)


def track_and_shutdown_project_io_executors(monkeypatch: object):
    """Ensure direct ProjectIOExecutor subprocesses exit before scope cleanup checks."""
    from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor

    executors: list[ProjectIOExecutor] = []
    original_init = ProjectIOExecutor.__init__

    def tracked_init(self: ProjectIOExecutor, *args: object, **kwargs: object) -> None:
        original_init(self, *args, **kwargs)
        executors.append(self)

    monkeypatch.setattr(ProjectIOExecutor, "__init__", tracked_init)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        for executor in reversed(executors):
            _force_shutdown_project_io_executor(executor)
