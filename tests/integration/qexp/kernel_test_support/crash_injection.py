"""Real-subprocess crash-at-write-point injection and hit verification helpers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

CRASH_POINT_ENV = "QEXP_KERNEL_CRASH_POINT"
CRASH_HIT_MARKER_ENV = "QEXP_KERNEL_CRASH_HIT_MARKER"


class CrashInjectionNotHitError(AssertionError):
    """Raised when a subprocess exited without hitting the requested crash injection point."""


@dataclass(frozen=True, slots=True)
class CrashInjectionResult:
    """Verified crash-injection subprocess outcome."""

    returncode: int
    target_point: str
    hit_marker_path: Path
    hit_record: dict[str, Any]
    stdout: str
    stderr: str


def maybe_crash_at(
    point: str,
    *,
    mode: Literal["exit", "sigkill"] = "exit",
    exit_code: int = 86,
) -> None:
    """Terminate the current process immediately if *point* matches the injected crash point.

    Records an atomic hit marker before termination so the parent test can prove
    the injection point was actually reached.
    """
    if os.environ.get(CRASH_POINT_ENV) != point:
        return
    marker_raw = os.environ.get(CRASH_HIT_MARKER_ENV)
    if marker_raw:
        marker_path = Path(marker_raw)
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = marker_path.with_name(f".{marker_path.name}.{os.getpid()}.tmp")
        payload = {"point": point, "pid": os.getpid(), "mode": mode}
        tmp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, marker_path)
    sys.stdout.flush()
    sys.stderr.flush()
    if mode == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    os._exit(exit_code)


def run_with_crash_injection(
    cmd: Sequence[str],
    *,
    target_point: str,
    hit_marker_path: Path,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float = 30.0,
) -> CrashInjectionResult:
    """Run *cmd* in a subprocess and assert that *target_point* was hit and terminated the child."""
    marker = Path(hit_marker_path)
    if marker.exists():
        marker.unlink()
    merged_env = os.environ.copy()
    if env is not None:
        merged_env.update(env)
    merged_env[CRASH_POINT_ENV] = target_point
    merged_env[CRASH_HIT_MARKER_ENV] = str(marker)

    proc = subprocess.run(
        list(cmd),
        cwd=cwd,
        env=merged_env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if not marker.exists():
        raise CrashInjectionNotHitError(
            f"Crash injection point {target_point!r} was not hit "
            f"(returncode={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r})."
        )
    hit_record = json.loads(marker.read_text(encoding="utf-8"))
    if hit_record.get("point") != target_point:
        raise CrashInjectionNotHitError(
            f"Expected crash point {target_point!r}, but hit marker recorded {hit_record!r}."
        )
    if proc.returncode == 0:
        raise CrashInjectionNotHitError(
            f"Crash injection point {target_point!r} recorded a hit but subprocess exited with 0."
        )
    return CrashInjectionResult(
        returncode=proc.returncode,
        target_point=target_point,
        hit_marker_path=marker,
        hit_record=hit_record,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


__all__ = [
    "CRASH_HIT_MARKER_ENV",
    "CRASH_POINT_ENV",
    "CrashInjectionNotHitError",
    "CrashInjectionResult",
    "maybe_crash_at",
    "run_with_crash_injection",
]
