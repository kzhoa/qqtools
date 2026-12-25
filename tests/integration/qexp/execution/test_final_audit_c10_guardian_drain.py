"""Integration regression test for C10: guardian drains surviving descendants before exit."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.execution import guardian


@pytest.mark.integration
@pytest.mark.parametrize(
    ("child_cmd_tpl", "expected_rc"),
    [
        ("sleep 60 & echo $! > {pid_file}; exit 0", 0),
        ("(trap '' TERM; exec sleep 60) & echo $! > {pid_file}; sleep 0.05; exit 7", 7),
    ],
)
def test_c10_guardian_drains_surviving_descendants_and_preserves_child_exit_code(
    tmp_path: Path,
    child_cmd_tpl: str,
    expected_rc: int,
) -> None:
    pid_file = tmp_path / "bg.pid"
    child_cmd = child_cmd_tpl.format(pid_file=pid_file)
    src_root = str(Path(guardian.__file__).parents[4])
    bootstrap = (
        f"import sys; sys.path.insert(0, {src_root!r}); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        f"raise SystemExit(run_guardian(['sh', '-c', {child_cmd!r}], "
        f"expected_runner_pid={os.getpid()}, working_directory={str(tmp_path)!r}))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", bootstrap],
        start_new_session=True,
        timeout=10,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == expected_rc, f"stderr={proc.stderr}"
    bg_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 1.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(bg_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            alive = False
            break
    if alive:
        try:
            os.kill(bg_pid, 9)
        except ProcessLookupError:
            pass
    assert not alive, f"surviving descendant pid={bg_pid} was not drained by guardian"
