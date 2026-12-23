"""Isolated-interpreter integration tests for ``qexp_v2.app.queries``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = PROJECT_ROOT / "src"

_FORBIDDEN_AGENT_SUBMODULES = (
    "daemon",
    "reactor",
    "dispatch",
    "working_set",
    "local_lanes",
    "local_probes",
    "sync_adapter",
    "progress_mailbox",
    "idle_controller",
)


def test_telemetry_reader_loads_only_agent_telemetry_in_fresh_process(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    forbidden = ",".join(f"qqtools.plugins.qexp.agent.{name}" for name in _FORBIDDEN_AGENT_SUBMODULES)
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "rt = Path(sys.argv[2])\n"
        "forbidden = sys.argv[3].split(',')\n"
        "from qqtools.plugins.qexp.app.queries import QueryFacade\n"
        "facade = QueryFacade(rt)\n"
        "reader = facade.telemetry_reader()\n"
        "snap = facade.run_read_only(reader.read_snapshot, verified_process=None, expected_instance_id=None)\n"
        "assert snap.telemetry_coverage == 'unavailable', snap\n"
        "assert 'qqtools.plugins.qexp.agent.telemetry.health' in sys.modules\n"
        "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]\n"
        "assert not loaded, f'forbidden agent modules loaded: {loaded}'\n"
        "assert not rt.exists()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script, str(SRC_ROOT), str(rt), forbidden],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
