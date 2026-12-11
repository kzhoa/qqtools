import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def _qexp_shim_bin() -> Path:
    from tests.conftest import TMP_ROOT

    shim_dir = TMP_ROOT / "qexp-shim-bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    chronyc = shim_dir / "chronyc"
    chronyc.write_text(
        "#!/bin/sh\ncat <<'CLOCK'\n"
        "System time : 0.000001 seconds slow of NTP time\n"
        "Root delay : 0.000002 seconds\n"
        "Root dispersion : 0.000001 seconds\n"
        "Skew : 0.001 ppm\n"
        "Leap status : Normal\nCLOCK\n",
        encoding="utf-8",
    )
    chronyc.chmod(0o755)
    nvidia_smi = shim_dir / "nvidia-smi"
    # Exit 0 with empty stdout so discover_gpu_inventory() resolves immediately
    # without falling back to a ~2.7s `import torch` probe on GPU dev hosts.
    nvidia_smi.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    nvidia_smi.chmod(0o755)
    return shim_dir


@pytest.fixture
def qexp_subprocess_bounded_clock(_qexp_shim_bin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Provide deterministic clock and empty-GPU shims via PATH for both
    # the pytest process and child processes while letting per-test PATH overrides win.
    monkeypatch.setenv("PATH", str(_qexp_shim_bin) + os.pathsep + os.environ["PATH"])


@pytest.fixture(autouse=True)
def _qexp_integration_prerequisites(
    qexp_healthy_clock,
    qexp_subprocess_bounded_clock,
    qexp_resource_scope,
    monkeypatch,
    request,
):
    """Use deterministic clock proof and honor the explicit fast-I/O marker."""
    environment = qexp_resource_scope.child_environment()
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("TMUX_PANE", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("QEXP_CACHE_ROOT", raising=False)
    for name in (
        "TMPDIR",
        "TMP",
        "TEMP",
        "HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "QEXP_MACHINE_RUNTIME_ROOT",
    ):
        monkeypatch.setenv(name, environment[name])
    monkeypatch.setattr(
        "qqtools.plugins.qexp.agent.context.tempfile.gettempdir",
        lambda: str(qexp_resource_scope.local_temp_root),
    )
    if request.node.get_closest_marker("qexp_fast_io") is not None:
        monkeypatch.setattr(os, "fsync", lambda _descriptor: None)
