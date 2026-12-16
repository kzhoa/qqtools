from __future__ import annotations

import configparser
import importlib.machinery
import importlib.util
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts.ci.dev_profiles import (
    HELD_LOCKS_ENV,
    EnvironmentLockBusyError,
    NestedLockError,
    cooperative_environment_lock,
    inspect_environment_metadata,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_dev_entry():
    loader = importlib.machinery.SourceFileLoader("qqtools_dev_entry_it", str(ROOT / "scripts/dev"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], "2 passed"),
        (["-q"], "2 passed"),
        (["-k", "retry"], "1 passed"),
        (["tests/integration/test_other.py::test_other", "-q"], "1 passed"),
    ],
)
def test_unit_lane_uses_pytest_parser_for_default_scope(tmp_path, args, expected):
    for directory, content in {
        "unit": "def test_retry(): pass\ndef test_normal(): pass\n",
        "integration": "def test_other(): pass\n",
    }.items():
        target = tmp_path / "tests" / directory / "test_other.py"
        target.parent.mkdir(parents=True)
        target.write_text(content)
    (tmp_path / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n")
    config = configparser.ConfigParser(interpolation=None)
    config.read(ROOT / "tox.ini")
    command = config["testenv:unit"]["commands"].strip().replace("{posargs:-q}", shlex.join(args or ["-q"]))
    result = subprocess.run([sys.executable, *shlex.split(command)[1:]], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert expected in result.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock semantics")
def test_cooperative_rwlock_allows_concurrent_readers_and_serializes_writer(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(HELD_LOCKS_ENV, raising=False)
    lock_path = tmp_path / "unit.lock"
    ready_file = tmp_path / "reader-ready"
    release_file = tmp_path / "reader-release"

    reader_script = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from scripts.ci.dev_profiles import cooperative_environment_lock

with cooperative_environment_lock(Path({str(lock_path)!r}), exclusive=False):
    Path({str(ready_file)!r}).write_text("ready", encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while not Path({str(release_file)!r}).exists() and time.monotonic() < deadline:
        time.sleep(0.05)
"""
    reader = subprocess.Popen([sys.executable, "-c", reader_script])
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_file.exists(), "background reader did not acquire LOCK_SH"

        # A second concurrent shared reader succeeds immediately without waiting.
        with cooperative_environment_lock(lock_path, exclusive=False, no_wait=True):
            pass

        # An exclusive writer with --no-wait fails fast while a reader holds LOCK_SH.
        with pytest.raises(EnvironmentLockBusyError):
            with cooperative_environment_lock(lock_path, exclusive=True, no_wait=True):
                pass

        # Releasing the reader allows the exclusive writer to proceed cleanly.
        release_file.write_text("go", encoding="utf-8")
        assert reader.wait(timeout=10) == 0
        with cooperative_environment_lock(lock_path, exclusive=True, no_wait=True):
            pass
    finally:
        release_file.write_text("go", encoding="utf-8")
        if reader.poll() is None:
            reader.terminate()
            reader.wait(timeout=5)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock semantics")
def test_nested_exclusive_lock_fails_fast_instead_of_deadlocking(tmp_path: Path) -> None:
    lock_path = tmp_path / "unit.lock"
    child_script = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from scripts.ci.dev_profiles import NestedLockError, cooperative_environment_lock

try:
    with cooperative_environment_lock(Path({str(lock_path)!r}), exclusive=True):
        sys.exit(0)
except NestedLockError:
    sys.exit(42)
"""
    with cooperative_environment_lock(lock_path, exclusive=False):
        assert str(lock_path.resolve()) in os.environ.get(HELD_LOCKS_ENV, "")
        completed = subprocess.run([sys.executable, "-c", child_script], check=False, timeout=5)
        assert completed.returncode == 42


def test_isolated_metadata_probe_ignores_workspace_egg_info_and_preserves_editable_kind(
    tmp_path: Path, monkeypatch
) -> None:
    import venv as venv_mod

    # 1. Workspace egg-info on PYTHONPATH is ignored under -I -B.
    fake_src = tmp_path / "src"
    egg_info = fake_src / "qqtools.egg-info"
    egg_info.mkdir(parents=True)
    (egg_info / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: qqtools\nVersion: 9.9.9\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONPATH", str(fake_src))
    meta = inspect_environment_metadata(Path(sys.executable), ["pytest"])
    assert meta is not None
    assert meta.installed.get("qqtools") != "9.9.9"

    # 2. Editable .pth exposing src/qqtools.egg-info must still classify as "editable", not "non-editable".
    venv_dir = tmp_path / "editable-venv"
    venv_mod.create(venv_dir, symlinks=True, with_pip=False)
    venv_py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    purelib = Path(
        subprocess.check_output(
            [str(venv_py), "-I", "-B", "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'],
            text=True,
        ).strip()
    )
    dist_info = purelib / "qqtools-1.4.7.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: qqtools\nVersion: 1.4.7\n", encoding="utf-8")
    (dist_info / "direct_url.json").write_text(
        f'{{"url": "file://{tmp_path}", "dir_info": {{"editable": true}}}}\n',
        encoding="utf-8",
    )
    (purelib / "__editable__.qqtools-1.4.7.pth").write_text(f"{fake_src}\n", encoding="utf-8")

    editable_meta = inspect_environment_metadata(venv_py, [])
    assert editable_meta is not None
    assert editable_meta.installed.get("qqtools") == "1.4.7"
    assert editable_meta.qqtools_install_kind == "editable"

    # 3. Externally exposed forbidden package via .pth (even without dist-info) is still detected!
    ext_dir = tmp_path / "external_site"
    ext_dir.mkdir()
    (ext_dir / "triton.py").write_text("EXPOSED = True\n", encoding="utf-8")
    (purelib / "expose_external.pth").write_text(f"{ext_dir}\n", encoding="utf-8")
    forbidden_meta = inspect_environment_metadata(venv_py, [], check_importable=["triton", "rich"])
    assert forbidden_meta is not None
    assert "triton" in forbidden_meta.importable_forbidden
    assert "rich" not in forbidden_meta.importable_forbidden


def test_direct_pytest_propagates_checkout_pythonpath_even_with_leading_empty_entry(tmp_path: Path) -> None:
    import shutil

    # Copy real tests/conftest.py into a fresh checkout so pytest executes pytest_configure directly.
    checkout = tmp_path / "checkout"
    (checkout / "src" / "qqtools").mkdir(parents=True)
    (checkout / "src" / "qqtools" / "__init__.py").write_text('DIRECT_MARKER = "direct-ok"\n', encoding="utf-8")
    (checkout / "tests").mkdir(parents=True)
    shutil.copy2(ROOT / "tests" / "conftest.py", checkout / "tests" / "conftest.py")
    shutil.copy2(ROOT / "pytest.ini", checkout / "pytest.ini")
    test_file = checkout / "tests" / "test_child_import.py"
    test_file.write_text(
        f"""
import os, subprocess, sys
def test_child_imports_this_checkout():
    assert os.environ["PYTHONPATH"].split(os.pathsep)[0] == {str(checkout / "src")!r}
    out = subprocess.check_output(
        [sys.executable, "-c", "import qqtools; print(qqtools.__file__ + '|' + qqtools.DIRECT_MARKER)"],
        text=True,
    ).strip()
    assert out.startswith({str(checkout / "src")!r}), out
    assert out.endswith("|direct-ok"), out
""",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": f":{tmp_path / 'other'}"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file), "-q"],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_two_worktrees_via_real_dev_launcher_import_own_source_concurrently(tmp_path: Path) -> None:
    import shutil
    import sysconfig
    import venv as venv_mod

    # Reuse the active unit/profile venv when available; otherwise build a temp unit venv linked to active site-packages.
    active_prefix = Path(sys.prefix)
    py_rel = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    profile_override: str | None = None
    if active_prefix.name == "unit" and (active_prefix / py_rel).is_file():
        shared_work_dir = active_prefix.parent
        target_python = Path(sys.executable)
    elif active_prefix.parent.name == "profiles" and (active_prefix / py_rel).is_file():
        shared_work_dir = active_prefix.parents[1]
        profile_override = active_prefix.name
        target_python = Path(sys.executable)
    else:
        shared_work_dir = tmp_path / "shared-tox"
        unit_dir = shared_work_dir / "unit"
        venv_mod.create(unit_dir, symlinks=True, system_site_packages=True)
        target_python = unit_dir / py_rel
        # Expose the active interpreter's site-packages so pytest works even when base Python lacks pytest.
        target_purelib = Path(
            subprocess.check_output(
                [str(target_python), "-I", "-B", "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'],
                text=True,
            ).strip()
        )
        active_sites = list(
            dict.fromkeys(p for p in (sysconfig.get_path("purelib"), sysconfig.get_path("platlib")) if p)
        )
        (target_purelib / "_test_active_site.pth").write_text("\n".join(active_sites) + "\n", encoding="utf-8")

    checkouts = {}
    for label in ("wt_a", "wt_b"):
        wt = tmp_path / label
        (wt / "src" / "qqtools").mkdir(parents=True)
        (wt / "src" / "qqtools" / "__init__.py").write_text(f'WORKTREE_MARKER = "{label}"\n', encoding="utf-8")
        (wt / "scripts" / "ci").mkdir(parents=True)
        shutil.copy2(ROOT / "dev-profiles.toml", wt / "dev-profiles.toml")
        shutil.copy2(ROOT / "pytest.ini", wt / "pytest.ini")
        shutil.copy2(ROOT / "scripts" / "dev", wt / "scripts" / "dev")
        for helper in ("__init__.py", "dev_profiles.py", "run_preflight.py", "test_workers.py"):
            src_file = ROOT / "scripts" / "ci" / helper
            if src_file.is_file():
                shutil.copy2(src_file, wt / "scripts" / "ci" / helper)
        (wt / "tests" / "unit").mkdir(parents=True)
        (wt / "tests" / "unit" / "test_marker.py").write_text(
            f"""
import json, subprocess, sys
from pathlib import Path
import qqtools

def test_own_worktree_in_parent_and_child():
    child = subprocess.check_output(
        [sys.executable, "-c", "import json, qqtools; print(json.dumps([qqtools.__file__, qqtools.WORKTREE_MARKER]))"],
        text=True,
    )
    child_file, child_marker = json.loads(child)
    assert qqtools.WORKTREE_MARKER == {label!r}
    assert child_marker == {label!r}
    assert str(Path({str(wt / "src")!r})) in qqtools.__file__
    assert str(Path({str(wt / "src")!r})) in child_file
""",
            encoding="utf-8",
        )
        checkouts[label] = wt

    before_meta = inspect_environment_metadata(target_python)
    assert before_meta is not None

    env = {
        **os.environ,
        "QQTOOLS_TOX_WORK_DIR": str(shared_work_dir),
    }
    env.pop("PYTHONPATH", None)
    if profile_override is not None:
        env["QQTOOLS_DEV_PROFILE"] = profile_override
    else:
        env.pop("QQTOOLS_DEV_PROFILE", None)
    env.pop(HELD_LOCKS_ENV, None)

    proc_a = subprocess.Popen(
        [sys.executable, str(checkouts["wt_a"] / "scripts" / "dev"), "test", "-n0", "tests/unit/test_marker.py", "-q"],
        cwd=checkouts["wt_a"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc_b = subprocess.Popen(
        [sys.executable, str(checkouts["wt_b"] / "scripts" / "dev"), "test", "-n0", "tests/unit/test_marker.py", "-q"],
        cwd=checkouts["wt_b"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out_a, err_a = proc_a.communicate(timeout=30)
    out_b, err_b = proc_b.communicate(timeout=30)
    assert proc_a.returncode == 0, out_a + err_a
    assert proc_b.returncode == 0, out_b + err_b

    after_meta = inspect_environment_metadata(target_python)
    assert after_meta is not None
    assert after_meta.installed == before_meta.installed


def test_concurrent_qexp_gate_processes_write_isolated_reports_under_shared_parent(tmp_path: Path, monkeypatch) -> None:
    import json

    entry = _load_dev_entry()
    parent = tmp_path / "shared-reports"
    monkeypatch.setenv("QEXP_GATE_REPORT_DIR", str(parent))
    dir_a = entry._allocate_qexp_report_dir()
    dir_b = entry._allocate_qexp_report_dir()
    assert dir_a.parent == parent and dir_b.parent == parent and dir_a != dir_b

    # Launch two real overlapping gate processes invoking _run_phase against distinct allocated report dirs.
    driver = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from scripts import qexp_integration_gate as gate

report_dir = gate._report_dir(Path(sys.argv[2]))
marker = sys.argv[3]
phase = gate._run_phase(
    "ordinary",
    [sys.executable, "-c", f"import sys, time; time.sleep(0.15); print({marker!r}); print({marker!r}, file=sys.stderr); sys.exit(1)"],
    report_dir,
    time.monotonic() + 30.0,
)
gate._write_json(report_dir / "summary.json", {"marker": marker, "status": phase["status"]})
"""
    proc_a = subprocess.Popen(
        [sys.executable, "-c", driver, str(ROOT), str(dir_a), "run-alpha"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc_b = subprocess.Popen(
        [sys.executable, "-c", driver, str(ROOT), str(dir_b), "run-beta"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out_a, err_a = proc_a.communicate(timeout=15)
    out_b, err_b = proc_b.communicate(timeout=15)
    assert proc_a.returncode == 0, out_a + err_a
    assert proc_b.returncode == 0, out_b + err_b

    assert json.loads((dir_a / "summary.json").read_text(encoding="utf-8"))["marker"] == "run-alpha"
    assert json.loads((dir_b / "summary.json").read_text(encoding="utf-8"))["marker"] == "run-beta"
    assert "run-alpha" in (dir_a / "ordinary-stderr.log").read_text(encoding="utf-8")
    assert "run-beta" in (dir_b / "ordinary-stderr.log").read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and signals")
def test_qexp_gate_interrupt_reaps_detached_child_even_under_repeated_sigterm(tmp_path: Path) -> None:
    import signal

    pid_file = tmp_path / "child.pid"
    child_code = f"""
import os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
time.sleep(30)
"""
    gate_driver = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
from scripts import qexp_integration_gate as gate
gate._run_phase("ordinary", [sys.executable, "-c", {child_code!r}], Path({str(tmp_path)!r}), time.monotonic() + 30.0)
"""
    gate_proc = subprocess.Popen([sys.executable, "-c", gate_driver], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 10.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists(), "detached child did not start"
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())

        # Send SIGINT followed immediately by SIGTERM while cleanup is in progress.
        gate_proc.send_signal(signal.SIGINT)
        time.sleep(0.1)
        if gate_proc.poll() is None:
            gate_proc.send_signal(signal.SIGTERM)
        gate_proc.wait(timeout=15)

        # Verify detached descendant ignoring SIGTERM was escalated to SIGKILL and is gone before exit.
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if gate_proc.poll() is None:
            gate_proc.kill()
            gate_proc.wait(timeout=5)
