"""Integration tests for lazy ``isolation/__init__.py`` and ``isolation._epoch_io`` leaf."""

from __future__ import annotations

import ast
import json
import os
import statistics
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from qqtools.plugins.qexp import _pkg
from qqtools.plugins.qexp import isolation as iso
from qqtools.plugins.qexp.isolation import _epoch_io, sandbox
from qqtools.plugins.qexp.isolation.sandbox import EpochFenceStore, SlotLockTable
from qqtools.plugins.qexp.kernel import Epoch

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
ISOLATION_DIR = SRC_ROOT / "qqtools" / "plugins" / "qexp" / "isolation"
EPOCH_IO_MODULE = _pkg.module_path("isolation._epoch_io")
COLD_START_BUDGET_MS = 105.0

_FORBIDDEN_ISOLATION_SUBMODULES = (
    "arbiter",
    "codec",
    "contracts",
    "oneshot",
    "pool",
    "sandbox",
    "send_gate",
    "worker",
)


def _isolated_probe_script(argv: list[str]) -> str:
    return textwrap.dedent(
        f"""
        import json, sys
        sys.path.insert(0, {str(SRC_ROOT)!r})
        from {_pkg.PACKAGE_ROOT}.isolation import _epoch_io as mod
        rc = mod.main({argv!r})
        pkg_root = {_pkg.PACKAGE_ROOT!r}
        loaded = sorted(
            name for name in sys.modules
            if name == f"{{pkg_root}}.kernel"
            or name.startswith(f"{{pkg_root}}.kernel.")
            or name.startswith(f"{{pkg_root}}.isolation.")
        )
        print(json.dumps({{
            "rc": rc,
            "loaded": loaded,
            "origin": getattr(mod, "__file__", None),
        }}))
        """
    )


def _run_epoch_io_module(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)
    return subprocess.run(
        [sys.executable, "-s", "-m", EPOCH_IO_MODULE, *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_isolation_init_is_lazy_pep562_and_sandbox_has_no_embedded_helpers() -> None:
    init_path = ISOLATION_DIR / "__init__.py"
    init_src = init_path.read_text(encoding="utf-8")
    init_tree = ast.parse(init_src, filename=str(init_path))
    top_fns = {node.name for node in init_tree.body if isinstance(node, ast.FunctionDef)}
    assert {"__getattr__", "__dir__"}.issubset(top_fns)

    for node in ast.walk(init_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "importlib" and not alias.name.startswith("importlib.")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert node.module == "__future__"
            else:
                assert node.level == 1 and node.module is None
        elif isinstance(node, ast.Name):
            assert node.id != "importlib"
    for node in init_tree.body:
        assert not isinstance(node, ast.Import)
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module == "__future__"

    sandbox_src = (ISOLATION_DIR / "sandbox.py").read_text(encoding="utf-8")
    for removed in (
        "_PUBLISH_EPOCH_HELPER",
        "_READ_EPOCH_HELPER",
        "_WRITE_ASSIGN_HELPER",
        "_ENSURE_SLOT_LOCK_HELPER",
    ):
        assert removed not in sandbox_src
    assert 'module_path("isolation._epoch_io")' in sandbox_src

    # Public facade still resolves attributes lazily and matches __dir__.
    assert "EpochFenceStore" in dir(iso)
    assert iso.EpochFenceStore is EpochFenceStore


def test_fresh_python_I_s_epoch_io_loads_zero_kernel_or_full_isolation(tmp_path: Path) -> None:
    probe_proc = subprocess.run(
        [sys.executable, "-I", "-s", "-c", _isolated_probe_script(["--probe"])],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(probe_proc.stdout)
    assert payload["rc"] == 0
    assert payload["origin"] is not None
    assert Path(payload["origin"]).resolve() == (ISOLATION_DIR / "_epoch_io.py").resolve()
    loaded = set(payload["loaded"])
    assert not any(
        name == f"{_pkg.PACKAGE_ROOT}.kernel" or name.startswith(f"{_pkg.PACKAGE_ROOT}.kernel.") for name in loaded
    )
    for sub in _FORBIDDEN_ISOLATION_SUBMODULES:
        assert f"{_pkg.PACKAGE_ROOT}.isolation.{sub}" not in loaded

    # Also verify real read-epoch execution stays isolated.
    read_proc = subprocess.run(
        [sys.executable, "-I", "-s", "-c", _isolated_probe_script(["read-epoch", str(tmp_path / "rt")])],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    # read-epoch writes "ABSENT" directly before our probe JSON line.
    assert read_proc.stdout.startswith("ABSENT")
    read_payload = json.loads(read_proc.stdout.removeprefix("ABSENT"))
    assert read_payload["rc"] == 0
    read_loaded = set(read_payload["loaded"])
    assert not any(
        name == f"{_pkg.PACKAGE_ROOT}.kernel" or name.startswith(f"{_pkg.PACKAGE_ROOT}.kernel.") for name in read_loaded
    )
    for sub in _FORBIDDEN_ISOLATION_SUBMODULES:
        assert f"{_pkg.PACKAGE_ROOT}.isolation.{sub}" not in read_loaded


def test_epoch_io_cold_start_wall_time_under_105ms(tmp_path: Path) -> None:
    runtime_root = tmp_path / "rt-bench"
    cmd_isolated = [
        sys.executable,
        "-I",
        "-s",
        "-c",
        (
            f"import runpy, sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
            f"sys.argv = [{EPOCH_IO_MODULE!r}, 'read-epoch', {str(runtime_root)!r}]; "
            f"runpy.run_module({EPOCH_IO_MODULE!r}, run_name='__main__')"
        ),
    ]
    # Single warmup so bytecode compilation does not skew steady cold-start wall time.
    warmup = subprocess.run(cmd_isolated, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    assert warmup.stdout == "ABSENT"

    isolated_samples_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd_isolated, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert proc.stdout == "ABSENT"
        isolated_samples_ms.append(elapsed_ms)

    median_isolated_ms = statistics.median(isolated_samples_ms)
    print(
        f"epoch_io -I -s cold-start samples_ms={[round(x, 2) for x in isolated_samples_ms]} "
        f"median_ms={median_isolated_ms:.2f}"
    )
    assert median_isolated_ms <= COLD_START_BUDGET_MS

    # Also measure exact sandbox invocation (`python -s -m <pkg>.isolation._epoch_io read-epoch`).
    module_samples_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        proc = _run_epoch_io_module(["read-epoch", str(runtime_root)])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert proc.returncode == 0
        assert proc.stdout == "ABSENT"
        module_samples_ms.append(elapsed_ms)

    median_module_ms = statistics.median(module_samples_ms)
    print(
        f"epoch_io -s -m cold-start samples_ms={[round(x, 2) for x in module_samples_ms]} "
        f"median_ms={median_module_ms:.2f}"
    )
    assert median_module_ms <= COLD_START_BUDGET_MS


def test_leading_zero_rank_rejected_identically_in_process_and_subprocess(tmp_path: Path) -> None:
    # Direct canonical integer parsing rejects leading zeros consistently.
    assert _epoch_io.parse_canonical_uint("0") == 0
    assert _epoch_io.parse_canonical_uint("10") == 10
    assert _epoch_io.parse_canonical_uint("010") is None
    assert _epoch_io.parse_canonical_epoch_str("010") is None

    bad_marker_names = (
        "e0000000009_p01.json",
        "e0000000009_p04.json",
        "e0000000009_p010.json",
        "e0000000009_p00.json",
        "e010_p1.json",
        "e01_p1.json",
        "e04_p1.json",
        "e00_p1.json",
        "e1_p1.json",
        "e010000000000_p1.json",
        "e0000000000_p1.json",
    )
    for bad_name in bad_marker_names:
        assert _epoch_io.parse_epoch_marker_name(bad_name) is None
        assert sandbox._parse_epoch_marker_name(bad_name) is None
    assert _epoch_io.parse_epoch_marker_name("e0000000001_p2.json") == (1, 2)
    assert sandbox._parse_epoch_marker_name("e0000000001_p2.json") == (1, 2)
    assert _epoch_io.parse_epoch_marker_name("e10000000000_p1.json") == (10_000_000_000, 1)
    assert sandbox._parse_epoch_marker_name("e10000000000_p1.json") == (10_000_000_000, 1)

    runtime_root = tmp_path / "rt-rank"
    store = EpochFenceStore(runtime_root)
    published = store.publish(Epoch(1), active=False, mode="normal")

    epochs_dir = runtime_root / "isolation" / "epochs"
    for bad_name in bad_marker_names:
        (epochs_dir / bad_name).write_text(
            json.dumps(
                {
                    "protocol_version": 2,
                    "executor_epoch": 9,
                    "active": True,
                    "mode": "normal",
                    "updated_at": "2026-12-22T12:00:00Z",
                }
            ),
            encoding="utf-8",
        )

    in_proc = store.read()
    sub_proc, ok = store.read_bounded(deadline_mono=time.monotonic() + 5.0)
    assert ok is True
    assert in_proc == published
    assert sub_proc == published

    # Subprocess CLI rejects non-canonical leading-zero epoch argument too.
    bad_pub = _run_epoch_io_module(["publish-epoch", str(runtime_root), "010", "1", "normal", "2026-12-22T12:00:00Z"])
    assert bad_pub.returncode == 1
    assert store.read() == published


def test_executor_epoch_zero_rejected_identically_in_process_and_subprocess(tmp_path: Path) -> None:
    import pytest

    from qqtools.plugins.qexp.isolation.sandbox import EpochFenceRecord
    from qqtools.plugins.qexp.kernel import ValidationError

    with pytest.raises(ValidationError) as exc_info:
        EpochFenceRecord(
            protocol_version=2,
            executor_epoch=Epoch(0),
            active=True,
            mode="normal",
            updated_at="2026-12-22T12:00:00Z",
        )
    assert exc_info.value.code == "invalid_epoch"

    runtime_root = tmp_path / "rt-epoch-zero"
    store = EpochFenceStore(runtime_root)
    with pytest.raises(ValidationError) as pub_exc:
        store.publish(Epoch(0), active=True, mode="normal")
    assert pub_exc.value.code == "invalid_epoch"

    with pytest.raises(ValidationError) as pub_bounded_exc:
        store.publish_bounded(Epoch(0), active=True, mode="normal", deadline_mono=time.monotonic() + 5.0)
    assert pub_bounded_exc.value.code == "invalid_epoch"

    bad_zero_cli = _run_epoch_io_module(
        ["publish-epoch", str(runtime_root), "0", "1", "normal", "2026-12-22T12:00:00Z"]
    )
    assert bad_zero_cli.returncode == 1

    # Malformed mirror epoch.json with executor_epoch=0 is rejected identically by read() and read_bounded().
    iso_dir = runtime_root / "isolation"
    iso_dir.mkdir(parents=True, exist_ok=True)
    (iso_dir / "epoch.json").write_text(
        json.dumps(
            {
                "protocol_version": 2,
                "executor_epoch": 0,
                "active": True,
                "mode": "normal",
                "updated_at": "2026-12-22T12:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    from qqtools.plugins.qexp.isolation.codec import CodecConstraintError

    with pytest.raises(CodecConstraintError, match="executor_epoch must be a positive int"):
        store.read()

    read_rec, read_ok = store.read_bounded(deadline_mono=time.monotonic() + 5.0)
    assert read_rec is None and read_ok is False

    # Structured field error codes (no substring collision: "inactive" must yield invalid_mode, not invalid_active).
    bad_field_cases = (
        ({"protocol_version": 1}, "invalid_protocol_version"),
        ({"executor_epoch": Epoch(0)}, "invalid_epoch"),
        ({"active": 1}, "invalid_active"),
        ({"mode": "inactive"}, "invalid_mode"),
        ({"updated_at": ""}, "invalid_updated_at"),
    )
    for overrides, expected_code in bad_field_cases:
        kwargs = {
            "protocol_version": 2,
            "executor_epoch": Epoch(1),
            "active": True,
            "mode": "normal",
            "updated_at": "2026-12-22T12:00:00Z",
        }
        kwargs.update(overrides)
        with pytest.raises(ValidationError) as field_exc:
            EpochFenceRecord(**kwargs)  # type: ignore[arg-type]
        assert field_exc.value.code == expected_code


def test_epoch_io_cli_subcommands_roundtrip_and_monotonic_guard(tmp_path: Path) -> None:
    runtime_root = tmp_path / "rt-cli"
    store = EpochFenceStore(runtime_root)
    rec, ok = store.publish_bounded(Epoch(2), active=True, mode="normal", deadline_mono=time.monotonic() + 5.0)
    assert ok is True and rec is not None and rec.executor_epoch == Epoch(2)

    # Attempting to publish an older epoch via subprocess returns exit code 2 and leaves epoch 2 intact.
    reg = _run_epoch_io_module(["publish-epoch", str(runtime_root), "1", "0", "normal", "2026-12-22T12:00:00Z"])
    assert reg.returncode == 2
    read_back, read_ok = store.read_bounded(deadline_mono=time.monotonic() + 5.0)
    assert read_ok is True and read_back == rec

    # Bounded slot lock creation and assignment file write execute through _epoch_io.
    table = SlotLockTable(runtime_root)
    assert table.ensure_slot_file_bounded(0, deadline_mono=time.monotonic() + 5.0) is True
    assert table.slot_path(0).is_file()
    assign_target = table.slot_assignment_path(0)
    wr = _run_epoch_io_module(["write-assign", str(assign_target), '{"ok":true}'])
    assert wr.returncode == 0
    assert assign_target.read_text(encoding="utf-8") == '{"ok":true}'
