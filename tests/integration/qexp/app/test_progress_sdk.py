"""End-to-end integration tests for the candidate 3-file pure-stdlib progress SDK."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.progress_mailbox import LiveAttemptRef, ProgressMailboxReader
from qqtools.plugins.qexp.app.progress.reader import validate_payload_v3 as reader_validate_payload_v3
from qqtools.plugins.qexp.kernel.errors import ValidationError
from qqtools.plugins.qexp.kernel.ids import AttemptId, FencingToken, ProjectId, TaskId

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SDK_CANDIDATE_ROOT = PROJECT_ROOT / "src"
SDK_PKG_DIR = SDK_CANDIDATE_ROOT / "qqtools" / "qexp"


def _load_candidate_modules():
    """Import candidate SDK in the current test process via an isolated spec path."""
    import importlib.util

    pkg_name = "_sdk_cand_qqtools_qexp"
    if pkg_name not in sys.modules:
        init_spec = importlib.util.spec_from_file_location(
            pkg_name,
            SDK_PKG_DIR / "__init__.py",
            submodule_search_locations=[str(SDK_PKG_DIR)],
        )
        assert init_spec is not None and init_spec.loader is not None
        pkg_mod = importlib.util.module_from_spec(init_spec)
        sys.modules[pkg_name] = pkg_mod

        wire_spec = importlib.util.spec_from_file_location(f"{pkg_name}._wire_v3", SDK_PKG_DIR / "_wire_v3.py")
        assert wire_spec is not None and wire_spec.loader is not None
        wire_mod = importlib.util.module_from_spec(wire_spec)
        sys.modules[f"{pkg_name}._wire_v3"] = wire_mod
        wire_spec.loader.exec_module(wire_mod)

        prog_spec = importlib.util.spec_from_file_location(f"{pkg_name}.progress", SDK_PKG_DIR / "progress.py")
        assert prog_spec is not None and prog_spec.loader is not None
        prog_mod = importlib.util.module_from_spec(prog_spec)
        sys.modules[f"{pkg_name}.progress"] = prog_mod
        prog_spec.loader.exec_module(prog_mod)

        pkg_mod.progress = prog_mod  # type: ignore[attr-defined]
    return sys.modules[f"{pkg_name}._wire_v3"], sys.modules[f"{pkg_name}.progress"]


def test_fresh_isolated_subprocess_and_mailbox_reader_compat(tmp_path: Path) -> None:
    """Fresh ``python -I`` imports only candidate SDK and writes ProgressMailboxReader-valid v3 JSON."""
    mailbox = tmp_path / "progress.json"
    env = {
        **os.environ,
        "QEXP_PROGRESS_PATH": str(mailbox),
        "QEXP_PROGRESS_INTERVAL_SECONDS": "1",
        "QEXP_PROGRESS_DETAIL": "1",
    }
    env.pop("RANK", None)
    env.pop("SLURM_PROCID", None)
    env.pop("OMPI_COMM_WORLD_RANK", None)
    script = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(SDK_CANDIDATE_ROOT)!r})
from qqtools.qexp import progress
assert Path(progress.__file__).resolve().is_relative_to(Path({str(SDK_CANDIDATE_ROOT)!r}).resolve())
assert not any(m.startswith("qqtools.plugins") for m in sys.modules)
assert "rich" not in sys.modules
assert "numpy" not in sys.modules
assert "torch" not in sys.modules
ok1 = progress.update(
    stage="train",
    current=5,
    total=10,
    unit="steps",
    message="epoch 1",
    metrics={{"loss": 0.42, "step": 5}},
    overall=progress.Counter(current=1, total=4, unit="epochs", label="outer"),
)
assert ok1 is True
assert progress.flush(timeout=2.0) is True
assert not any(m.startswith("qqtools.plugins") for m in sys.modules)
assert "rich" not in sys.modules
assert "numpy" not in sys.modules
assert "torch" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert mailbox.is_file()

    data = json.loads(mailbox.read_text(encoding="utf-8"))
    assert data["protocol_version"] == 3
    assert data["activity"] == {"stage": "train", "current": 5, "total": 10, "unit": "steps", "message": "epoch 1"}
    assert data["overall"] == {"current": 1, "total": 4, "unit": "epochs", "label": "outer"}
    assert data["metrics"] == {"loss": 0.42, "step": 5}
    assert data["completeness"] == {"complete": True, "omitted_metrics": 0, "reasons": []}
    assert data["local_seq"] == 1

    # Verify real L3 ProgressMailboxReader consumes the exact SDK output cleanly.
    proj_id = ProjectId("proj_" + "a" * 32)
    task_id = TaskId.from_entropy(b"\x01" * 8)
    attempt_id = AttemptId(task_id=task_id, attempt_number=1)
    token = FencingToken(1)
    reader = ProgressMailboxReader(startup_sequence=3, clock=lambda: "2026-12-22T07:00:00Z")
    ref = LiveAttemptRef(
        project_id=proj_id,
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=token,
        mailbox_path=mailbox,
    )
    samples = reader.poll_batch([ref])
    assert len(samples) == 1
    assert samples[0].local_seq == 1
    assert samples[0].progress_seq == 3_000_000_001
    assert samples[0].payload["protocol_version"] == 3
    assert samples[0].payload["activity"]["stage"] == "train"
    assert samples[0].payload["overall"]["label"] == "outer"


def test_p2_never_recreates_deleted_parent_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, progress = _load_candidate_modules()
    parent = tmp_path / "evidence" / "attempt-1"
    parent.mkdir(parents=True)
    mailbox = parent / "progress.json"
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(mailbox))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "1")
    shutil.rmtree(parent)
    assert not parent.exists()

    progress.update(stage="train", current=1, total=2, unit="steps")
    progress.flush(timeout=0.5)
    assert not parent.exists()
    assert not mailbox.exists()


def test_unset_path_is_zero_overhead_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    _, progress = _load_candidate_modules()
    monkeypatch.delenv("QEXP_PROGRESS_PATH", raising=False)
    before = {t.name for t in threading.enumerate()}
    assert progress.update(stage="train", current=1, total=10) is False
    assert progress.flush(timeout=0.5) is True
    after = {t.name for t in threading.enumerate()}
    assert "qexp-progress-writer" not in after - before


@pytest.mark.parametrize(("env_var", "val"), [("RANK", "1"), ("SLURM_PROCID", "2"), ("OMPI_COMM_WORLD_RANK", "3")])
def test_nonzero_rank_suppresses_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_var: str, val: str
) -> None:
    _, progress = _load_candidate_modules()
    mailbox = tmp_path / "progress.json"
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(mailbox))
    for k in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(env_var, val)
    assert progress.update(stage="train", current=1, total=2) is False
    assert progress.flush(timeout=0.5) is True
    assert not mailbox.exists()


def test_fork_disables_child_writes(tmp_path: Path) -> None:
    mailbox = tmp_path / "progress.json"
    env = {
        **os.environ,
        "QEXP_PROGRESS_PATH": str(mailbox),
        "QEXP_PROGRESS_INTERVAL_SECONDS": "1",
    }
    env.pop("RANK", None)
    env.pop("SLURM_PROCID", None)
    env.pop("OMPI_COMM_WORLD_RANK", None)
    script = f"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, {str(SDK_CANDIDATE_ROOT)!r})
from qqtools.qexp import progress
assert Path(progress.__file__).resolve().is_relative_to(Path({str(SDK_CANDIDATE_ROOT)!r}).resolve())
assert progress.update(stage="parent", current=1, total=2) is True
pid = os.fork()
if pid == 0:
    accepted = progress.update(stage="child", current=2, total=2)
    flushed = progress.flush(timeout=1.0)
    os._exit(0 if (accepted is False and flushed is False) else 42)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
assert progress.flush(timeout=2.0) is True
data = json.loads(open({str(mailbox)!r}, encoding="utf-8").read())
assert data["activity"]["stage"] == "parent"
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_oversized_metrics_trimmed_with_size_limit_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wire, progress = _load_candidate_modules()
    assert wire.MAX_PAYLOAD_V3_BYTES == 8192
    # Fill 32 metrics with long names + high-precision floats so base exceeds 8 KiB if we also pass long message.
    # Actually validate fit_payload_v3 directly with a near-limit message + multiple metrics AND verify via update().
    metrics = {f"m{'x' * 55}_{i:02d}": float(i) + 0.123456789012345 for i in range(32)}
    fitted = wire.fit_payload_v3(
        update_id="u" * 32,
        stage="train",
        current=1,
        total=10,
        unit="steps",
        message="a" * 1024,
        overall=None,
        metrics=metrics,
        completeness={"complete": True, "omitted_metrics": 0, "reasons": []},
        local_seq=1,
    )
    assert fitted is not None
    assert len(wire.encode_json_v3(fitted, max_bytes=8192)) <= 8192

    # Build a synthetic payload that definitely forces size_limit trimming (> 8192 bytes before trim).
    huge_metrics = {f"metric_{'k' * 50}_{i:02d}": (i * 10**12) + 123456789 for i in range(32)}
    # Check using a forced message padding to cross 8192 only if all metrics stay?
    # Note: 32 * (~80 bytes) = ~2560 bytes, so test with max-size stage/unit/message UTF-8 multi-byte chars!
    # Wait: JSON ensures_ascii=False, so 4-byte UTF-8 char counts as 4 bytes while keeping byte limit <= 1024.
    # 32 metrics * 80 bytes + 1024 message = ~3600 bytes (< 8192). Use fit_payload_v3 with a tiny monkeypatch? No,
    # test the actual 8 KiB boundary by checking validate_payload_v3 rejects > 8192 and fit trims on byte limit!
    orig_max = wire.MAX_PAYLOAD_V3_BYTES
    monkeypatch.setattr(wire, "MAX_PAYLOAD_V3_BYTES", 400)
    try:
        trimmed = wire.fit_payload_v3(
            update_id="u" * 32,
            stage="train",
            current=1,
            total=10,
            unit="steps",
            message="ok",
            overall=None,
            metrics=huge_metrics,
            completeness={"complete": True, "omitted_metrics": 0, "reasons": []},
            local_seq=1,
        )
        assert trimmed is not None
        assert trimmed["completeness"]["complete"] is False
        assert trimmed["completeness"]["omitted_metrics"] > 0
        assert "size_limit" in trimmed["completeness"]["reasons"]
        assert len(trimmed["metrics"]) < 32
    finally:
        monkeypatch.setattr(wire, "MAX_PAYLOAD_V3_BYTES", orig_max)

    # Also verify >32 metrics sets metric_limit through real update() + flush().
    mailbox = tmp_path / "metrics_limit.json"
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(mailbox))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "1")
    many_metrics = {f"m{i}": i for i in range(35)}
    assert progress.update(stage="train", current=1, total=5, metrics=many_metrics) is True
    assert progress.flush(timeout=2.0) is True
    written = json.loads(mailbox.read_text(encoding="utf-8"))
    assert len(written["metrics"]) == 32
    assert written["completeness"]["complete"] is False
    assert written["completeness"]["omitted_metrics"] == 3
    assert "metric_limit" in written["completeness"]["reasons"]


def test_validate_update_rejects_invalid_inputs() -> None:
    _, progress = _load_candidate_modules()
    assert progress.validate_update(stage="")
    assert progress.validate_update(stage="x" * 65)
    assert progress.validate_update(stage="bad\nstage")
    assert progress.validate_update(stage="train", current=True)  # type: ignore[arg-type]
    assert progress.validate_update(stage="train", total=False)  # type: ignore[arg-type]
    assert progress.validate_update(stage="train", current=5, total=3)
    assert progress.validate_update(stage="train", unit="u" * 33)
    assert progress.validate_update(stage="train", message="m" * 1025)
    assert progress.validate_update(stage="train", overall=progress.Counter(current=4, total=2))
    assert progress.validate_update(stage="train", overall=progress.Counter(current=1, label=""))
    assert progress.validate_update(stage="train", overall=progress.Counter(current=1, label="l" * 65))
    assert progress.validate_update(stage="train", current=1, total=2, unit="steps", message="ok") == ()


def test_symlink_target_and_symlink_parent_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wire, progress = _load_candidate_modules()
    real_target = tmp_path / "victim.json"
    real_target.write_text('{"keep":true}', encoding="utf-8")
    symlink_path = tmp_path / "progress.json"
    symlink_path.symlink_to(real_target)

    payload = {
        "protocol_version": 3,
        "update_id": "a" * 32,
        "activity": {"stage": "train", "current": 1, "total": 2, "unit": "steps", "message": None},
        "overall": None,
        "metrics": {},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    with pytest.raises((OSError, ValueError)):
        wire.read_advisory_snapshot(symlink_path)
    with pytest.raises(ValueError, match="invalid progress target"):
        wire.replace_advisory_snapshot(symlink_path, payload)
    assert real_target.read_text(encoding="utf-8") == '{"keep":true}'
    assert symlink_path.is_symlink()

    # Through progress.update/flush, symlink stays untouched.
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(symlink_path))
    progress.update(stage="train", current=1, total=2)
    assert progress.flush(timeout=0.5) is False
    assert real_target.read_text(encoding="utf-8") == '{"keep":true}'
    assert symlink_path.is_symlink()

    # Symlink parent directory also rejected.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(OSError):
        wire.replace_advisory_snapshot(sym_dir / "progress.json", payload)
    assert list(real_dir.iterdir()) == []


def test_duck_typed_scalars_coerced_without_importing_numpy_or_torch() -> None:
    script = f"""
import sys
sys.path.insert(0, {str(SDK_CANDIDATE_ROOT)!r})
from qqtools.qexp._wire_v3 import capture_metrics, coerce_scalar_metric

class _DType:
    def __init__(self, kind): self.kind = kind

class _Device:
    def __init__(self, t): self.type = t

class _FakeNpFloat:
    __module__ = "numpy"
    ndim = 0
    dtype = _DType("f")
    def item(self): return 0.75

class _FakeNpBool:
    __module__ = "numpy"
    ndim = 0
    dtype = _DType("b")
    def item(self): return True

class _FakeTorchCpu:
    __module__ = "torch"
    ndim = 0
    device = _Device("cpu")
    dtype = "torch.float32"
    def is_complex(self): return False
    def is_floating_point(self): return True
    def item(self): return 1.25

class _FakeTorchCuda:
    __module__ = "torch"
    ndim = 0
    device = _Device("cuda")
    dtype = "torch.float32"
    def item(self): raise AssertionError("CUDA .item() must never be called")

class _UnrelatedObj:
    def item(self): return 99

assert coerce_scalar_metric(_FakeNpFloat()) == 0.75
assert coerce_scalar_metric(_FakeNpBool()) is None
assert coerce_scalar_metric(_FakeTorchCpu()) == 1.25
assert coerce_scalar_metric(_FakeTorchCuda()) is None
assert coerce_scalar_metric(_UnrelatedObj()) is None
assert coerce_scalar_metric(True) is None
assert coerce_scalar_metric(float("nan")) is None
assert coerce_scalar_metric(float("inf")) is None

captured, comp = capture_metrics({{
    "np": _FakeNpFloat(),
    "t_cpu": _FakeTorchCpu(),
    "t_cuda": _FakeTorchCuda(),
    "b": True,
    "nan": float("nan"),
}})
assert captured == {{"np": 0.75, "t_cpu": 1.25}}
assert comp == {{"complete": False, "omitted_metrics": 3, "reasons": ["invalid_metrics"]}}
assert "numpy" not in sys.modules
assert "torch" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-I", "-S", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def _wait_for_json(path: Path, predicate, *, timeout: float = 1.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict | None = None
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = None
            if isinstance(data, dict):
                last = data
                if predicate(data):
                    return data
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for predicate on {path}; last={last!r}")


def test_local_seq_persists_monotonic_across_flush_cycles_and_mailbox_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, progress = _load_candidate_modules()
    mailbox = tmp_path / "flush_cycles.v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(mailbox))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "1")
    for k in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(k, raising=False)

    proj_id = ProjectId("proj_" + "c" * 32)
    task_id = TaskId.from_entropy(b"\x02" * 8)
    attempt_id = AttemptId(task_id=task_id, attempt_number=1)
    reader = ProgressMailboxReader(startup_sequence=7, clock=lambda: "2026-12-22T07:00:00Z")
    ref = LiveAttemptRef(
        project_id=proj_id,
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=FencingToken(1),
        mailbox_path=mailbox,
    )

    assert progress.update(stage="train", current=1, total=10, unit="steps") is True
    assert progress.flush(timeout=2.0) is True
    s1 = reader.poll_batch([ref])
    assert len(s1) == 1
    assert s1[0].local_seq == 1
    assert s1[0].progress_seq == 7_000_000_001

    assert progress.update(stage="train", current=2, total=10, unit="steps") is True
    assert progress.flush(timeout=2.0) is True
    s2 = reader.poll_batch([ref])
    assert len(s2) == 1
    assert s2[0].local_seq == 2
    assert s2[0].progress_seq == 7_000_000_002


def test_coalesced_update_drains_automatically_after_interval(tmp_path: Path) -> None:
    _, progress = _load_candidate_modules()
    mailbox = tmp_path / "coalesced.v3.json"
    reporter = progress._Reporter(mailbox, interval_seconds=0.05, detail=True)
    try:
        assert reporter.offer(
            stage="train", current=1, total=10, unit="steps", message=None, metrics=None, overall=None
        )
        first = _wait_for_json(mailbox, lambda d: d["activity"]["current"] == 1, timeout=1.0)
        assert first["local_seq"] == 1

        # Same-stage non-final update inside the throttle window must drain automatically with no flush/3rd update.
        assert reporter.offer(
            stage="train", current=2, total=10, unit="steps", message=None, metrics=None, overall=None
        )
        second = _wait_for_json(mailbox, lambda d: d["activity"]["current"] == 2, timeout=1.0)
        assert second["local_seq"] == 2
    finally:
        assert reporter.close(timeout=1.0) is True


def test_stage_change_and_completion_bypass_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, progress = _load_candidate_modules()
    mailbox = tmp_path / "progress.json"
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(mailbox))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "60")
    for k in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(k, raising=False)

    try:
        assert progress.update(stage="warmup", current=1, total=10) is True
        first = _wait_for_json(mailbox, lambda d: d["activity"]["stage"] == "warmup", timeout=1.0)
        assert first["local_seq"] == 1

        # Stage change bypasses 60s interval WITHOUT calling flush().
        assert progress.update(stage="train", current=1, total=10) is True
        second = _wait_for_json(mailbox, lambda d: d["activity"]["stage"] == "train", timeout=1.0)
        assert second["local_seq"] == 2

        # Completion (current == total) bypasses 60s interval WITHOUT calling flush().
        assert progress.update(stage="train", current=10, total=10) is True
        third = _wait_for_json(
            mailbox, lambda d: d["activity"]["stage"] == "train" and d["activity"]["current"] == 10, timeout=1.0
        )
        assert third["local_seq"] == 3
    finally:
        assert progress.flush(timeout=2.0) is True


def test_throttled_in_window_updates_skip_metric_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P2-3: In-window intermediate training updates coalesce without calling capture_metrics or locking."""
    _, progress = _load_candidate_modules()
    mailbox = tmp_path / "fastpath.v3.json"
    calls = 0
    orig_capture = progress.capture_metrics

    def _counting_capture(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_capture(*args, **kwargs)

    monkeypatch.setattr(progress, "capture_metrics", _counting_capture)
    reporter = progress._Reporter(mailbox, interval_seconds=60.0, detail=True)
    try:
        # First tick writes immediately (1 capture).
        assert reporter.offer(
            stage="train", current=1, total=100, unit="steps", message=None, metrics={"loss": 1.0}, overall=None
        )
        _wait_for_json(mailbox, lambda d: d["activity"]["current"] == 1, timeout=1.0)
        assert calls == 1

        # Throttled intermediate ticks MUST NOT invoke capture_metrics!
        for step in range(2, 20):
            assert reporter.offer(
                stage="train",
                current=step,
                total=100,
                unit="steps",
                message=None,
                metrics={"loss": 1.0 / step},
                overall=None,
            )
        assert calls == 1

        # Stage change bypasses throttle and captures promptly.
        assert reporter.offer(
            stage="eval", current=1, total=10, unit="steps", message=None, metrics={"acc": 0.9}, overall=None
        )
        _wait_for_json(mailbox, lambda d: d["activity"]["stage"] == "eval", timeout=1.0)
        assert calls == 2

        # Completion (current == total) bypasses throttle and captures promptly.
        assert reporter.offer(
            stage="eval", current=10, total=10, unit="steps", message=None, metrics={"acc": 0.95}, overall=None
        )
        _wait_for_json(
            mailbox, lambda d: d["activity"]["stage"] == "eval" and d["activity"]["current"] == 10, timeout=1.0
        )
        assert calls == 3
    finally:
        assert reporter.close(timeout=1.0) is True


def test_wire_v3_shared_conformance_vectors() -> None:
    """Verify exact accept/reject parity between sdk_candidate._wire_v3 and app.progress.reader."""
    wire, _ = _load_candidate_modules()

    def _base(**overrides):
        doc = {
            "protocol_version": 3,
            "update_id": "a" * 32,
            "activity": {"stage": "train", "current": 1, "total": 10, "unit": "steps", "message": "ok"},
            "overall": None,
            "metrics": {"loss": 0.5, "step": 1},
            "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
        }
        doc.update(overrides)
        return doc

    valid_vectors = [
        ("base", _base()),
        (
            "overall_and_local_seq_zero",
            _base(
                overall={"current": 0, "total": 4, "unit": "epochs", "label": "outer"},
                local_seq=0,
            ),
        ),
        ("local_seq_max", _base(local_seq=999_999_999)),
        ("metrics_empty", _base(metrics={})),
        ("metrics_32", _base(metrics={f"m{i}": i for i in range(32)})),
    ]
    for label, vec in valid_vectors:
        sdk_out = wire.validate_payload_v3(vec)
        app_out = reader_validate_payload_v3(vec)
        assert sdk_out == app_out, f"parity mismatch on valid vector {label!r}"

    bad_missing = _base()
    del bad_missing["metrics"]

    bad_extra = _base(extra=1)
    bad_act_bool = _base(activity={"stage": "train", "current": True, "total": 10, "unit": "steps", "message": None})
    bad_seq_bool = _base(local_seq=True)
    bad_metric_bool = _base(metrics={"flag": True})
    bad_proto_bool = _base(protocol_version=True)
    bad_nan = _base(metrics={"loss": float("nan")})
    bad_inf = _base(metrics={"loss": float("inf")})
    bad_over_32 = _base(metrics={f"m{i}": i for i in range(33)})
    bad_over_8k = _base(
        activity={"stage": "s" * 64, "current": 1, "total": 2, "unit": "u" * 32, "message": "é" * 512},
        metrics={f"metric_{'x' * 50}_{i:02d}": 1.1234567890123456 for i in range(32)},
    )
    bad_gt = _base(activity={"stage": "train", "current": 11, "total": 10, "unit": "steps", "message": None})
    bad_seq_neg = _base(local_seq=-1)
    bad_seq_stride = _base(local_seq=1_000_000_000)
    bad_cur_neg = _base(activity={"stage": "train", "current": -1, "total": 10, "unit": "steps", "message": None})
    bad_tot_neg = _base(activity={"stage": "train", "current": 0, "total": -1, "unit": "steps", "message": None})

    invalid_vectors = [
        ("missing_metrics", bad_missing),
        ("extra_field", bad_extra),
        ("bool_current", bad_act_bool),
        ("bool_local_seq", bad_seq_bool),
        ("bool_metric", bad_metric_bool),
        ("bool_protocol_version", bad_proto_bool),
        ("nan_metric", bad_nan),
        ("inf_metric", bad_inf),
        ("over_32_metrics", bad_over_32),
        ("current_gt_total", bad_gt),
        ("local_seq_negative", bad_seq_neg),
        ("local_seq_stride", bad_seq_stride),
        ("negative_current", bad_cur_neg),
        ("negative_total", bad_tot_neg),
    ]
    # Also confirm >8 KiB rejection when encoded payload exceeds 8192 bytes (using valid-length message + metrics).
    # Note: 32 * ~75B + 1024B < 8192B normally, so verify the byte limit check directly with a tiny valid dict > 8192B
    # or multi-byte UTF-8 check: if bad_over_8k fits under 8192, test via monkeypatched limit or check encoding length.
    if len(wire.encode_json_v3(bad_over_8k, max_bytes=16384)) > 8192:
        invalid_vectors.append(("over_8k", bad_over_8k))
    else:
        import qqtools.plugins.qexp.app.progress.reader as reader_mod

        orig_sdk, orig_app = wire.MAX_PAYLOAD_V3_BYTES, reader_mod.MAX_PAYLOAD_V3_BYTES
        wire.MAX_PAYLOAD_V3_BYTES = reader_mod.MAX_PAYLOAD_V3_BYTES = 200
        try:
            with pytest.raises(ValueError):
                wire.validate_payload_v3(_base())
            with pytest.raises((ValidationError, ValueError)):
                reader_validate_payload_v3(_base())
        finally:
            wire.MAX_PAYLOAD_V3_BYTES, reader_mod.MAX_PAYLOAD_V3_BYTES = orig_sdk, orig_app

    for label, vec in invalid_vectors:
        with pytest.raises(ValueError, match="."):
            wire.validate_payload_v3(vec)
        with pytest.raises((ValidationError, ValueError)):
            reader_validate_payload_v3(vec)


def test_invalid_fast_path_update_returns_false_and_preserves_valid_coalesced_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-2: Invalid fast-path offer (e.g. Counter(current=-1)) returns False and preserves prior valid slot."""
    _, progress = _load_candidate_modules()
    mailbox = tmp_path / "fast_slot_invalid.v3.json"
    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(mailbox))
    monkeypatch.setenv("QEXP_PROGRESS_INTERVAL_SECONDS", "1")
    for k in ("RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(k, raising=False)

    # First frame writes immediately and establishes _last_stage="train" + _next_due.
    assert progress.update(stage="train", current=1, total=100, unit="step") is True
    _wait_for_json(mailbox, lambda d: d["activity"]["current"] == 1)

    capture_calls = [0]
    orig_capture = progress.capture_metrics

    def _counting_capture(*args: object, **kwargs: object):
        capture_calls[0] += 1
        return orig_capture(*args, **kwargs)

    monkeypatch.setattr(progress, "capture_metrics", _counting_capture)

    # Valid throttled update goes into _fast_slot without invoking capture_metrics.
    assert (
        progress.update(
            stage="train",
            current=42,
            total=100,
            unit="step",
            metrics={"loss": 0.42},
            overall=progress.Counter(current=2, total=5, unit="epoch"),
        )
        is True
    )
    assert capture_calls[0] == 0

    # Invalid throttled update MUST return False and MUST NOT overwrite or discard the valid slot!
    assert (
        progress.update(
            stage="train",
            current=43,
            total=100,
            unit="step",
            overall=progress.Counter(current=-1, total=5, unit="epoch"),
        )
        is False
    )
    assert capture_calls[0] == 0

    # When the interval elapses, the prior valid report (current=42, overall=2/5) is preserved and flushed!
    flushed = _wait_for_json(mailbox, lambda d: d["activity"]["current"] == 42, timeout=2.0)
    assert flushed["metrics"]["loss"] == 0.42
    assert flushed["overall"]["current"] == 2 and flushed["overall"]["total"] == 5
    assert progress.flush(timeout=1.0) is True
