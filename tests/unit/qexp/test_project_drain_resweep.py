"""Unit tests for _drain_local error-sweep convergence on shifting directory cursors."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from qqtools.plugins.qexp import project_drain
from qqtools.plugins.qexp.agent.bindings import ProjectBinding


def test_drain_local_resweeps_after_progress_until_zero_retirements(tmp_path, monkeypatch) -> None:
    binding = ProjectBinding.from_canonical_paths("proj-1", tmp_path / "shared" / ".qexp", "gpu-1", enabled=False)
    runtime = SimpleNamespace(root=tmp_path / "runtime", project_paths=lambda _pid: {"root": tmp_path / "proj"})
    monkeypatch.setattr(project_drain, "_select_binding", lambda _rt, _root: (1, binding))
    monkeypatch.setattr(
        project_drain,
        "local_state",
        lambda _rt, _b: {"state": "draining", "inspection_complete": True, "counts": {}, "examples": {}},
    )

    # Simulate:
    # 1. Initial pass hits corrupt entry and retires 1 -> triggers sweep 1.
    # 2. Sweep 1 finishes with 2 retired (simulating tmpfs skipping entries) -> triggers sweep 2.
    # 3. Sweep 2 finishes with 1 retired -> triggers sweep 3.
    # 4. Sweep 3 finishes with 0 retired -> terminates cleanly with deduplicated error.
    passes = iter(
        [
            {"examined": 2, "retired": 1, "remaining": "known", "errors": ["Evidence corrupt.json: bad json"]},
            {"examined": 3, "retired": 2, "remaining": "known", "errors": ["Evidence corrupt.json: bad json"]},
            {"examined": 2, "retired": 1, "remaining": "known", "errors": ["Evidence corrupt.json: bad json"]},
            {"examined": 1, "retired": 0, "remaining": "known", "errors": ["Evidence corrupt.json: bad json"]},
        ]
    )
    sweep_starts = 0

    def fake_cleanup_pass(_rt, _b, *, registry_revision, sweep):
        nonlocal sweep_starts
        if sweep is not None:
            sweep_starts += 1
            sweep.clear()
        return next(passes)

    monkeypatch.setattr(project_drain, "cleanup_pass", fake_cleanup_pass)

    result, code = project_drain._drain_local(runtime, binding.shared_root, wait=False, deadline=1e12)
    assert code == 1
    assert sweep_starts == 3
    assert result["state"] == "unavailable"
    assert result["cleanup"]["retired"] == 4
    assert result["reason"] == "Evidence corrupt.json: bad json"
