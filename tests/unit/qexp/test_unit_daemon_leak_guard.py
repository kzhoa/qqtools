"""Fast in-process regression tests for the qexp unit-test daemon spawn guard."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app.commands import activation as cmd_activation
from qqtools.plugins.qexp.app.commands import group_ops as cmd_group_ops
from qqtools.plugins.qexp.app.commands import submission as cmd_submission
from qqtools.plugins.qexp.app.commands import task_ops as cmd_task_ops
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_agent_runtime
from qqtools.plugins.qexp.kernel import MachineName
from tests.helpers.qexp import resources as qexp_resources
from tests.unit.qexp.conftest import _run_spawn_guard, install_unit_agent_spawn_guard


def test_autouse_guard_survives_monkeypatch_undo(monkeypatch: pytest.MonkeyPatch) -> None:
    guard_fn = cmd_activation._default_spawn_agent
    assert guard_fn.__name__ == "_forbidden_default_spawn_agent"
    monkeypatch.setenv("QQTOOLS_TEMP_DUMMY_KEY", "1")
    monkeypatch.undo()
    assert cmd_activation._default_spawn_agent is guard_fn


def test_guard_blocks_all_activation_entrypoints_without_spawning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt_root = tmp_path / "rt"
    rt_root.mkdir()
    init_agent_runtime(rt_root, machine_name=MachineName("m1"), agent_mode="daemon", allow_volatile_for_test=True)

    def _forbid_popen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"subprocess.Popen must not be called: args={args!r}")

    monkeypatch.setattr(subprocess, "Popen", _forbid_popen)

    violations: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        install_unit_agent_spawn_guard(mp, violations)

        res1 = cmd_activation.ensure_local_agent_active(rt_root, allow_volatile_for_test=True)
        assert res1.outcome == "failed"
        assert len(violations) == 1

        ok2, warn2 = cmd_task_ops.invoke_post_mutation_activation(rt_root, activate=True, allow_volatile_for_test=True)
        assert ok2 is False and warn2 is not None
        assert len(violations) == 2

        ok3, warn3 = cmd_group_ops.invoke_post_mutation_activation(rt_root, activate=True, allow_volatile_for_test=True)
        assert ok3 is False and warn3 is not None
        assert len(violations) == 3

        res4 = cmd_submission.ensure_local_agent_active(rt_root, allow_volatile_for_test=True)
        assert res4.outcome == "failed"
        assert len(violations) == 4


def test_guard_teardown_fails_even_when_caller_swallows_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt_root = tmp_path / "rt"
    rt_root.mkdir()
    init_agent_runtime(rt_root, machine_name=MachineName("m1"), agent_mode="daemon", allow_volatile_for_test=True)

    guard_gen = _run_spawn_guard()
    next(guard_gen)
    monkeypatch.undo()
    ok, warn = cmd_task_ops.invoke_post_mutation_activation(rt_root, activate=True, allow_volatile_for_test=True)
    assert ok is False and warn is not None
    with pytest.raises(pytest.fail.Exception, match="unit_test_agent_spawn_forbidden"):
        next(guard_gen)


def test_injected_spawn_agent_callback_unaffected(tmp_path: Path) -> None:
    rt_root = tmp_path / "rt"
    rt_root.mkdir()
    init_agent_runtime(rt_root, machine_name=MachineName("m1"), agent_mode="daemon", allow_volatile_for_test=True)

    calls: list[Path] = []

    def _fake_spawn(paths: Any, *, instance_id: Any) -> int:
        calls.append(paths.root)
        raise ValueError("injected_spawn_sentinel")

    res = cmd_activation.ensure_local_agent_active(
        rt_root,
        allow_volatile_for_test=True,
        spawn_agent=_fake_spawn,
    )
    assert calls == [rt_root]
    assert res.outcome == "failed"
    assert "injected_spawn_sentinel" in res.detail


def test_resource_scope_rejects_relative_env_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    owned = tmp_path / "owned"
    owned.mkdir()
    monkeypatch.chdir(owned)
    assert qexp_resources._matches_runtime_scope("rt", Path(os.path.realpath(owned)), None, None) is False
