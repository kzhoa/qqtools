"""Lightweight unit-test guard against accidental detached qexp daemon spawns.

Blocks ``activation._default_spawn_agent`` in ``tests/unit/qexp/`` with an
independent ``pytest.MonkeyPatch.context()`` so test-body ``monkeypatch.undo()``
calls cannot uninstall it. Injected ``spawn_agent=`` callbacks, explicit
test-local patches, and non-agent subprocesses remain unaffected.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from qqtools.plugins.qexp.app.commands import activation as cmd_activation


def install_unit_agent_spawn_guard(
    mp: pytest.MonkeyPatch,
    violations: list[str],
) -> None:
    """Patch ``activation._default_spawn_agent`` to record violations and fail fast."""

    def _forbidden_default_spawn_agent(paths: Any, *, instance_id: Any) -> Any:
        root_text = getattr(paths, "root", paths)
        inst_text = getattr(instance_id, "value", instance_id)
        record = (
            f"unit_test_agent_spawn_forbidden: runtime_root={root_text} instance_id={inst_text} "
            "(patch activation.ensure_local_agent_active or pass spawn_agent= in unit tests)"
        )
        violations.append(record)
        raise RuntimeError(record)

    mp.setattr(cmd_activation, "_default_spawn_agent", _forbidden_default_spawn_agent)


def _run_spawn_guard() -> Iterator[None]:
    violations: list[str] = []
    try:
        with pytest.MonkeyPatch.context() as mp:
            install_unit_agent_spawn_guard(mp, violations)
            yield
    finally:
        if violations:
            pytest.fail("Blocked real detached qexp agent spawn in unit test:\n" + "\n".join(violations))


@pytest.fixture(autouse=True)
def _forbid_real_agent_spawn_in_unit_tests() -> Iterator[None]:
    """Fail loudly if a qexp unit test falls through to ``_default_spawn_agent``."""
    yield from _run_spawn_guard()
