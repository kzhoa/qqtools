"""Integration tests for Stage 3B: end-to-end --on group CLI policy & settlement commit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.notifications import NotificationHook, notification_runtime
from qqtools.plugins.qexp.notifications.feishu import FeishuNotifier
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.terminal_commit import (
    TerminalTransition,
    commit_terminal_transition_locked,
    dispatch_terminal_results,
)
from tests.helpers.qexp.scheduling import claim_task

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def test_notify_on_group_end_to_end_terminal_commit_and_multi_machine_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    cfg2 = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, "gpu-2", tmp_path / "rt2")
    rt1 = MachineRuntime(tmp_path / "m1")
    rt2 = MachineRuntime(tmp_path / "m2")
    initialize_machine(rt1, "gpu-1")
    initialize_machine(rt2, "gpu-2")
    register_projects(rt1, [cfg.shared_root])
    register_projects(rt2, [cfg.shared_root])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QEXP_GROUP_WEBHOOK", "https://open.feishu.cn/open-apis/bot/v2/hook/group-e2e")
    for rt in (rt1, rt2):
        assert (
            main(
                [
                    "--machine-runtime-root",
                    str(rt.root),
                    "notify",
                    "setup",
                    "--webhook-env",
                    "QEXP_GROUP_WEBHOOK",
                    "--on",
                    "group",
                    "--json",
                ]
            )
            == 0
        )
        capsys.readouterr()

    project_id = rt1.resolve_project_binding(cfg.shared_root).project_id
    create_group(cfg, "e2e-sweep", workers=["gpu-1", "gpu-2"])
    t1 = submit(cfg, ["true"], name="step-1", group="e2e-sweep")
    t2 = submit(cfg, ["false"], name="step-2", group="e2e-sweep", sharing_mode="spillover")
    att1 = claim_task(cfg, t1.task_id, [0])
    att2 = claim_task(cfg2, t2.task_id, [0])
    assert att1 is not None and att2 is not None

    sent_cards: list[dict] = []

    class FakeResponse:
        status = 200

        def read(self) -> bytes:
            return b'{"code": 0}'

    def fake_urlopen(request, timeout):
        del timeout
        sent_cards.append(json.loads(request.data))
        return FakeResponse()

    hook = NotificationHook(registry={"feishu": FeishuNotifier(urlopen=fake_urlopen)})

    # Commit t1 -> succeeded (t2 still active -> 0 cards).
    t1_locked = load_task(cfg, t1.task_id)
    with authority_locks(cfg, t1_locked):
        res1 = commit_terminal_transition_locked(
            cfg,
            t1_locked,
            TerminalTransition(
                task_id=t1.task_id,
                attempt_id=att1.attempt_id,
                attempt_number=att1.attempt_number,
                fencing_token=att1.current_fencing_token,
                phase="succeeded",
                reason="completed",
                exit_code=0,
                allowed_task_phases=frozenset({"running"}),
                allowed_attempt_phases=frozenset({"claimed", "running"}),
                claim_mode="active",
            ),
        )
    with notification_runtime(rt1.root, project_id=project_id):
        dispatch_terminal_results(cfg, [res1], on_lifecycle_event=hook.handle)
    assert sent_cards == []

    # Commit t2 -> failed (Group now settled -> 1 summary card sent; duplicate dispatch on rt1 suppressed).
    t2_locked = load_task(cfg2, t2.task_id)
    with authority_locks(cfg2, t2_locked):
        res2 = commit_terminal_transition_locked(
            cfg2,
            t2_locked,
            TerminalTransition(
                task_id=t2.task_id,
                attempt_id=att2.attempt_id,
                attempt_number=att2.attempt_number,
                fencing_token=att2.current_fencing_token,
                phase="failed",
                reason="nonzero_exit",
                exit_code=1,
                allowed_task_phases=frozenset({"running"}),
                allowed_attempt_phases=frozenset({"claimed", "running"}),
                claim_mode="active",
            ),
        )
    with notification_runtime(rt2.root, project_id=project_id):
        dispatch_terminal_results(cfg2, [res2], on_lifecycle_event=hook.handle)
    with notification_runtime(rt1.root, project_id=project_id):
        dispatch_terminal_results(cfg, [res2], on_lifecycle_event=hook.handle)

    assert len(sent_cards) == 1
    card_md = sent_cards[0]["card"]["elements"][0]["content"]
    assert "- **Group**: `e2e-sweep`" in card_md
    assert "- **Total Tasks**: `2`" in card_md
    assert "- **Succeeded**: `1`" in card_md
    assert "- **Failed**: `1`" in card_md
    assert t2.task_id in card_md
    assert "step-2" in card_md
