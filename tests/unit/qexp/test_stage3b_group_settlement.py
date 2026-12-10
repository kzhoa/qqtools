"""Unit tests for Stage 3B: --on group Feishu Group settlement summaries."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine, register_projects
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.notification_policy import replace_policy
from qqtools.plugins.qexp.notifications import NotificationHook, notification_key, notification_runtime
from qqtools.plugins.qexp.notifications.base import GroupSettlementEvent
from qqtools.plugins.qexp.notifications.feishu import FeishuNotifier
from qqtools.plugins.qexp.runtime.group_namespace import read_group
from qqtools.plugins.qexp.runtime.paths import group_path
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.terminal_commit import TaskLifecycleEvent


def test_feishu_renders_group_settlement_variants() -> None:
    seen: list[dict] = []

    class FakeResponse:
        status = 200

        def read(self) -> bytes:
            return b'{"code": 0}'

    def urlopen(request, timeout):
        del timeout
        seen.append(json.loads(request.data))
        return FakeResponse()

    notifier = FeishuNotifier(urlopen=urlopen)
    base = {
        "event_type": "group_settled",
        "project_id": "proj-1",
        "project": "/tmp/proj/.qexp",
        "group_name": "sweep-a",
        "creation_operation_id": None,
        "settlement_seq": 4,
        "total_tasks": 3,
        "duration_ms": 125_000,
        "finished_at": "2026-12-10T12:02:05Z",
        "dispatching_machine_name": "gpu-1",
    }

    notifier.send(
        GroupSettlementEvent(**base, succeeded_count=3, failed_count=0, cancelled_count=0),
        webhook="https://example.invalid/hook",
        secret=None,
        timeout_seconds=5,
    )
    notifier.send(
        GroupSettlementEvent(**base, succeeded_count=2, failed_count=0, cancelled_count=1),
        webhook="https://example.invalid/hook",
        secret=None,
        timeout_seconds=5,
    )
    notifier.send(
        GroupSettlementEvent(
            **base,
            succeeded_count=1,
            failed_count=2,
            cancelled_count=0,
            failed_highlights=(("t-fail-1", "run`1"), ("t-fail-2", None)),
        ),
        webhook="https://example.invalid/hook",
        secret=None,
        timeout_seconds=5,
    )

    assert seen[0]["card"]["header"]["template"] == "green"
    assert seen[1]["card"]["header"]["template"] == "orange"
    assert seen[2]["card"]["header"]["template"] == "red"
    md = seen[2]["card"]["elements"][0]["content"]
    assert "- **Group**: `sweep-a`" in md
    assert "- **Total Tasks**: `3`" in md
    assert "- **Succeeded**: `1`" in md
    assert "- **Failed**: `2`" in md
    assert "- **Cancelled**: `0`" in md
    assert "- **Group Duration**: `2m 05s`" in md
    assert "- **Failed Tasks**:" in md
    assert "`t-fail-1` (`run\\`1`)" in md
    assert "`t-fail-2`" in md


def test_group_settlement_trigger_dedup_growth_and_lock_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    rt1 = MachineRuntime(tmp_path / "machine-1")
    rt2 = MachineRuntime(tmp_path / "machine-2")
    initialize_machine(rt1, "gpu-1")
    initialize_machine(rt2, "gpu-2")
    register_projects(rt1, [cfg.shared_root])
    register_projects(rt2, [cfg.shared_root])
    for rt in (rt1, rt2):
        replace_policy(
            rt.root,
            "global",
            0,
            {
                "enabled": True,
                "destination": {
                    "provider": "feishu",
                    "source": "env",
                    "webhook_env": "QEXP_TEST_GROUP_HOOK",
                    "signing": "unsigned",
                },
                "events": "group",
            },
        )
    monkeypatch.setenv("QEXP_TEST_GROUP_HOOK", "https://open.feishu.cn/open-apis/bot/v2/hook/secret-tok")

    project_id = rt1.resolve_project_binding(cfg.shared_root).project_id
    create_group(cfg, "cohort-a")
    ungrouped = submit(cfg, ["true"], name="solo")
    t1 = submit(cfg, ["true"], name="job-1", group="cohort-a")
    t2 = submit(cfg, ["false"], name="job-2", group="cohort-a")

    cards: list[dict] = []

    class FakeResponse:
        status = 200

        def read(self) -> bytes:
            return b'{"code": 0}'

    def fake_urlopen(request, timeout):
        del timeout
        # Verify policy.lock is NOT held during HTTP I/O on either runtime.
        policy_lock = rt1.root / "notifications" / "policy.lock"
        fd = os.open(policy_lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        cards.append(json.loads(request.data))
        return FakeResponse()

    hook = NotificationHook(registry={"feishu": FeishuNotifier(urlopen=fake_urlopen)})

    # Ungrouped terminal event is suppressed without emitting or scanning group dashboard.
    solo_loaded = load_task(cfg, ungrouped.task_id)
    solo_loaded.state["projection"] = "succeeded"
    save_task(cfg, solo_loaded)
    with notification_runtime(rt1.root, project_id=project_id):
        hook.handle(
            cfg,
            TaskLifecycleEvent(
                event_type="task_terminal",
                task_id=ungrouped.task_id,
                attempt_id="a-solo",
                attempt_number=1,
                previous_task_phase="running",
                phase="succeeded",
                reason="completed",
                exit_code=0,
                execution_machine_name="gpu-1",
                dispatching_machine_name="gpu-1",
                finished_at="2026-12-10T10:00:00Z",
                task_revision=2,
            ),
        )
    assert cards == []

    # First group task completes while t2 is still queued -> no summary yet.
    t1_loaded = load_task(cfg, t1.task_id)
    t1_loaded.state["projection"] = "succeeded"
    save_task(cfg, t1_loaded)
    ev1 = TaskLifecycleEvent(
        event_type="task_terminal",
        task_id=t1.task_id,
        attempt_id="a-1",
        attempt_number=1,
        previous_task_phase="running",
        phase="succeeded",
        reason="completed",
        exit_code=0,
        execution_machine_name="gpu-1",
        dispatching_machine_name="gpu-1",
        finished_at="2026-12-10T10:01:00Z",
        task_revision=2,
    )
    with notification_runtime(rt1.root, project_id=project_id):
        hook.handle(cfg, ev1)
    assert cards == []

    # Second task fails while pending_submission_commit is artificially active -> blocked from premature settlement.
    t2_loaded = load_task(cfg, t2.task_id)
    t2_loaded.state["projection"] = "failed"
    save_task(cfg, t2_loaded)
    raw_grp = read_group(cfg.shared_root, "cohort-a")
    raw_grp["group"]["pending_submission_commit"] = {"operation_id": "op-pending"}
    atomic_replace(group_path(cfg.shared_root, "cohort-a"), raw_grp)
    ev2 = TaskLifecycleEvent(
        event_type="task_terminal",
        task_id=t2.task_id,
        attempt_id="a-2",
        attempt_number=1,
        previous_task_phase="running",
        phase="failed",
        reason="nonzero_exit",
        exit_code=1,
        execution_machine_name="gpu-2",
        dispatching_machine_name="gpu-2",
        finished_at="2026-12-10T10:02:00Z",
        task_revision=2,
    )
    with notification_runtime(rt1.root, project_id=project_id):
        hook.handle(cfg, ev2)
    assert cards == []

    # Clear pending_submission_commit -> settles once on rt1, deduplicated on rt2.
    raw_grp["group"]["pending_submission_commit"] = None
    atomic_replace(group_path(cfg.shared_root, "cohort-a"), raw_grp)
    with notification_runtime(rt1.root, project_id=project_id):
        hook.handle(cfg, ev2)
    with notification_runtime(rt2.root, project_id=project_id):
        hook.handle(cfg, ev2)
    assert len(cards) == 1
    body = cards[0]["card"]["elements"][0]["content"]
    assert "- **Group**: `cohort-a`" in body
    assert "- **Total Tasks**: `2`" in body
    assert "- **Failed**: `1`" in body
    assert t2.task_id in body
    assert "secret-tok" not in json.dumps(cards[0])

    # Open Group grows with a 3rd task -> new cohort settles cleanly with a distinct claim key.
    t3 = submit(cfg, ["true"], name="job-3", group="cohort-a")
    t3_loaded = load_task(cfg, t3.task_id)
    t3_loaded.state["projection"] = "succeeded"
    save_task(cfg, t3_loaded)
    ev3 = TaskLifecycleEvent(
        event_type="task_terminal",
        task_id=t3.task_id,
        attempt_id="a-3",
        attempt_number=1,
        previous_task_phase="running",
        phase="succeeded",
        reason="completed",
        exit_code=0,
        execution_machine_name="gpu-1",
        dispatching_machine_name="gpu-1",
        finished_at="2026-12-10T10:03:00Z",
        task_revision=2,
    )
    with notification_runtime(rt2.root, project_id=project_id):
        hook.handle(cfg, ev3)
    assert len(cards) == 2
    assert "- **Total Tasks**: `3`" in cards[1]["card"]["elements"][0]["content"]
    assert notification_key(
        "feishu",
        GroupSettlementEvent(
            "group_settled", project_id, str(cfg.shared_root), "cohort-a", None, 3, 2, 1, 1, 0, 1, "t", "gpu-1"
        ),
    ) != notification_key(
        "feishu",
        GroupSettlementEvent(
            "group_settled", project_id, str(cfg.shared_root), "cohort-a", None, 4, 3, 2, 1, 0, 1, "t", "gpu-1"
        ),
    )
