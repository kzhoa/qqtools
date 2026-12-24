"""Regression tests for Round-2 CLI/Control-Plane Audit findings #33 and #34."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from qqtools.plugins.qexp import kernel, projections
from qqtools.plugins.qexp.app.notifications import delivery, models
from qqtools.plugins.qexp.app.progress.pull_log import parse_progress_from_log_text
from qqtools.plugins.qpipeline.runner.eval_runner import evaluate_runner
from qqtools.plugins.qpipeline.types import Stage


class _FakeNotifier:
    name = "feishu"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def send(self, event: Any, config: Any, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append({"event": event, "config": config})
        return {"ok": True}


class _FakeReader:
    def __init__(self, group: Any) -> None:
        self._group = group

    def read_group(self, _name: kernel.GroupName) -> Any:
        return self._group


class _FakeQueryStore:
    def __init__(self, counts: dict[str, int], *, verified: bool = True) -> None:
        self._counts = counts
        self._state = projections.CoverageState.VERIFIED if verified else projections.CoverageState.UNVERIFIED

    def dashboard_summary(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            coverage=SimpleNamespace(state=self._state),
            phase_counts=self._counts,
            recent_failed_sample=(SimpleNamespace(task_id="task-f", name="bad-job"),),
        )


def _make_group(next_seq: int) -> Any:
    return SimpleNamespace(
        name=kernel.GroupName("grp-cleanup"),
        pending_submission=None,
        next_seq=next_seq,
        member_intervals_hot=(SimpleNamespace(seq_start=1, op_id=kernel.OperationId("op-origin")),),
        intervals_root=None,
    )


def _make_terminal_event(task_id: str, phase: str = "succeeded") -> models.TaskLifecycleEvent:
    return models.TaskLifecycleEvent(
        task_id=task_id,
        attempt_id=f"{task_id}-att-1",
        phase=phase,
        finished_at="2026-12-24T05:00:00Z",
        project_id="proj-1",
        project="/tmp/proj-1",
        group_name="grp-cleanup",
        task_name="job",
    )


def test_r2_33_group_settlement_continues_after_member_cleanup(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    rt = tmp_path / "runtime"
    (shared / "notifications").mkdir(parents=True)
    rt.mkdir(parents=True)

    # Group has next_seq=3 (2 lifetime tasks submitted), 1 earlier terminal member was cleaned,
    # and the newly appended task finished as succeeded (1 retained terminal member).
    ev_seq3 = _make_terminal_event("task-0002", phase="succeeded")
    settled_seq3 = delivery._group_settled(
        delivery._layout(shared),
        ev_seq3,
        "proj-1",
        "grp-cleanup",
        _FakeReader(_make_group(next_seq=3)),  # type: ignore[arg-type]
        _FakeQueryStore({"succeeded": 1}),  # type: ignore[arg-type]
        "gpu-01",
    )
    assert isinstance(settled_seq3, models.GroupSettlementEvent)
    assert settled_seq3.settlement_seq == 3
    assert settled_seq3.total_tasks == 1
    assert settled_seq3.succeeded_count == 1
    assert settled_seq3.failed_count == 0
    assert settled_seq3.cancelled_count == 0

    # Append another task that fails (next_seq=4, 1 cleaned, 2 retained: 1 succeeded + 1 failed).
    ev_seq4 = _make_terminal_event("task-0003", phase="failed")
    settled_seq4 = delivery._group_settled(
        delivery._layout(shared),
        ev_seq4,
        "proj-1",
        "grp-cleanup",
        _FakeReader(_make_group(next_seq=4)),  # type: ignore[arg-type]
        _FakeQueryStore({"succeeded": 1, "failed": 1}),  # type: ignore[arg-type]
        "gpu-01",
    )
    assert isinstance(settled_seq4, models.GroupSettlementEvent)
    assert settled_seq4.settlement_seq == 4
    assert settled_seq4.total_tasks == 2
    assert settled_seq4.succeeded_count == 1
    assert settled_seq4.failed_count == 1


def test_r2_33_group_settlement_fail_closed_on_active_empty_or_unverified(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    (shared / "notifications").mkdir(parents=True)
    layout = delivery._layout(shared)
    ev = _make_terminal_event("task-0002", phase="succeeded")
    reader = _FakeReader(_make_group(next_seq=4))

    # Non-terminal retained member blocks settlement.
    assert (
        delivery._group_settled(
            layout,
            ev,
            "proj-1",
            "grp-cleanup",
            reader,  # type: ignore[arg-type]
            _FakeQueryStore({"succeeded": 1, "queued": 1}),  # type: ignore[arg-type]
            "gpu-01",
        )
        is None
    )

    # All members cleaned (empty retained cohort) blocks settlement.
    assert (
        delivery._group_settled(
            layout,
            ev,
            "proj-1",
            "grp-cleanup",
            reader,  # type: ignore[arg-type]
            _FakeQueryStore({}),  # type: ignore[arg-type]
            "gpu-01",
        )
        is None
    )

    # Unverified coverage fails closed.
    assert (
        delivery._group_settled(
            layout,
            ev,
            "proj-1",
            "grp-cleanup",
            reader,  # type: ignore[arg-type]
            _FakeQueryStore({"succeeded": 1}, verified=False),  # type: ignore[arg-type]
            "gpu-01",
        )
        is None
    )

    # Retained count exceeding lifetime submitted count (next_seq - 1) fails closed.
    assert (
        delivery._group_settled(
            layout,
            ev,
            "proj-1",
            "grp-cleanup",
            reader,  # type: ignore[arg-type]
            _FakeQueryStore({"succeeded": 4}),  # type: ignore[arg-type]
            "gpu-01",
        )
        is None
    )


def _run_eval_runner_and_capture(stage: Stage | None = None) -> list[str]:
    messages: list[str] = []
    logger = SimpleNamespace(info=messages.append, warning=messages.append, error=messages.append)
    task = SimpleNamespace(
        has_implemented=lambda _name: False,
        pre_batch_forward=lambda b: b,
        batch_forward=lambda model, b: model(b[0]),
        post_batch_forward=lambda out, _b: out,
        batch_metric=lambda _out, _b: {"loss": 0.1},
        post_metrics_to_value=lambda result, stage=None: float(result.get("loss", 0.0)),
    )
    args = SimpleNamespace(device=torch.device("cpu"), rank=0, distributed=False, print_freq=1)
    loader = DataLoader(TensorDataset(torch.zeros(3, 2)), batch_size=1)
    model = torch.nn.Linear(2, 1)
    kwargs: dict[str, Any] = {"args": args, "logger": logger}
    if stage is not None:
        kwargs["stage"] = stage
    evaluate_runner(model, task, loader, **kwargs)  # type: ignore[arg-type]
    return messages


def test_r2_34_part_a_eval_runner_emits_explicit_stage_for_pull_log() -> None:
    test_msgs = _run_eval_runner_and_capture()
    test_log = "\n".join(f"[2026-12-24T05:00:00Z] {m}" for m in test_msgs)
    parsed_test = parse_progress_from_log_text(
        test_log,
        task_id="t0123456789a",
        attempt_id="att-1",
        attempt_number=1,
        machine_name="gpu-01",
    )
    assert parsed_test is not None
    assert parsed_test["progress"]["activity"]["stage"] == "test"
    assert parsed_test["progress"]["activity"]["current"] == 3

    val_msgs = _run_eval_runner_and_capture(Stage.VAL)
    val_log = "\n".join(f"[2026-12-24T05:00:00Z] {m}" for m in val_msgs)
    parsed_val = parse_progress_from_log_text(
        val_log,
        task_id="t0123456789a",
        attempt_id="att-1",
        attempt_number=1,
        machine_name="gpu-01",
    )
    assert parsed_val is not None
    assert parsed_val["progress"]["activity"]["stage"] == "validation"
    assert parsed_val["progress"]["activity"]["current"] == 3

    # Legacy unqualified Evaluation progress still maps to validation.
    legacy_obs = parse_progress_from_log_text(
        "2026-12-24 05:00:00 Evaluation progress: 12 batches processed\n",
        task_id="t0123456789a",
        attempt_id="att-1",
        attempt_number=1,
        machine_name="gpu-01",
    )
    assert legacy_obs is not None
    assert legacy_obs["progress"]["activity"]["stage"] == "validation"
    assert legacy_obs["progress"]["activity"]["current"] == 12


def test_r2_34_part_b_early_stop_preserves_observed_counters_and_clears_validation_stage() -> None:
    log_text = "\n".join(
        [
            "2026-12-24 05:00:00 [Train] Epoch 1/5 Batch 10/50 Step 10/50 loss=1.5",
            "2026-12-24 05:01:00 [Val] Batch 5/5 val_loss=0.4",
            "2026-12-24 05:01:05 Training finished: reason=early_stop",
        ]
    )
    obs = parse_progress_from_log_text(
        log_text,
        task_id="t0123456789a",
        attempt_id="att-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=datetime(2026, 12, 24, 5, 1, 5, tzinfo=timezone.utc),
    )
    assert obs is not None
    act = obs["progress"]["activity"]
    overall = obs["progress"]["overall"]
    assert act["stage"] == "train"
    assert act["current"] == 10
    assert act["total"] == 50
    assert act["unit"] == "step"
    assert "reason=early_stop" in (act["message"] or "")
    assert overall == {"current": 10, "total": 50, "unit": "step", "label": "Training"}
    assert obs["eta_seconds"] == 0.0

    # When no Step/Epoch overall is present, early stop clears stale validation stage and does not invent totals.
    no_overall_log = "\n".join(
        [
            "2026-12-24 05:00:00 [Train] Batch 3/10 loss=1.2",
            "2026-12-24 05:01:00 Evaluation progress (val): 2 batches processed",
            "2026-12-24 05:01:05 Training finished: reason=early_stop",
        ]
    )
    obs_no_overall = parse_progress_from_log_text(
        no_overall_log,
        task_id="t0123456789a",
        attempt_id="att-1",
        attempt_number=1,
        machine_name="gpu-01",
        default_timestamp=datetime(2026, 12, 24, 5, 1, 5, tzinfo=timezone.utc),
    )
    assert obs_no_overall is not None
    assert obs_no_overall["progress"]["activity"]["stage"] == "train"
    assert obs_no_overall["progress"]["overall"] is None
    assert obs_no_overall["eta_seconds"] == 0.0
