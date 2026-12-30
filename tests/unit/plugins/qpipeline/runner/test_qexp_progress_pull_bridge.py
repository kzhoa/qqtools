"""Bridge unit tests covering qpipeline torch evaluation progress visibility to qexp pull-log parsing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from qqtools.plugins.qexp.app.progress.pull_log import parse_progress_from_log_text
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.contracts import ObserverBindings
from qqtools.plugins.qpipeline.runner.eval_runner import evaluate_runner
from qqtools.plugins.qpipeline.runner.runner_utils.progress import ProgressTracker
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunningState
from qqtools.plugins.qpipeline.types import Stage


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


def test_a2_27_qpipeline_validation_progress_visible_to_pull() -> None:
    messages: list[str] = []
    logger = SimpleNamespace(info=messages.append, warning=messages.append)
    tracker = ProgressTracker(logger=logger, print_freq=2, render_type="plain", rank=0)
    hub = ObserverBindings(logger=logger)
    hub.bind("progress_tick", tracker.on_progress_tick)
    hub.bind("table_update", tracker.on_table_update)
    hub.bind("evaluation_started", tracker.on_eval_start)
    hub.bind("evaluation_committed", tracker.on_eval_end)
    hub.freeze()

    loader = DataLoader(TensorDataset(torch.zeros(5, 2)), batch_size=1)
    model = torch.nn.Linear(2, 1)
    task = SimpleNamespace(
        train_loader=loader,
        has_implemented=lambda _name: False,
        pre_batch_forward=lambda b: b,
        batch_forward=lambda m, b: m(b[0]),
        post_batch_forward=lambda out, _b: out,
        batch_metric=lambda _out, _batch: {"loss": 0.25},
        post_metrics_to_value=lambda result, stage=None: float(result.get("loss", 0.0)),
    )
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=None,
        config=RunConfig(print_freq=2, distributed=False),
        device=torch.device("cpu"),
        logger=logger,
        state=RunningState(epoch=1, global_step=12),
        observers=hub,
    )
    agent._evaluate_loader(model, loader, stage=Stage.VAL)

    val_lines = [m for m in messages if m.startswith("[Val] ")]
    # 5 batches with print_freq=2 -> batches 2, 4, and final 5.
    assert len(val_lines) == 3
    parsed = parse_progress_from_log_text(
        f"[2026-12-22T08:00:00Z] {val_lines[-1]}\n",
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
    )
    assert parsed is not None
    assert parsed["progress"]["activity"]["stage"] == "validation"
    assert parsed["progress"]["activity"]["current"] == 5
    assert parsed["progress"]["activity"]["total"] == 5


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
