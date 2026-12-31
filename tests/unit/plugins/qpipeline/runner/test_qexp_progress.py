"""Pure adapter/TTY tests; no training, GPU, or external services required."""

from types import MappingProxyType, SimpleNamespace

import pytest

from qqtools.plugins.qpipeline.integrations import qexp_progress
from qqtools.plugins.qpipeline.runner.contracts import (
    EpochCommittedFact,
    EpochStartedFact,
    EvaluationBatchCommittedFact,
    EvaluationCommittedFact,
    EvaluationStartedFact,
    TrainBoundaryCommittedFact,
)
from qqtools.plugins.qpipeline.runner.observation_plugins import ObservationContext
from qqtools.plugins.qpipeline.runner.runner_utils import render_mode
from qqtools.plugins.qpipeline.runner.runner_utils.evaluation import EvaluationResult
from qqtools.plugins.qpipeline.types import Stage
from qqtools.qexp import progress as progress_api


class Sink:
    def __init__(self):
        self.updates = []
        self.closed = False

    def offer(self, **payload):
        parts = payload.pop("message_parts")
        renderer = payload.pop("render_message")
        payload["message"] = renderer(parts)
        self.updates.append(payload)
        return True

    def close(self):
        self.closed = True


@pytest.mark.parametrize("mode", [None, "auto"])
@pytest.mark.parametrize("rich,tqdm", [(True, True), (True, False), (False, True), (False, False)])
def test_non_tty_auto_never_uses_live_rendering(mode, rich, tqdm):
    assert render_mode.resolve_render_mode(mode, rich, tqdm, is_terminal=False)[0] == "plain"


@pytest.mark.parametrize(
    "mode,rich,tqdm,expected",
    [
        ("rich", True, True, "rich"),
        ("rich", False, True, "tqdm"),
        ("tqdm", True, True, "tqdm"),
        ("plain", True, True, "plain"),
    ],
)
def test_explicit_renderer_preserves_dependency_fallbacks(mode, rich, tqdm, expected):
    assert render_mode.resolve_render_mode(mode, rich, tqdm, is_terminal=False)[0] == expected


def test_actual_streams_are_probed_independently(monkeypatch):
    monkeypatch.setattr(render_mode.sys, "stdout", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(render_mode.sys, "stderr", SimpleNamespace(isatty=lambda: True))
    assert render_mode.resolve_render_mode("auto", True, True)[0] == "tqdm"
    monkeypatch.setattr(render_mode.sys, "stderr", object())
    assert render_mode.resolve_render_mode("auto", True, True)[0] == "plain"


def test_broken_isatty_is_noninteractive(monkeypatch):
    def broken():
        raise OSError("closed")

    monkeypatch.setattr(render_mode.sys, "stdout", SimpleNamespace(isatty=broken))
    monkeypatch.setattr(render_mode.sys, "stderr", SimpleNamespace(isatty=broken))
    assert render_mode.resolve_render_mode("auto", True, True)[0] == "plain"


def _observer(monkeypatch, *, rank=0, max_steps=15000, max_epochs=10, detail="1"):
    monkeypatch.setenv("QEXP_PROGRESS_PATH", "/unused")
    if detail is None:
        monkeypatch.delenv("QEXP_PROGRESS_DETAIL", raising=False)
    else:
        monkeypatch.setenv("QEXP_PROGRESS_DETAIL", detail)
    return qexp_progress.qexp_progress_factory(
        ObservationContext(rank=rank, max_steps=max_steps, max_epochs=max_epochs)
    )


def test_adapter_absent_without_live_progress_opt_in(monkeypatch):
    # Explicit "0" opts out of Push writes; unset QEXP_PROGRESS_DETAIL retains L1 older-runner Push compatibility.
    assert _observer(monkeypatch, rank=0, detail="0") is None
    assert _observer(monkeypatch, rank=0, detail=None) is not None


@pytest.mark.parametrize("rank", [1, 2, 7])
def test_nonzero_rank_does_not_create_plugin(monkeypatch, rank):
    assert _observer(monkeypatch, rank=rank) is None


def test_adapter_absent_outside_qexp(monkeypatch):
    monkeypatch.delenv("QEXP_PROGRESS_PATH", raising=False)
    assert qexp_progress.qexp_progress_factory(ObservationContext(rank=0, max_steps=10, max_epochs=2)) is None


def test_fact_adapter_preserves_training_and_loader_local_evaluation(monkeypatch):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch)
    callbacks = dict(observer.subscriptions)
    assert "progress_tick" not in callbacks
    assert "table_update" not in callbacks

    callbacks["epoch_started"](EpochStartedFact(global_step=7300, epoch=3, total_batches=100, max_epochs=10))
    assert sink.updates[-1] == dict(
        stage="train",
        current=7300,
        total=15000,
        unit="step",
        message="Epoch 4/10",
        overall=progress_api.Counter(current=7300, total=15000, unit="step", label="Training"),
    )
    callbacks["train_boundary"](
        TrainBoundaryCommittedFact(
            global_step=7340,
            epoch=3,
            batch_index=39,
            total_batches=100,
            did_optimizer_step=True,
            batch_metrics={},
            lr=None,
        )
    )
    assert sink.updates[-1]["message"] == "Epoch 4/10 · Batch 40/100"
    callbacks["evaluation_started"](
        EvaluationStartedFact(
            epoch=3,
            global_step=7340,
            total_batches=20,
            evaluation_stage="val",
            loader_name="Dataset B",
            loader_index=1,
            model_variant="standard",
        )
    )
    assert sink.updates[-1] == dict(
        stage="validation",
        current=0,
        total=20,
        unit="batch",
        message="Dataset B · Standard · Epoch 4/10",
        overall=progress_api.Counter(current=7340, total=15000, unit="step", label="Training"),
    )
    callbacks["evaluation_batch_committed"](
        EvaluationBatchCommittedFact(stage=Stage.VAL, epoch=3, global_step=7340, batch_index=9, total_batches=20)
    )
    assert sink.updates[-1]["current"] == 10
    assert sink.updates[-1]["message"] == "Dataset B · Standard · Epoch 4/10"

    callbacks["evaluation_started"](
        EvaluationStartedFact(
            epoch=3,
            global_step=7340,
            total_batches=2,
            evaluation_stage="test",
            loader_name=None,
            loader_index=1,
            model_variant="ema",
        )
    )
    assert sink.updates[-1]["message"] == "Loader 2 · EMA · Epoch 4/10"
    callbacks["evaluation_batch_committed"](
        EvaluationBatchCommittedFact(stage=Stage.TEST, epoch=3, global_step=7340, batch_index=1, total_batches=2)
    )
    assert sink.updates[-1]["stage"] == "test"
    assert sink.updates[-1]["current"] == 2
    callbacks["evaluation_committed"](
        EvaluationCommittedFact(
            epoch=3,
            global_step=7340,
            evaluation=EvaluationResult(models=()),
            is_best=False,
            previous_best=None,
            lr=None,
        )
    )
    assert sink.updates[-1]["stage"] == "train"
    assert sink.updates[-1]["message"] == "Epoch 4/10 · Batch 40/100"
    callbacks["epoch_committed"](
        EpochCommittedFact(completed_epoch=3, next_epoch=4, global_step=7340, epoch_metrics={})
    )
    assert sink.updates[-1]["message"] == "Epoch 4/10 completed"


def test_selected_adapter_emits_only_already_computed_cpu_metrics(monkeypatch):
    monkeypatch.setenv("QEXP_PROGRESS_DETAIL", "1")
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch)
    callbacks = dict(observer.subscriptions)
    assert "progress_tick" not in callbacks
    callbacks["train_boundary"](
        TrainBoundaryCommittedFact(
            global_step=2,
            epoch=0,
            batch_index=1,
            total_batches=10,
            did_optimizer_step=True,
            batch_metrics=MappingProxyType({"loss": 0.25}),
            lr=0.001,
        )
    )
    assert sink.updates[-1]["metrics"] == {"loss": 0.25, "lr": 0.001}
    assert sink.updates[-1]["_metrics_source_count"] == 2
    assert sink.updates[-1]["current"] == 2


def test_selected_adapter_preserves_bounded_source_omission_count(monkeypatch):
    monkeypatch.setenv("QEXP_PROGRESS_DETAIL", "1")
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch)
    metrics = MappingProxyType({f"metric_{index}": index for index in range(33)})
    dict(observer.subscriptions)["train_boundary"](
        TrainBoundaryCommittedFact(
            global_step=2,
            epoch=0,
            batch_index=1,
            total_batches=10,
            did_optimizer_step=True,
            batch_metrics=metrics,
            lr=None,
        )
    )
    assert len(sink.updates[-1]["metrics"]) == 32
    assert sink.updates[-1]["_metrics_source_count"] == 33


def test_empty_evaluation_and_unmatched_start_fallback(monkeypatch):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch, max_steps=20, max_epochs=4)
    callbacks = dict(observer.subscriptions)
    callbacks["evaluation_started"](
        EvaluationStartedFact(
            epoch=1,
            global_step=5,
            total_batches=0,
            evaluation_stage="test",
            loader_name=None,
            loader_index=None,
            model_variant="ema",
        )
    )
    assert sink.updates[-1] == dict(
        stage="test",
        current=None,
        total=None,
        unit="batch",
        message="EMA · Epoch 2/4",
        overall=progress_api.Counter(current=5, total=20, unit="step", label="Training"),
    )
    callbacks["evaluation_batch_committed"](
        EvaluationBatchCommittedFact(stage=Stage.VAL, epoch=1, global_step=5, batch_index=2, total_batches=5)
    )
    assert sink.updates[-1] == dict(stage="validation", current=3, total=5, unit="batch", message=None, overall=None)


@pytest.mark.parametrize("batch_index,total_batches", [(-1, 5), (5, 5), (0, 0)])
def test_invalid_counts_do_not_claim_batch_completion(monkeypatch, batch_index, total_batches):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch)
    dict(observer.subscriptions)["evaluation_batch_committed"](
        EvaluationBatchCommittedFact(
            stage=Stage.VAL, epoch=0, global_step=0, batch_index=batch_index, total_batches=total_batches
        )
    )
    assert sink.updates[-1]["current"] is None


@pytest.mark.parametrize("max_steps", [0, -1, True, 4, 2**63])
def test_overall_unknown_limits_do_not_reject_activity(monkeypatch, max_steps):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch, max_steps=max_steps)
    observer.on_epoch_start(EpochStartedFact(global_step=5, epoch=0, total_batches=10, max_epochs=2))
    offer = sink.updates[-1]
    assert offer["total"] is None
    assert offer["overall"] == progress_api.Counter(current=5, unit="step", label="Training")
    assert progress_api.validate_update(**offer) == ()


def test_overall_unknown_limits_without_max_steps_or_max_epochs(monkeypatch):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch, max_steps=None, max_epochs=None)
    observer.on_epoch_start(EpochStartedFact(global_step=5, epoch=0, total_batches=10, max_epochs=None))
    offer = sink.updates[-1]
    assert offer["total"] is None
    assert offer["overall"] == progress_api.Counter(current=5, unit="step", label="Training")
    assert progress_api.validate_update(**offer) == ()


def test_epoch_mode_estimates_global_overall_across_train_eval_and_epoch_end(monkeypatch):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch, max_steps=None, max_epochs=4)
    callbacks = dict(observer.subscriptions)

    callbacks["epoch_started"](EpochStartedFact(global_step=0, epoch=0, total_batches=10, max_epochs=4))
    assert sink.updates[-1]["overall"] == progress_api.Counter(current=0, total=40, unit="batch", label="Training")
    assert progress_api.validate_update(**sink.updates[-1]) == ()

    callbacks["train_boundary"](
        TrainBoundaryCommittedFact(
            global_step=5,
            epoch=0,
            batch_index=4,
            total_batches=10,
            did_optimizer_step=True,
            batch_metrics={},
            lr=None,
        )
    )
    assert sink.updates[-1]["overall"] == progress_api.Counter(current=5, total=40, unit="batch", label="Training")

    callbacks["evaluation_started"](
        EvaluationStartedFact(
            epoch=0,
            global_step=5,
            total_batches=4,
            evaluation_stage="val",
            loader_name="val",
            loader_index=0,
            model_variant="standard",
        )
    )
    assert sink.updates[-1]["overall"] == progress_api.Counter(current=5, total=40, unit="batch", label="Training")
    callbacks["evaluation_batch_committed"](
        EvaluationBatchCommittedFact(stage=Stage.VAL, epoch=0, global_step=5, batch_index=1, total_batches=4)
    )
    assert sink.updates[-1]["overall"] == progress_api.Counter(current=5, total=40, unit="batch", label="Training")

    callbacks["epoch_committed"](EpochCommittedFact(completed_epoch=0, next_epoch=1, global_step=10, epoch_metrics={}))
    assert sink.updates[-1]["overall"] == progress_api.Counter(current=10, total=40, unit="batch", label="Training")

    callbacks["epoch_started"](EpochStartedFact(global_step=30, epoch=3, total_batches=10, max_epochs=4))
    callbacks["epoch_committed"](EpochCommittedFact(completed_epoch=3, next_epoch=4, global_step=40, epoch_metrics={}))
    assert sink.updates[-1]["overall"] == progress_api.Counter(current=40, total=40, unit="batch", label="Training")

    # Huge max_epochs * total_batches falls back cleanly to epoch unit without int64 overflow.
    huge_epochs = 2**62
    overflow_obs = _observer(monkeypatch, max_steps=None, max_epochs=huge_epochs)
    overflow_obs.on_epoch_start(EpochStartedFact(global_step=0, epoch=1, total_batches=10, max_epochs=huge_epochs))
    assert sink.updates[-1]["overall"] == progress_api.Counter(
        current=1, total=huge_epochs, unit="epoch", label="Training"
    )
    assert progress_api.validate_update(**sink.updates[-1]) == ()


def test_plain_progress_emits_epoch_and_step_parsable_by_pull_log():
    from qqtools.plugins.qexp.app.progress.pull_log import parse_progress_from_log_text
    from qqtools.plugins.qpipeline.runner.contracts import ProgressTickFact
    from qqtools.plugins.qpipeline.runner.runner_utils.progress import PlainProgress

    messages: list[str] = []
    logger = SimpleNamespace(info=messages.append)

    # EPOCH mode plain log includes 1-based Epoch X/Y and Batch cur/tot.
    epoch_plain = PlainProgress(logger)
    epoch_plain.on_epoch_start(EpochStartedFact(global_step=0, epoch=1, total_batches=10, max_epochs=5))
    epoch_plain.on_table_update(
        ProgressTickFact(
            stage=Stage.TRAIN,
            epoch=1,
            global_step=14,
            batch_index=3,
            total_batches=10,
            batch_metrics={"loss": 0.25},
            average_metrics={},
            lr=0.001,
        )
    )
    assert messages[-1].startswith("[Train] Epoch 2/5 Batch 4/10 ")
    parsed_epoch = parse_progress_from_log_text(
        f"[2026-12-22T08:00:00Z] {messages[-1]}\n",
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
    )
    assert parsed_epoch is not None
    assert parsed_epoch["progress"]["overall"] == {
        "current": 14,
        "total": 50,
        "unit": "batch",
        "label": "Training",
    }

    # STEP mode plain log includes Step cur/tot and parses into step-unit overall.
    step_plain = PlainProgress(logger)
    step_plain.on_epoch_start(
        EpochStartedFact(global_step=40, epoch=2, total_batches=10, max_epochs=None, max_steps=200)
    )
    step_plain.on_table_update(
        ProgressTickFact(
            stage=Stage.TRAIN,
            epoch=2,
            global_step=45,
            batch_index=4,
            total_batches=10,
            batch_metrics={"loss": 0.12},
            average_metrics={},
            lr=0.0005,
        )
    )
    assert messages[-1].startswith("[Train] Epoch 3 Batch 5/10 Step 45/200 ")
    parsed_step = parse_progress_from_log_text(
        f"[2026-12-22T08:00:00Z] {messages[-1]}\n",
        task_id="0123456789ab",
        attempt_id="0123456789ab-attempt-1",
        attempt_number=1,
        machine_name="gpu-01",
    )
    assert parsed_step is not None
    assert parsed_step["progress"]["overall"] == {
        "current": 45,
        "total": 200,
        "unit": "step",
        "label": "Training",
    }


def test_plain_progress_and_tracker_eval_lifecycle_use_evaluation_stage():
    from qqtools.plugins.qpipeline.runner.contracts import EvaluationCommittedFact, EvaluationStartedFact
    from qqtools.plugins.qpipeline.runner.runner_utils.evaluation import EvaluationResult
    from qqtools.plugins.qpipeline.runner.runner_utils.progress import PlainProgress, ProgressTracker

    logger = SimpleNamespace(info=lambda *a, **kw: None, warning=lambda *a, **kw: None)
    plain = PlainProgress(logger)
    start_fact = EvaluationStartedFact(epoch=0, global_step=1, total_batches=3, evaluation_stage="val")
    plain.on_eval_start(start_fact)
    assert plain.current_stage == "val"

    end_fact = EvaluationCommittedFact(
        epoch=0,
        global_step=1,
        evaluation=EvaluationResult(models=()),
        is_best=False,
        previous_best=None,
        lr=None,
    )
    plain.on_eval_end(end_fact)
    assert plain.current_stage == "train"

    tracker = ProgressTracker(logger, print_freq=10, render_type="plain", rank=0)
    tracker.on_eval_start(start_fact)
    assert tracker.strategy.current_stage == "val"

    # ProgressTracker must not silently swallow strategy errors (ObserverBindings owns best-effort isolation).
    tracker.strategy = SimpleNamespace(
        on_eval_start=lambda _ctx: (_ for _ in ()).throw(RuntimeError("strategy boom")),
        on_eval_end=lambda _ctx: (_ for _ in ()).throw(RuntimeError("strategy end boom")),
    )
    with pytest.raises(RuntimeError, match="strategy boom"):
        tracker.on_eval_start(start_fact)
    with pytest.raises(RuntimeError, match="strategy end boom"):
        tracker.on_eval_end(end_fact)


def test_evaluation_carries_committed_step_but_new_run_does_not(monkeypatch):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch, max_steps=10)
    observer.on_epoch_start(EpochStartedFact(global_step=5, epoch=0, total_batches=10, max_epochs=2))
    start = EvaluationStartedFact(
        epoch=0,
        global_step=None,
        total_batches=4,
        evaluation_stage="val",
        loader_name=None,
        loader_index=0,
        model_variant="standard",
    )
    observer.on_evaluation_started(start)
    assert sink.updates[-1]["overall"].current == 5
    observer.on_evaluation_batch_committed(
        EvaluationBatchCommittedFact(stage=Stage.VAL, epoch=0, global_step=99, batch_index=1, total_batches=4)
    )
    assert sink.updates[-1]["current"] == 2
    assert sink.updates[-1]["overall"].current == 5
    fresh = _observer(monkeypatch, max_steps=10)
    fresh.on_evaluation_started(start)
    assert sink.updates[-1]["overall"] is None


def test_epoch_ordinal_is_message_not_completed_epoch_counter(monkeypatch):
    sink = Sink()
    monkeypatch.setattr(progress_api, "_offer_managed_progress", sink.offer)
    observer = _observer(monkeypatch, max_steps=10)
    observer.on_epoch_start(EpochStartedFact(global_step=0, epoch=0, total_batches=10, max_epochs=2))
    assert sink.updates[-1]["overall"].current == 0
    assert "Epoch 1" in sink.updates[-1]["message"]
    assert sink.updates[-1]["overall"].unit == "step"
