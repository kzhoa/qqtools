import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import qqtools as qt
import qqtools.plugins.qpipeline.qpipeline as qpipeline_module
import qqtools.plugins.qpipeline.runner as runner_package
import qqtools.plugins.qpipeline.runner.eval_runner as eval_runner_module
import qqtools.plugins.qpipeline.runner.runner as runner_module
import qqtools.plugins.qpipeline.runner.runner_utils.progress as progress_module
from qqtools.plugins.qpipeline import Stage
from qqtools.plugins.qpipeline.entry import create_pipeline_class
from qqtools.plugins.qpipeline.qpipeline import prepare_logdir, qPipeline
from qqtools.plugins.qpipeline.runner.eval_runner import evaluate_runner, infer_runner
from qqtools.plugins.qpipeline.task.qtask import OPTIONAL_METHODS, TASK_LIFECYCLE_HOOKS, qTaskBase


def test_prepare_logdir_writes_config_yaml(tmp_path):
    args = qt.qDict(
        {
            "log_dir": str(tmp_path / "run_a"),
            "config_file": None,
            "ckp_file": None,
            "seed": 1,
        }
    )

    prepare_logdir(args)
    assert Path(args.config_file).exists()
    assert Path(args.config_file).name == "config.yaml"


def test_prepare_logdir_writes_ckp_recover_yaml(tmp_path):
    args = qt.qDict(
        {
            "log_dir": str(tmp_path / "run_b"),
            "config_file": None,
            "ckp_file": str(tmp_path / "some_ckp.pt"),
            "seed": 1,
        }
    )

    prepare_logdir(args)
    assert Path(args.config_file).exists()
    assert Path(args.config_file).name == "config_ckprecover.yaml"


def test_create_pipeline_class_injects_prepare_methods():
    def _prepare_model(_args):
        return "model"

    def _prepare_task(_args):
        return "task"

    cls = create_pipeline_class(_prepare_model, _prepare_task)
    assert cls.prepare_model(None) == "model"
    assert cls.prepare_task(None) == "task"


def test_task_lifecycle_hooks_match_optional_methods_contract():
    lifecycle_hooks_in_optional_methods = {name for name in OPTIONAL_METHODS if name in TASK_LIFECYCLE_HOOKS}
    assert lifecycle_hooks_in_optional_methods == set(TASK_LIFECYCLE_HOOKS)


def test_prepare_training_session_restores_before_binding_runtime(tmp_path):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    manager = Mock()
    state = runner_module.RunningState(batch_idx_in_epoch=1)
    path = str(tmp_path / "checkpoint.pt")
    policy = runner_module.CheckpointPolicy(1, path, False, False)
    setup = runner_module.OptimSession(qt.qDict(), optimizer, runtime_kind="bound", restore_requested=True)
    task, stopper, tracker = Mock(train_loader=[object()]), Mock(), Mock()
    device = torch.device("cpu")
    payload = {
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "scheduler_state_dict": None,
        "state": {"epoch": 0, "global_step": 0, "batch_idx_in_epoch": 1},
    }
    events = []
    manager.read_checkpoint.side_effect = lambda *a, **kw: (events.append("read"), payload)[1]
    manager.preflight_training_state.side_effect = lambda *a, **kw: events.append("preflight")
    restored_step = Mock()
    manager.restore_training_state.side_effect = lambda *a, **kw: (
        events.append("restore"),
        setattr(optimizer, "step", restored_step),
    )
    runtime = runner_module._prepare_training_session(
        config=runner_module.RunConfig(),
        logger=Mock(),
        state=state,
        task=task,
        model=model,
        device=device,
        checkpoint_manager=manager,
        checkpoint_policy=policy,
        optim_session=setup,
        ema_model=None,
        early_stopper=stopper,
        best_model_tracker=tracker,
    )
    assert events == ["read", "preflight", "restore"]
    manager.read_checkpoint.assert_called_once_with(path, map_location="cpu")
    manager.preflight_training_state.assert_called_once_with(
        payload,
        model=model,
        ema_model=None,
        expected_runtime_kind="bound",
        checkpoint_path=path,
        best_model_tracker=tracker,
        early_stopper=stopper,
        resume_mode="resume",
    )
    manager.restore_training_state.assert_called_once_with(
        payload,
        model=model,
        task=task,
        state=state,
        ema_model=None,
        device=device,
        optim_runtime=runtime,
        early_stopper=stopper,
        best_model_tracker=tracker,
        resume_mode="resume",
    )
    assert runtime.optimizer is optimizer
    runtime.step()
    restored_step.assert_called_once_with()
    assert (state.epoch, state.batch_idx_in_epoch) == (1, 0)


def test_infer_runner_without_checkpoint(base_args, tiny_task, tiny_model):
    results = infer_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        distributed=False,
    )
    assert results is not None
    assert "pred" in results
    assert results["pred"].shape[0] == len(tiny_task.test_loader.dataset)
    assert "labels" in results


def test_infer_runner_distributed_non_zero_rank_returns_none(monkeypatch, base_args, tiny_task, tiny_model):
    args = base_args.copy()
    args.distributed = False
    args.rank = 1
    args.runner.ddp_eval_dedup = False
    monkeypatch.setattr(runner_module.qt.qdist, "get_rank", lambda: 1)
    monkeypatch.setattr(
        "qqtools.plugins.qpipeline.runner.runner_utils.ddpdeduper.output_deduper._all_gather_object",
        lambda value: [value, value],
    )
    results = infer_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=args,
        distributed=True,
    )
    assert results is None


def test_infer_runner_explicit_distributed_prepares_eval_loader_when_args_false(
    monkeypatch, base_args, tiny_task, tiny_model
):
    args = base_args.copy()
    args.distributed = False
    args.runner.ddp_eval_dedup = False
    forward_calls = 0
    original_forward = tiny_task.batch_forward

    def counting_forward(model, batch_data):
        nonlocal forward_calls
        forward_calls += 1
        return original_forward(model, batch_data)

    tiny_task.batch_forward = counting_forward
    monkeypatch.setattr(
        "qqtools.plugins.qpipeline.runner.runner_utils.ddpdeduper.output_deduper._all_gather_object",
        lambda _value: [2, 1],
    )
    with pytest.raises(RuntimeError, match="DDP evaluation loader batch-count mismatch"):
        infer_runner(
            model=tiny_model,
            task=tiny_task,
            dataloader=tiny_task.test_loader,
            args=args,
            distributed=True,
        )
    assert forward_calls == 0


@pytest.mark.parametrize("initial_training", [True, False])
def test_infer_runner_restores_model_training_mode_on_success(base_args, tiny_task, tiny_model, initial_training):
    tiny_model.train(initial_training)
    training_flags_in_forward = []
    original_forward = tiny_task.batch_forward

    def recording_forward(model, batch_data):
        training_flags_in_forward.append(model.training)
        return original_forward(model, batch_data)

    tiny_task.batch_forward = recording_forward
    results = infer_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        distributed=False,
    )
    assert results is not None
    assert training_flags_in_forward
    assert all(flag is False for flag in training_flags_in_forward)
    assert tiny_model.training is initial_training


def test_infer_runner_restores_model_training_mode_on_forward_exception(base_args, tiny_task, tiny_model):
    tiny_model.train(True)
    logger = Mock()

    def failing_forward(_model, _batch_data):
        raise RuntimeError("forward boom")

    tiny_task.batch_forward = failing_forward
    with pytest.raises(RuntimeError, match="forward boom"):
        infer_runner(
            model=tiny_model,
            task=tiny_task,
            dataloader=tiny_task.test_loader,
            args=base_args,
            distributed=False,
            logger=logger,
        )
    assert tiny_model.training is True
    logger.error.assert_called_once()


def test_infer_runner_restores_model_training_mode_on_gather_exception(monkeypatch, base_args, tiny_task, tiny_model):
    tiny_model.train(True)

    def failing_gather(**_kwargs):
        raise RuntimeError("gather boom")

    monkeypatch.setattr(eval_runner_module, "_build_output_bank_result", failing_gather)
    with pytest.raises(RuntimeError, match="gather boom"):
        infer_runner(
            model=tiny_model,
            task=tiny_task,
            dataloader=tiny_task.test_loader,
            args=base_args,
            distributed=False,
        )
    assert tiny_model.training is True


def test_infer_runner_restores_model_training_mode_on_eval_transition_exception(base_args, tiny_task):
    class FailingEvalChild(torch.nn.Module):
        def train(self, mode: bool = True):
            if not mode:
                raise RuntimeError("eval transition boom")
            return super().train(mode)

    dropout = torch.nn.Dropout()
    child = FailingEvalChild()
    model = torch.nn.Sequential(dropout, child)
    model.train(True)

    with pytest.raises(RuntimeError, match="eval transition boom"):
        infer_runner(
            model=model,
            task=tiny_task,
            dataloader=tiny_task.test_loader,
            args=base_args,
            distributed=False,
        )

    assert model.training is True
    assert dropout.training is True
    assert child.training is True


def test_evaluate_runner_and_agent_restore_model_training_mode_on_eval_transition_exception(base_args, tiny_task):
    from qqtools.plugins.qpipeline.runner.agent import RunningAgent
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig

    class FailingEvalChild(torch.nn.Module):
        def train(self, mode: bool = True):
            if not mode:
                raise RuntimeError("eval transition boom")
            return super().train(mode)

    for runner_kind in ("evaluate_runner", "agent"):
        dropout = torch.nn.Dropout()
        child = FailingEvalChild()
        model = torch.nn.Sequential(dropout, child)
        model.train(True)

        with pytest.raises(RuntimeError, match="eval transition boom"):
            if runner_kind == "evaluate_runner":
                evaluate_runner(
                    model=model,
                    task=tiny_task,
                    dataloader=tiny_task.test_loader,
                    args=base_args,
                    stage=Stage.TEST,
                )
            else:
                agent = RunningAgent(
                    model=model,
                    task=tiny_task,
                    loss_fn=None,
                    optimizer=None,
                    config=RunConfig(device=torch.device("cpu")),
                    device=torch.device("cpu"),
                )
                agent._evaluate_loader(model, tiny_task.val_loader, stage=Stage.VAL)

        assert model.training is True, runner_kind
        assert dropout.training is True, runner_kind
        assert child.training is True, runner_kind


def test_optional_methods_exist_on_qtaskbase_and_regist_middleware_runs(base_args, tiny_task, tiny_model):
    for name in OPTIONAL_METHODS:
        assert hasattr(qTaskBase, name), f"OPTIONAL_METHODS entry {name!r} missing from qTaskBase"

    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)
    pipeline = pipeline_cls(args)

    registered = []
    pipeline.regist_middleware(lambda pipe: registered.append(pipe))
    assert registered == [pipeline]


def test_infer_runner_args_required(tiny_task, tiny_model):
    with pytest.raises(ValueError):
        infer_runner(
            model=tiny_model,
            task=tiny_task,
            dataloader=tiny_task.test_loader,
            args=None,
            distributed=False,
        )


def test_evaluate_once_runner_returns_structured_result(base_args, tiny_task, tiny_model):
    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        return_outputs=False,
    )

    assert results is not None
    stage = results.models[0].stages[0]
    assert stage.score is not None
    assert "mse" in stage.loaders[0].metrics
    assert stage.loaders[0].outputs is None


def test_evaluate_once_runner_return_outputs_includes_metrics_and_predictions(base_args, tiny_task, tiny_model):
    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        return_outputs=True,
    )

    assert results is not None
    loader = results.models[0].stages[0].loaders[0]
    assert loader.outputs is not None
    assert "pred" in loader.outputs
    assert "labels" in loader.outputs
    assert loader.outputs["pred"].shape[0] == len(tiny_task.test_loader.dataset)


def test_qpipeline_uses_args_test_to_enter_test_mode(base_args, tiny_task, tiny_model):
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)

    pipeline = pipeline_cls(args)

    assert pipeline.mode == "test"
    assert pipeline.loss_fn is None


def test_qpipeline_mode_overrides_args_test(base_args, tiny_task, tiny_model):
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)

    pipeline = pipeline_cls(args, mode="test")
    assert pipeline.mode == "test"

    args2 = base_args.copy()
    args2.test = False
    pipeline2 = pipeline_cls(args2, mode="test")
    assert pipeline2.mode == "test"


def test_qpipeline_imports_eval_runners_from_eval_runner_module():
    assert qpipeline_module.evaluate_runner is eval_runner_module.evaluate_runner
    assert qpipeline_module.infer_runner is eval_runner_module.infer_runner


def test_runner_package_exports_functions_from_owner_modules():
    assert runner_package.train_runner is runner_module.train_runner
    assert runner_package.evaluate_runner is eval_runner_module.evaluate_runner
    assert runner_package.infer_runner is eval_runner_module.infer_runner


def test_evaluate_runner_uses_dedup_runtime_gather(monkeypatch, base_args, tiny_task, tiny_model):
    class RuntimeStub:
        enabled = True

        def __init__(self):
            self.calls = []

        def gather_avg_bank(self, avg_bank, distributed, device):
            self.calls.append(("avg", sorted(avg_bank.keys()), distributed, str(device)))
            return {"mse": 123.0}

        def gather_tensor_bank(self, tensor_bank, distributed, device):
            self.calls.append(("tensor", sorted(tensor_bank.bank.keys()), distributed, str(device)))
            return {}

        def gather_output_bank(self, output_bank, distributed, device):
            self.calls.append(("output", sorted(output_bank.bank.keys()), distributed, str(device)))
            return {"pred": torch.zeros(1, 1), "labels": torch.zeros(1, 1)}

    runtime = RuntimeStub()

    class LoaderWithRuntime:
        def __iter__(self_nonlocal):
            return iter(tiny_task.test_loader)

        def __len__(self_nonlocal):
            return len(tiny_task.test_loader)

        dedup_runtime = runtime

    monkeypatch.setattr(eval_runner_module, "_prepare_eval_loader", lambda dataloader, args: LoaderWithRuntime())

    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        return_outputs=True,
    )

    assert results is not None
    assert results.models[0].stages[0].loaders[0].metrics["mse"] == 123.0
    assert any(call[0] == "avg" for call in runtime.calls)
    assert any(call[0] == "output" for call in runtime.calls)


def test_evaluate_runner_runs_score_hook_before_non_primary_output_return(
    monkeypatch, base_args, tiny_task, tiny_model
):
    hook_calls = []

    def post_metrics_to_value(result, *, stage):
        hook_calls.append((result, stage))
        return result["mse"]

    tiny_task.post_metrics_to_value = post_metrics_to_value
    monkeypatch.setattr(
        eval_runner_module,
        "_build_output_bank_result",
        lambda **_kwargs: None,
    )

    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        return_outputs=True,
    )

    assert results is None
    assert len(hook_calls) == 1
    assert "mse" in hook_calls[0][0]
    assert hook_calls[0][1] is Stage.TEST


def test_qpipeline_test_mode_evaluate_once_defaults_to_test_loader(base_args, tiny_task, tiny_model):
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)
    pipeline = pipeline_cls(args)

    results = pipeline.evaluate_once()

    assert results is not None
    assert results.target_value("test_metric") is not None


def test_evaluate_runner_passes_explicit_stage(base_args, tiny_task, tiny_model):
    received_stages = []

    def post_metrics_to_value(result, *, stage):
        received_stages.append(stage)
        return result["mse"]

    tiny_task.post_metrics_to_value = post_metrics_to_value
    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        stage=Stage.VAL,
    )

    assert results is not None
    assert results.target_value("val_metric") is not None
    assert received_stages == [Stage.VAL]


def test_evaluate_runner_exposes_none_test_score(base_args, tiny_task, tiny_model):
    def post_metrics_to_value(result, *, stage):
        assert stage is Stage.TEST
        return None

    tiny_task.post_metrics_to_value = post_metrics_to_value
    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
    )

    assert results is not None
    assert "mse" in results.models[0].stages[0].loaders[0].metrics
    assert results.target_value("test_metric") is None


def test_qpipeline_evaluate_once_forwards_stage(monkeypatch, base_args, tiny_task, tiny_model):
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)
    pipeline = pipeline_cls(args)
    received_kwargs = {}

    def evaluate_runner_stub(**kwargs):
        received_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr(qpipeline_module, "evaluate_runner", evaluate_runner_stub)
    pipeline.evaluate_once(tiny_task.val_loader, stage=Stage.VAL)

    assert received_kwargs["stage"] is Stage.VAL
    assert received_kwargs["dataloader"] is tiny_task.val_loader


@pytest.mark.parametrize("val_stage", [Stage.VAL, "val"])
def test_qpipeline_evaluate_once_val_requires_explicit_dataloader_without_loader_access(
    monkeypatch, base_args, tiny_task, tiny_model, val_stage
):
    accessed: list[str] = []

    class _SpyLoaderTask(type(tiny_task)):
        def __init__(self, inner):
            super().__init__()
            self._inner_val = inner.val_loader
            self._inner_test = inner.test_loader

        @property
        def val_loader(self):
            accessed.append("val_loader")
            return self._inner_val

        @val_loader.setter
        def val_loader(self, value):
            self._inner_val = value

        @property
        def test_loader(self):
            accessed.append("test_loader")
            return self._inner_test

        @test_loader.setter
        def test_loader(self, value):
            self._inner_test = value

    spy_task = _SpyLoaderTask(tiny_task)
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: spy_task)
    pipeline = pipeline_cls(args)
    accessed.clear()

    monkeypatch.setattr(
        qpipeline_module,
        "evaluate_runner",
        Mock(side_effect=AssertionError("evaluate_runner must not be called")),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="requires an explicit dataloader"):
            pipeline.evaluate_once(stage=val_stage)
    assert accessed == []
    assert not [w for w in caught if "[qPipeline]No dataloader provided" in str(w.message)]

    # Explicit val_loader works without touching test_loader; explicit cross-stage test_loader still works.
    received = []
    monkeypatch.setattr(qpipeline_module, "evaluate_runner", lambda **kw: received.append(kw) or object())
    pipeline.evaluate_once(spy_task._inner_val, stage=val_stage)
    assert accessed == []
    assert received[-1]["dataloader"] is spy_task._inner_val
    assert received[-1]["stage"] is Stage.VAL

    pipeline.evaluate_once(spy_task._inner_test, stage=val_stage)
    assert received[-1]["dataloader"] is spy_task._inner_test
    assert received[-1]["stage"] is Stage.VAL


@pytest.mark.parametrize(
    ("test_loader_value", "expected_match"),
    [
        (None, "task.test_loader is None"),
        ({"a": object(), "b": object()}, "multiple named loaders"),
    ],
)
def test_qpipeline_evaluate_once_test_default_rejects_none_and_dict_test_loader(
    base_args, tiny_task, tiny_model, test_loader_value, expected_match
):
    tiny_task.test_loader = test_loader_value
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)
    pipeline = pipeline_cls(args)

    with pytest.warns(Warning, match="No dataloader provided, use task.test_loader"):
        with pytest.raises(ValueError, match=expected_match):
            pipeline.evaluate_once()


def test_qpipeline_infer_returns_outputs(base_args, tiny_task, tiny_model):
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)
    pipeline = pipeline_cls(args)

    results = pipeline.infer()

    assert results is not None
    assert "pred" in results
    assert "labels" in results


def test_qpipeline_fit_rejects_test_mode(base_args, tiny_task, tiny_model):
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)
    pipeline = pipeline_cls(args)

    with pytest.raises(RuntimeError, match="train mode"):
        pipeline.fit()


def test_progress_tracker_auto_mode_logs_info(monkeypatch):
    logger = Mock()

    class _DummyStrategy:
        def on_epoch_start(self, context):
            return None

        def on_progress_tick(self, context):
            return None

        def on_table_update(self, context):
            return None

        def on_epoch_end(self, context):
            return None

        def on_run_end(self):
            return None

        def on_eval_start(self, context):
            return None

        def on_eval_end(self, context):
            return None

    monkeypatch.setattr(progress_module, "HAS_RICH", True)
    monkeypatch.setattr(progress_module, "HAS_TQDM", True)
    monkeypatch.setattr(progress_module.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(progress_module.sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(progress_module, "create_progress_strategy", lambda mode, logger, freq: _DummyStrategy())

    progress_module.ProgressTracker(logger=logger, print_freq=5, render_type="auto")

    logger.info.assert_called_with("Mode auto -> rich")
    logger.warning.assert_not_called()


def test_progress_tracker_explicit_unavailable_mode_logs_warning(monkeypatch):
    logger = Mock()

    class _DummyStrategy:
        def on_epoch_start(self, context):
            return None

        def on_progress_tick(self, context):
            return None

        def on_table_update(self, context):
            return None

        def on_epoch_end(self, context):
            return None

        def on_run_end(self):
            return None

        def on_eval_start(self, context):
            return None

        def on_eval_end(self, context):
            return None

    monkeypatch.setattr(progress_module, "HAS_RICH", False)
    monkeypatch.setattr(progress_module, "HAS_TQDM", True)
    monkeypatch.setattr(progress_module, "create_progress_strategy", lambda mode, logger, freq: _DummyStrategy())

    progress_module.ProgressTracker(logger=logger, print_freq=5, render_type="rich")

    logger.warning.assert_called_with("Mode rich -> tqdm")


def test_train_runner_progress_tick_contains_batch_time(monkeypatch, base_args, tiny_task, tiny_model, tiny_optimizer):
    captured_progress_contexts = []

    class _CaptureProgressTracker:
        def __init__(self, logger, print_freq=10, render_type=None, rank=0):
            return None

        def on_epoch_start(self, context):
            return None

        def on_progress_tick(self, context):
            captured_progress_contexts.append(context)

        def on_table_update(self, context):
            return None

        def on_epoch_end(self, context):
            return None

        def on_run_end(self):
            return None

        def on_eval_start(self, context):
            return None

        def on_eval_end(self, context):
            return None

    monkeypatch.setattr(runner_module, "ProgressTracker", _CaptureProgressTracker)

    runner_module.train_runner(
        model=tiny_model,
        task=tiny_task,
        loss_fn=torch.nn.MSELoss(),
        optimizer=tiny_optimizer,
        args=base_args,
        max_epochs=1,
        max_steps=1,
        run_mode="step",
        eval_interval=100,
        save_dir=str(base_args.log_dir),
        print_freq=1,
    )

    assert len(captured_progress_contexts) > 0

    first_context = captured_progress_contexts[0]
    assert first_context.batch_metrics is not None
    assert "batch_time" in first_context.batch_metrics
    assert isinstance(first_context.batch_metrics["batch_time"], float)
    assert first_context.batch_metrics["batch_time"] >= 0.0

    assert first_context.average_metrics is not None
    assert "batch_time" in first_context.average_metrics
    assert isinstance(first_context.average_metrics["batch_time"], (int, float))


def test_eval_emits_progress_tick_for_val_and_test_stages(tiny_task, tiny_model, tiny_optimizer):
    config = runner_module.RunConfig(
        render_type="plain",
        distributed=False,
        rank=0,
        max_epochs=1,
        max_steps=1,
        device=torch.device("cpu"),
    )

    from qqtools.plugins.qpipeline.runner.contracts import ObserverBindings

    observers = ObserverBindings()
    captured_stages = []
    observers.bind("progress_tick", lambda fact: captured_stages.append(fact.stage.value))
    observers.freeze()
    agent = runner_module.RunningAgent(
        model=tiny_model,
        task=tiny_task,
        loss_fn=torch.nn.MSELoss(),
        optimizer=tiny_optimizer,
        config=config,
        device=torch.device("cpu"),
        logger=Mock(),
        observers=observers,
    )

    agent._evaluate_loader(tiny_model, tiny_task.val_loader, stage="val")
    agent._evaluate_loader(tiny_model, tiny_task.test_loader, stage="test")

    val_ticks = [stage for stage in captured_stages if stage == "val"]
    test_ticks = [stage for stage in captured_stages if stage == "test"]

    assert len(val_ticks) == len(tiny_task.val_loader)
    assert len(test_ticks) == len(tiny_task.test_loader)


@pytest.mark.parametrize(
    ("ema_params", "expected_auto_offload"),
    [({}, False), ({"auto_offload": False}, False), ({"auto_offload": True}, True)],
)
def test_qpipeline_fit_forwards_accum_grad_and_ema_auto_offload(
    monkeypatch, base_args, ema_params, expected_auto_offload
):
    captured_kwargs = {}

    class DummyPipeline(qPipeline):
        @staticmethod
        def prepare_task(args):
            raise NotImplementedError

        @staticmethod
        def prepare_model(args):
            raise NotImplementedError

    def fake_train_runner(**kwargs):
        captured_kwargs.update(kwargs)
        return {"final_step": 0}

    args = base_args.copy()
    args.runner.update(
        {
            "run_mode": "step",
            "max_steps": 12,
            "eval_interval": "0.5epoch",
            "save_interval": "1epoch",
            "accum_grad": 4,
        }
    )
    args["optim"] = {"ema_params": ema_params}

    monkeypatch.setattr(qpipeline_module, "train_runner", fake_train_runner)

    pipeline = object.__new__(DummyPipeline)
    pipeline.args = args
    pipeline.mode = "train"
    pipeline.model = Mock()
    pipeline.task = Mock()
    pipeline.loss_fn = Mock()
    pipeline.ema_model = Mock()
    pipeline.logger = Mock()

    pipeline.fit(use_profiler=True)

    assert captured_kwargs["accum_grad"] == 4
    assert captured_kwargs["run_mode"] == "step"
    assert captured_kwargs["max_steps"] == 12
    assert captured_kwargs["eval_interval"] == "0.5epoch"
    assert captured_kwargs["save_interval"] == "1epoch"
    assert captured_kwargs["use_profiler"] is True
    assert captured_kwargs["auto_offload"] is expected_auto_offload


@pytest.mark.parametrize("mode", ["train", "test"])
@pytest.mark.parametrize("bad_kind", ["missing", "empty", "dir"])
def test_qpipeline_fails_fast_on_invalid_ckp_file_before_logdir_or_init_fallback(
    tmp_path, base_args, tiny_task, tiny_model, mode, bad_kind
):
    log_dir = tmp_path / f"run_{mode}_{bad_kind}"
    init_file = tmp_path / "init.pt"
    torch.save(tiny_model.state_dict(), init_file)

    args = base_args.copy()
    args.log_dir = str(log_dir)
    args.init_file = str(init_file)
    if bad_kind == "missing":
        args.ckp_file = str(tmp_path / "missing.pt")
    elif bad_kind == "empty":
        args.ckp_file = ""
    else:
        args.ckp_file = str(tmp_path)

    class DummyPipeline(qPipeline):
        @staticmethod
        def prepare_task(a):
            return tiny_task

        @staticmethod
        def prepare_model(a):
            return tiny_model

    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        DummyPipeline(args, mode=mode, task=tiny_task, model=tiny_model)

    assert not log_dir.exists()


class _CountingSizedLoader:
    def __init__(self, inner_loader):
        self._inner = inner_loader
        self.len_calls = 0

    def __len__(self):
        self.len_calls += 1
        return len(self._inner)

    def __iter__(self):
        return iter(self._inner)


class _CountingUnsizedLoader:
    def __init__(self, inner_loader):
        self._inner = inner_loader
        self.len_calls = 0

    def __len__(self):
        self.len_calls += 1
        raise TypeError("unsized loader")

    def __iter__(self):
        return iter(self._inner)


@pytest.mark.parametrize(
    ("stage_input", "expected_stage"),
    [
        (Stage.VAL, Stage.VAL),
        (Stage.TEST, Stage.TEST),
        ("val", Stage.VAL),
        ("test", Stage.TEST),
    ],
)
def test_evaluate_runner_injects_masked_batch_context_for_opt_in_task(
    base_args, tiny_task, tiny_model, stage_input, expected_stage
):
    seen_contexts = []

    def batch_forward(model, batch_data, *, ctx):
        seen_contexts.append(ctx)
        pred = model(batch_data["x"])
        return {"pred": pred, "target": batch_data["y"]}

    tiny_task.batch_forward = batch_forward
    loader = _CountingSizedLoader(tiny_task.test_loader)
    expected_total = len(tiny_task.test_loader)

    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=loader,
        args=base_args,
        stage=stage_input,
    )

    assert results is not None
    assert results.models[0].stages[0].stage is expected_stage
    assert loader.len_calls == 1
    assert len(seen_contexts) == expected_total
    for idx, ctx in enumerate(seen_contexts):
        assert ctx.stage is expected_stage
        assert ctx.batch_index == idx
        assert ctx.total_batches == expected_total
        assert ctx.epoch is None
        assert ctx.global_step is None
        assert ctx.optim_phase is None


def test_evaluate_runner_non_opt_in_skips_context_and_len_probe(monkeypatch, base_args, tiny_task, tiny_model):
    def forbid_ctx(*_args, **_kwargs):
        raise AssertionError("BatchContext must not be constructed for non-opt-in tasks")

    monkeypatch.setattr(eval_runner_module, "BatchContext", forbid_ctx)
    loader = _CountingSizedLoader(tiny_task.test_loader)

    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=loader,
        args=base_args,
        stage=Stage.VAL,
    )

    assert results is not None
    assert loader.len_calls == 0


def test_infer_runner_opt_in_minimal_task_without_metrics_or_loss(base_args, tiny_model):
    seen_contexts = []
    batches = [
        (torch.randn(3, 6), torch.randn(3, 1)),
        (torch.randn(2, 6), torch.randn(2, 1)),
    ]

    class MinimalInferTask:
        @staticmethod
        def pre_batch_forward(batch_data):
            x, y = batch_data
            return {"x": x, "y": y}

        @staticmethod
        def batch_forward(model, batch_data, *, ctx):
            seen_contexts.append(ctx)
            return {"pred": model(batch_data["x"])}

        @staticmethod
        def post_batch_forward(out, batch_data):
            return out

    loader = _CountingSizedLoader(batches)
    results = infer_runner(
        model=tiny_model,
        task=MinimalInferTask(),
        dataloader=loader,
        args=base_args,
        distributed=False,
    )

    assert results is not None
    assert results["pred"].shape == (5, 1)
    assert results["labels"].shape == (5, 1)
    assert loader.len_calls == 1
    assert len(seen_contexts) == 2
    for idx, ctx in enumerate(seen_contexts):
        assert ctx.stage is Stage.INFER
        assert ctx.batch_index == idx
        assert ctx.total_batches == 2
        assert ctx.epoch is None
        assert ctx.global_step is None
        assert ctx.optim_phase is None


@pytest.mark.parametrize("opt_in", [False, True])
def test_evaluate_runner_unsized_loader_len_probes(base_args, tiny_task, tiny_model, opt_in):
    seen_contexts = []
    if opt_in:

        def batch_forward(model, batch_data, *, ctx):
            seen_contexts.append(ctx)
            return {"pred": model(batch_data["x"]), "target": batch_data["y"]}

        tiny_task.batch_forward = batch_forward

    loader = _CountingUnsizedLoader(tiny_task.test_loader)
    results = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=loader,
        args=base_args,
        stage=Stage.TEST,
    )

    assert results is not None
    assert loader.len_calls == (1 if opt_in else 0)
    if opt_in:
        assert len(seen_contexts) > 0
        assert all(ctx.total_batches is None and ctx.stage is Stage.TEST for ctx in seen_contexts)


@pytest.mark.parametrize("opt_in", [False, True])
def test_infer_runner_plain_unsized_loader_len_probes(base_args, tiny_task, tiny_model, opt_in):
    seen_contexts = []
    if opt_in:

        def batch_forward(model, batch_data, *, ctx):
            seen_contexts.append(ctx)
            return {"pred": model(batch_data["x"]), "target": batch_data["y"]}

        tiny_task.batch_forward = batch_forward

    args = base_args.copy()
    args.render_type = "plain"
    loader = _CountingUnsizedLoader(tiny_task.test_loader)

    results = infer_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=loader,
        args=args,
        distributed=False,
    )

    assert results is not None
    assert loader.len_calls == (1 if opt_in else 0)
    if opt_in:
        assert len(seen_contexts) > 0
        assert all(ctx.total_batches is None and ctx.stage is Stage.INFER for ctx in seen_contexts)


def test_infer_runner_auto_tqdm_unsized_and_single_len_probe_for_sized(base_args, tiny_task, tiny_model):
    seen_contexts = []

    def batch_forward(model, batch_data, *, ctx):
        seen_contexts.append(ctx)
        return {"pred": model(batch_data["x"]), "target": batch_data["y"]}

    tiny_task.batch_forward = batch_forward
    args = base_args.copy()
    args.render_type = "auto"

    class _SingleProbeUnsizedLoader(_CountingUnsizedLoader):
        def __len__(self):
            self.len_calls += 1
            if self.len_calls > 1:
                raise RuntimeError("unsized loader __len__ must not be called twice")
            raise TypeError("unsized loader")

    unsized_loader = _SingleProbeUnsizedLoader(tiny_task.test_loader)
    unsized_results = infer_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=unsized_loader,
        args=args,
        distributed=False,
    )
    assert unsized_results is not None
    assert unsized_loader.len_calls == 1
    assert all(ctx.total_batches is None for ctx in seen_contexts)

    seen_contexts.clear()
    sized_loader = _CountingSizedLoader(tiny_task.test_loader)
    sized_results = infer_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=sized_loader,
        args=args,
        distributed=False,
    )
    assert sized_results is not None
    assert sized_loader.len_calls == 1
    assert all(ctx.total_batches == len(tiny_task.test_loader) for ctx in seen_contexts)


def test_pre_and_post_batch_forward_preserved_with_opt_in_ctx(base_args, tiny_task, tiny_model):
    replaced_batches = []
    seen_contexts = []

    def pre_batch_forward(batch_data):
        x, y = batch_data
        replaced = {"x": x, "y": y + 1.0, "tag": "replaced"}
        replaced_batches.append(replaced)
        return replaced

    def batch_forward(model, batch_data, *, ctx):
        assert batch_data["tag"] == "replaced"
        seen_contexts.append(ctx)
        return {"pred": model(batch_data["x"]), "target": batch_data["y"]}

    def post_batch_forward(out, batch_data):
        assert batch_data["tag"] == "replaced"
        return {**out, "pred": out["pred"] * 0.0 + 7.0}

    tiny_task.pre_batch_forward = pre_batch_forward
    tiny_task.batch_forward = batch_forward
    tiny_task.post_batch_forward = post_batch_forward

    eval_result = evaluate_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        return_outputs=True,
        stage=Stage.TEST,
    )
    assert eval_result is not None
    eval_outputs = eval_result.models[0].stages[0].loaders[0].outputs
    assert torch.allclose(eval_outputs["pred"], torch.full_like(eval_outputs["pred"], 7.0))
    assert len(replaced_batches) == len(tiny_task.test_loader)
    assert all(ctx.stage is Stage.TEST for ctx in seen_contexts)

    seen_contexts.clear()
    infer_result = infer_runner(
        model=tiny_model,
        task=tiny_task,
        dataloader=tiny_task.test_loader,
        args=base_args,
        distributed=False,
    )
    assert infer_result is not None
    assert torch.allclose(infer_result["pred"], torch.full_like(infer_result["pred"], 7.0))
    assert all(ctx.stage is Stage.INFER for ctx in seen_contexts)


@pytest.mark.parametrize(
    "bad_stage", [Stage.TRAIN, Stage.INFER, "train", "infer", "unknown", np.array(["test"]), ["val"]]
)
def test_evaluate_runner_rejects_invalid_stage_before_model_eval(
    monkeypatch, base_args, tiny_task, tiny_model, bad_stage
):
    tiny_model.train()
    monkeypatch.setattr(tiny_model, "eval", Mock(side_effect=AssertionError("model.eval must not be called")))
    monkeypatch.setattr(
        eval_runner_module,
        "_prepare_eval_loader",
        Mock(side_effect=AssertionError("_prepare_eval_loader must not be called")),
    )
    with pytest.raises(ValueError, match="Unsupported evaluation stage"):
        evaluate_runner(
            model=tiny_model,
            task=tiny_task,
            dataloader=tiny_task.test_loader,
            args=base_args,
            stage=bad_stage,
        )
    assert tiny_model.training is True


@pytest.mark.parametrize("loader_kind", ["single", "dict"])
@pytest.mark.parametrize("bad_stage", [Stage.TRAIN, Stage.INFER, "train", "infer", "unknown", np.array(["test"])])
def test_qpipeline_evaluate_once_rejects_invalid_stage_before_loader_resolution(
    monkeypatch, base_args, tiny_task, tiny_model, loader_kind, bad_stage
):
    tiny_task.test_loader = (
        {"a": tiny_task.val_loader, "b": tiny_task.val_loader} if loader_kind == "dict" else tiny_task.val_loader
    )
    args = base_args.copy()
    args.test = True
    pipeline_cls = create_pipeline_class(lambda _args: tiny_model, lambda _args: tiny_task)
    pipeline = pipeline_cls(args)

    monkeypatch.setattr(tiny_model, "eval", Mock(side_effect=AssertionError("model.eval must not be called")))
    monkeypatch.setattr(
        qpipeline_module,
        "evaluate_runner",
        Mock(side_effect=AssertionError("evaluate_runner must not be called")),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="Unsupported evaluation stage"):
            pipeline.evaluate_once(stage=bad_stage)
    assert not [w for w in caught if "[qPipeline]No dataloader provided" in str(w.message)]
