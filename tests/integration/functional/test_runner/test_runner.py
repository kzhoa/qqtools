"""
Test cases for runner2.py - Unified Training Runner
"""

import argparse
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import qqtools as qt
from qqtools.plugins.qpipeline.qlogger import qLogger
from qqtools.plugins.qpipeline.runner import runner as runner_module
from qqtools.plugins.qpipeline.runner.contracts import (
    EventListenerBindings,
    ObserverBindings,
    ProgressTickFact,
    TrainBoundaryCommittedFact,
)
from qqtools.plugins.qpipeline.runner.hooks import RunnerHooks
from qqtools.plugins.qpipeline.runner.runner import (
    MetricsJsonlObserver,
    RunningAgent,
    _is_periodic_trigger,
    _resolve_step_mode_max_steps,
    _resolve_train_runner_policy,
    train_runner,
)
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointPlugin, CheckpointPolicy
from qqtools.plugins.qpipeline.runner.runner_utils.evaluation import EvaluationResult, ModelEvaluation, StageEvaluation
from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import BoundRuntime
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode, RunningState
from qqtools.plugins.qpipeline.types import Stage
from qqtools.torch.ddp import BalancedBatchSampler

from .conftest import SimpleModel, SimpleTask

TERMINAL_LINE_PREFIXES = (
    "Training finished:",
    "Training stopped:",
    "Training failed:",
)


class DeterministicEarlyStopTask(SimpleTask):
    def __init__(self, val_metric_seq, num_samples=50, num_features=10):
        super().__init__(num_samples=num_samples, num_features=num_features)
        self._val_metric_seq = list(val_metric_seq)
        self._eval_count = 0

    def post_metrics_to_value(self, result: Dict[str, float]) -> float:
        current_idx = min(self._eval_count, len(self._val_metric_seq) - 1)
        metric_value = self._val_metric_seq[current_idx]
        self._eval_count += 1
        return metric_value


class NaNLossTask(SimpleTask):
    def __init__(self, nan_on_loss_call: int, num_samples=50, num_features=10):
        super().__init__(num_samples=num_samples, num_features=num_features)
        self.nan_on_loss_call = nan_on_loss_call
        self.loss_call_count = 0

    def batch_loss(self, out: Dict, batch_data, loss_fn=None) -> Dict[str, tuple[torch.Tensor, int]]:
        self.loss_call_count += 1
        if self.loss_call_count >= self.nan_on_loss_call:
            pred = out["pred"]
            nan_loss = pred.sum() * float("nan")
            return {"loss": (nan_loss, pred.shape[0])}
        return super().batch_loss(out, batch_data, loss_fn=loss_fn)


# ============================================================================
# Unit Tests for RunConfig
# ============================================================================


class TestRunConfig:
    """Test RunConfig class"""

    def test_run_config_defaults(self):
        """Test RunConfig default values"""
        config = RunConfig()
        assert config.run_mode == RunMode.EPOCH
        assert config.max_epochs is None
        assert config.max_steps is None
        assert config.eval_interval == 1

    def test_run_config_excludes_composed_early_stop_policy(self):
        assert not hasattr(RunConfig(), "early_stop")


class TestQLogger:
    """Test console-only qLogger behavior after sheet decoupling."""

    def test_qlogger_console_methods(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = qLogger(tmpdir, console=True)
            logger.info("hello")
            logger.warning("world")
            logger.close()

            debug_log = Path(tmpdir) / "debug.log"
            assert debug_log.exists()

    def test_qlogger_columns_parameter_is_removed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(TypeError):
                qLogger(tmpdir, columns=["epoch", "global_step"])


class TestEventContracts:
    def test_observer_bindings_freeze_registration(self):
        bindings = ObserverBindings()
        bindings.freeze()

        with pytest.raises(RuntimeError, match="frozen"):
            bindings.bind("progress_tick", lambda fact: None)

    def test_epoch_start_advances_custom_batch_sampler_without_distributed(self):
        batch_sampler = BalancedBatchSampler(
            np.linspace(1.0, 256.0, num=256),
            batch_size=4,
            rank=0,
            world_size=2,
            shuffle=True,
            seed=13,
        )
        task = SimpleTask(num_samples=16, num_features=10)
        task.train_loader = DataLoader(
            TensorDataset(torch.arange(256)),
            batch_sampler=batch_sampler,
        )
        model = SimpleModel(input_dim=10)
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(distributed=False),
            state=RunningState(epoch=0),
        )

        agent._start_new_epoch()
        epoch_zero_plan = list(batch_sampler)

        agent.state.epoch = 1
        agent._start_new_epoch()

        assert batch_sampler._plan_cache.epoch == 1
        assert list(batch_sampler) != epoch_zero_plan

    def test_epoch_start_calls_shared_sampler_once(self):
        class EpochRecorder:
            def __init__(self):
                self.epochs = []

            def set_epoch(self, epoch):
                self.epochs.append(epoch)

        class SharedSamplerLoader:
            def __init__(self, sampler):
                self.sampler = sampler
                self.batch_sampler = sampler

            def __len__(self):
                return 1

        recorder = EpochRecorder()
        task = SimpleTask(num_samples=16, num_features=10)
        task.train_loader = SharedSamplerLoader(recorder)
        model = SimpleModel(input_dim=10)
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(distributed=False),
            state=RunningState(epoch=3),
        )

        agent._start_new_epoch()

        assert recorder.epochs == [3]


# ============================================================================
# Unit Tests for TrainingAgent
# ============================================================================


class TestTrainingAgent:
    """Test TrainingAgent class"""

    def setup_method(self):
        """Setup for each test"""
        self.task = SimpleTask(num_samples=100, num_features=10)
        self.model = SimpleModel(input_dim=10)
        self.device = torch.device("cpu")

    def test_training_agent_initialization(self):
        """Test TrainingAgent initialization"""
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        config = RunConfig()
        agent = RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            config=config,
        )
        assert agent.optimizer is optimizer

    def test_tensor_bank_auto_enabled_when_task_has_both_interfaces(self):
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        logger = Mock()
        task = SimpleTask(num_samples=16, num_features=10)
        task.has_implemented = Mock(side_effect=lambda name: name in {"batch_cache", "epoch_metric"})

        agent = RunningAgent(
            model=self.model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            config=RunConfig(),
            device=self.device,
            logger=logger,
        )

        assert agent.use_tensor_bank is True
        assert agent.train_tensor_bank is not None
        logger.warning.assert_not_called()

    def test_tensor_bank_auto_disabled_when_task_has_partial_interfaces(self):
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        logger = Mock()
        task = SimpleTask(num_samples=16, num_features=10)
        task.has_implemented = Mock(side_effect=lambda name: name == "batch_cache")

        agent = RunningAgent(
            model=self.model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            config=RunConfig(),
            device=self.device,
            logger=logger,
        )

        assert agent.use_tensor_bank is False
        assert agent.train_tensor_bank is None
        logger.warning.assert_called_once()

    def test_train_batch(self):
        """Test _train_one_batch method"""
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        config = RunConfig()
        agent = RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            config=config,
            device=self.device,
        )

        batch_data, batch_target = next(iter(self.task.train_loader))
        batch = (batch_data, batch_target)
        agent.state.batch_idx_in_epoch = 1
        metrics, did_optimizer_step = agent._train_one_batch(batch, len(self.task.train_loader), emit_events=False)

        assert "loss" in metrics
        assert metrics["loss"] > 0
        assert did_optimizer_step is True

    def test_evaluate(self):
        """Test evaluate method"""
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        config = RunConfig()
        agent = RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            config=config,
            device=self.device,
        )

        results = agent.evaluate(use_ema=False)

        assert results.target_value("val_metric") is not None
        assert results.target_value("test_metric") is not None
        assert "mse" in results.models[0].stages[0].loaders[0].metrics

    def test_checkpoint_plugin_requires_checkpoint_manager(self):
        with pytest.raises(ValueError, match="checkpoint_manager is required"):
            CheckpointPlugin(
                checkpoint_manager=None,
                model=self.model,
                task=self.task,
                state=RunningState(),
                policy=CheckpointPolicy(1, None, False, False),
            )

    def test_checkpoint_hook_slots_reject_duplicate_plugins(self):
        hooks = RunnerHooks()
        hooks.set_after_validation_hook(lambda context: None, provider_id="first")

        with pytest.raises(RuntimeError, match="already owned"):
            hooks.set_after_validation_hook(lambda context: None, provider_id="second")


# ============================================================================
# Integration Tests for train_runner
# ============================================================================


class TestTrainRunner:
    @staticmethod
    def _make_args() -> argparse.Namespace:
        return argparse.Namespace(
            device=torch.device("cpu"),
            rank=0,
            distributed=False,
            runner=argparse.Namespace(
                checkpoint={},
                early_stop={},
                # Provide a default to ensure tests are consistent
                log_granularity=["eval"],
            ),
            ckp_file=None,
            init_file=None,
            render_type="plain",
        )

    @staticmethod
    def _create_training_components(num_samples: int = 50, num_features: int = 10, lr: float = 0.001):
        task = SimpleTask(num_samples=num_samples, num_features=num_features)
        model = SimpleModel(input_dim=num_features)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        return task, model, loss_fn, optimizer

    def setup_method(self):
        """Setup for each test"""
        self.args = self._make_args()

    @staticmethod
    def _read_metrics_rows(metrics_file: Path):
        return [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]

    @staticmethod
    def _read_debug_log(log_dir: str) -> str:
        return (Path(log_dir) / "debug.log").read_text(encoding="utf-8")

    @staticmethod
    def _assert_single_terminal_line(log_text: str, expected_text: str) -> None:
        terminal_lines = [
            line for line in log_text.splitlines() if any(prefix in line for prefix in TERMINAL_LINE_PREFIXES)
        ]
        assert len(terminal_lines) == 1
        assert expected_text in terminal_lines[0]

    def teardown_method(self, method):
        """Cleanup after each test to release any file locks (e.g. debug.log)."""
        import logging

        try:
            logging.shutdown()
        except Exception:
            pass

    def test_train_runner_epoch_mode(self):
        """Test train_runner in epoch mode"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=2,
                eval_interval=1,
                save_dir=tmpdir,
                run_mode="epoch",
            )

            assert result["final_epoch"] == 2

            assert result["best_monitored_key"] == "val_metric"
            assert result["best_monitored_metric"] is not None
            assert result["best_model_metrics_snapshot"]["models"][0]["stages"][0]["score"] is not None
            assert result["total_train_time"] > 0
            assert result["early_stopped"] is False
            assert result["terminal_event"] == {
                "status": "finished",
                "reason": "max_epochs",
                "text": "Training finished: reason=max_epochs",
                "epoch": result["final_epoch"],
                "step": result["final_step"],
            }

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training finished: reason=max_epochs")
            assert "[DEBUG] Reached max_epochs=2" in log_text
            assert "[DEBUG] Training loop stopping at epoch 2" in log_text
            assert "Training completed:" not in log_text

    def test_direct_runner_uses_exact_custom_observation_sequence(self, tmp_path):
        calls = []

        class SyntheticObserver:
            identifier = "synthetic"

            def __init__(self):
                self.subscriptions = (("epoch_started", lambda fact: calls.append(("epoch", fact.epoch))),)

            def close(self):
                calls.append(("close", None))

        def factory(context):
            calls.append(("factory", context.rank))
            return SyntheticObserver()

        task, model, loss_fn, optimizer = self._create_training_components()
        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=self.args,
            max_epochs=1,
            save_dir=str(tmp_path),
            run_mode="epoch",
            observation_plugins=(factory,),
        )

        assert result["final_epoch"] == 1
        assert calls[0] == ("factory", 0)
        assert ("epoch", 0) in calls
        assert calls[-1] == ("close", None)

    def test_empty_observation_sequence_disables_optional_factories(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QEXP_PROGRESS_PATH", str(tmp_path / "progress.json"))
        task, model, loss_fn, optimizer = self._create_training_components()

        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=self.args,
            max_epochs=1,
            save_dir=str(tmp_path),
            run_mode="epoch",
            observation_plugins=(),
        )

        assert result["final_epoch"] == 1
        assert not (tmp_path / "progress.json").exists()

    def test_default_observation_provider_reaches_direct_runner(self, tmp_path, monkeypatch):
        updates = []
        monkeypatch.setenv("QEXP_PROGRESS_PATH", str(tmp_path / "progress.json"))
        monkeypatch.setattr(
            "qqtools.qexp.progress._offer_managed_progress",
            lambda **fields: updates.append(fields) or True,
        )
        task, model, loss_fn, optimizer = self._create_training_components()

        result = train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            args=self.args,
            max_epochs=1,
            save_dir=str(tmp_path),
            run_mode="epoch",
        )

        assert result["final_epoch"] == 1
        assert any(update["stage"] == "train" for update in updates)
        assert any(update["stage"] == "validation" for update in updates)

    def test_optional_observer_closes_when_later_runner_setup_fails(self, tmp_path, monkeypatch):
        closes = []

        class SyntheticObserver:
            identifier = "synthetic"
            subscriptions = ()

            def close(self):
                closes.append("closed")

        def fail_progress_tracker(*args, **kwargs):
            raise RuntimeError("renderer setup failed")

        monkeypatch.setattr(runner_module, "ProgressTracker", fail_progress_tracker)
        task, model, loss_fn, optimizer = self._create_training_components()

        with pytest.raises(RuntimeError, match="renderer setup failed"):
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=1,
                save_dir=str(tmp_path),
                observation_plugins=(lambda _: SyntheticObserver(),),
            )
        assert closes == ["closed"]

    def test_malformed_observation_sequence_is_rejected_as_public_argument(self, tmp_path):
        task, model, loss_fn, optimizer = self._create_training_components()

        with pytest.raises(TypeError, match="observation_plugins"):
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=1,
                save_dir=str(tmp_path),
                observation_plugins=object(),
            )

    def test_train_runner_rejects_non_boolean_regular_checkpoint_retention(self):
        task, model, loss_fn, optimizer = self._create_training_components()
        self.args.runner.checkpoint = {"regular_latest_only": "false"}

        with pytest.raises(ValueError, match="regular_latest_only must be a boolean"):
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=1,
                eval_interval=1,
                run_mode="epoch",
            )

    def test_train_runner_step_mode(self):
        """Test train_runner in step mode"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_steps=10,
                eval_interval=5,
                save_dir=tmpdir,
                run_mode="step",
            )

            assert result["final_step"] >= 10
            assert result["best_monitored_key"] == "val_metric"
            assert result["best_monitored_metric"] is not None
            assert result["early_stopped"] is False
            assert result["terminal_event"]["status"] == "finished"
            assert result["terminal_event"]["reason"] == "max_steps"
            assert result["terminal_event"]["text"] == "Training finished: reason=max_steps"
            assert result["terminal_event"]["epoch"] == result["final_epoch"]
            assert result["terminal_event"]["step"] == result["final_step"]

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training finished: reason=max_steps")
            assert "[DEBUG] Reached max_steps=10" in log_text
            assert "[DEBUG] Training loop stopping at epoch" in log_text
            assert "Training completed:" not in log_text

    def test_train_runner_emits_early_stop_terminal_event(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task = DeterministicEarlyStopTask([1.0, 0.9, 0.9, 0.9, 0.9])
            model = SimpleModel(input_dim=10)
            loss_fn = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            self.args.runner.early_stop = {
                "target": "val_metric",
                "patience": 2,
                "mode": "min",
                "min_delta": 0.0,
            }

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=10,
                eval_interval=1,
                save_dir=tmpdir,
                run_mode="epoch",
            )

            assert result["early_stopped"] is True
            assert result["terminal_event"]["status"] == "finished"
            assert result["terminal_event"]["reason"] == "early_stop"
            assert result["terminal_event"]["text"] == "Training finished: reason=early_stop"
            assert result["terminal_event"]["epoch"] == result["final_epoch"]
            assert result["terminal_event"]["step"] == result["final_step"]

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training finished: reason=early_stop")
            assert "EarlyStopping: 1/2" in log_text
            assert "EarlyStopping: 2/2" in log_text
            assert "Early stopping triggered" not in log_text

    def test_epoch_result_logs_metric_sources_for_missing_current_and_reuse_states(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(num_samples=50)

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=3,
                eval_interval=2,
                save_dir=tmpdir,
                run_mode="epoch",
            )

            assert result["final_epoch"] == 3

            log_text = self._read_debug_log(tmpdir)
            assert "[val] metric: n/a source=missing" in log_text
            assert "[test] metric: n/a source=missing" in log_text
            assert "source=current_eval" in log_text
            assert "source=latest_eval_reuse" in log_text

    def test_epoch_result_logs_step_mode_mid_epoch_eval_as_reuse_at_epoch_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(num_samples=48)

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_steps=4,
                eval_interval=2,
                save_dir=tmpdir,
                run_mode="step",
            )

            assert result["final_epoch"] == 1

            log_text = self._read_debug_log(tmpdir)
            assert "eval trigger: run_mode=RunMode.STEP" in log_text
            assert "[val] metric:" in log_text
            assert "[test] metric:" in log_text
            assert "source=current_eval" not in log_text
            assert "source=latest_eval_reuse" in log_text

    def test_train_runner_emits_user_interrupt_terminal_event(self, monkeypatch):
        captured_terminal_event = {}
        original_emit = runner_module._emit_terminal_event

        def _capture_terminal_event(logger, terminal_event):
            captured_terminal_event["event"] = terminal_event
            return original_emit(logger, terminal_event)

        def _interrupt_run(self):
            self.state.epoch = 1
            self.state.global_step = 3
            raise KeyboardInterrupt()

        monkeypatch.setattr(runner_module, "_emit_terminal_event", _capture_terminal_event)
        monkeypatch.setattr(runner_module.RunningAgent, "run", _interrupt_run)

        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=2,
                eval_interval=1,
                save_dir=tmpdir,
                run_mode="epoch",
            )

            assert result["early_stopped"] is False
            assert result["terminal_event"] == {
                "status": "stopped",
                "reason": "user_interrupt",
                "text": "Training stopped: reason=user_interrupt",
                "epoch": 1,
                "step": 3,
            }
            assert captured_terminal_event["event"] == result["terminal_event"]

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training stopped: reason=user_interrupt")
            assert "Training interrupted by user" not in log_text

    def test_train_runner_emits_exception_terminal_event(self, monkeypatch):
        captured_terminal_event = {}
        original_emit = runner_module._emit_terminal_event

        def _capture_terminal_event(logger, terminal_event):
            captured_terminal_event["event"] = terminal_event
            return original_emit(logger, terminal_event)

        def _failing_run(self):
            self.state.epoch = 2
            self.state.global_step = 7
            raise ValueError("run failure")

        monkeypatch.setattr(runner_module, "_emit_terminal_event", _capture_terminal_event)
        monkeypatch.setattr(runner_module.RunningAgent, "run", _failing_run)

        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()

            with pytest.raises(ValueError, match="run failure"):
                train_runner(
                    model=model,
                    task=task,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    args=self.args,
                    max_epochs=2,
                    eval_interval=1,
                    save_dir=tmpdir,
                    run_mode="epoch",
                )

            assert captured_terminal_event["event"] == {
                "status": "failed",
                "reason": "exception",
                "text": "Training failed: reason=exception",
                "epoch": 2,
                "step": 7,
                "exception_type": "ValueError",
            }

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training failed: reason=exception")
            assert "Traceback" not in log_text
            assert "run failure" not in log_text

    def test_train_runner_emits_oom_terminal_event(self, monkeypatch):
        captured_terminal_event = {}
        original_emit = runner_module._emit_terminal_event

        def _capture_terminal_event(logger, terminal_event):
            captured_terminal_event["event"] = terminal_event
            return original_emit(logger, terminal_event)

        def _failing_run(self):
            self.state.epoch = 0
            self.state.global_step = 5
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

        monkeypatch.setattr(runner_module, "_emit_terminal_event", _capture_terminal_event)
        monkeypatch.setattr(runner_module.RunningAgent, "run", _failing_run)

        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()

            with pytest.raises(RuntimeError, match="CUDA out of memory"):
                train_runner(
                    model=model,
                    task=task,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    args=self.args,
                    max_steps=5,
                    eval_interval=1,
                    save_dir=tmpdir,
                    run_mode="step",
                )

            assert captured_terminal_event["event"] == {
                "status": "failed",
                "reason": "oom",
                "text": "Training failed: reason=oom",
                "epoch": 0,
                "step": 5,
                "exception_type": "RuntimeError",
            }

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training failed: reason=oom")
            assert "CUDA out of memory. Tried to allocate 1.00 GiB" not in log_text

    def test_train_runner_emits_nan_detected_terminal_event_in_epoch_mode(self, monkeypatch):
        captured_terminal_event = {}
        original_emit = runner_module._emit_terminal_event
        eval_call_count = {"count": 0}

        def _capture_terminal_event(logger, terminal_event):
            captured_terminal_event["event"] = terminal_event
            return original_emit(logger, terminal_event)

        def _capture_eval(self, signal):
            eval_call_count["count"] += 1
            return original_eval(self, signal)

        original_eval = runner_module.RunningAgent._run_evaluation_and_update
        monkeypatch.setattr(runner_module, "_emit_terminal_event", _capture_terminal_event)
        monkeypatch.setattr(runner_module.RunningAgent, "_run_evaluation_and_update", _capture_eval)

        with tempfile.TemporaryDirectory() as tmpdir:
            task = NaNLossTask(nan_on_loss_call=1)
            model = SimpleModel(input_dim=10)
            loss_fn = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=2,
                eval_interval=1,
                save_interval=1,
                save_dir=tmpdir,
                run_mode="epoch",
            )

            assert result["early_stopped"] is False
            assert result["terminal_event"] == {
                "status": "failed",
                "reason": "nan_detected",
                "text": "Training failed: reason=nan_detected",
                "epoch": result["final_epoch"],
                "step": result["final_step"],
            }
            assert captured_terminal_event["event"] == result["terminal_event"]
            assert eval_call_count["count"] == 0
            assert list(Path(tmpdir).glob("*.pt")) == []

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training failed: reason=nan_detected")
            assert "NaN detected before evaluation on ranks=[0]" in log_text

    def test_train_runner_emits_nan_detected_terminal_event_in_step_mode(self, monkeypatch):
        captured_terminal_event = {}
        original_emit = runner_module._emit_terminal_event
        eval_call_count = {"count": 0}

        def _capture_terminal_event(logger, terminal_event):
            captured_terminal_event["event"] = terminal_event
            return original_emit(logger, terminal_event)

        def _capture_eval(self, signal):
            eval_call_count["count"] += 1
            return original_eval(self, signal)

        original_eval = runner_module.RunningAgent._run_evaluation_and_update
        monkeypatch.setattr(runner_module, "_emit_terminal_event", _capture_terminal_event)
        monkeypatch.setattr(runner_module.RunningAgent, "_run_evaluation_and_update", _capture_eval)

        with tempfile.TemporaryDirectory() as tmpdir:
            task = NaNLossTask(nan_on_loss_call=2, num_samples=80)
            model = SimpleModel(input_dim=10)
            loss_fn = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_steps=10,
                eval_interval=2,
                save_interval=2,
                save_dir=tmpdir,
                run_mode="step",
            )

            assert result["early_stopped"] is False
            assert result["terminal_event"] == {
                "status": "failed",
                "reason": "nan_detected",
                "text": "Training failed: reason=nan_detected",
                "epoch": result["final_epoch"],
                "step": result["final_step"],
            }
            assert captured_terminal_event["event"] == result["terminal_event"]
            assert eval_call_count["count"] == 0
            assert list(Path(tmpdir).glob("*.pt")) == []

            log_text = self._read_debug_log(tmpdir)
            self._assert_single_terminal_line(log_text, "Training failed: reason=nan_detected")
            assert "NaN detected before evaluation on ranks=[0]" in log_text

    def test_train_runner_auto_offload_default_is_false(self, monkeypatch):
        captured = {}

        class _FakeAgent:
            def __init__(self, *args, auto_offload=True, **kwargs):  # noqa: ARG002
                captured["auto_offload"] = auto_offload
                self.state = kwargs.get("state") or RunningState()
                self.best_model_tracker = Mock()
                self.train_loader = kwargs["task"].train_loader

            def run(self):
                self.state.epoch = 1
                return False

        monkeypatch.setattr("qqtools.plugins.qpipeline.runner.runner.RunningAgent", _FakeAgent)

        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=1,
                eval_interval=1,
                save_dir=tmpdir,
                run_mode="epoch",
            )

        assert captured["auto_offload"] is False

    def test_train_runner_auto_offload_can_be_enabled(self, monkeypatch):
        captured = {}

        class _FakeAgent:
            def __init__(self, *args, auto_offload=True, **kwargs):  # noqa: ARG002
                captured["auto_offload"] = auto_offload
                self.state = kwargs.get("state") or RunningState()
                self.best_model_tracker = Mock()
                self.train_loader = kwargs["task"].train_loader

            def run(self):
                self.state.epoch = 1
                return False

        monkeypatch.setattr("qqtools.plugins.qpipeline.runner.runner.RunningAgent", _FakeAgent)

        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=1,
                eval_interval=1,
                save_dir=tmpdir,
                run_mode="epoch",
                auto_offload=True,
            )

        assert captured["auto_offload"] is True

    def test_train_runner_writes_eval_sheetdata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()

            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=2,
                eval_interval=1,
                save_dir=tmpdir,
                run_mode="epoch",
                log_granularity=["eval"],
            )

            metrics_file = Path(tmpdir) / "metrics.jsonl"
            assert metrics_file.exists()

            rows = self._read_metrics_rows(metrics_file)
            assert len(rows) >= 1
            evaluations = [row for row in rows if row["event"] == "evaluation"]
            assert evaluations
            assert evaluations[0]["evaluation"]["models"][0]["stages"][0]["score"] is not None

    def test_train_runner_writes_batch_sheetdata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()

            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_steps=4,
                eval_interval=10,
                save_dir=tmpdir,
                run_mode="step",
                log_granularity=["batch"],
            )

            metrics_file = Path(tmpdir) / "metrics.jsonl"
            assert metrics_file.exists()

            rows = self._read_metrics_rows(metrics_file)
            assert len(rows) >= 1
            assert any(row["event"] == "train_batch" and "loss" in row["metrics"] for row in rows)

    def test_train_runner_rank_nonzero_skips_sheetdata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()
            args = self._make_args()
            args.rank = 1

            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=args,
                max_steps=4,
                eval_interval=2,
                save_dir=tmpdir,
                run_mode="step",
                log_granularity=["eval", "batch"],
            )

            metrics_file = Path(tmpdir) / "metrics.jsonl"
            assert not metrics_file.exists()

    def test_train_runner_with_gradient_clipping(self):
        """Test train_runner with gradient clipping"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(lr=0.1)

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=2,
                clip_grad=1.0,
                eval_interval=1,
                save_dir=tmpdir,
            )

            assert result["best_monitored_metric"] is not None

    def test_train_runner_with_lrscheduler(self):
        """Test train_runner with a learning rate scheduler"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(lr=0.01)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)

            result = train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                scheduler_step_on="optimizer_step",
                args=self.args,
                max_epochs=2,
                eval_interval=1,
                save_dir=tmpdir,
            )

            assert result["best_monitored_metric"] is not None
            # Default non-plateau schedulers now follow optimizer-step semantics.
            final_lr = optimizer.param_groups[0]["lr"]
            assert final_lr < 0.01

    def test_train_runner_with_warmup_cosine_lrscheduler(self):
        """Test train_runner with a warmup cosine learning rate scheduler"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(lr=0.01)

            warmup_epochs = 1
            total_epochs = 5
            warmup_steps = len(task.train_loader) * warmup_epochs
            cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=(total_epochs - warmup_epochs) * len(task.train_loader),
                eta_min=0.0001,
            )
            warmup = optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.1,
                total_iters=warmup_steps,
            )
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, cosine_scheduler],
                milestones=[warmup_steps],
            )

            # Run for a few epochs to observe LR changes
            max_epochs = 3  # Test with 3 epochs
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                scheduler_step_on="optimizer_step",
                args=self.args,
                max_epochs=max_epochs,
                eval_interval=1,
                save_dir=tmpdir,
            )

            final_lr = optimizer.param_groups[0]["lr"]
            initial_lr = 0.01

            assert final_lr < initial_lr
            print(f"Final LR for warmup cosine scheduler: {final_lr}")

    def test_train_runner_with_cosine_lrscheduler(self):
        """Test train_runner with a standard CosineAnnealingLR scheduler"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(lr=0.01)

            # Using standard PyTorch CosineAnnealingLR
            max_epochs = 5
            total_steps = max_epochs * len(task.train_loader)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=0.0001)

            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                scheduler_step_on="optimizer_step",
                args=self.args,
                max_epochs=max_epochs,
                eval_interval=1,
                save_dir=tmpdir,
            )

            final_lr = optimizer.param_groups[0]["lr"]
            # After 5 epochs, the LR should be close to eta_min (0.0001)
            assert final_lr == pytest.approx(0.0001, abs=1e-5)
            print(f"Final LR for cosine scheduler: {final_lr}")

    def test_train_runner_non_plateau_scheduler_defaults_to_optimizer_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(lr=0.01)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                scheduler_step_on="optimizer_step",
                args=self.args,
                max_steps=4,
                eval_interval=3,
                save_dir=tmpdir,
                run_mode="step",
            )

            assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01 * (0.5**4))

    def test_train_runner_non_plateau_scheduler_can_step_on_valid_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components(lr=0.01)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                scheduler_step_on="valid_end",
                args=self.args,
                max_steps=4,
                eval_interval=2,
                save_dir=tmpdir,
                run_mode="step",
            )

            assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01 * (0.5**2))

    def test_missing_target_logs_each_consumer_boundary(self):
        task, model, loss_fn, _ = self._create_training_components()
        task.val_loader = None
        task.test_loader = None
        args = copy.deepcopy(self.args)
        args.optim = qt.qDict(
            {
                "optimizer": "adam",
                "optimizer_params": {"lr": 0.01},
                "scheduler": "plateau",
                "scheduler_params": {"mode": "min", "factor": 0.1, "patience": 1},
            }
        )
        logger = Mock()

        with tempfile.TemporaryDirectory() as tmpdir:
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                args=args,
                logger=logger,
                max_epochs=1,
                eval_interval=1,
                save_dir=tmpdir,
            )

        expected_boundary = ("val_metric", 0, len(task.train_loader))
        assert (
            "BestModelTracker skipped: target=%r default=skip_compare_and_checkpoint epoch=%s step=%s.",
            *expected_boundary,
        ) in [call.args for call in logger.debug.call_args_list]
        assert (
            "Plateau scheduler skipped: target=%r default=skip_metric_step epoch=%s step=%s.",
            *expected_boundary,
        ) in [call.args for call in logger.debug.call_args_list]
        assert (
            "EarlyStopper skipped: target=%r default=skip_patience_update epoch=%s step=%s.",
            *expected_boundary,
        ) in [call.args for call in logger.debug.call_args_list]

    def test_train_runner_with_plateau_lrscheduler(self):
        """Test train_runner with a declarative plateau scheduler"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, _ = self._create_training_components(lr=0.01)
            args = copy.deepcopy(self.args)
            args.optim = qt.qDict(
                {
                    "optimizer": "adam",
                    "optimizer_params": {"lr": 0.01},
                    "scheduler": "plateau",
                    "scheduler_params": {"mode": "min", "factor": 0.1, "patience": 1},
                }
            )

            max_epochs = 5
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                args=args,
                max_epochs=max_epochs,
                eval_interval=1,
                save_interval=1,
                save_dir=tmpdir,
            )

            ckps = sorted(Path(tmpdir).glob("epoch*_step*.pt"))
            assert ckps
            saved = torch.load(ckps[-1], map_location="cpu", weights_only=True)
            assert saved["optim_runtime_kind"] == "bound"
            final_lr = saved["optimizer_state_dict"]["param_groups"][0]["lr"]
            # After some epochs, the LR should have been reduced due to plateau
            # Since patience is 1, and we run for 5 epochs, it should reduce multiple times.
            # Initial LR: 0.01
            # After 1st reduction: 0.001
            # After 2nd reduction: 0.0001
            # etc.
            # Let's verify it's significantly lower than the initial LR.
            assert final_lr < 0.01
            print(f"Final LR for plateau scheduler: {final_lr}")

    def test_train_runner_without_runner_config_raises(self):
        """Test train_runner raises when args.runner is missing"""
        with tempfile.TemporaryDirectory() as tmpdir:
            task, model, loss_fn, optimizer = self._create_training_components()
            args_without_runner = argparse.Namespace(
                device=torch.device("cpu"),
                rank=0,
                ckp_file=None,
                init_file=None,
            )

            with pytest.raises(AttributeError):
                train_runner(
                    model=model,
                    task=task,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    args=args_without_runner,
                    max_epochs=1,
                    eval_interval=1,
                    save_dir=tmpdir,
                )

    def test_train_runner_rejects_non_boolean_ddp_eval_dedup(self):
        self.args.runner.ddp_eval_dedup = "false"
        task, model, loss_fn, optimizer = self._create_training_components()

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            pytest.raises(ValueError, match="runner.ddp_eval_dedup must be a boolean"),
        ):
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                optimizer=optimizer,
                args=self.args,
                max_epochs=1,
                eval_interval=1,
                save_dir=tmpdir,
            )


# ============================================================================
# Tests for Config and RunMode
# ============================================================================


class TestConfigAndMode:
    """Test RunMode and RunConfig"""

    def test_run_mode_enum(self):
        """Test RunMode enum"""
        assert RunMode.EPOCH.value == "epoch"
        assert RunMode.STEP.value == "step"

    def test_run_config_string_conversion(self):
        """Test RunConfig string to enum conversion"""
        # RunConfig is frozen, so we pass run_mode as a string
        config = RunConfig(run_mode="epoch")
        assert isinstance(config.run_mode, RunMode)
        assert config.run_mode == RunMode.EPOCH


class TestTrainRunnerPolicy:
    """Test policy resolution and boundary validation for train_runner."""

    @pytest.mark.parametrize(
        "run_mode,max_epochs,max_steps,expected_message",
        [
            ("epoch", "2", None, "max_epochs must be a positive integer"),
            ("epoch", 0, None, "max_epochs must be a positive integer"),
            ("epoch", -1, None, "max_epochs must be a positive integer"),
            ("step", "2", 3, "max_epochs must be a positive integer when specified in run_mode='step'"),
            ("step", 0, 3, "max_epochs must be a positive integer when specified in run_mode='step'"),
            ("step", -1, 3, "max_epochs must be a positive integer when specified in run_mode='step'"),
            ("step", None, "3", "max_steps must be a positive integer"),
            ("step", None, 0, "max_steps must be a positive integer"),
            ("step", None, -2, "max_steps must be a positive integer"),
        ],
    )
    def test_rejects_invalid_active_boundaries(
        self,
        run_mode,
        max_epochs,
        max_steps,
        expected_message,
    ):
        with pytest.raises(ValueError, match=expected_message):
            _resolve_train_runner_policy(
                run_mode=run_mode,
                max_epochs=max_epochs,
                max_steps=max_steps,
                eval_interval=1,
                save_interval=1,
            )

    def test_requires_max_epochs_for_epoch_mode(self):
        with pytest.raises(ValueError, match="max_epochs must be specified when run_mode='epoch'"):
            _resolve_train_runner_policy(
                run_mode="epoch",
                max_epochs=None,
                max_steps=5,
                eval_interval=1,
                save_interval=1,
            )

    def test_requires_max_steps_for_step_mode(self):
        with pytest.raises(ValueError, match="max_steps must be specified when run_mode='step'"):
            _resolve_train_runner_policy(
                run_mode="step",
                max_epochs=None,
                max_steps=None,
                eval_interval=1,
                save_interval=1,
            )

    @pytest.mark.parametrize(
        "eval_interval,save_interval,expected_message",
        [
            (True, 1, "eval_interval must be a positive integer"),
            (1, True, "save_interval must be a positive integer"),
        ],
    )
    def test_rejects_bool_interval_values(
        self,
        eval_interval,
        save_interval,
        expected_message,
    ):
        with pytest.raises(ValueError, match=expected_message):
            _resolve_train_runner_policy(
                run_mode="epoch",
                max_epochs=2,
                max_steps=None,
                eval_interval=eval_interval,
                save_interval=save_interval,
            )

    def test_keeps_step_secondary_epoch_boundary_and_defaults(self):
        (
            resolved_run_mode,
            effective_eval_interval,
            effective_save_interval,
            effective_max_epochs,
            effective_max_steps,
            policy_warnings,
        ) = _resolve_train_runner_policy(
            run_mode="step",
            max_epochs=5,
            max_steps=4,
            eval_interval=2,
            save_interval=None,
        )

        assert resolved_run_mode == RunMode.STEP
        assert effective_eval_interval == 2
        assert effective_save_interval == 2
        assert effective_max_epochs == 5
        assert effective_max_steps == 4
        assert len(policy_warnings) == 1
        assert "secondary stopping boundary" in policy_warnings[0]

    def test_keeps_step_mode_with_explicit_max_steps_and_no_epoch_cap(self):
        (
            resolved_run_mode,
            effective_eval_interval,
            effective_save_interval,
            effective_max_epochs,
            effective_max_steps,
            policy_warnings,
        ) = _resolve_train_runner_policy(
            run_mode="step",
            max_epochs=None,
            max_steps=4,
            eval_interval=2,
            save_interval=None,
        )

        assert resolved_run_mode == RunMode.STEP
        assert effective_eval_interval == 2
        assert effective_save_interval == 2
        assert effective_max_epochs is None
        assert effective_max_steps == 4
        assert policy_warnings == []

    def test_infers_step_mode_max_steps_with_accum_grad_and_keeps_epoch_cap(self):
        task = SimpleTask(num_samples=100, num_features=10)

        inferred_max_steps, retained_max_epochs, warnings = _resolve_step_mode_max_steps(
            run_mode="step",
            task=task,
            max_epochs=3,
            max_steps=None,
            accum_grad=2,
        )

        expected_steps = ((len(task.train_loader) + 2 - 1) // 2) * 3
        assert inferred_max_steps == expected_steps
        assert retained_max_epochs == 3
        assert len(warnings) == 1
        assert "accum_grad=2" in warnings[0]

    def test_infer_step_mode_max_steps_requires_train_loader_len(self):
        task = SimpleNamespace(train_loader=object())

        with pytest.raises(
            ValueError,
            match="provide max_steps explicitly or ensure len\\(task.train_loader\\) is available as a positive integer",
        ):
            _resolve_step_mode_max_steps(
                run_mode="step",
                task=task,
                max_epochs=3,
                max_steps=None,
                accum_grad=1,
            )


class TestPeriodicTrigger:
    """Test periodic trigger semantics shared by train loop and listeners."""

    @pytest.mark.parametrize(
        "run_mode,interval,global_step,epoch,is_epoch_end,expected",
        [
            (RunMode.STEP, 2, 0, 0, False, False),
            (RunMode.STEP, 2, 2, 0, False, True),
            (RunMode.STEP, 1, 1, 0, False, True),
            (RunMode.EPOCH, 2, 0, 0, True, False),
            (RunMode.EPOCH, 2, 0, 1, True, True),
            (RunMode.EPOCH, 2, 0, 1, False, False),
            (RunMode.STEP, None, 3, 0, False, False),
        ],
    )
    def test_is_periodic_trigger(self, run_mode, interval, global_step, epoch, is_epoch_end, expected):
        assert (
            _is_periodic_trigger(
                run_mode=run_mode,
                interval=interval,
                global_step=global_step,
                epoch=epoch,
                is_epoch_end=is_epoch_end,
            )
            == expected
        )

    def test_metrics_jsonl_observer_uses_completed_step_trigger_semantics(self):
        metrics_logger = Mock()
        run_config = RunConfig(run_mode=RunMode.STEP, eval_interval=2, max_steps=4)
        observer = MetricsJsonlObserver(
            logger=metrics_logger,
            run_config=run_config,
            log_granularity=["eval", "batch"],
        )

        context = TrainBoundaryCommittedFact(
            epoch=0,
            global_step=2,
            batch_index=0,
            total_batches=2,
            batch_metrics={"loss": 1.0},
            did_optimizer_step=True,
            lr=None,
        )
        observer.on_train_boundary(context)

        metrics_logger.write.assert_not_called()

    def test_metrics_jsonl_observer_preserves_non_step_microbatches_under_accum_grad(self):
        metrics_logger = Mock()
        run_config = RunConfig(run_mode=RunMode.STEP, eval_interval=2, max_steps=3, accum_grad=2)
        observer = MetricsJsonlObserver(
            logger=metrics_logger,
            run_config=run_config,
            log_granularity=["eval", "batch"],
        )

        # Six microbatches with accum_grad=2: optimizer steps occur at microbatches 2 (step=1), 4 (step=2), 6 (step=3).
        # Only microbatch 4 triggers evaluation (step=2, did_optimizer_step=True); microbatch 5 (step=2, False) must log.
        schedule = [
            (0, 0, False),
            (1, 1, True),
            (2, 1, False),
            (3, 2, True),
            (4, 2, False),
            (5, 3, True),
        ]
        for batch_index, global_step, did_optimizer_step in schedule:
            observer.on_train_boundary(
                TrainBoundaryCommittedFact(
                    epoch=0,
                    global_step=global_step,
                    batch_index=batch_index,
                    total_batches=6,
                    batch_metrics={"loss": float(batch_index + 1)},
                    did_optimizer_step=did_optimizer_step,
                    lr=0.01,
                )
            )

        written_losses = [call.args[0]["metrics"]["loss"] for call in metrics_logger.write.call_args_list]
        assert written_losses == [1.0, 2.0, 3.0, 5.0, 6.0]


class TestRunningAgentPerformanceOptimizations:
    def setup_method(self):
        self.task = SimpleTask(num_samples=100, num_features=10)
        self.model = SimpleModel(input_dim=10)
        self.loss_fn = nn.MSELoss()
        self.device = torch.device("cpu")

    def _build_agent(self, max_steps: int = 20) -> RunningAgent:
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        config = RunConfig(
            run_mode=RunMode.STEP,
            max_steps=max_steps,
            eval_interval=10_000,
            print_freq=10_000,
        )
        return RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=self.loss_fn,
            optimizer=optimizer,
            config=config,
            device=self.device,
        )

    def test_eval_loop_skips_progress_fact_when_no_observer(self):
        agent = self._build_agent(max_steps=1)
        results = agent._evaluate_loader(
            agent.model,
            self.task.val_loader,
            stage="val",
        )
        assert "mse" in results

    def test_eval_loop_emits_scalar_progress_metrics_when_listener_registered(self):
        captured_progress_metrics = []
        observers = ObserverBindings()
        observers.bind("progress_tick", lambda fact: captured_progress_metrics.append(fact.batch_metrics))
        observers.freeze()
        agent = RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=self.loss_fn,
            optimizer=optim.Adam(self.model.parameters(), lr=0.001),
            config=RunConfig(max_steps=1, print_freq=10_000),
            device=self.device,
            observers=observers,
        )
        results = agent._evaluate_loader(
            agent.model,
            self.task.val_loader,
            stage="val",
        )

        assert "mse" in results
        assert len(captured_progress_metrics) == len(self.task.val_loader)
        for progress_metrics in captured_progress_metrics:
            assert progress_metrics is not None
            assert all(isinstance(metric_value, float) for metric_value in progress_metrics.values())

    def test_eval_loop_works_with_and_without_progress_observer(self):
        agent_fast = self._build_agent(max_steps=1)
        fast_results = agent_fast._evaluate_loader(
            agent_fast.model,
            self.task.val_loader,
            stage="val",
        )

        observers = ObserverBindings()
        observers.bind("progress_tick", lambda fact: None)
        observers.freeze()
        agent_slow = RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=self.loss_fn,
            optimizer=optim.Adam(self.model.parameters(), lr=0.001),
            config=RunConfig(max_steps=1, print_freq=10_000),
            device=self.device,
            observers=observers,
        )
        slow_results = agent_slow._evaluate_loader(
            agent_slow.model,
            self.task.val_loader,
            stage="val",
        )

        assert "mse" in fast_results
        assert "mse" in slow_results

    def test_train_progress_tick_skips_avg_gather_on_non_table_batches(self):
        task = SimpleTask(num_samples=136, num_features=10)
        assert len(task.train_loader) == 6

        ticks = []
        tables = []
        observers = ObserverBindings()
        observers.bind("progress_tick", ticks.append)
        observers.bind("table_update", tables.append)
        observers.freeze()

        model = SimpleModel(input_dim=10)
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=self.loss_fn,
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(run_mode=RunMode.EPOCH, max_epochs=1, eval_interval=100, print_freq=4),
            device=self.device,
            observers=observers,
        )
        gather_calls = []
        original_gather = agent.train_avg_bank.gather_average

        def counted_gather(*args, **kwargs):
            gather_calls.append(agent.state.batch_idx_in_epoch)
            return original_gather(*args, **kwargs)

        agent.train_avg_bank.gather_average = counted_gather
        agent.run()

        assert len(ticks) == 6
        assert len(tables) == 2
        # Batches 1,2,3,5 have average_metrics=None; batches 4 (print_freq) and 6 (epoch end) share frozen averages.
        assert [t.average_metrics is None for t in ticks] == [True, True, True, False, True, False]
        assert ticks[3] is tables[0]
        assert ticks[5] is tables[1]
        # Calls: batch 4 (table), batch 6 (table), and batch 6 (_finalize_epoch).
        assert gather_calls == [4, 6, 6]

        # When only progress_tick is bound (no table_update), zero batch-time gathers occur even on print_freq multiples.
        tick_only = []
        tick_only_observers = ObserverBindings()
        tick_only_observers.bind("progress_tick", tick_only.append)
        tick_only_observers.freeze()
        model2 = SimpleModel(input_dim=10)
        agent2 = RunningAgent(
            model=model2,
            task=task,
            loss_fn=self.loss_fn,
            optimizer=optim.Adam(model2.parameters(), lr=0.001),
            config=RunConfig(run_mode=RunMode.EPOCH, max_epochs=1, eval_interval=100, print_freq=2),
            device=self.device,
            observers=tick_only_observers,
        )
        gather_calls_2 = []
        original_gather_2 = agent2.train_avg_bank.gather_average

        def counted_gather_2(*args, **kwargs):
            gather_calls_2.append(agent2.state.batch_idx_in_epoch)
            return original_gather_2(*args, **kwargs)

        agent2.train_avg_bank.gather_average = counted_gather_2
        agent2.run()

        assert len(tick_only) == 6
        assert all(t.average_metrics is None for t in tick_only)
        # Only the single _finalize_epoch gather at batch 6 runs.
        assert gather_calls_2 == [6]

    def test_eval_progress_tick_skips_avg_gather_on_non_table_batches(self, monkeypatch):
        from qqtools.plugins.qpipeline.runner.runner_utils.ddpdeduper import EvalDedupRuntime

        task = SimpleTask(num_samples=256, num_features=10)
        val_batches = len(task.val_loader)
        assert val_batches >= 3

        ticks = []
        tables = []
        observers = ObserverBindings()
        observers.bind("progress_tick", ticks.append)
        observers.bind("table_update", tables.append)
        observers.freeze()

        agent = RunningAgent(
            model=self.model,
            task=task,
            loss_fn=self.loss_fn,
            optimizer=optim.Adam(self.model.parameters(), lr=0.001),
            config=RunConfig(run_mode=RunMode.EPOCH, max_epochs=1, print_freq=val_batches),
            device=self.device,
            observers=observers,
        )
        gather_count = 0
        original_gather = EvalDedupRuntime.gather_avg_bank

        def counted_eval_gather(self_rt, *args, **kwargs):
            nonlocal gather_count
            gather_count += 1
            return original_gather(self_rt, *args, **kwargs)

        monkeypatch.setattr(EvalDedupRuntime, "gather_avg_bank", counted_eval_gather)
        agent._evaluate_loader(agent.model, task.val_loader, stage="val")

        assert len(ticks) == val_batches
        assert len(tables) == 1
        assert all(t.average_metrics is None for t in ticks[:-1])
        assert ticks[-1].average_metrics is not None
        assert ticks[-1] is tables[0]
        # Final table_update gather is reused at evaluation completion (no duplicate gather).
        assert gather_count == 1

        # Empty loader still runs one finalization gather cleanly.
        gather_count = 0
        assert agent._evaluate_loader(agent.model, [], stage="val") == {}
        assert gather_count == 1

    def test_raw_metric_keys_do_not_overwrite_train_score_or_current_train_loss(self):
        from qqtools.plugins.qpipeline.runner.hooks import RunnerHooks
        from qqtools.plugins.qpipeline.types import Stage

        class ReservedKeyTask(SimpleTask):
            def batch_metric(self, out, batch_data):
                return {
                    "metric": (torch.tensor(123.0), 1),
                    "loss": (torch.tensor(999.0), 1),
                    "batch_time": (torch.tensor(888.0), 1),
                }

            def post_metrics_to_value(self, result, *, stage: Stage):
                if stage is Stage.TRAIN:
                    return 0.4
                return 0.25

        task = ReservedKeyTask(num_samples=48, num_features=10)
        model = SimpleModel(input_dim=10)
        val_hook_losses = []
        val_evaluations = []
        boundary_hook_losses = []
        hooks = RunnerHooks()

        def _capture_val(ctx):
            val_hook_losses.append(ctx.latest_train_loss)
            val_evaluations.append(ctx.evaluation)

        hooks.set_after_validation_hook(_capture_val, provider_id="test.loss")
        hooks.set_boundary_cursor_hook(
            lambda ctx: boundary_hook_losses.append(ctx.latest_train_loss), provider_id="test.loss"
        )
        hooks.freeze()
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=self.loss_fn,
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(run_mode=RunMode.EPOCH, max_epochs=1, eval_interval=1, print_freq=100),
            device=self.device,
            hooks=hooks,
        )
        agent.run()

        # Raw "metric": 123.0 must never overwrite task-derived train score 0.4.
        assert agent.state.current_train_metric == pytest.approx(0.4)
        # Raw "loss": 999.0 and "batch_time": 888.0 must not mix into runner-owned AvgBank averages or state loss.
        assert agent.state.current_train_loss is not None
        assert agent.state.current_train_loss < 100.0
        assert len(val_evaluations) == 1
        assert val_evaluations[0].training is not None
        assert val_evaluations[0].training.metrics["loss"] < 100.0
        assert val_evaluations[0].training.metrics["batch_time"] < 100.0
        # Best/regular NaN guard hook contexts at the epoch-end boundary receive identical latest_train_loss.
        assert len(val_hook_losses) == 1
        assert len(boundary_hook_losses) == len(task.train_loader)
        assert val_hook_losses[0] == boundary_hook_losses[-1] == agent.state.current_train_loss


class TestWarmupAvgBankReset:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.model = SimpleModel()
        self.task = SimpleTask(num_samples=48, num_features=10)
        self.loss_fn = nn.MSELoss()
        self.device = torch.device("cpu")

    def _build_agent_with_warmup(self, warmup_steps: int) -> RunningAgent:
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100)
        config = RunConfig(
            run_mode=RunMode.STEP,
            max_steps=100,
            eval_interval=10_000,
            print_freq=10_000,
        )
        return RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=self.loss_fn,
            optim_runtime=BoundRuntime(
                optimizer=optimizer,
                scheduler=scheduler,
                step_on="optimizer_step",
            ),
            warmup_reset_step=warmup_steps if warmup_steps > 0 else None,
            config=config,
            device=self.device,
        )

    def test_warmup_reset_guard_is_enabled_when_warmup_enabled(self):
        agent = self._build_agent_with_warmup(warmup_steps=5)
        assert agent._should_reset_avg_after_warmup is True

    def test_warmup_reset_guard_is_disabled_when_no_scheduler(self):
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        config = RunConfig(
            run_mode=RunMode.STEP,
            max_steps=100,
            eval_interval=10_000,
            print_freq=10_000,
        )
        agent = RunningAgent(
            model=self.model,
            task=self.task,
            loss_fn=self.loss_fn,
            optimizer=optimizer,
            config=config,
            device=self.device,
        )
        assert agent._should_reset_avg_after_warmup is False

    def test_warmup_reset_guard_disables_after_warmup_ends(self):
        agent = self._build_agent_with_warmup(warmup_steps=3)

        # Simulate warmup steps by advancing completed optimizer step count
        agent.state.global_step = 3

        agent._reset_avg_after_warmup()
        assert agent._should_reset_avg_after_warmup is False

    def test_warmup_reset_guard_resets_avg_bank_on_warmup_end(self):
        agent = self._build_agent_with_warmup(warmup_steps=2)

        # Accumulate some data in avg_bank
        agent.train_avg_bank.add("loss", 1.5, 1.0)
        agent.train_avg_bank.add("loss", 2.0, 1.0)
        assert agent.train_avg_bank.avgMeters  # non-empty

        # Advance past warmup
        agent.state.global_step = 2

        agent._reset_avg_after_warmup()

        # avg_bank should have been reset
        assert not agent.train_avg_bank.avgMeters

    def test_warmup_reset_guard_stays_enabled_during_warmup(self):
        agent = self._build_agent_with_warmup(warmup_steps=5)

        # Only advance 2 steps — still in warmup
        agent.state.global_step = 2

        agent.train_avg_bank.add("loss", 1.0, 1.0)

        agent._reset_avg_after_warmup()

        # Still in warmup — the guard must not reset the metrics.
        assert agent._should_reset_avg_after_warmup is True
        assert agent.train_avg_bank.avgMeters

    def test_warmup_reset_only_clears_train_avg_bank_preserving_interval_and_tensor_banks(self):
        class CacheEnabledTask(SimpleTask):
            def batch_cache(self, out, batch_data):
                return {"pred": out["pred"].detach()}

            def epoch_metric(self, cached_data):
                return {"cached_count": float(cached_data["pred"].shape[0])}

        self.task = CacheEnabledTask(num_samples=48, num_features=10)
        agent = self._build_agent_with_warmup(warmup_steps=2)
        assert agent.train_tensor_bank is not None

        agent.train_avg_bank.add("mae", 1.5, 2.0)
        agent.interval_avg_bank.add("mae", 3.0, 4.0)
        agent.train_tensor_bank.add({"pred": torch.tensor([[1.0], [2.0]])})

        agent.state.global_step = 2

        agent._reset_avg_after_warmup()

        assert agent._should_reset_avg_after_warmup is False
        assert not agent.train_avg_bank.avgMeters
        assert agent.interval_avg_bank.gather_average(False) == {"mae": 3.0}
        assert "pred" in agent.train_tensor_bank.bank
        assert len(agent.train_tensor_bank.bank["pred"]) == 1


class _CountingScalarTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, value: float):
        return torch.Tensor._make_subclass(cls, torch.tensor(float(value)), require_grad=False)

    def __init__(self, value: float):
        del value
        self.item_calls = 0

    def item(self):
        self.item_calls += 1
        return super().item()


class TestSinglePassMetricScalarizationAndAccumGrad:
    def test_train_and_eval_batch_scalarize_tensor_values_and_counts_once(self):
        recorded_train_tensors: list[dict[str, _CountingScalarTensor]] = []
        recorded_eval_tensors: list[dict[str, _CountingScalarTensor]] = []

        class CountingMetricTask(SimpleTask):
            def __init__(self):
                super().__init__(num_samples=32, num_features=10)
                self.in_eval = False

            def batch_metric(self, out, batch_data):
                del out, batch_data
                mae_val = _CountingScalarTensor(2.5)
                mae_cnt = _CountingScalarTensor(4.0)
                loss_val = _CountingScalarTensor(999.0)
                loss_cnt = _CountingScalarTensor(7.0)
                bt_val = _CountingScalarTensor(888.0)
                bt_cnt = _CountingScalarTensor(5.0)
                bucket = {
                    "mae_val": mae_val,
                    "mae_cnt": mae_cnt,
                    "loss_val": loss_val,
                    "loss_cnt": loss_cnt,
                    "bt_val": bt_val,
                    "bt_cnt": bt_cnt,
                }
                if self.in_eval:
                    recorded_eval_tensors.append(bucket)
                    return {"mae": (mae_val, mae_cnt)}
                recorded_train_tensors.append(bucket)
                return {
                    "mae": (mae_val, mae_cnt),
                    "loss": (loss_val, loss_cnt),
                    "batch_time": (bt_val, bt_cnt),
                }

        model = SimpleModel()
        task = CountingMetricTask()
        observers = ObserverBindings()
        progress_facts = []
        table_facts = []
        observers.bind("progress_tick", progress_facts.append)
        observers.bind("table_update", table_facts.append)
        observers.freeze()

        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(run_mode=RunMode.STEP, max_steps=10, eval_interval=100, print_freq=1),
            device=torch.device("cpu"),
            observers=observers,
        )

        first_batch = next(iter(task.train_loader))

        # emit_events=True: contributing value/count scalarized once; discarded reserved keys never scalarized.
        agent.state.batch_idx_in_epoch = 1
        batch_metrics, _ = agent._train_one_batch(first_batch, total_batches=1, emit_events=True)
        emitted = recorded_train_tensors[-1]
        assert emitted["mae_val"].item_calls == 1
        assert emitted["mae_cnt"].item_calls == 1
        assert emitted["loss_val"].item_calls == 0
        assert emitted["loss_cnt"].item_calls == 0
        assert emitted["bt_val"].item_calls == 0
        assert emitted["bt_cnt"].item_calls == 0
        assert batch_metrics["mae"] == pytest.approx(2.5)
        assert batch_metrics["loss"] < 100.0
        assert batch_metrics["batch_time"] < 100.0
        assert agent.train_avg_bank.gather_average(False)["mae"] == pytest.approx(2.5)
        assert agent.interval_avg_bank.gather_average(False)["mae"] == pytest.approx(2.5)
        assert agent.train_avg_bank.avgMeters["loss"].count == len(first_batch[0])
        assert agent.train_avg_bank.avgMeters["batch_time"].count == pytest.approx(1.0)

        # emit_events=False: non-reserved values extracted once, loss skipped, no count scalarization.
        agent.state.batch_idx_in_epoch = 2
        suppressed_metrics, _ = agent._train_one_batch(first_batch, total_batches=2, emit_events=False)
        suppressed = recorded_train_tensors[-1]
        assert suppressed["mae_val"].item_calls == 1
        assert suppressed["mae_cnt"].item_calls == 0
        assert suppressed["loss_val"].item_calls == 0
        assert suppressed["loss_cnt"].item_calls == 0
        assert suppressed["bt_val"].item_calls == 1
        assert suppressed["bt_cnt"].item_calls == 0
        assert suppressed_metrics["batch_time"] == pytest.approx(888.0)

        # Evaluation batch with both progress_tick and table_update active: 1x value and 1x count per batch.
        task.in_eval = True
        eval_metrics = agent._evaluate_loader(model, task.val_loader, Stage.VAL)
        assert eval_metrics["mae"] == pytest.approx(2.5)
        assert recorded_eval_tensors
        assert len(progress_facts) > 1
        assert len(table_facts) > 1
        for bucket in recorded_eval_tensors:
            assert bucket["mae_val"].item_calls == 1
            assert bucket["mae_cnt"].item_calls == 1

    def test_accum_grad_unequal_counts_and_incomplete_window_record_every_microbatch(self):
        # 3 microbatches with unequal counts (2, 6, 4) under accum_grad=2 (1 complete + 1 incomplete window).
        batches = [
            (torch.randn(2, 10), torch.randn(2, 1)),
            (torch.randn(6, 10), torch.randn(6, 1)),
            (torch.randn(4, 10), torch.randn(4, 1)),
        ]
        mae_values = [1.0, 5.0, 10.0]

        class UnequalAccumTask(SimpleTask):
            def __init__(self):
                super().__init__(num_samples=32, num_features=10)
                self.train_loader = batches
                self.val_loader = batches[:1]
                self.test_loader = batches[:1]
                self._idx = 0

            def batch_metric(self, out, batch_data):
                del out
                count = batch_data["y"].shape[0]
                value = mae_values[self._idx]
                self._idx += 1
                return {"mae": (torch.tensor(value), count), "per_batch": (value, 1)}

            def batch_loss(self, out, batch_data, loss_fn):
                value = out["pred"].sum() * 0 + mae_values[self._idx - 1]
                return {"loss": (value, len(batch_data["y"]))}

        model = SimpleModel()
        task = UnequalAccumTask()
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(
                run_mode=RunMode.EPOCH,
                max_epochs=1,
                eval_interval=99,
                print_freq=100,
                accum_grad=2,
            ),
            device=torch.device("cpu"),
        )

        step_flags = []
        microbatch_losses = []
        for idx, batch in enumerate(batches):
            agent.state.batch_idx_in_epoch = idx + 1
            metrics, did_step = agent._train_one_batch(batch, total_batches=len(batches))
            step_flags.append(did_step)
            microbatch_losses.append(metrics["loss"])

        assert step_flags == [False, True, True]
        expected_mae = (1.0 * 2 + 5.0 * 6 + 10.0 * 4) / (2 + 6 + 4)
        assert microbatch_losses == mae_values
        for bank in (agent.train_avg_bank, agent.interval_avg_bank):
            assert bank.avgMeters["loss"].count == 12
            assert bank.avgMeters["batch_time"].count == 3
            metrics = bank.gather_average(False)
            assert metrics["mae"] == pytest.approx(expected_mae)
            assert metrics["loss"] == pytest.approx(6.0)
            assert metrics["per_batch"] == pytest.approx(16 / 3)
        assert agent._finalize_epoch()["train_loss"] == pytest.approx(6.0)
        assert agent.state.current_train_loss == 10

    def test_named_loss_scalarization_and_reporting_boundaries(self):
        ignored = _CountingScalarTensor(999)
        counts = [_CountingScalarTensor(n) for n in (1, 3)]
        values = []

        class NamedTask(SimpleTask):
            def batch_metric(self, out, batch_data):
                return {"loss.b": (ignored, ignored), "loss.raw": (4, 2)}

            def batch_loss(self, out, batch_data, loss_fn):
                x = out["pred"].sum() * 0
                i = len(values)
                value = (x + (2, 8)[i]).as_subclass(_CountingScalarTensor)
                value.item_calls = 0
                values.append(value)
                return {"loss": {"a": (x + (1, 3)[i], 1), "b": (value, counts[i])}, "aux": x + 999}

            def post_metrics_to_value(self, result, *, stage):
                return result["loss"]

        model = SimpleModel()
        task = NamedTask()
        tables = []
        observers = ObserverBindings()
        observers.bind("table_update", tables.append)
        observers.freeze()
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            optimizer=optim.SGD(model.parameters(), lr=0.1),
            config=RunConfig(print_freq=1, device="cpu"),
            observers=observers,
        )
        for i, batch in enumerate(task.train_loader, 1):
            agent.state.batch_idx_in_epoch = i
            latest, _ = agent._train_one_batch(batch, 2)
            if i == 2:
                break
        assert latest["loss"] == agent.state.current_train_loss == 11
        assert latest["loss.b"] == 8
        assert ignored.item_calls == 0
        assert [v.item_calls for v in values + counts] == [1, 1, 1, 1]
        assert tables[-1].average_metrics["loss"] == 8.5
        assert tables[-1].average_metrics["loss.b"] == 6.5
        assert agent.interval_avg_bank.avgMeters["loss.raw"].count == 4
        epoch = agent._finalize_epoch()
        assert epoch["train_loss"] == epoch["train_metric"] == 8.5
        assert epoch["train_loss.a"] == 2
        assert epoch["train_loss.b"] == 6.5

    def test_single_loss_rejects_malformed_sequences(self):
        from qqtools.plugins.qpipeline.runner.runner_utils.training_loss import prepare_training_loss

        val = torch.tensor(2.0, requires_grad=True)
        terms, backward_loss, invalid = prepare_training_loss(
            {"loss": val}, schema=None, distributed=False, device=torch.device("cpu"), accumulating=False
        )
        assert terms["loss"][1] == 1.0 and backward_loss is val and not invalid

        for accumulating in (False, True):
            for bad in ((), [], (val,), [val], (val, 2, 3), [val, 2, 3]):
                with pytest.raises(ValueError, match=r"loss must be a \(value, count\) pair"):
                    prepare_training_loss(
                        {"loss": bad},
                        schema=None,
                        distributed=False,
                        device=torch.device("cpu"),
                        accumulating=accumulating,
                    )

    def test_evaluate_all_models_preserves_mixed_submodule_modes_with_ema_offload(self):
        from qqtools.plugins.qpipeline.entry_utils.qema import qEMA

        class MixedModeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(10, 4)
                self.frozen_bn = nn.BatchNorm1d(4)
                self.out = nn.Linear(4, 1)

            def forward(self, x):
                return self.out(self.frozen_bn(self.fc(x)))

        model = MixedModeModel()
        model.train(True)
        model.frozen_bn.eval()
        ema_model = qEMA(model, decay=0.9, device=torch.device("cpu"))
        task = SimpleTask(num_samples=48, num_features=10)
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(run_mode=RunMode.EPOCH, max_epochs=1, use_ema=True),
            device=torch.device("cpu"),
            ema_model=ema_model,
            auto_offload=True,
        )

        val_loaders, test_loaders = agent._resolve_evaluation_loaders()
        agent.evaluate_all_models(val_loaders, test_loaders)

        assert model.training is True
        assert model.fc.training is True
        assert model.frozen_bn.training is False

    def test_finalize_epoch_ignores_reserved_keys_from_task_epoch_metric(self):
        class ReservedEpochMetricTask(SimpleTask):
            def batch_cache(self, out, batch_data):
                return {"pred": out["pred"].detach()}

            def epoch_metric(self, cached_data):
                del cached_data
                return {"loss": 999.0, "batch_time": 888.0, "custom_epoch": 12.5}

            def post_metrics_to_value(self, result, *, stage: Stage):
                del stage
                return float(result["loss"])

        model = SimpleModel()
        task = ReservedEpochMetricTask(num_samples=48, num_features=10)
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            optimizer=optim.Adam(model.parameters(), lr=0.001),
            config=RunConfig(run_mode=RunMode.EPOCH, max_epochs=1, eval_interval=99, print_freq=100),
            device=torch.device("cpu"),
        )
        agent.train_avg_bank.add("loss", 2.0, 1.0)
        agent.train_avg_bank.add("batch_time", 0.25, 1.0)
        agent.train_tensor_bank.add({"pred": torch.tensor([[1.0], [2.0]])})

        epoch_res = agent._finalize_epoch()

        assert epoch_res["train_loss"] != 999.0
        assert epoch_res["train_batch_time"] == pytest.approx(0.25)
        assert epoch_res["train_custom_epoch"] == pytest.approx(12.5)
        assert epoch_res["train_metric"] == pytest.approx(2.0)
        assert agent.state.current_train_metric == pytest.approx(2.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
