"""Optimization runtime, checkpoint and public pipeline integration."""

import copy
import json
import math
import os
import subprocess
import sys
import tarfile
from collections import OrderedDict, namedtuple
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import yaml
from torch import nn

import qqtools as qt
from qqtools.config.yaml.qyaml import load_yaml
from qqtools.plugins.qpipeline.cmd_args import prepare_cmd_args
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController,
    OptimPhasePlan,
    ParamGroupLayout,
    compile_optim_phase_plan,
)
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.entry_utils.scheduler import qWarmupScheduler
from qqtools.plugins.qpipeline.qpipeline import prepare_logdir, qPipeline
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.optim_setup import StandardOptimRuntime, unwrap_logical_model
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


def test_lazy_public_exports_in_clean_interpreter():
    code = """
import sys
import qqtools.plugins.qpipeline as pipeline
module = "qqtools.plugins.qpipeline.entry_utils.phased_optim"
assert module not in sys.modules
for name in ("OptimPhase", "OptimPhasePlan", "ParamGroupLayout", "compile_optim_phase_plan", "OptimPhaseController"):
    value = getattr(pipeline, name)
    assert value is getattr(sys.modules[module], name)
assert not hasattr(pipeline, "validate_phase_checkpoint_state")
"""
    subprocess.run([sys.executable, "-c", f"import sys; sys.path = {sys.path!r}\n" + code], check=True, timeout=60)


class RecordingTask(TinyTask):
    def __init__(self):
        super().__init__(num_samples=90)
        self.steps = []
        self.ends = []
        self.loaded = None

    def on_train_batch_end(self, context):
        if context.did_optimizer_step:
            self.steps.append((context.global_step, context.batch_index, context.lr))

    def on_epoch_end(self, context):
        self.ends.append(context.completed_epoch)

    def state_dict(self):
        return {"ends": self.ends, "nested": [(torch.ones(1),)]}

    def load_state_dict(self, state):
        self.loaded = state
        self.ends = state["ends"]


def _args(phased=True, restore=None):
    args = qt.qDict(
        {
            "device": "cpu",
            "rank": 0,
            "render_type": "plain",
            "ckp_file": str(restore) if restore else None,
            "runner": {"checkpoint": {"regular_latest_only": False}, "completion": {"save": True}},
            "optim": {"optimizer": "adamw", "optimizer_params": {"lr": 0.02}, "scheduler": ""},
        }
    )
    if phased:
        args.optim.ema_params = qt.qDict({"ema": True, "ema_decay": 0.8})
        args.optim.phases = qt.qDict(
            {
                "warmup": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.1}},
                "stable": {"scheduler": "constant"},
                "decay": {"scheduler": "cosine", "steps": 2, "ema_decay": 0.5},
            }
        )
    return args


def _run(directory, args, *, model=None, ema=None, **kwargs):
    torch.manual_seed(111)
    task = RecordingTask()
    if model is None:
        model = nn.Linear(6, 1)
        if args.optim.phases:
            ema = qEMA(model)
    result = train_runner(
        model,
        task,
        nn.MSELoss(),
        args=args,
        ema_model=ema,
        run_mode="step",
        max_steps=6,
        eval_interval=2,
        save_interval=4,
        accum_grad=4,
        save_dir=str(directory),
        observation_plugins=(),
        **kwargs,
    )
    assert result["final_step"] == 6
    return task, model, ema


def _read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("warmup", [None, 0, 2])
def test_standard_trajectory_and_direct_agent(tmp_path, warmup):
    def build(model):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
        scheduler = None
        if warmup is not None:
            scheduler = qWarmupScheduler(optimizer, warmup, 0.2, torch.optim.lr_scheduler.StepLR(optimizer, 2, 0.75))
        return optimizer, scheduler

    model = nn.Linear(6, 1)
    reference = copy.deepcopy(model)
    optimizer, scheduler = build(model)
    agent = RunningAgent(model, RecordingTask(), nn.MSELoss(), optimizer, scheduler)
    assert agent.optimizer is optimizer and agent.scheduler is scheduler
    assert agent._optimizer_step == optimizer.step and agent._zero_grad == optimizer.zero_grad
    assert agent._get_current_lr.__self__ is agent._optim_updates
    assert agent._get_current_lr.__func__ is StandardOptimRuntime.current_lr
    assert agent._after_update == (scheduler.step_after_optimizer_update if scheduler else None)
    with pytest.raises(AttributeError):
        agent.optimizer = optimizer
    task, _, _ = _run(tmp_path, _args(False), model=model, optimizer=optimizer, scheduler=scheduler)
    expected, schedule = build(reference)
    if schedule is None:
        expected.param_groups[0]["initial_lr"] = 0.02
    lrs = []
    for _ in range(3):
        for index, (x, y) in enumerate(task.train_loader):
            if index % 4 == 0:
                expected.zero_grad()
                count = 0
            nn.functional.mse_loss(reference(x), y).mul(len(x)).backward()
            count += len(x)
            if index in (3, 6):
                for parameter in reference.parameters():
                    parameter.grad.div_(count)
                expected.step()
                if schedule:
                    schedule.step_after_optimizer_update()
                lrs.append(expected.param_groups[0]["lr"])
    assert [lr for _, _, lr in task.steps] == lrs
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), expected.state_dict(), rtol=0, atol=0)
    assert "optim_phase_state" not in _read(tmp_path / "epoch2_step6.pt")


def test_agent_evaluation_and_runtime_exclusion():
    model, task = nn.Linear(6, 1), RecordingTask()
    agent = RunningAgent(model, task, nn.MSELoss(), optimizer=None, device=torch.device("cpu"))
    assert agent.optimizer is agent._get_current_lr() is None
    assert agent.evaluate().target_value("val_metric") == 0
    with pytest.raises(ValueError, match="non-null optimizer"):
        agent.run()
    optimizer = torch.optim.Adam(model.parameters())
    runtime = StandardOptimRuntime(optimizer, None)
    for conflict in ({"optimizer": optimizer}, {"scheduler": Mock()}):
        with pytest.raises(ValueError, match="optim_updates"):
            RunningAgent(model, task, None, optim_updates=runtime, **conflict)


def test_phased_boundary_resume_and_completion(tmp_path):
    task, model, ema = _run(tmp_path, _args())
    assert [step for step, _, _ in task.steps] == list(range(1, 7))
    assert [idx for _, idx, _ in task.steps] == [3, 6] * 3
    assert [lr for _, _, lr in task.steps] == pytest.approx([0.011, 0.02, 0.02, 0.02, 0.01, 0])
    assert ema.n_averaged.item() == 6 and ema.avg_fn.keywords["decay"] == 0.5
    best = tmp_path / "best_epoch0_step2.pt"
    regular = tmp_path / "epoch1_step4.pt"
    complete = tmp_path / "epoch2_step6.pt"
    assert set(tmp_path.glob("*.pt")) == {best, regular, complete}
    for index, path in enumerate((best, regular, complete), 1):
        saved = _read(path)
        assert saved["scheduler_state_dict"] is None
        assert (
            saved["optim_phase_state"]["completed_steps"]
            == saved["state"]["global_step"]
            == saved["global_step"]
            == 2 * index
        )
        assert saved["state"]["batch_idx_in_epoch"] == 7
        assert saved["task_state_dict"]["ends"] == ([] if index == 1 else list(range(index)))
        dest = tmp_path / f"resume-{index}"
        resumed, actual, shadow = _run(dest, _args(restore=path))
        assert resumed.steps == task.steps[2 * index :]
        assert resumed.loaded["nested"][0][0].device.type == "cpu"
        torch.testing.assert_close(actual.state_dict(), model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(shadow.state_dict(), ema.state_dict(), rtol=0, atol=0)
        if path == complete:
            assert not list(dest.glob("*.pt"))
        else:
            final = _read(dest / complete.name)
            expected = _read(complete)
            assert final["optim_phase_state"] == expected["optim_phase_state"]
            torch.testing.assert_close(final["optimizer_state_dict"], expected["optimizer_state_dict"], rtol=0, atol=0)


def test_phased_corruption_rejected_before_applying_weights(tmp_path):
    _run(tmp_path, _args())
    source = tmp_path / "best_epoch0_step2.pt"
    for mutate, match in [
        (lambda c: c.pop("ema_state_dict"), "ema_state_dict"),
        (lambda c: c.pop("scheduler_state_dict"), "scheduler_state_dict"),
        (lambda c: c["state"].pop("epoch"), "state.epoch"),
        (lambda c: c["state"].update(epoch=True), "state.epoch"),
        (lambda c: c["state"].update(epoch=-1), "state.epoch"),
        (lambda c: c["state"].pop("batch_idx_in_epoch"), "batch_idx_in_epoch"),
        (lambda c: c.update(scheduler_state_dict={}), "scheduler_state_dict"),
        (lambda c: c.pop("optimizer_state_dict"), "optimizer_state_dict"),
        (lambda c: c["optimizer_state_dict"].update(param_groups=[]), "param_groups"),
        (lambda c: c.update(global_step=True), "global_step"),
        (lambda c: c["state"].update(global_step=3), "global_step"),
        (lambda c: c["optim_phase_state"].update(completed_steps=3), "global_step"),
        (lambda c: c["state"].update(batch_idx_in_epoch=3), "accumulation"),
        (lambda c: c["state"].update(batch_idx_in_epoch=False), "accumulation"),
        (lambda c: c["model_state_dict"].update(bias=c["model_state_dict"]["bias"].to_sparse()), "bias.*layout"),
        (lambda c: c["model_state_dict"].update(bias=torch.zeros(2)), "bias.*shape"),
        (lambda c: c["ema_state_dict"].update({"module.bias": torch.zeros(2)}), "module.bias.*shape"),
        (lambda c: c["ema_state_dict"].update(extra=torch.ones(1)), "extra"),
        (lambda c: c["ema_state_dict"].pop("module.bias"), "module.bias"),
    ]:
        data = _read(source)
        mutate(data)
        path = tmp_path / "bad.pt"
        torch.save(data, path)
        model = nn.Linear(6, 1)
        ema = qEMA(model)
        ema.set_decay = Mock(wraps=ema.set_decay)
        original = copy.deepcopy((model.state_dict(), ema.state_dict()))
        with pytest.raises((ValueError, RuntimeError), match=match):
            _run(tmp_path / "bad", _args(restore=path), model=model, ema=ema)
        torch.testing.assert_close((model.state_dict(), ema.state_dict()), original, rtol=0, atol=0)
        ema.set_decay.assert_not_called()
        assert ema.avg_fn.keywords["decay"] == 0.99


def test_restore_modes_and_task_device(tmp_path):
    standard, phased = tmp_path / "standard", tmp_path / "phased"
    _run(standard, _args(False))
    _run(phased, _args())
    for is_phased in (False, True):
        for bad_path in (str(tmp_path / "missing.pt"), "", str(tmp_path)):
            bad_args = _args(is_phased)
            bad_args.ckp_file = bad_path
            with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
                _run(tmp_path / f"bad_{is_phased}", bad_args)
    # Disappearing checkpoint after startup validation (before startup_descriptor) must never start fresh.
    vanishing = tmp_path / "vanishing.pt"
    vanishing.write_bytes((standard / "epoch2_step6.pt").read_bytes())
    import qqtools.plugins.qpipeline.runner.runner as runner_module

    original_validate = runner_module.validate_checkpoint_restore

    def delete_after_validate(ckp_file, save_dir, resume_mode):
        original_validate(ckp_file, save_dir, resume_mode)
        if ckp_file == str(vanishing):
            Path(ckp_file).unlink(missing_ok=True)

    vanish_model = nn.Linear(6, 1)
    before_weights = copy.deepcopy(vanish_model.state_dict())
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(runner_module, "validate_checkpoint_restore", delete_after_validate)
            _run(tmp_path / "vanish_run", _args(False, restore=vanishing), model=vanish_model)
    torch.testing.assert_close(vanish_model.state_dict(), before_weights, rtol=0, atol=0)
    assert not list((tmp_path / "vanish_run").glob("*.pt"))
    with pytest.raises(ValueError, match="standard checkpoint"):
        _run(tmp_path, _args(restore=standard / "epoch2_step6.pt"))
    manager, model, task = CheckpointManager(str(tmp_path)), nn.Linear(6, 1), RecordingTask()
    path = phased / "epoch2_step6.pt"
    with pytest.raises(ValueError, match="standard mode"):
        manager.load(str(path), torch.device("cpu"), model, task, scheduler=None)
    payload = manager.read_checkpoint(str(path), map_location="cpu")
    Pair = namedtuple("Pair", "first second")
    shared = payload["task_state_dict"]["nested"][0][0]
    state = payload["task_state_dict"]
    state["keyed"] = {shared: state["nested"]}
    state["nested"].append(state)
    state["ordered"] = OrderedDict(pair=Pair(shared, qt.qDict({"value": shared})))
    manager.restore_training_state(
        payload, model=model, task=task, state=RunningState(), ema_model=None, device=torch.device("meta")
    )
    nested, ordered = task.loaded["nested"], task.loaded["ordered"]
    assert type(nested) is list and type(nested[0]) is tuple
    assert type(ordered) is OrderedDict and type(ordered["pair"]) is Pair
    pair = ordered["pair"]
    assert type(pair.second) is qt.qDict
    assert pair.first is pair.second.value is nested[0][0]
    assert next(iter(task.loaded["keyed"])) is pair.first
    assert task.loaded["keyed"][pair.first] is nested
    assert nested[1] is task.loaded
    assert pair.first.device.type == "meta" and shared.device.type == "cpu"


def test_phased_options_and_ignored_root_settings(tmp_path):
    args = _args()
    model = nn.Linear(6, 1)
    optimizer = torch.optim.Adam(model.parameters())
    for conflict in ({"optimizer": optimizer}, {"scheduler": torch.optim.lr_scheduler.StepLR(optimizer, 1)}):
        with pytest.raises(ValueError, match="pre-built"):
            _run(tmp_path, args, model=model, **conflict)
    with pytest.raises(ValueError, match="EMA model"):
        _run(tmp_path, args, model=model)
    args.optim.scheduler_params = {"T_max": "0epoch", "target": "invalid"}
    args.optim.warmup_params = {"warmup_steps": "0epoch"}
    logger = Mock()
    _run(tmp_path, args, logger=logger)
    logger.warning.assert_called_once()
    assert "scheduler_params" in logger.warning.call_args.args[0]
    for phased in (False, True):
        args = _args(phased)
        args.optim.scheduler = "linear->constant"
        with pytest.raises(ValueError, match="unsupported"):
            _run(tmp_path, args)


def test_unwrap_only_framework_wrappers():
    model = nn.Module()
    model.module = nn.Linear(1, 1)
    model._orig_mod = nn.Linear(1, 1)
    assert unwrap_logical_model(model) is model
    assert unwrap_logical_model(torch.compile(model, backend="eager")) is model


def test_inherited_config_order_and_pipeline_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(qt, "parse_device", lambda rank: torch.device("cpu"))
    (tmp_path / "base.yaml").write_text("""optim:
  loss: mse
  optimizer: adam
  optimizer_params: {lr: 0.01}
  phases:
    warmup: {scheduler: linear, steps: 1}
    stable: {scheduler: constant}
""")
    child = tmp_path / "child.yaml"
    child.write_text("""$BASE: ./base.yaml
optim:
  phases:
    decay: {scheduler: cosine, steps: 1}
runner:
  run_mode: step
  max_steps: 3
  max_epochs: null
  clip_grad: null
  eval_interval: 3
  save_interval: 3
""")
    args = load_yaml(str(child))
    args.log_dir = str(tmp_path)
    args.config_file = args.ckp_file = None
    args.ddp_detect = False
    args.seed = 123
    args.print_freq = 10
    for filename in ("config.yaml", "config_ckprecover.yaml"):
        prepare_logdir(args)
        assert Path(args.config_file).name == filename
        assert list(load_yaml(args.config_file).optim.phases) == ["warmup", "stable", "decay"]
        args.ckp_file = "checkpoint.pt"
    args.ckp_file = None
    pipeline = qPipeline(args, task=TinyTask(), model=nn.Linear(6, 1))
    try:
        assert pipeline.fit()["final_step"] == 3
        assert "optim_phase_state" in _read(tmp_path / "epoch0_step3.pt")
    finally:
        pipeline.logger.close()


def test_standard_commits_only_resolved_settings(tmp_path):
    args = _args(False)
    args.optim.scheduler = "cosine"
    args.optim.scheduler_params = qt.qDict({"T_max": "2epoch", "eta_min": 0.0})
    args.optim.warmup_params = qt.qDict({"warmup_steps": "0.5epoch", "warmup_factor": 0.2})
    with pytest.warns(UserWarning, match="Both warmup_steps and scheduler_params"):
        _run(tmp_path, args)
    assert args.optim.scheduler_params.T_max == 4
    assert args.optim.warmup_params.warmup_steps == 1
    assert args.optim.warmup_params.warmup_factor == 0.2


@pytest.mark.parametrize("max_steps", [None, 10])
def test_epoch_resume_rejects_excess_updates_before_loading_weights(tmp_path, max_steps):
    def run(model, epochs, accumulation, source=None):
        task = TinyTask(num_samples=50)
        assert len(task.train_loader) == 4
        return train_runner(
            model,
            task,
            nn.MSELoss(),
            args=_args(restore=source),
            ema_model=qEMA(model),
            run_mode="step" if source and max_steps is not None else "epoch",
            max_steps=max_steps if source else None,
            max_epochs=epochs,
            accum_grad=accumulation,
            save_interval=1,
            save_dir=str(tmp_path),
            observation_plugins=(),
        )

    assert run(nn.Linear(6, 1), 2, 1)["final_step"] == 8
    source = next(tmp_path.glob("epoch*_step4.pt"))
    model = nn.Linear(6, 1)
    original = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="Restored epoch progress requires more updates than optim.phases budget"):
        run(model, 4, 2, source)
    torch.testing.assert_close(model.state_dict(), original, rtol=0, atol=0)


def test_epoch_cap_and_partial_window_define_plan_budget(tmp_path):
    args = _args()
    args.optim.phases.warmup.steps = "1epoch"
    model = nn.Linear(6, 1)
    result = train_runner(
        model,
        RecordingTask(),
        nn.MSELoss(),
        args=args,
        ema_model=qEMA(model),
        run_mode="step",
        max_steps=10,
        max_epochs=3,
        accum_grad=4,
        eval_interval=99,
        save_interval=99,
        save_dir=str(tmp_path),
        observation_plugins=(),
    )
    assert result["final_step"] == 6
    plan = _read(tmp_path / "epoch2_step6.pt")["optim_phase_state"]["plan"]
    assert [phase["end_step"] for phase in plan["phases"]] == [2, 4, 6]


def test_phased_save_requires_optimizer_and_strict_update_count(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    model, task, state = nn.Linear(6, 1), RecordingTask(), RunningState(global_step=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    with pytest.raises(ValueError, match="optimizer"):
        manager.save(state, model, task, optim_phase_state={"completed_steps": 1})
    for invalid in (True, 0, 1.0):
        with pytest.raises(ValueError, match="completed_steps"):
            manager.save(state, model, task, optimizer, optim_phase_state={"completed_steps": invalid})
    assert not list(tmp_path.glob("*.pt"))


def test_phased_save_rejects_incomplete_or_invalid_schema(tmp_path):
    _run(tmp_path / "source", _args())
    phase = _read(tmp_path / "source" / "epoch2_step6.pt")["optim_phase_state"]
    manager = CheckpointManager(str(tmp_path))
    model = nn.Linear(6, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    for mutate, match in [
        (lambda p: p.pop("plan"), "keys"),
        (lambda p: p.pop("param_group_names_hash"), "keys"),
        (lambda p: p.update(param_group_names_hash=""), "param_group_names_hash"),
        (lambda p: p.update(version=True), "version"),
        (lambda p: p.update(version=2), "version"),
        (lambda p: p.update(plan={}), "plan"),
        (lambda p: p.update(completed_steps=7), "budget"),
    ]:
        invalid = dict(phase)
        mutate(invalid)
        state = RunningState(global_step=invalid["completed_steps"])
        with pytest.raises(ValueError, match=match):
            manager.save(state, model, RecordingTask(), optimizer, optim_phase_state=invalid)
    assert not list(tmp_path.glob("*.pt"))


@pytest.mark.parametrize("startup", [True, False])
def test_runner_cleanup_preserves_primary_failure(tmp_path, startup):
    runner = "qqtools.plugins.qpipeline.runner.runner"
    with (
        patch(f"{runner}.qLogger") as logger,
        patch(f"{runner}.MetricsJsonlLogger") as metrics,
        patch(f"{runner}.install_observation_plugins") as lifecycle,
        patch(f"{runner}.profile") as profiler,
        patch(f"{runner}.ProgressTracker") as progress,
        patch.object(RunningAgent, "run") as run,
    ):
        primary = RuntimeError("primary failure")
        if startup:
            progress.side_effect = primary
        else:
            run.side_effect = primary
            profiler.return_value.stop.side_effect = ValueError("profiler failure")
        with pytest.raises(RuntimeError, match="primary failure") as caught:
            _run(tmp_path, _args(), use_profiler=True)
        assert caught.value is primary
        if not startup:
            profiler.return_value.stop.assert_called_once()
            assert "profiler failure" in primary.__notes__[0]
        lifecycle.return_value.close.assert_called_once()
        metrics.return_value.abort.assert_called_once()
        logger.return_value.close.assert_called_once()


def test_interrupt_during_logger_creation_returns_terminal_event(tmp_path):
    with patch("qqtools.plugins.qpipeline.runner.runner.qLogger", side_effect=KeyboardInterrupt):
        result = train_runner(
            nn.Linear(6, 1),
            RecordingTask(),
            nn.MSELoss(),
            args=_args(False),
            save_dir=str(tmp_path),
            run_mode="step",
            max_steps=1,
            observation_plugins=(),
        )
    assert result["terminal_event"]["reason"] == "user_interrupt"
    assert result["final_step"] == 0


def _curve_args(restore=None, *, scheduler="", phases=None, resume_mode=None):
    args = _args(phased=False, restore=restore)
    if scheduler:
        args.optim.scheduler = scheduler
    if phases is not None:
        args.optim.phases = qt.qDict(phases)
    if resume_mode is not None:
        args.runner.resume_mode = resume_mode
    return args


def _run_curve(dest, args, *, task=None, max_steps=8, save_interval=4):
    return train_runner(
        nn.Linear(6, 1),
        RecordingTask() if task is None else task,
        nn.MSELoss(),
        args=args,
        run_mode="step",
        max_steps=max_steps,
        eval_interval=99,
        save_interval=save_interval,
        accum_grad=1,
        save_dir=str(dest),
        observation_plugins=(),
    )


@pytest.mark.parametrize(
    ("label", "scheduler", "phases", "expected_lrs"),
    [
        (
            "dsl_one_minus_sqrt",
            "warmup(2, start_factor=0.1) -> stable(2) -> one_minus_sqrt(4, eta_min=1e-4)",
            None,
            [
                0.011,
                0.02,
                0.02,
                0.02,
                1e-4 + (0.02 - 1e-4) * (1.0 - math.sqrt(0.25)),
                1e-4 + (0.02 - 1e-4) * (1.0 - math.sqrt(0.5)),
                1e-4 + (0.02 - 1e-4) * (1.0 - math.sqrt(0.75)),
                1e-4,
            ],
        ),
        (
            "dsl_linear",
            "warmup(2, start_factor=0.1) -> stable(2) -> linear(4, eta_min=1e-4)",
            None,
            [
                0.011,
                0.02,
                0.02,
                0.02,
                0.02 + (1e-4 - 0.02) * 0.25,
                0.02 + (1e-4 - 0.02) * 0.5,
                0.02 + (1e-4 - 0.02) * 0.75,
                1e-4,
            ],
        ),
        (
            "expr_inv_sqrt",
            "",
            {
                "warmup": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.1}},
                "stable": {"scheduler": "constant", "steps": 2},
                "cooldown": {"scheduler": "expr", "steps": 4, "scheduler_params": {"expr": "1 / sqrt(1 + 9 * u)"}},
            },
            [
                0.011,
                0.02,
                0.02,
                0.02,
                0.02 / math.sqrt(1.0 + 9.0 * 0.25),
                0.02 / math.sqrt(1.0 + 9.0 * 0.5),
                0.02 / math.sqrt(1.0 + 9.0 * 0.75),
                0.02 / math.sqrt(10.0),
            ],
        ),
        (
            "expr_exp",
            "",
            {
                "warmup": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.1}},
                "stable": {"scheduler": "constant", "steps": 2},
                "cooldown": {"scheduler": "expr", "steps": 4, "scheduler_params": {"expr": "exp(-5 * u)"}},
            },
            [
                0.011,
                0.02,
                0.02,
                0.02,
                0.02 * math.exp(-5.0 * 0.25),
                0.02 * math.exp(-5.0 * 0.5),
                0.02 * math.exp(-5.0 * 0.75),
                0.02 * math.exp(-5.0),
            ],
        ),
    ],
)
def test_phased_curves_dsl_and_expr_runner_resume(tmp_path, label, scheduler, phases, expected_lrs):
    def run_case(dest, restore=None):
        torch.manual_seed(202)
        model = nn.Linear(6, 1)
        task = RecordingTask()
        args = _curve_args(restore=restore, scheduler=scheduler, phases=phases)
        result = train_runner(
            model,
            task,
            nn.MSELoss(),
            args=args,
            run_mode="step",
            max_steps=8,
            eval_interval=99,
            save_interval=4,
            accum_grad=1,
            save_dir=str(dest),
            observation_plugins=(),
        )
        assert result["final_step"] == 8
        return task, model

    full_dir = tmp_path / label
    task, model = run_case(full_dir)
    assert [step for step, _, _ in task.steps] == list(range(1, 9))
    assert [lr for _, _, lr in task.steps] == pytest.approx(expected_lrs, rel=1e-12, abs=1e-15)

    midpoint = next(full_dir.glob("epoch*_step4.pt"))
    complete = next(full_dir.glob("epoch*_step8.pt"))
    resume_dir = tmp_path / f"{label}_resume"
    resumed_task, resumed_model = run_case(resume_dir, restore=midpoint)
    assert resumed_task.steps == task.steps[4:]
    torch.testing.assert_close(resumed_model.state_dict(), model.state_dict(), rtol=0, atol=0)
    expected_ckpt = _read(complete)
    resumed_ckpt = _read(resume_dir / complete.name)
    assert resumed_ckpt["optim_phase_state"] == expected_ckpt["optim_phase_state"]
    torch.testing.assert_close(
        resumed_ckpt["optimizer_state_dict"], expected_ckpt["optimizer_state_dict"], rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("curve_name", "phase_spec", "expected_tail"),
    [
        (
            "one_minus_sqrt",
            {"scheduler": "one_minus_sqrt", "steps": 3, "scheduler_params": {"eta_min": 0.002}},
            [
                0.002 + (0.02 - 0.002) * (1.0 - math.sqrt(1.0 / 3.0)),
                0.002 + (0.02 - 0.002) * (1.0 - math.sqrt(2.0 / 3.0)),
                0.002,
            ],
        ),
        (
            "expr",
            {"scheduler": "expr", "steps": 3, "scheduler_params": {"expr": "1 / sqrt(1 + 9 * u)"}},
            [
                0.02 / math.sqrt(1.0 + 9.0 * (1.0 / 3.0)),
                0.02 / math.sqrt(1.0 + 9.0 * (2.0 / 3.0)),
                0.02 / math.sqrt(10.0),
            ],
        ),
    ],
)
def test_fork_truncating_stable_into_new_curve_or_expr(tmp_path, curve_name, phase_spec, expected_tail):
    source_dir = tmp_path / f"src_{curve_name}"
    torch.manual_seed(303)
    src_args = _curve_args(
        phases={
            "warmup": {"scheduler": "linear", "steps": 1, "scheduler_params": {"start_factor": 0.5}},
            "stable": {"scheduler": "constant", "steps": 5},
        }
    )
    _run_curve(source_dir, src_args, max_steps=6, save_interval=3)
    boundary = next(source_dir.glob("epoch*_step3.pt"))

    fork_dir = tmp_path / f"fork_{curve_name}"
    torch.manual_seed(303)
    fork_task = RecordingTask()
    fork_args = _curve_args(
        restore=boundary,
        resume_mode="fork",
        phases={
            "warmup": {"scheduler": "linear", "steps": 1, "scheduler_params": {"start_factor": 0.5}},
            "stable": {"scheduler": "constant", "steps": 2},
            "cooldown": phase_spec,
        },
    )
    result = _run_curve(fork_dir, fork_args, task=fork_task, max_steps=6, save_interval=6)
    assert result["final_step"] == 6
    assert [step for step, _, _ in fork_task.steps] == [4, 5, 6]
    assert [lr for _, _, lr in fork_task.steps] == pytest.approx(expected_tail, rel=1e-12, abs=1e-15)


def test_recovery_yaml_round_trip_preserves_expr_and_parenthesized_multiplier(tmp_path):
    args = qt.qDict(
        {
            "log_dir": str(tmp_path),
            "config_file": None,
            "ckp_file": None,
            "optim": {
                "optimizer": "adamw",
                "optimizer_params": {"lr": 0.01},
                "scheduler": "",
                "phases": {
                    "inv_sqrt": {"scheduler": "expr", "steps": 4, "scheduler_params": {"expr": "1 / sqrt(1 + 9 * u)"}},
                    "const_mul": {"scheduler": "expr", "steps": 4, "scheduler_params": {"expr": "(1e-3)"}},
                },
            },
        }
    )
    original_plan = compile_optim_phase_plan(args.optim, effective_budget=8)
    for filename in ("config.yaml", "config_ckprecover.yaml"):
        prepare_logdir(args)
        assert Path(args.config_file).name == filename
        reloaded = load_yaml(args.config_file)
        assert reloaded.optim.phases.inv_sqrt.scheduler_params.expr == "1 / sqrt(1 + 9 * u)"
        assert reloaded.optim.phases.const_mul.scheduler_params.expr == "(1e-3)"
        assert type(reloaded.optim.phases.const_mul.scheduler_params.expr) is str
        reloaded_plan = compile_optim_phase_plan(reloaded.optim, effective_budget=8)
        assert reloaded_plan.plan_digest == original_plan.plan_digest
        args.ckp_file = "checkpoint.pt"


def test_runtime_unsampled_expr_failure_and_recovery_contract(tmp_path):
    phases = {
        "hold": {"scheduler": "constant", "steps": 1},
        "fail_expr": {"scheduler": "expr", "steps": 3, "scheduler_params": {"expr": "1 / abs(2 / 3 - u)"}},
    }
    fail_dir = tmp_path / "initial_fail"
    torch.manual_seed(404)
    with pytest.raises(ValueError) as caught:
        _run_curve(fail_dir, _curve_args(phases=phases), max_steps=4, save_interval=1)
    for token in ("fail_expr", "3", str(2 / 3)):
        assert token in str(caught.value), str(caught.value)
    assert not getattr(caught.value, "__notes__", None)

    step1_ckp = next(fail_dir.glob("epoch*_step1.pt"))
    step2_ckp = next(fail_dir.glob("epoch*_step2.pt"))

    # Cold-start resume from step 2 reproduces the deterministic failure at step 3.
    with pytest.raises(ValueError) as resumed_caught:
        _run_curve(tmp_path / "resume_step2", _curve_args(restore=step2_ckp, phases=phases), max_steps=4)
    for token in ("fail_expr", "3", str(2 / 3)):
        assert token in str(resumed_caught.value)

    # In-phase fork from step 2 cannot mutate an already-started expr phase.
    fixed_phases = {
        "hold": {"scheduler": "constant", "steps": 1},
        "fail_expr": {"scheduler": "expr", "steps": 3, "scheduler_params": {"expr": "1 / (1 + u)"}},
    }
    with pytest.raises(ValueError, match="Fork changes executed history"):
        _run_curve(
            tmp_path / "in_phase_fork",
            _curve_args(restore=step2_ckp, resume_mode="fork", phases=fixed_phases),
            max_steps=4,
        )

    # Fork from boundary checkpoint at step 1 (before fail_expr starts) succeeds cleanly.
    recovered_phases = {
        "hold": {"scheduler": "constant", "steps": 1},
        "recovered": {"scheduler": "expr", "steps": 4, "scheduler_params": {"expr": "1 / (1 + u)"}},
    }
    result = _run_curve(
        tmp_path / "fork_from_step1",
        _curve_args(restore=step1_ckp, resume_mode="fork", phases=recovered_phases),
        max_steps=5,
        save_interval=4,
    )
    assert result["final_step"] == 5


def _frozen_v154_phase_state(param_group_names_hash: str) -> dict:
    """Literal frozen v1.5.4 9-key optim_phase_state independent of HEAD's to_dict()."""
    return {
        "version": 1,
        "completed_steps": 2,
        "param_group_names_hash": param_group_names_hash,
        "plan": {
            "phases": [
                {
                    "name": "warmup",
                    "end_step": 2,
                    "optimizer": "adamw",
                    "optimizer_params": {
                        "weight_decay": 0.0,
                        "betas": [0.9, 0.999],
                        "eps": 1e-8,
                        "amsgrad": False,
                        "lr": 0.02,
                    },
                    "reset_optimizer": False,
                    "ema_decay": None,
                    "curve": "linear",
                    "start_lr": 0.002,
                    "end_lr": 0.02,
                },
                {
                    "name": "stable",
                    "end_step": 4,
                    "optimizer": "adamw",
                    "optimizer_params": {
                        "weight_decay": 0.0,
                        "betas": [0.9, 0.999],
                        "eps": 1e-8,
                        "amsgrad": False,
                        "lr": 0.02,
                    },
                    "reset_optimizer": False,
                    "ema_decay": None,
                    "curve": "constant",
                    "start_lr": 0.02,
                    "end_lr": 0.02,
                },
                {
                    "name": "decay",
                    "end_step": 6,
                    "optimizer": "adamw",
                    "optimizer_params": {
                        "weight_decay": 0.0,
                        "betas": [0.9, 0.999],
                        "eps": 1e-8,
                        "amsgrad": False,
                        "lr": 0.02,
                    },
                    "reset_optimizer": False,
                    "ema_decay": None,
                    "curve": "cosine",
                    "start_lr": 0.02,
                    "end_lr": 0.0,
                },
            ]
        },
    }


def _legacy_optim_config() -> dict:
    return {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": "",
        "phases": {
            "warmup": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.1}},
            "stable": {"scheduler": "constant", "steps": 2},
            "decay": {"scheduler": "cosine", "steps": 2},
        },
    }


def test_frozen_v154_nine_key_checkpoint_restore(tmp_path):
    model = nn.Linear(6, 1)
    groups = ParamGroupLayout.from_model(model)
    plan = compile_optim_phase_plan(_legacy_optim_config(), effective_budget=6)
    expected_v154_digest = "4b6d84eb0ebd41898bc71b4dd344d8191e37cadc1f1be0fe726a13d1b90a9781"
    assert plan.plan_digest == expected_v154_digest
    phase_state = _frozen_v154_phase_state(groups.param_group_names_hash)
    assert OptimPhasePlan.from_dict(phase_state["plan"]).plan_digest == expected_v154_digest
    assert all("curve_expr" not in phase and len(phase) == 9 for phase in phase_state["plan"]["phases"])

    optimizer = torch.optim.AdamW(
        [{"params": list(params), "lr": 0.02, "initial_lr": 0.02, "weight_decay": 0.0} for params in groups.groups],
        lr=0.02,
    )
    manager = CheckpointManager(str(tmp_path))
    state = RunningState(global_step=2)
    manager.save(state, model, RecordingTask(), optimizer, optim_phase_state=phase_state)
    ckp_path = next(tmp_path.glob("*.pt"))

    payload = manager.read_checkpoint(str(ckp_path), map_location="cpu")
    controller = OptimPhaseController.from_checkpoint(
        plan,
        groups,
        optimizer_state=payload["optimizer_state_dict"],
        phase_state=payload["optim_phase_state"],
        global_step=payload["global_step"],
    )
    assert controller.phase_state_dict()["plan"] == phase_state["plan"]
    assert controller.current_lr() == pytest.approx(0.02)
    controller.after_update()
    assert controller.completed_steps == 3
    assert controller.current_lr() == pytest.approx(0.02)


def _extract_tag_src(repo_root: Path, dest: Path, tag: str) -> Path | None:
    check = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", tag],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        return None
    archive = subprocess.run(
        ["git", "-C", str(repo_root), "archive", tag, "src/qqtools"],
        capture_output=True,
        check=True,
    )
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=BytesIO(archive.stdout)) as tar:
        tar.extractall(dest, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    return dest / "src"


def _run_tag_subprocess(
    tag_src: Path, repo_root: Path, cwd: Path, expected_version: str, code: str
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tag_src)
    blocked = {str(repo_root.resolve()), str((repo_root / "src").resolve())}
    # Strip the repo checkout and its src/ before importing qqtools so PYTHONPATH wins.
    bootstrap = (
        f"import sys\n"
        f"from pathlib import Path\n"
        f"_blocked = {blocked!r}\n"
        f"sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) not in _blocked]\n"
        f"import qqtools\n"
        f"assert qqtools.__version__ == {expected_version!r}, f'Expected {expected_version}, got {{qqtools.__version__}}'\n"
        f"assert Path(qqtools.__file__).resolve().is_relative_to(Path({str(tag_src.resolve())!r})), (\n"
        f"    f'Expected qqtools from {tag_src.resolve()}, got {{qqtools.__file__}}'\n"
        f")\n"
    )
    return subprocess.run(
        [sys.executable, "-c", bootstrap + code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_cross_version_v154_checkpoint_interop(tmp_path):
    repo_root = Path(__file__).resolve().parents[4]
    v154_src = _extract_tag_src(repo_root, tmp_path / "v154", "v1.5.4")
    assert v154_src is not None, "Expected git tag v1.5.4 to be available for live cross-version interoperability test"

    # (a) v1.5.4 writes a real CheckpointManager + OptimPhaseController checkpoint -> HEAD restores it.
    v154_ckp_dir = tmp_path / "v154_saved"
    v154_ckp_dir.mkdir()
    save_code = f"""
import json, torch
from torch import nn
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController, ParamGroupLayout, compile_optim_phase_plan,
)
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

class _DummyTask:
    def has_implemented(self, name): return False
    def state_dict(self): return {{}}
    def load_state_dict(self, s): pass

torch.manual_seed(505)
model = nn.Linear(6, 1)
groups = ParamGroupLayout.from_model(model)
plan = compile_optim_phase_plan({json.dumps(_legacy_optim_config())}, effective_budget=6)
ctrl = OptimPhaseController.from_fresh(plan, groups)
for _ in range(2):
    ctrl.zero_grad()
    model(torch.randn(2, 6)).sum().backward()
    ctrl.step()
    ctrl.after_update()
mgr = CheckpointManager({str(v154_ckp_dir)!r})
mgr.save(RunningState(global_step=2), model, _DummyTask(), ctrl.optimizer, optim_phase_state=ctrl.phase_state_dict())
print("DIGEST=" + plan.plan_digest)
print("LR=" + repr(ctrl.current_lr()))
"""
    save_proc = _run_tag_subprocess(v154_src, repo_root, tmp_path, "1.5.4", save_code)
    assert save_proc.returncode == 0, save_proc.stderr
    v154_digest = next(line.split("=", 1)[1] for line in save_proc.stdout.splitlines() if line.startswith("DIGEST="))
    v154_lr = float(next(line.split("=", 1)[1] for line in save_proc.stdout.splitlines() if line.startswith("LR=")))

    head_model = nn.Linear(6, 1)
    head_groups = ParamGroupLayout.from_model(head_model)
    head_plan = compile_optim_phase_plan(_legacy_optim_config(), effective_budget=6)
    head_mgr = CheckpointManager(str(v154_ckp_dir))
    v154_payload = head_mgr.read_checkpoint(str(next(v154_ckp_dir.glob("*.pt"))), map_location="cpu")
    head_ctrl = OptimPhaseController.from_checkpoint(
        head_plan,
        head_groups,
        optimizer_state=v154_payload["optimizer_state_dict"],
        phase_state=v154_payload["optim_phase_state"],
        global_step=v154_payload["global_step"],
    )
    assert head_plan.plan_digest == v154_digest
    assert head_ctrl.current_lr() == pytest.approx(v154_lr)

    # (b) HEAD writes a checkpoint from new arrow DSL linear(...) -> v1.5.4 restores via structured optim.phases.
    dsl_dir = tmp_path / "head_dsl_linear"
    dsl_plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.02},
            "scheduler": "warmup(2, start_factor=0.1) -> stable(2) -> linear(2, eta_min=0.01)",
        },
        effective_budget=6,
    )
    dsl_model = nn.Linear(6, 1)
    dsl_groups = ParamGroupLayout.from_model(dsl_model)
    dsl_ctrl = OptimPhaseController.from_fresh(dsl_plan, dsl_groups)
    for _ in range(2):
        dsl_ctrl.zero_grad()
        dsl_model(torch.randn(2, 6)).sum().backward()
        dsl_ctrl.step()
        dsl_ctrl.after_update()
    dsl_mgr = CheckpointManager(str(dsl_dir))
    dsl_mgr.save(
        RunningState(global_step=2),
        dsl_model,
        RecordingTask(),
        dsl_ctrl.optimizer,
        optim_phase_state=dsl_ctrl.phase_state_dict(),
    )
    dsl_ckp = next(dsl_dir.glob("*.pt"))
    equiv_structured = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": "",
        "phases": {
            "warmup": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.1}},
            "stable": {"scheduler": "constant", "steps": 2},
            "linear": {"scheduler": "linear", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
        },
    }
    # (b) HEAD writes DSL linear(...), one_minus_sqrt, and expr checkpoints -> verify all three in one v1.5.4 process.
    bad_checks = []
    for tag, spec in [
        ("one_minus_sqrt", {"scheduler": "one_minus_sqrt", "steps": 4, "scheduler_params": {"eta_min": 0.001}}),
        ("expr", {"scheduler": "expr", "steps": 4, "scheduler_params": {"expr": "1 / sqrt(1 + 9 * u)"}}),
    ]:
        bad_dir = tmp_path / f"head_{tag}"
        bad_plan = compile_optim_phase_plan(
            {"optimizer": "adamw", "optimizer_params": {"lr": 0.02}, "scheduler": "", "phases": {tag: spec}},
            effective_budget=4,
        )
        bad_model = nn.Linear(6, 1)
        bad_groups = ParamGroupLayout.from_model(bad_model)
        bad_ctrl = OptimPhaseController.from_fresh(bad_plan, bad_groups)
        CheckpointManager(str(bad_dir)).save(
            RunningState(global_step=0),
            bad_model,
            RecordingTask(),
            bad_ctrl.optimizer,
            optim_phase_state=bad_ctrl.phase_state_dict(),
        )
        bad_checks.append((tag, str(bad_dir), str(next(bad_dir.glob("*.pt")))))

    verify_code = f"""
import json
from torch import nn
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController, OptimPhasePlan, ParamGroupLayout, compile_optim_phase_plan,
)
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager

model = nn.Linear(6, 1)
groups = ParamGroupLayout.from_model(model)
plan = compile_optim_phase_plan({json.dumps(equiv_structured)}, effective_budget=6)
mgr = CheckpointManager({str(dsl_dir)!r})
payload = mgr.read_checkpoint({str(dsl_ckp)!r}, map_location="cpu")
ctrl = OptimPhaseController.from_checkpoint(
    plan,
    groups,
    optimizer_state=payload["optimizer_state_dict"],
    phase_state=payload["optim_phase_state"],
    global_step=payload["global_step"],
)
assert plan.plan_digest == {dsl_plan.plan_digest!r}
assert ctrl.current_lr() == {dsl_ctrl.current_lr()!r}
print("ROLLBACK_OK")

for tag, bad_dir, bad_ckp in {bad_checks!r}:
    bad_payload = CheckpointManager(bad_dir).read_checkpoint(bad_ckp, map_location="cpu")
    try:
        OptimPhasePlan.from_dict(bad_payload["optim_phase_state"]["plan"])
    except ValueError as exc:
        print(f"REJECTED_{{tag}}:" + str(exc))
    else:
        raise AssertionError(f"Expected v1.5.4 to reject {{tag}} checkpoint")
"""
    verify_proc = _run_tag_subprocess(v154_src, repo_root, tmp_path, "1.5.4", verify_code)
    assert verify_proc.returncode == 0, verify_proc.stdout + verify_proc.stderr
    assert "ROLLBACK_OK" in verify_proc.stdout, verify_proc.stdout
    for tag, _, _ in bad_checks:
        assert f"REJECTED_{tag}:" in verify_proc.stdout, verify_proc.stdout


def test_stage_dsl_multi_stage_runner_and_fork(tmp_path):
    parent_args = _args(phased=False)
    parent_args.optim.ema_params = qt.qDict({"ema": True, "ema_decay": 0.8})
    parent_args.optim.phases = qt.qDict(
        {
            "stage1": {
                "steps": 4,
                "scheduler": "warmup(1, start_factor=0.5) -> stable() -> cosine(1, eta_min=0.01)",
            },
            "stage2": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.05, "momentum": 0.9},
                "scheduler": "stable() -> cosine(1, eta_min=0.0)",
            },
        }
    )
    parent_task, parent_model, _ = _run(tmp_path / "parent", parent_args)
    ckp = tmp_path / "parent" / "epoch1_step4.pt"
    assert ckp.is_file()
    payload = _read(ckp)
    assert payload["optim_phase_state"]["completed_steps"] == 4
    assert [p["name"] for p in payload["optim_phase_state"]["plan"]["phases"]] == [
        "stage1_0_warmup",
        "stage1_1_stable",
        "stage1_2_cosine",
        "stage2_0_stable",
        "stage2_1_cosine",
    ]

    # Fork from switch boundary (step 4) using equivalent flat phases for stage2
    fork_args = _args(phased=False, restore=ckp)
    fork_args.runner.resume_mode = "fork"
    fork_args.optim.ema_params = qt.qDict({"ema": True, "ema_decay": 0.8})
    fork_args.optim.phases = qt.qDict(
        {
            "stage1_0_warmup": {"steps": 1, "scheduler": "linear", "scheduler_params": {"start_factor": 0.5}},
            "stage1_1_stable": {"steps": 2, "scheduler": "constant"},
            "stage1_2_cosine": {"steps": 1, "scheduler": "cosine", "scheduler_params": {"eta_min": 0.01}},
            "stage2_0_stable": {
                "steps": 1,
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.05, "momentum": 0.9},
                "scheduler": "constant",
            },
            "stage2_1_cosine": {"steps": 1, "scheduler": "cosine", "scheduler_params": {"eta_min": 0.0}},
        }
    )
    fork_task, _, _ = _run(tmp_path / "fork", fork_args)
    assert [step for step, _, _ in fork_task.steps] == [5, 6]
    assert parent_task.steps[-1][0] == 6
    assert torch.isfinite(next(parent_model.parameters())).all()


def test_stage_dsl_base_cli_prepare_logdir_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(qt, "parse_device", lambda rank: torch.device("cpu"))
    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text("""seed: 7
log_dir: ./unused
optim:
  loss: mse
  optimizer: adamw
  optimizer_params: {lr: 0.01, weight_decay: 0.0001}
  scheduler: "warmup(1, start_factor=0.5) -> stable() -> cosine(2, eta_min=0.001)"
runner:
  run_mode: step
  max_steps: 6
  max_epochs: null
  clip_grad: null
  eval_interval: 6
  save_interval: 6
""")
    child_yaml = tmp_path / "child.yaml"
    stage1_dsl = "warmup(1, start_factor=0.5) -> stable() -> cosine(1, eta_min=0.005)"
    stage2_dsl = "stable() -> cosine(1, eta_min=0.0)"
    log_dir = tmp_path / "run_out"
    child_yaml.write_text(f"""$BASE: ./base.yaml
log_dir: "{log_dir}"
optim:
  scheduler: null
  phases:
    stage1:
      steps: 3
      scheduler: "{stage1_dsl}"
    stage2:
      optimizer: sgd
      optimizer_params: {{lr: 0.02, momentum: 0.9}}
      scheduler: "{stage2_dsl}"
""")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--config",
            str(child_yaml),
            "--optim.phases.stage1.steps",
            "4",
            "--optim.phases.stage2.optimizer_params.lr",
            "0.05",
        ],
    )
    args = prepare_cmd_args()
    args.ddp_detect = False
    original_plan = compile_optim_phase_plan(args.optim, effective_budget=6)
    prepare_logdir(args)

    reloaded = load_yaml(str(log_dir / "config.yaml"), reject_duplicate_keys=True)
    reloaded_plan = compile_optim_phase_plan(reloaded.optim, effective_budget=6)

    assert reloaded_plan.plan_digest == original_plan.plan_digest
    assert tuple(p.name for p in reloaded_plan.phases) == tuple(p.name for p in original_plan.phases)
    assert list(reloaded.optim.phases.keys()) == ["stage1", "stage2"]
    assert reloaded.optim.phases.stage1.scheduler == stage1_dsl
    assert reloaded.optim.phases.stage2.scheduler == stage2_dsl
    assert reloaded.optim.phases.stage1.steps == 4
    assert reloaded.optim.phases.stage2.optimizer_params.lr == pytest.approx(0.05)


def test_cross_version_v156_stage_dsl_checkpoint_interop(tmp_path):
    repo_root = Path(__file__).resolve().parents[4]
    v156_src = _extract_tag_src(repo_root, tmp_path / "v156", "v1.5.6")
    assert v156_src is not None, "Expected git tag v1.5.6 to be available for live cross-version interoperability test"

    stage_dsl_config = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": "",
        "phases": {
            "stage1": {
                "steps": 4,
                "scheduler": "warmup(1, start_factor=0.5) -> stable() -> cosine(1, eta_min=0.01)",
            },
            "stage2": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.05, "momentum": 0.9},
                "scheduler": "stable() -> cosine(1, eta_min=0.0)",
            },
        },
    }
    equiv_flat_config = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": "",
        "phases": {
            "stage1_0_warmup": {"steps": 1, "scheduler": "linear", "scheduler_params": {"start_factor": 0.5}},
            "stage1_1_stable": {"steps": 2, "scheduler": "constant"},
            "stage1_2_cosine": {"steps": 1, "scheduler": "cosine", "scheduler_params": {"eta_min": 0.01}},
            "stage2_0_stable": {
                "steps": 1,
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.05, "momentum": 0.9},
                "scheduler": "constant",
            },
            "stage2_1_cosine": {"steps": 1, "scheduler": "cosine", "scheduler_params": {"eta_min": 0.0}},
        },
    }

    # Deterministic 6-step reference run (fixed initial weights and per-step inputs).
    torch.manual_seed(606)
    init_state = copy.deepcopy(nn.Linear(6, 1).state_dict())
    step_inputs = [torch.randn(2, 6) for _ in range(6)]
    step_inputs_data = [[row.tolist() for row in x] for x in step_inputs]

    head_plan = compile_optim_phase_plan(stage_dsl_config, effective_budget=6)
    ref_model = nn.Linear(6, 1)
    ref_model.load_state_dict(copy.deepcopy(init_state))
    ref_groups = ParamGroupLayout.from_model(ref_model)
    ref_ctrl = OptimPhaseController.from_fresh(head_plan, ref_groups)

    ckp_steps = (3, 4, 5)
    head_ckps: dict[int, tuple[Path, Path, float, dict]] = {}
    for step_idx in range(1, 7):
        ref_ctrl.zero_grad()
        ref_model(step_inputs[step_idx - 1]).sum().backward()
        ref_ctrl.step()
        ref_ctrl.after_update()
        if step_idx in ckp_steps:
            ckp_dir = tmp_path / f"head_step{step_idx}"
            CheckpointManager(str(ckp_dir)).save(
                RunningState(global_step=step_idx),
                ref_model,
                RecordingTask(),
                ref_ctrl.optimizer,
                optim_phase_state=ref_ctrl.phase_state_dict(),
            )
            head_ckps[step_idx] = (
                ckp_dir,
                next(ckp_dir.glob("*.pt")),
                ref_ctrl.current_lr(),
                copy.deepcopy(ref_ctrl.optimizer.state_dict()["state"]),
            )
    ref_final_weights = copy.deepcopy(ref_model.state_dict())
    ref_final_lr = ref_ctrl.current_lr()

    # Check non-empty optimizer states at step=3 (AdamW) and step=5 (SGD), empty at step=4 (switch boundary).
    assert head_ckps[3][3] and all("exp_avg" in s and "exp_avg_sq" in s for s in head_ckps[3][3].values())
    assert not head_ckps[4][3]
    assert head_ckps[5][3] and all("momentum_buffer" in s for s in head_ckps[5][3].values())

    v156_ckp_root = tmp_path / "v156_flat_saved"
    v156_ckp_root.mkdir()
    head_ckp_meta = {s: (str(d), str(p), lr) for s, (d, p, lr, _) in head_ckps.items()}
    interop_code = f"""
import copy, json, torch
from torch import nn
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController, ParamGroupLayout, compile_optim_phase_plan,
)
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

class _DummyTask:
    def has_implemented(self, name): return False
    def state_dict(self): return {{}}
    def load_state_dict(self, s): pass

flat_plan = compile_optim_phase_plan({json.dumps(equiv_flat_config)}, effective_budget=6)
assert flat_plan.plan_digest == {head_plan.plan_digest!r}
step_inputs = [torch.tensor(x, dtype=torch.float32) for x in {json.dumps(step_inputs_data)}]
ref_final_lr = {ref_final_lr!r}

# Compare against v1.5.6 uninterrupted reference run from the same initial state.
head_ckps = {head_ckp_meta!r}

# (a) Restore HEAD stage-DSL checkpoints at steps 3, 4, 5 on v1.5.6 and run to step 6.
v156_ref_model = nn.Linear(6, 1)
torch.manual_seed(606)
v156_init_state = copy.deepcopy(nn.Linear(6, 1).state_dict())
v156_ref_model.load_state_dict(copy.deepcopy(v156_init_state))
v156_ref_groups = ParamGroupLayout.from_model(v156_ref_model)
v156_ref_ctrl = OptimPhaseController.from_fresh(flat_plan, v156_ref_groups)
for step_idx in range(1, 7):
    v156_ref_ctrl.zero_grad()
    v156_ref_model(step_inputs[step_idx - 1]).sum().backward()
    v156_ref_ctrl.step()
    v156_ref_ctrl.after_update()
    if step_idx in (3, 4, 5):
        out_dir = f"{str(v156_ckp_root)}/step{{step_idx}}"
        CheckpointManager(out_dir).save(
            RunningState(global_step=step_idx),
            v156_ref_model,
            _DummyTask(),
            v156_ref_ctrl.optimizer,
            optim_phase_state=v156_ref_ctrl.phase_state_dict(),
        )
assert v156_ref_ctrl.current_lr() == ref_final_lr

for step_idx in (3, 4, 5):
    ckp_dir, ckp_path, expected_lr = head_ckps[step_idx]
    payload = CheckpointManager(ckp_dir).read_checkpoint(ckp_path, map_location="cpu")
    model = nn.Linear(6, 1)
    model.load_state_dict(payload["model_state_dict"])
    groups = ParamGroupLayout.from_model(model)
    ctrl = OptimPhaseController.from_checkpoint(
        flat_plan,
        groups,
        optimizer_state=payload["optimizer_state_dict"],
        phase_state=payload["optim_phase_state"],
        global_step=payload["global_step"],
    )
    assert ctrl.current_lr() == expected_lr
    # Assert exact optimizer state tensor parity after restore
    saved_state = payload["optimizer_state_dict"]["state"]
    restored_state = ctrl.optimizer.state_dict()["state"]
    assert set(restored_state.keys()) == set(saved_state.keys())
    for pid, entry in saved_state.items():
        for k, v in entry.items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(restored_state[pid][k], v, rtol=0, atol=0)
            else:
                assert restored_state[pid][k] == v
    # Continue through step 6 (step=3 crosses the AdamW->SGD switch boundary)
    for nxt in range(step_idx + 1, 7):
        ctrl.zero_grad()
        model(step_inputs[nxt - 1]).sum().backward()
        ctrl.step()
        ctrl.after_update()
    assert ctrl.current_lr() == ref_final_lr
    torch.testing.assert_close(model.state_dict(), v156_ref_model.state_dict(), rtol=0, atol=0)
    print(f"HEAD_TO_V156_STEP{{step_idx}}_OK")

print("V156_DIGEST=" + flat_plan.plan_digest)
print("V156_FINAL_LR=" + repr(v156_ref_ctrl.current_lr()))
"""
    proc = _run_tag_subprocess(v156_src, repo_root, tmp_path, "1.5.6", interop_code)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for step_idx in ckp_steps:
        assert f"HEAD_TO_V156_STEP{step_idx}_OK" in proc.stdout, proc.stdout
    v156_digest = next(line.split("=", 1)[1] for line in proc.stdout.splitlines() if line.startswith("V156_DIGEST="))
    v156_final_lr = float(
        next(line.split("=", 1)[1] for line in proc.stdout.splitlines() if line.startswith("V156_FINAL_LR="))
    )
    assert head_plan.plan_digest == v156_digest
    assert v156_final_lr == pytest.approx(ref_final_lr, rel=0, abs=0)

    # (b) Restore v1.5.6 flat checkpoints at steps 3, 4, 5 on HEAD stage-local DSL and run to step 6.
    for step_idx in ckp_steps:
        ckp_dir = v156_ckp_root / f"step{step_idx}"
        payload = CheckpointManager(str(ckp_dir)).read_checkpoint(str(next(ckp_dir.glob("*.pt"))), map_location="cpu")
        model = nn.Linear(6, 1)
        model.load_state_dict(payload["model_state_dict"])
        groups = ParamGroupLayout.from_model(model)
        ctrl = OptimPhaseController.from_checkpoint(
            head_plan,
            groups,
            optimizer_state=payload["optimizer_state_dict"],
            phase_state=payload["optim_phase_state"],
            global_step=payload["global_step"],
        )
        assert ctrl.current_lr() == pytest.approx(head_ckps[step_idx][2], rel=0, abs=0)
        torch.testing.assert_close(
            ctrl.optimizer.state_dict()["state"], payload["optimizer_state_dict"]["state"], rtol=0, atol=0
        )
        for nxt in range(step_idx + 1, 7):
            ctrl.zero_grad()
            model(step_inputs[nxt - 1]).sum().backward()
            ctrl.step()
            ctrl.after_update()
        assert ctrl.current_lr() == pytest.approx(ref_final_lr, rel=0, abs=0)
        torch.testing.assert_close(model.state_dict(), ref_final_weights, rtol=0, atol=0)
