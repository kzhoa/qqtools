"""Optimization runtime, checkpoint and public pipeline integration."""

import copy
import json
import math
import subprocess
import sys
from collections import OrderedDict, namedtuple
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import yaml
from torch import nn

import qqtools as qt
from qqtools.config.yaml.qyaml import load_yaml
from qqtools.plugins.qpipeline.cmd_args import prepare_cmd_args
from qqtools.plugins.qpipeline.entry_utils.no_decay import unwrap_logical_model
from qqtools.plugins.qpipeline.entry_utils.optim_plan import (
    OptimController,
    OptimPlan,
    ParamGroupLayout,
    compile_optim_plan,
)
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.qpipeline import prepare_logdir, qPipeline
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import BoundRuntime, PlanRuntime
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


def test_lazy_public_exports_in_clean_interpreter():
    code = """
import sys
import qqtools.plugins.qpipeline as pipeline
module = "qqtools.plugins.qpipeline.entry_utils.optim_plan"
assert module not in sys.modules
for name in ("OptimPhase", "OptimPlan", "ParamGroupLayout", "compile_optim_plan", "OptimController"):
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
        if ema is None and (args.optim.get("ema_params") or {}).get("ema", False):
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


@pytest.mark.parametrize("with_scheduler", [False, True])
def test_standard_trajectory_and_direct_agent(tmp_path, with_scheduler):
    def build(model):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 2, 0.75) if with_scheduler else None
        return optimizer, scheduler

    model = nn.Linear(6, 1)
    reference = copy.deepcopy(model)
    optimizer, scheduler = build(model)
    agent = RunningAgent(
        model,
        RecordingTask(),
        nn.MSELoss(),
        optim_runtime=BoundRuntime(
            optimizer=optimizer,
            scheduler=scheduler,
            step_on="optimizer_step" if scheduler is not None else None,
        ),
    )
    assert agent.optimizer is optimizer and agent.scheduler is scheduler
    assert agent._get_current_lr.__self__ is agent._optim_runtime
    assert agent._get_current_lr.__func__ is BoundRuntime.current_lr
    with pytest.raises(AttributeError):
        agent.optimizer = optimizer
    run_kwargs = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
    if scheduler is not None:
        run_kwargs["scheduler_step_on"] = "optimizer_step"
    task, _, _ = _run(tmp_path, _args(False), **run_kwargs)
    expected, schedule = build(reference)
    if schedule is None:
        pass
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
                    schedule.step()
                lrs.append(expected.param_groups[0]["lr"])
    assert [lr for _, _, lr in task.steps] == lrs
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), expected.state_dict(), rtol=0, atol=0)
    saved = _read(tmp_path / "epoch2_step6.pt")
    assert saved["optim_runtime_kind"] == "bound"
    assert "optim_plan_state" not in saved


def test_agent_evaluation_and_runtime_exclusion():
    model, task = nn.Linear(6, 1), RecordingTask()
    agent = RunningAgent(model, task, nn.MSELoss(), optimizer=None, device=torch.device("cpu"))
    assert agent.optimizer is agent._get_current_lr() is None
    assert agent.evaluate().target_value("val_metric") == 0
    with pytest.raises(ValueError, match="non-null optimizer"):
        agent.run()
    optimizer = torch.optim.Adam(model.parameters())
    runtime = BoundRuntime(optimizer=optimizer, scheduler=None)
    for conflict in ({"optimizer": optimizer}, {"scheduler": Mock()}):
        with pytest.raises(ValueError, match="optim_runtime"):
            RunningAgent(model, task, None, optim_runtime=runtime, **conflict)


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
        assert "global_step" not in saved and "epoch" not in saved
        assert "completed_steps" not in saved["optim_plan_state"]
        assert saved["state"]["global_step"] == 2 * index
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
            assert final["optim_plan_state"] == expected["optim_plan_state"]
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
        (lambda c: c["state"].update(global_step=True), "global_step"),
        (lambda c: c["state"].update(global_step=5), "lr mismatch"),
        (lambda c: c["optim_plan_state"].update(completed_steps=3), "unsupported"),
        (lambda c: c["state"].update(batch_idx_in_epoch=3), "accumulation"),
        (lambda c: c["state"].update(batch_idx_in_epoch=False), "batch_idx_in_epoch must be a non-negative integer"),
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
    with pytest.raises(ValueError, match="does not contain 'ema_state_dict'"):
        _run(tmp_path, _args(restore=standard / "epoch2_step6.pt"))
    manager, model, task = CheckpointManager(str(tmp_path)), nn.Linear(6, 1), RecordingTask()
    path = phased / "epoch2_step6.pt"
    with pytest.raises(ValueError, match="OptimController.from_checkpoint"):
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
    with pytest.raises(ValueError, match="Cannot inject"):
        _run(tmp_path, args, model=model, scheduler=torch.optim.lr_scheduler.StepLR(optimizer, 1))
    with pytest.raises(ValueError, match="Cannot adopt"):
        _run(tmp_path, args, model=model, optimizer=optimizer, ema=qEMA(model, 0.8))
    with pytest.raises(ValueError, match="EMA model"):
        _run(tmp_path, args, model=model)
    args.optim.scheduler_params = {"T_max": "0epoch", "target": "invalid"}
    args.optim.warmup_params = {"warmup_steps": "0epoch"}
    logger = Mock()
    _run(tmp_path / "phased_warn", args, logger=logger)
    warnings = [call.args[0] for call in logger.warning.call_args_list]
    assert len(warnings) == 1
    assert "scheduler_params" in warnings[0]

    # Shorthand mode warns when both warmup and scheduler parameters use epoch suffixes.
    shorthand_args = _args(phased=False)
    shorthand_args.optim.scheduler = "step"
    shorthand_args.optim.scheduler_params = qt.qDict({"step_size": "1epoch", "gamma": 0.5})
    shorthand_args.optim.warmup_params = qt.qDict({"warmup_steps": "1epoch", "warmup_factor": 0.5})
    shorthand_logger = Mock()
    _run(tmp_path / "shorthand_warn", shorthand_args, logger=shorthand_logger)
    shorthand_warnings = [call.args[0] for call in shorthand_logger.warning.call_args_list]
    assert any("epoch suffixes" in msg for msg in shorthand_warnings)
    for phased, expected_match in (
        (False, "expected a function call"),
        (True, "Combining optim.scheduler with -> and optim.phases is unsupported"),
    ):
        args = _args(phased)
        args.optim.scheduler = "linear->constant"
        with pytest.raises(ValueError, match=expected_match):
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
        assert "optim_plan_state" in _read(tmp_path / "epoch0_step3.pt")
    finally:
        pipeline.logger.close()


def test_standard_commits_only_resolved_settings(tmp_path):
    args = _args(False)
    args.optim.scheduler = "cosine"
    args.optim.scheduler_params = qt.qDict({"T_max": "2epoch", "eta_min": 0.0})
    args.optim.warmup_params = qt.qDict({"warmup_steps": "0.5epoch", "warmup_factor": 0.2})
    with pytest.warns(UserWarning, match="shorter than post-warmup budget"):
        _run(tmp_path, args)
    # Declarative OptimPlan compilation leaves user args intact without in-place mutation.
    assert args.optim.scheduler_params.T_max == "2epoch"
    assert args.optim.warmup_params.warmup_steps == "0.5epoch"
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
    with pytest.raises(ValueError, match="Restored epoch progress requires more updates than optim plan budget"):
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
    plan = _read(tmp_path / "epoch2_step6.pt")["optim_plan_state"]["plan"]
    assert [phase["end_step"] for phase in plan["phases"]] == [2, 4, 6]


def test_plan_save_goes_exclusively_through_optim_runtime(tmp_path):
    manager = CheckpointManager(str(tmp_path))
    model, task, state = nn.Linear(6, 1), RecordingTask(), RunningState(global_step=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    with pytest.raises(TypeError):
        manager.save(state, model, task, optimizer, optim_plan_state={"plan": {}})
    plan = compile_optim_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 0.01}, "scheduler": "constant"}, total_steps=4
    )
    ctrl = OptimController.from_fresh(plan, ParamGroupLayout.from_model(model))
    ctrl.optimizer.param_groups[0]["eps"] = 1e-3
    with pytest.raises(RuntimeError, match="eps mismatch"):
        manager.save(RunningState(), model, task, optim_runtime=PlanRuntime(ctrl))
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
    assert resumed_ckpt["optim_plan_state"] == expected_ckpt["optim_plan_state"]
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
    original_plan = compile_optim_plan(args.optim, total_steps=8)
    for filename in ("config.yaml", "config_ckprecover.yaml"):
        prepare_logdir(args)
        assert Path(args.config_file).name == filename
        reloaded = load_yaml(args.config_file)
        assert reloaded.optim.phases.inv_sqrt.scheduler_params.expr == "1 / sqrt(1 + 9 * u)"
        assert reloaded.optim.phases.const_mul.scheduler_params.expr == "(1e-3)"
        assert type(reloaded.optim.phases.const_mul.scheduler_params.expr) is str
        reloaded_plan = compile_optim_plan(reloaded.optim, total_steps=8)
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
    assert payload["state"]["global_step"] == 4
    assert "completed_steps" not in payload["optim_plan_state"]
    assert [p["name"] for p in payload["optim_plan_state"]["plan"]["phases"]] == [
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
    original_plan = compile_optim_plan(args.optim, total_steps=6)
    prepare_logdir(args)

    reloaded = load_yaml(str(log_dir / "config.yaml"), reject_duplicate_keys=True)
    reloaded_plan = compile_optim_plan(reloaded.optim, total_steps=6)

    assert reloaded_plan.plan_digest == original_plan.plan_digest
    assert tuple(p.name for p in reloaded_plan.phases) == tuple(p.name for p in original_plan.phases)
    assert list(reloaded.optim.phases.keys()) == ["stage1", "stage2"]
    assert reloaded.optim.phases.stage1.scheduler == stage1_dsl
    assert reloaded.optim.phases.stage2.scheduler == stage2_dsl
    assert reloaded.optim.phases.stage1.steps == 4
    assert reloaded.optim.phases.stage2.optimizer_params.lr == pytest.approx(0.05)


def test_uniform_checkpoint_version_and_patch_forward_compat(tmp_path):
    """All 1.6.0 checkpoints write qqtools_version and optim_runtime_kind; 1.6.99 patch resumes cleanly."""
    # 1. Declarative plan checkpoint
    plan_dir = tmp_path / "plan"
    plan_args = _args(phased=False)
    plan_args.optim.scheduler = "cosine"
    plan_args.optim.scheduler_params = qt.qDict({"T_max": 6, "eta_min": 0.0})
    _run(plan_dir, plan_args)
    plan_ckp = _read(plan_dir / "epoch2_step6.pt")
    assert plan_ckp["qqtools_version"] == qt.__version__
    assert plan_ckp["optim_runtime_kind"] == "plan"

    # Patch forward-compatibility (1.6.99) resumes cleanly on declarative plan.
    patched_path = tmp_path / "plan_1699.pt"
    patched_payload = dict(_read(plan_dir / "epoch1_step4.pt"))
    patched_payload["qqtools_version"] = "1.6.99"
    torch.save(patched_payload, patched_path)
    resumed_args = copy.deepcopy(plan_args)
    resumed_args.ckp_file = str(patched_path)
    resumed_task, _, _ = _run(tmp_path / "plan_resumed", resumed_args)
    assert [step for step, _, _ in resumed_task.steps] == [5, 6]

    # 2. Metric-driven plateau checkpoint (bound kind)
    plat_dir = tmp_path / "plateau"
    plat_args = _args(phased=False)
    plat_args.optim.scheduler = "plateau"
    plat_args.optim.scheduler_params = qt.qDict({"patience": 1, "factor": 0.5})
    _run(plat_dir, plat_args)
    plat_ckp = _read(plat_dir / "epoch2_step6.pt")
    assert plat_ckp["qqtools_version"] == qt.__version__
    assert plat_ckp["optim_runtime_kind"] == "bound"

    # 3. Python-injected checkpoint (bound kind)
    inj_dir = tmp_path / "injected"
    inj_model = nn.Linear(6, 1)
    inj_opt = torch.optim.SGD(inj_model.parameters(), lr=0.02)
    inj_sched = torch.optim.lr_scheduler.StepLR(inj_opt, step_size=2, gamma=0.5)
    _run(
        inj_dir,
        _args(phased=False),
        model=inj_model,
        optimizer=inj_opt,
        scheduler=inj_sched,
        scheduler_step_on="optimizer_step",
    )
    inj_ckp = _read(inj_dir / "epoch2_step6.pt")
    assert inj_ckp["qqtools_version"] == qt.__version__
    assert inj_ckp["optim_runtime_kind"] == "bound"


@pytest.mark.parametrize("legacy_kind", ["standard", "optim_phase_state"])
def test_legacy_checkpoint_rejected_before_mutation_and_init_file_loads_weights(tmp_path, legacy_kind):
    """Pre-1.6.0 checkpoints without optim_runtime_kind fail fast on resume/fork/load, while init_file loads weights."""
    src_dir = tmp_path / "src"
    _, src_model, _ = _run(src_dir, _args(phased=False))
    legacy_payload = _read(src_dir / "epoch2_step6.pt")
    legacy_payload.pop("optim_runtime_kind", None)
    legacy_payload.pop("qqtools_version", None)
    if legacy_kind == "optim_phase_state":
        legacy_payload["optim_phase_state"] = legacy_payload.pop("optim_plan_state")
    else:
        legacy_payload.pop("optim_plan_state", None)
        legacy_payload["scheduler_state_dict"] = {"current_step": 6}
    legacy_path = tmp_path / f"legacy_{legacy_kind}.pt"
    torch.save(legacy_payload, legacy_path)

    # CheckpointManager.load rejects without mutating model weights.
    load_model = nn.Linear(6, 1)
    orig_w = copy.deepcopy(load_model.state_dict())
    load_opt = torch.optim.AdamW(load_model.parameters(), lr=0.02)
    with pytest.raises(ValueError, match="missing 'optim_runtime_kind'"):
        CheckpointManager(str(tmp_path / "load")).load(
            str(legacy_path), torch.device("cpu"), load_model, RecordingTask(), optimizer=load_opt
        )
    torch.testing.assert_close(load_model.state_dict(), orig_w, rtol=0, atol=0)

    # train_runner resume & fork reject without mutating model weights.
    for mode in ("resume", "fork"):
        args = _args(phased=False, restore=legacy_path)
        args.runner.resume_mode = mode
        m = nn.Linear(6, 1)
        before = copy.deepcopy(m.state_dict())
        with pytest.raises(ValueError, match="missing 'optim_runtime_kind'"):
            _run(tmp_path / f"{legacy_kind}_{mode}", args, model=m)
        torch.testing.assert_close(m.state_dict(), before, rtol=0, atol=0)

    # Weight-only init_file still loads legacy model weights cleanly via real qPipeline
    # for both single-rank and DDP (module.-prefixed) legacy checkpoints.
    src_state = {k: v.detach().clone() for k, v in src_model.state_dict().items()}
    ddp_legacy_payload = copy.deepcopy(legacy_payload)
    ddp_legacy_payload["model_state_dict"] = {f"module.{k}": v for k, v in src_state.items()}
    ddp_legacy_path = tmp_path / f"legacy_{legacy_kind}_ddp.pt"
    torch.save(ddp_legacy_payload, ddp_legacy_path)

    class _InitPipe(qPipeline):
        @staticmethod
        def prepare_task(a):
            return RecordingTask()

        @staticmethod
        def prepare_model(a):
            return nn.Linear(6, 1)

        @staticmethod
        def prepare_loss(a):
            return nn.MSELoss()

    for variant, ckpt_file in (("single", legacy_path), ("ddp", ddp_legacy_path)):
        init_args = _args(phased=False)
        init_args.seed = 42
        init_args.init_file = str(ckpt_file)
        init_args.log_dir = str(tmp_path / f"{legacy_kind}_init_{variant}")
        init_args.distributed = False
        init_args.local_rank = 0
        init_args.runner.run_mode = "step"
        init_args.runner.max_steps = 1
        init_args.runner.eval_interval = 99
        init_args.runner.save_interval = 99
        init_model = nn.Linear(6, 1)
        with torch.no_grad():
            for p in init_model.parameters():
                p.fill_(-123.0)
        pipe = _InitPipe(init_args, mode="train", task=RecordingTask(), model=init_model)
        for name, param in pipe.model.named_parameters():
            assert torch.equal(param.detach().cpu(), src_state[name].cpu()), f"Mismatch for {variant} param {name}"


def test_name_agnostic_equivalence_and_bidirectional_fork(tmp_path):
    """Equivalent cosine+warmup shorthand, arrow DSL, and optim.phases produce identical plan_digest and fork."""
    shorthand_cfg = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": "cosine",
        "scheduler_params": {"T_max": 4, "eta_min": 0.002},
        "warmup_params": {"warmup_steps": 2, "warmup_factor": 0.1},
    }
    dsl_cfg = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": "warmup(2, start_factor=0.1) -> cosine(4, eta_min=0.002)",
    }
    phases_cfg = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": None,
        "phases": {
            "alpha": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.1}},
            "beta": {"scheduler": "cosine", "steps": 4, "scheduler_params": {"eta_min": 0.002}},
        },
    }
    p_short = compile_optim_plan(shorthand_cfg, total_steps=6)
    p_dsl = compile_optim_plan(dsl_cfg, total_steps=6)
    p_phases = compile_optim_plan(phases_cfg, total_steps=6)
    assert p_short.plan_digest == p_dsl.plan_digest == p_phases.plan_digest

    def _mk_args(optim_dict, restore=None):
        a = _args(phased=False, restore=restore)
        a.optim = qt.qDict(optim_dict)
        if restore is not None:
            a.runner.resume_mode = "fork"
        return a

    # Run shorthand parent and phases parent.
    short_task, short_model, _ = _run(tmp_path / "short", _mk_args(shorthand_cfg))
    phases_task, phases_model, _ = _run(tmp_path / "phases", _mk_args(phases_cfg), ema=None)
    assert [lr for _, _, lr in short_task.steps] == pytest.approx([lr for _, _, lr in phases_task.steps])
    torch.testing.assert_close(short_model.state_dict(), phases_model.state_dict(), rtol=0, atol=0)

    # Bidirectional fork: shorthand -> dsl, phases -> shorthand.
    s_to_d, _, _ = _run(tmp_path / "s_to_d", _mk_args(dsl_cfg, tmp_path / "short" / "epoch1_step4.pt"))
    p_to_s, _, _ = _run(tmp_path / "p_to_s", _mk_args(shorthand_cfg, tmp_path / "phases" / "epoch1_step4.pt"))
    assert [lr for _, _, lr in s_to_d.steps] == pytest.approx([lr for _, _, lr in short_task.steps[4:]])
    assert [lr for _, _, lr in p_to_s.steps] == pytest.approx([lr for _, _, lr in phases_task.steps[4:]])


def test_scheduler_null_with_warmup_and_cosine_tmax_bounds(tmp_path):
    """scheduler: null + warmup_params works; T_max < R warns and holds; T_max > R fails fast."""
    # scheduler: null + warmup_params
    null_args = _args(phased=False)
    null_args.optim.scheduler = None
    null_args.optim.warmup_params = qt.qDict({"warmup_steps": 2, "warmup_factor": 0.1})
    null_task, _, _ = _run(tmp_path / "null_warmup", null_args)
    assert null_task.steps[0][2] == pytest.approx(0.02 * 0.55)
    assert null_task.steps[1][2] == pytest.approx(0.02)
    assert null_task.steps[-1][2] == pytest.approx(0.02)

    # T_max < R with eta_min == 0.0 emits UserWarning and holds at 0.0.
    short_zero_args = _args(phased=False)
    short_zero_args.optim.scheduler = "cosine"
    short_zero_args.optim.scheduler_params = qt.qDict({"T_max": 3, "eta_min": 0.0})
    with pytest.warns(UserWarning, match="shorter than post-warmup budget"):
        short_zero_task, _, _ = _run(tmp_path / "short_tmax_zero", short_zero_args)
    assert short_zero_task.steps[-1][2] == pytest.approx(0.0)

    # T_max < R with eta_min > 0 holds quietly at eta_min without warning.
    short_args = _args(phased=False)
    short_args.optim.scheduler = "cosine"
    short_args.optim.scheduler_params = qt.qDict({"T_max": 3, "eta_min": 0.001})
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short_task, _, _ = _run(tmp_path / "short_tmax", short_args)
    assert not [w for w in caught if issubclass(w.category, UserWarning) and "shorter than" in str(w.message)]
    assert short_task.steps[-1][2] == pytest.approx(0.001)

    # T_max > R fails fast.
    long_args = _args(phased=False)
    long_args.optim.scheduler = "cosine"
    long_args.optim.scheduler_params = qt.qDict({"T_max": 10, "eta_min": 0.001})
    with pytest.raises(ValueError, match="T_max.*exceeds post-warmup budget"):
        _run(tmp_path / "long_tmax", long_args)


def test_rmsprop_declarative_and_phased_runs(tmp_path):
    """rmsprop works in both single-phase declarative and multi-phase runs."""
    decl_args = _args(phased=False)
    decl_args.optim.optimizer = "rmsprop"
    decl_args.optim.optimizer_params = qt.qDict({"lr": 0.01, "alpha": 0.9, "momentum": 0.5})
    decl_args.optim.scheduler = "cosine"
    decl_args.optim.scheduler_params = qt.qDict({"T_max": 6, "eta_min": 0.001})
    decl_task, decl_model, _ = _run(tmp_path / "rmsprop_decl", decl_args)
    assert decl_task.steps[-1][0] == 6
    assert torch.isfinite(decl_model.weight).all()

    phased_args = _args(phased=False)
    phased_args.optim.optimizer = "rmsprop"
    phased_args.optim.optimizer_params = qt.qDict({"lr": 0.01, "alpha": 0.9})
    phased_args.optim.phases = qt.qDict(
        {
            "warm": {"scheduler": "constant", "steps": 3},
            "cool": {"scheduler": "cosine", "steps": 3, "optimizer": "adamw", "optimizer_params": {"lr": 0.005}},
        }
    )
    phased_task, phased_model, _ = _run(tmp_path / "rmsprop_phased", phased_args, ema=None)
    assert phased_task.steps[-1][0] == 6
    assert torch.isfinite(phased_model.weight).all()


def test_batch_context_optim_phase_for_declarative_plan_and_none_for_eval(tmp_path):
    """Declarative OptimPlan runs populate BatchContext.optim_phase; eval/infer see None."""
    from qqtools.plugins.qpipeline.runner.runner import RunningAgent

    class _CtxRecorder(TinyTask):
        def __init__(self):
            super().__init__(num_samples=90)
            self.train_phases = []
            self.eval_phases = []

        def batch_forward(self, model, batch_data, *, ctx=None):
            if ctx is not None:
                if ctx.stage.value == "train":
                    self.train_phases.append(ctx.optim_phase)
                else:
                    self.eval_phases.append(ctx.optim_phase)
            return super().batch_forward(model, batch_data)

    task = _CtxRecorder()
    model = nn.Linear(6, 1)
    args = _args(phased=False)
    args.optim.scheduler = "cosine"
    args.optim.scheduler_params = qt.qDict({"T_max": 6, "eta_min": 0.0})
    train_runner(
        model,
        task,
        nn.MSELoss(),
        args=args,
        run_mode="step",
        max_steps=6,
        eval_interval=3,
        save_interval=99,
        save_dir=str(tmp_path / "train"),
        observation_plugins=(),
    )
    assert task.train_phases and all(p is not None and p.name == "main" for p in task.train_phases)
    assert task.eval_phases and all(p is None for p in task.eval_phases)

    eval_task = _CtxRecorder()
    eval_agent = RunningAgent(model, eval_task, nn.MSELoss(), optimizer=None, device=torch.device("cpu"))
    eval_agent.evaluate()
    assert eval_task.eval_phases and all(p is None for p in eval_task.eval_phases)


def test_adr_qpipeline_0009_train_avg_bank_reset_once_across_resume(tmp_path):
    """ADR-QPIPELINE-0009: train_avg_bank resets once when crossing warmup_reset_step, never after."""
    args = _args(phased=False)
    args.optim.scheduler = "cosine"
    args.optim.scheduler_params = qt.qDict({"T_max": 4, "eta_min": 0.0})
    args.optim.warmup_params = qt.qDict({"warmup_steps": 2, "warmup_factor": 0.1})
    logger_ref = Mock()
    train_runner(
        nn.Linear(6, 1),
        RecordingTask(),
        nn.MSELoss(),
        args=args,
        logger=logger_ref,
        run_mode="step",
        max_steps=6,
        eval_interval=2,
        save_interval=1,
        accum_grad=4,
        save_dir=str(tmp_path / "ref"),
        observation_plugins=(),
    )
    reset_logs = [c.args[0] for c in logger_ref.info.call_args_list if "Training metrics have been reset" in str(c)]
    assert len(reset_logs) == 1

    # Resume BEFORE warmup ends (step 1 < 2): resets once after step 2.
    before_args = copy.deepcopy(args)
    before_args.ckp_file = str(tmp_path / "ref" / "epoch0_step1.pt")
    logger_before = Mock()
    _run(tmp_path / "before", before_args, logger=logger_before)
    before_resets = [
        c.args[0] for c in logger_before.info.call_args_list if "Training metrics have been reset" in str(c)
    ]
    assert len(before_resets) == 1

    # Resume AFTER warmup ends (step 3 >= 2): does NOT reset again.
    after_args = copy.deepcopy(args)
    after_args.ckp_file = str(tmp_path / "ref" / "epoch1_step3.pt")
    logger_after = Mock()
    _run(tmp_path / "after", after_args, logger=logger_after)
    after_resets = [c.args[0] for c in logger_after.info.call_args_list if "Training metrics have been reset" in str(c)]
    assert len(after_resets) == 0


def test_plateau_valid_end_skip_spec_mismatch_and_hybrid_muon(tmp_path):
    """Metric-driven plateau: absent-target skip, PlateauSpec mismatch rejection on resume, and hybrid_muon + plateau."""
    # 1. Absent target skips safely with debug log.
    no_val_task = RecordingTask()
    no_val_task.val_loader = None
    plat_args = _args(phased=False)
    plat_args.optim.scheduler = "plateau"
    plat_args.optim.scheduler_params = qt.qDict({"patience": 1, "factor": 0.5})
    logger = Mock()
    train_runner(
        nn.Linear(6, 1),
        no_val_task,
        nn.MSELoss(),
        args=plat_args,
        logger=logger,
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        save_dir=str(tmp_path / "plat_skip"),
        observation_plugins=(),
    )
    assert any("Plateau scheduler skipped" in str(c) for c in logger.debug.call_args_list)

    # 2. PlateauSpec mismatch on resume fails fast without mutating weights.
    ckp = tmp_path / "plat_skip" / "epoch0_step2.pt"
    bad_args = copy.deepcopy(plat_args)
    bad_args.ckp_file = str(ckp)
    bad_args.optim.scheduler_params.patience = 5
    m_bad = nn.Linear(6, 1)
    orig_w = copy.deepcopy(m_bad.state_dict())
    with pytest.raises(ValueError, match="matching PlateauSpec"):
        train_runner(
            m_bad,
            RecordingTask(),
            nn.MSELoss(),
            args=bad_args,
            run_mode="step",
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            save_dir=str(tmp_path / "plat_mismatch"),
            observation_plugins=(),
        )
    torch.testing.assert_close(m_bad.state_dict(), orig_w, rtol=0, atol=0)

    # 3. hybrid_muon + plateau runs and saves optim_runtime_kind == "bound".
    class _HM(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(6, 8)
            self.fc2 = nn.Linear(8, 1)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    hm_args = _args(phased=False)
    hm_args.optim.optimizer = "hybrid_muon"
    hm_args.optim.optimizer_params = qt.qDict({"lr": 0.01, "weight_decay": 0.01})
    hm_args.optim.scheduler = "plateau"
    hm_args.optim.scheduler_params = qt.qDict({"patience": 1, "factor": 0.5})
    _run(tmp_path / "hm_plat", hm_args, model=_HM())
    assert _read(tmp_path / "hm_plat" / "epoch2_step6.pt")["optim_runtime_kind"] == "bound"


def test_three_line_pattern_adopts_into_plan_and_explicit_bound_overrides(tmp_path):
    """First-class 3-line prepare_optimizer + prepare_scheduler + train_runner adopts into plan and supports bidirectional fork."""
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
    from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler

    model = nn.Linear(6, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.02)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

    # Scheduler-only injection still fails fast.
    with pytest.raises(ValueError, match="Cannot inject a custom scheduler without also injecting optimizer"):
        _run(tmp_path / "sched_only", _args(phased=False), model=model, scheduler=sched)

    # First-class 3-line pattern on phased/cosine YAML adopts into "plan" with exact parity & bidirectional fork.
    plan_args = _args(phased=True)
    m_yaml = nn.Linear(6, 1)
    m_3line = copy.deepcopy(m_yaml)
    yaml_task, yaml_model, _ = _run(tmp_path / "yaml_ref", plan_args, model=m_yaml, ema=qEMA(m_yaml))

    opt_3line = prepare_optimizer(plan_args, m_3line)
    sched_3line = prepare_scheduler(plan_args, opt_3line)
    three_task, three_model, _ = _run(
        tmp_path / "three_line",
        plan_args,
        model=m_3line,
        optimizer=opt_3line,
        scheduler=sched_3line,
        ema=qEMA(m_3line),
    )
    assert three_task.steps == yaml_task.steps
    torch.testing.assert_close(three_model.state_dict(), yaml_model.state_dict(), rtol=0, atol=0)
    ckp_3line = _read(tmp_path / "three_line" / "epoch2_step6.pt")
    assert ckp_3line["optim_runtime_kind"] == "plan"

    # Bidirectional fork: pure YAML resumes/forks from 3-line checkpoint seamlessly.
    fork_args = _args(phased=True, restore=tmp_path / "three_line" / "epoch1_step4.pt")
    fork_args.runner.resume_mode = "fork"
    fork_task, _, _ = _run(tmp_path / "yaml_fork_from_3line", fork_args)
    assert [step for step, _, _ in fork_task.steps] == [5, 6]

    # Reverse direction: 3-line pattern forks from pure YAML checkpoint seamlessly with identical tail.
    rev_args = _args(phased=True, restore=tmp_path / "yaml_ref" / "epoch1_step4.pt")
    rev_args.runner.resume_mode = "fork"
    rev_model = nn.Linear(6, 1)
    rev_opt = prepare_optimizer(rev_args, rev_model)
    rev_sched = prepare_scheduler(rev_args, rev_opt)
    rev_task, rev_model_out, _ = _run(
        tmp_path / "three_line_fork_from_yaml",
        rev_args,
        model=rev_model,
        optimizer=rev_opt,
        scheduler=rev_sched,
        ema=qEMA(rev_model),
    )
    assert [step for step, _, _ in rev_task.steps] == [5, 6]
    assert rev_task.steps == yaml_task.steps[-2:]
    torch.testing.assert_close(rev_model_out.state_dict(), yaml_model.state_dict(), rtol=0, atol=0)

    # Explicit custom (optimizer, torch scheduler) overrides YAML cosine -> runs as "bound".
    cos_args = _args(phased=False)
    cos_args.optim.scheduler = "cosine"
    cos_args.optim.scheduler_params = qt.qDict({"T_max": 6})
    m_override = nn.Linear(6, 1)
    o_override = torch.optim.SGD(m_override.parameters(), lr=0.02)
    s_override = torch.optim.lr_scheduler.StepLR(o_override, step_size=1, gamma=0.5)
    _run(
        tmp_path / "explicit_override",
        cos_args,
        model=m_override,
        optimizer=o_override,
        scheduler=s_override,
        scheduler_step_on="optimizer_step",
    )
    assert o_override.param_groups[0]["lr"] == pytest.approx(0.02 * (0.5**6))
    assert _read(tmp_path / "explicit_override" / "epoch2_step6.pt")["optim_runtime_kind"] == "bound"

    # Explicit valid_end + optimizer_step both execute accurately.
    for step_on, expected_final in (("optimizer_step", 0.02 * (0.5**6)), ("valid_end", 0.02 * (0.5**3))):
        m = nn.Linear(6, 1)
        o = torch.optim.SGD(m.parameters(), lr=0.02)
        s = torch.optim.lr_scheduler.StepLR(o, step_size=1, gamma=0.5)
        _run(
            tmp_path / f"inj_{step_on}",
            _args(phased=False),
            model=m,
            optimizer=o,
            scheduler=s,
            scheduler_step_on=step_on,
            scheduler_target=None,
        )
        assert o.param_groups[0]["lr"] == pytest.approx(expected_final)

    # Injected ReduceLROnPlateau with explicit valid_end and train_metric target receives metric and reduces LR.
    class _ConstantTrainMetricTask(RecordingTask):
        def post_metrics_to_value(self, result):
            return 1.0

    plateau_m = nn.Linear(6, 1)
    plateau_o = torch.optim.SGD(plateau_m.parameters(), lr=0.02)
    plateau_s = torch.optim.lr_scheduler.ReduceLROnPlateau(plateau_o, mode="min", factor=0.5, patience=0)
    train_runner(
        plateau_m,
        _ConstantTrainMetricTask(),
        nn.MSELoss(),
        args=_args(phased=False),
        optimizer=plateau_o,
        scheduler=plateau_s,
        scheduler_step_on="valid_end",
        scheduler_target="train_metric",
        run_mode="step",
        max_steps=6,
        eval_interval=2,
        save_interval=2,
        save_dir=str(tmp_path / "inj_plateau_train_metric"),
        observation_plugins=(),
    )
    assert plateau_o.param_groups[0]["lr"] < 0.02


def _plateau_args(
    *,
    optimizer="sgd",
    momentum=0.9,
    lr=0.1,
    patience=0,
    cooldown=5,
    warmup_steps=2,
    warmup_factor=0.5,
    target="val_metric",
    ckp_file=None,
    resume_mode="resume",
):
    opt_params = {"lr": lr, "momentum": momentum} if optimizer == "sgd" else {"lr": lr}
    return qt.qDict(
        {
            "device": "cpu",
            "rank": 0,
            "render_type": "plain",
            "ckp_file": str(ckp_file) if ckp_file else None,
            "runner": {
                "resume_mode": resume_mode,
                "checkpoint": {"regular_latest_only": False},
                "completion": {"save": True},
                "early_stop": {"enabled": False},
            },
            "optim": {
                "optimizer": optimizer,
                "optimizer_params": opt_params,
                "scheduler": "plateau",
                "scheduler_params": {
                    "mode": "min",
                    "factor": 0.5,
                    "patience": patience,
                    "cooldown": cooldown,
                    "target": target,
                },
                "warmup_params": {"warmup_steps": warmup_steps, "warmup_factor": warmup_factor},
            },
        }
    )


def test_plateau_warmup_handoff_nonfinite_score_and_resume(tmp_path):
    class _NonFiniteValTask(RecordingTask):
        def post_metrics_to_value(self, result):
            return float("nan")

    run_dir = tmp_path / "plateau_handoff"
    task1 = _NonFiniteValTask()
    train_runner(
        nn.Linear(6, 1),
        task1,
        nn.MSELoss(),
        args=_plateau_args(cooldown=5, warmup_steps=2, warmup_factor=0.5),
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        save_dir=str(run_dir),
        observation_plugins=(),
    )
    ckp_step2 = run_dir / "epoch0_step2.pt"
    assert ckp_step2.is_file()
    saved = torch.load(ckp_step2, map_location="cpu", weights_only=True)
    assert math.isclose(saved["scheduler_state_dict"]["lr"], 0.05)
    assert saved["scheduler_state_dict"]["best"] is None
    assert saved["scheduler_state_dict"]["cooldown_counter"] == 5

    # Resume cleanly from the exact handoff checkpoint (where lr == 0.05 <= base_lr == 0.1).
    task2 = _NonFiniteValTask()
    train_runner(
        nn.Linear(6, 1),
        task2,
        nn.MSELoss(),
        args=_plateau_args(cooldown=5, warmup_steps=2, warmup_factor=0.5, ckp_file=ckp_step2, resume_mode="resume"),
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        save_dir=str(run_dir),
        observation_plugins=(),
    )
    assert task2.steps and math.isclose(task2.steps[0][2], 0.05)


def test_plateau_fork_cooldown_change_and_rejects_optimizer_identity_change(tmp_path):
    class _NonFiniteValTask(RecordingTask):
        def post_metrics_to_value(self, result):
            return float("nan")

    parent_dir = tmp_path / "parent"
    train_runner(
        nn.Linear(6, 1),
        _NonFiniteValTask(),
        nn.MSELoss(),
        args=_plateau_args(optimizer="sgd", momentum=0.9, cooldown=5, warmup_steps=2, warmup_factor=0.5),
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        save_dir=str(parent_dir),
        observation_plugins=(),
    )
    parent_ckp = parent_dir / "epoch0_step2.pt"
    assert parent_ckp.is_file()

    # Reject changing optimizer class on fork (and recipe mismatch on resume).
    with pytest.raises(ValueError, match="optimizer_kind"):
        train_runner(
            nn.Linear(6, 1),
            _NonFiniteValTask(),
            nn.MSELoss(),
            args=_plateau_args(
                optimizer="adamw",
                cooldown=0,
                warmup_steps=2,
                warmup_factor=0.5,
                ckp_file=parent_ckp,
                resume_mode="fork",
            ),
            run_mode="step",
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            save_dir=str(tmp_path / "bad_fork_adamw"),
            observation_plugins=(),
        )
    with pytest.raises(ValueError, match="matching YAML optimizer recipe"):
        train_runner(
            nn.Linear(6, 1),
            _NonFiniteValTask(),
            nn.MSELoss(),
            args=_plateau_args(
                optimizer="sgd",
                momentum=0.5,
                cooldown=5,
                warmup_steps=2,
                warmup_factor=0.5,
                ckp_file=parent_ckp,
                resume_mode="resume",
            ),
            run_mode="step",
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            save_dir=str(tmp_path / "bad_resume_momentum"),
            observation_plugins=(),
        )

    # Fork changing cooldown 5 -> 0 resets counters cleanly and produces a resumable child checkpoint.
    child_dir = tmp_path / "child"
    train_runner(
        nn.Linear(6, 1),
        _NonFiniteValTask(),
        nn.MSELoss(),
        args=_plateau_args(
            optimizer="sgd",
            momentum=0.9,
            cooldown=0,
            warmup_steps=2,
            warmup_factor=0.5,
            ckp_file=parent_ckp,
            resume_mode="fork",
        ),
        run_mode="step",
        max_steps=4,
        eval_interval=10,
        save_interval=2,
        save_dir=str(child_dir),
        observation_plugins=(),
    )
    child_ckp = child_dir / "epoch0_step4.pt"
    assert child_ckp.is_file()
    child_saved = torch.load(child_ckp, map_location="cpu", weights_only=True)
    assert math.isclose(child_saved["scheduler_state_dict"]["lr"], 0.05)
    assert child_saved["scheduler_state_dict"]["best"] is None
    assert child_saved["scheduler_state_dict"]["bad_epochs"] == 0
    assert child_saved["scheduler_state_dict"]["cooldown_counter"] == 0

    # Child checkpoint resumes cleanly.
    train_runner(
        nn.Linear(6, 1),
        _NonFiniteValTask(),
        nn.MSELoss(),
        args=_plateau_args(
            optimizer="sgd",
            momentum=0.9,
            cooldown=0,
            warmup_steps=2,
            warmup_factor=0.5,
            ckp_file=child_ckp,
            resume_mode="resume",
        ),
        run_mode="step",
        max_steps=6,
        eval_interval=10,
        save_interval=2,
        save_dir=str(child_dir),
        observation_plugins=(),
    )


def test_injected_plateau_policy_preserves_warmup_and_target_in_train_runner(tmp_path):
    from qqtools.plugins.qpipeline.entry_utils.scheduler import PlateauPolicy, prepare_scheduler

    class _CustomTargetTask(RecordingTask):
        def __init__(self):
            super().__init__()
            self.seen_targets = []

        def post_metrics_to_value(self, result):
            self.seen_targets.append(result)
            return float("nan")

    model = nn.Linear(6, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched_args = _plateau_args(
        optimizer="sgd",
        momentum=0.0,
        lr=0.1,
        patience=0,
        cooldown=0,
        warmup_steps=2,
        warmup_factor=0.5,
        target="train_metric",
    )
    sched = prepare_scheduler(sched_args, opt, total_steps=4)
    assert isinstance(sched, PlateauPolicy)
    assert sched.spec.target == "train_metric"
    assert sched.spec.warmup_steps == 2

    injected_args = qt.qDict(
        {
            "device": "cpu",
            "rank": 0,
            "render_type": "plain",
            "ckp_file": None,
            "runner": {
                "checkpoint": {"regular_latest_only": False},
                "completion": {"save": True},
                "early_stop": {"enabled": False},
            },
            "optim": {},
        }
    )
    task = _CustomTargetTask()
    train_runner(
        model,
        task,
        nn.MSELoss(),
        args=injected_args,
        optimizer=opt,
        scheduler=sched,
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        save_dir=str(tmp_path / "inj_plateau_policy"),
        observation_plugins=(),
    )
    # Warmup ran on step 1 (0.05 -> 0.075), then handoff at step 2 with nonfinite metric reduced 0.1 -> 0.05.
    assert task.steps and math.isclose(task.steps[0][2], 0.075)
    assert math.isclose(opt.param_groups[0]["lr"], 0.025)


def test_plateau_target_single_authority_and_resume_consistency(tmp_path):
    """PlateauSpec.target is the sole authority across YAML, optimizer-only, and 3-line without mutating LR on error."""
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
    from qqtools.plugins.qpipeline.entry_utils.scheduler import PlateauPolicy, PlateauSpec, prepare_scheduler

    # 1. Explicit PlateauPolicy with spec.target='val_metric' rejects conflicting scheduler_target='train_metric'.
    m = nn.Linear(6, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    plat = PlateauPolicy(opt, PlateauSpec(target="val_metric", base_lr=0.1, patience=0, factor=0.5))
    with pytest.raises(ValueError, match="Conflicting scheduler_target"):
        train_runner(
            m,
            RecordingTask(),
            nn.MSELoss(),
            args=_plateau_args(patience=0, cooldown=0),
            optimizer=opt,
            scheduler=plat,
            scheduler_target="train_metric",
            run_mode="step",
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            save_dir=str(tmp_path / "conflict_injected"),
            observation_plugins=(),
        )

    # 2. YAML (omitted or explicit target), optimizer-only (with step warmup), and 3-line all reject
    # conflicting scheduler_target='train_metric' before mutating optimizer LR.
    for omit_target in (False, True):
        yaml_args = _plateau_args(patience=0, cooldown=0, warmup_steps=2, warmup_factor=0.5, target="val_metric")
        if omit_target:
            yaml_args.optim.scheduler_params.pop("target", None)
        with pytest.raises(ValueError, match="Conflicting scheduler_target"):
            train_runner(
                nn.Linear(6, 1),
                RecordingTask(),
                nn.MSELoss(),
                args=yaml_args,
                scheduler_target="train_metric",
                run_mode="step",
                max_steps=4,
                eval_interval=2,
                save_interval=2,
                save_dir=str(tmp_path / f"conflict_yaml_{omit_target}"),
                observation_plugins=(),
            )
        m_opt = nn.Linear(6, 1)
        o_opt = prepare_optimizer(yaml_args, m_opt)
        assert o_opt.param_groups[0]["lr"] == pytest.approx(0.1)
        with pytest.raises(ValueError, match="Conflicting scheduler_target"):
            train_runner(
                m_opt,
                RecordingTask(),
                nn.MSELoss(),
                args=yaml_args,
                optimizer=o_opt,
                scheduler_target="train_metric",
                run_mode="step",
                max_steps=4,
                eval_interval=2,
                save_interval=2,
                save_dir=str(tmp_path / f"conflict_opt_only_{omit_target}"),
                observation_plugins=(),
            )
        # Optimizer LR must remain untouched (0.1, NOT warmed down to 0.05) when conflict fails fast.
        assert o_opt.param_groups[0]["lr"] == pytest.approx(0.1)

        m_3l = nn.Linear(6, 1)
        o_3l = prepare_optimizer(yaml_args, m_3l)
        s_3l = prepare_scheduler(yaml_args, o_3l)
        with pytest.raises(ValueError, match="Conflicting scheduler_target"):
            train_runner(
                m_3l,
                RecordingTask(),
                nn.MSELoss(),
                args=yaml_args,
                optimizer=o_3l,
                scheduler=s_3l,
                scheduler_target="train_metric",
                run_mode="step",
                max_steps=4,
                eval_interval=2,
                save_interval=2,
                save_dir=str(tmp_path / f"conflict_3line_{omit_target}"),
                observation_plugins=(),
            )

    # 3. Configuring target='train_metric' in optim.scheduler_params.target persists into spec_digest
    # and rejects resuming with a different target.
    train_target_args = _plateau_args(patience=0, cooldown=0, warmup_steps=0, target="train_metric")
    m_save = nn.Linear(6, 1)
    opt_save = prepare_optimizer(train_target_args, m_save)
    train_runner(
        m_save,
        RecordingTask(),
        nn.MSELoss(),
        args=train_target_args,
        optimizer=opt_save,
        scheduler=prepare_scheduler(train_target_args, opt_save),
        scheduler_target="train_metric",
        run_mode="step",
        max_steps=2,
        eval_interval=2,
        save_interval=2,
        save_dir=str(tmp_path / "persist_target"),
        observation_plugins=(),
    )
    ckpt_path = tmp_path / "persist_target" / "epoch0_step2.pt"
    saved = _read(ckpt_path)
    assert saved["scheduler_state_dict"]["spec"]["target"] == "train_metric"

    resume_args = _plateau_args(patience=0, cooldown=0, warmup_steps=0, target="val_metric", ckp_file=str(ckpt_path))
    m_res = nn.Linear(6, 1)
    opt_res = prepare_optimizer(resume_args, m_res)
    with pytest.raises(ValueError, match="matching PlateauSpec"):
        train_runner(
            m_res,
            RecordingTask(),
            nn.MSELoss(),
            args=resume_args,
            optimizer=opt_res,
            scheduler=prepare_scheduler(resume_args, opt_res),
            run_mode="step",
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            save_dir=str(tmp_path / "persist_target"),
            observation_plugins=(),
        )


@pytest.mark.parametrize(
    "warmup_params",
    [
        {"warmup_epochs": 1, "warmup_factor": 0.5},
        {"warmup_steps": "1epoch", "warmup_factor": 0.5},
    ],
)
def test_plateau_epoch_warmup_parity_across_yaml_optimizer_only_and_three_line(tmp_path, warmup_params):
    """Plateau + epoch-based warmup (with accum_grad) matches identically across YAML, optimizer-only, and 3-line."""
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
    from qqtools.plugins.qpipeline.entry_utils.scheduler import PlateauPolicy, prepare_scheduler

    def _make_args(ckp_file=None):
        a = _plateau_args(patience=0, cooldown=0, warmup_steps=0, warmup_factor=0.5, ckp_file=ckp_file)
        a.optim.warmup_params = qt.qDict(warmup_params)
        a.runner.run_mode = "epoch"
        a.runner.max_epochs = 2
        a.runner.max_steps = None
        return a

    # Standalone stepping an unbound epoch-warmup PlateauPolicy fails clearly.
    m_standalone = nn.Linear(6, 1)
    o_standalone = prepare_optimizer(_make_args(), m_standalone)
    s_standalone = prepare_scheduler(_make_args(), o_standalone)
    assert isinstance(s_standalone, PlateauPolicy)
    with pytest.raises(ValueError, match="steps_per_epoch"):
        s_standalone.step(1.0)

    # Pure YAML reference with accum_grad=2 (len(train_loader)=7 -> steps_per_epoch=4, warmup=4, budget=8).
    m_yaml = nn.Linear(6, 1)
    m_opt_only = copy.deepcopy(m_yaml)
    m_3line = copy.deepcopy(m_yaml)

    torch.manual_seed(0)
    t_yaml = RecordingTask()
    train_runner(
        m_yaml,
        t_yaml,
        nn.MSELoss(),
        args=_make_args(),
        run_mode="epoch",
        max_epochs=2,
        accum_grad=2,
        eval_interval=1,
        save_interval=1,
        save_dir=str(tmp_path / "yaml"),
        observation_plugins=(),
    )

    # Optimizer-only injection path.
    torch.manual_seed(0)
    t_opt = RecordingTask()
    o_only = prepare_optimizer(_make_args(), m_opt_only)
    train_runner(
        m_opt_only,
        t_opt,
        nn.MSELoss(),
        args=_make_args(),
        optimizer=o_only,
        run_mode="epoch",
        max_epochs=2,
        accum_grad=2,
        eval_interval=1,
        save_interval=1,
        save_dir=str(tmp_path / "opt_only"),
        observation_plugins=(),
    )

    # 3-line pattern path (prepare_optimizer + prepare_scheduler + train_runner).
    torch.manual_seed(0)
    t_3line = RecordingTask()
    o_3line = prepare_optimizer(_make_args(), m_3line)
    s_3line = prepare_scheduler(_make_args(), o_3line)
    train_runner(
        m_3line,
        t_3line,
        nn.MSELoss(),
        args=_make_args(),
        optimizer=o_3line,
        scheduler=s_3line,
        run_mode="epoch",
        max_epochs=2,
        accum_grad=2,
        eval_interval=1,
        save_interval=1,
        save_dir=str(tmp_path / "three_line"),
        observation_plugins=(),
    )

    assert s_3line.spec.warmup_steps == 4
    assert t_opt.steps == t_yaml.steps
    assert t_3line.steps == t_yaml.steps
    torch.testing.assert_close(m_opt_only.state_dict(), m_yaml.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(m_3line.state_dict(), m_yaml.state_dict(), rtol=0, atol=0)

    # Budget check still rejects warmup_steps >= budget in epoch mode on 3-line pattern.
    m_bad = nn.Linear(6, 1)
    bad_args = _make_args()
    bad_args.runner.max_epochs = 1
    o_bad = prepare_optimizer(bad_args, m_bad)
    s_bad = prepare_scheduler(bad_args, o_bad)
    with pytest.raises(ValueError, match="warmup_steps"):
        train_runner(
            m_bad,
            RecordingTask(),
            nn.MSELoss(),
            args=bad_args,
            optimizer=o_bad,
            scheduler=s_bad,
            run_mode="epoch",
            max_epochs=1,
            accum_grad=2,
            eval_interval=1,
            save_interval=1,
            save_dir=str(tmp_path / "bad_budget"),
            observation_plugins=(),
        )
