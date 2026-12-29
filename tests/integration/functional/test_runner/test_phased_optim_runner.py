"""Optimization runtime, checkpoint and public pipeline integration."""

import copy
import subprocess
import sys
from collections import OrderedDict, namedtuple
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

import qqtools as qt
from qqtools.config.yaml.qyaml import load_yaml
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
