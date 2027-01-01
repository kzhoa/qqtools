"""Fork isolation, training continuity and independent experiment policies."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.optim_plan import compile_optim_plan
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.entry_utils.type_qconfig import EarlyStopConfig, RunnerConfig
from qqtools.plugins.qpipeline.qpipeline import qPipeline
from qqtools.plugins.qpipeline.runner.contracts import BoundaryDispatchError
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.best_model import BestModelTracker
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import (
    CheckpointManager,
    CheckpointPlugin,
    CheckpointPolicy,
)
from qqtools.plugins.qpipeline.runner.runner_utils.earlystop import EarlyStopper
from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


class FlatTask(TinyTask):
    loaded = None

    def post_metrics_to_value(self, result):
        return 1.0

    def state_dict(self):
        return {"private": 42}

    def load_state_dict(self, state):
        self.loaded = state


def _args(phases=None, parent=None):
    optim = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.02},
        "scheduler": "",
        "ema_params": {"ema": True, "ema_decay": 0.8},
    }
    if phases is not None:
        optim["phases"] = phases
    args = qt.qDict(
        {
            "device": "cpu",
            "seed": 10,
            "ddp_detect": False,
            "rank": 0,
            "render_type": "plain",
            "runner": {"early_stop": {"patience": 100}, "checkpoint": {"regular_latest_only": False}},
            "optim": optim,
        }
    )
    if parent is not None:
        args.ckp_file = str(parent)
        args.runner.resume_mode = "fork"
    return args


def _run(directory, args, steps=4, *, interval=1, distributed=False):
    torch.manual_seed(91)
    task = FlatTask(num_samples=90)
    model = nn.Linear(6, 1)
    result = train_runner(
        model,
        task,
        nn.MSELoss(),
        args=args,
        save_dir=str(directory),
        run_mode="step",
        max_steps=steps,
        accum_grad=2,
        eval_interval=interval,
        save_interval=interval,
        ema_model=qEMA(model, decay=0.8),
        distributed=distributed,
        observation_plugins=(),
    )
    assert result["final_step"] == steps
    return task


def _checkpoint(directory, step):
    (path,) = directory.glob(f"epoch*_step{step}.pt")
    return path


def _snapshot(directory):
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in directory.iterdir() if p.is_file()}


def _observe_start(monkeypatch, check):
    register = CheckpointPlugin.register

    def inspect(plugin, hooks):
        register(plugin, hooks)
        check(plugin, plugin._optim_runtime)

    monkeypatch.setattr(CheckpointPlugin, "register", inspect)


CONSTANT = {"stable": {"scheduler": "constant"}}


@pytest.mark.parametrize("phases", [None, CONSTANT])
def test_fork_projects_only_cursor_and_preserves_training(tmp_path, phases, monkeypatch):
    source, child = tmp_path / "source", tmp_path / "child"
    args = _args(phases)
    args.runner.checkpoint.regular_latest_only = True
    _run(source, args, 6)
    path = _checkpoint(source, 6)
    saved = torch.load(path, weights_only=True)
    assert saved["earlystop_state_dict"]["counters"]["val_metric"] > 0
    assert saved["state"]["best_ckp_file"]
    assert saved["latest_regular_ckp_file"] == path.name
    assert saved["optimizer_state_dict"]["state"][0]["step"] == 6
    assert saved["ema_state_dict"]["n_averaged"] == 6
    before = _snapshot(source)
    seen = []

    def inspect(plugin, runtime):
        seen.append(plugin.state.global_step)
        assert plugin.state == RunningState(epoch=1, global_step=6, batch_idx_in_epoch=4)
        assert plugin.checkpoint_manager.latest_regular_ckp_file is None
        assert plugin.best_model_tracker.state_dict() == BestModelTracker().state_dict()
        assert plugin.early_stopper.state_dict() == EarlyStopper.from_config({}).state_dict()
        for module, key in ((plugin.model, "model"), (runtime.optimizer, "optimizer"), (plugin.ema_model, "ema")):
            torch.testing.assert_close(module.state_dict(), saved[f"{key}_state_dict"], atol=0, rtol=0)
        if phases is None:
            actual_plan_state = runtime.controller.plan_state_dict()
            assert runtime.controller.completed_steps == saved["state"]["global_step"]
            assert len(actual_plan_state["plan"]["phases"]) == len(saved["optim_plan_state"]["plan"]["phases"]) == 1
            assert actual_plan_state["plan"]["phases"][0]["end_step"] == 8
            assert saved["optim_plan_state"]["plan"]["phases"][0]["end_step"] == 6

    _observe_start(monkeypatch, inspect)
    args = _args(phases, path)
    args.runner.checkpoint.regular_latest_only = True
    if phases:
        args.optim.phases = qt.qDict(
            {"stable": {"scheduler": "constant", "steps": 6}, "extra": {"scheduler": "constant"}}
        )
    task = _run(child, args, 8)
    assert seen == [6] and task.loaded == {"private": 42}
    assert _snapshot(source) == before
    assert list(child.glob("epoch*.pt")) == [_checkpoint(child, 8)]
    assert torch.load(_checkpoint(child, 8), weights_only=True)["state"]["best_step"] == 7


@pytest.mark.parametrize("phases", [None, CONSTANT])
def test_invalid_fork_cursor(tmp_path, phases):
    source = tmp_path / "parent"
    _run(source, _args(phases))
    path = _checkpoint(source, 2)
    data = torch.load(path, weights_only=True)
    for key, value in (("epoch", True), ("global_step", -1), ("batch_idx_in_epoch", 3)):
        original = data["state"][key]
        data["state"][key] = value
        torch.save(data, path)
        with pytest.raises(ValueError, match=key):
            _run(tmp_path / "child", _args(phases, path))
        data["state"][key] = original


def test_rotation_confined_to_local_checkpoints(tmp_path):
    child = tmp_path / "child"
    child.mkdir()
    manager = CheckpointManager(str(child))
    outside = tmp_path / "epoch1_step3.pt"
    outside.touch()
    target = child / "epoch1_step4.pt"
    target.touch()
    alias = child / "best_epoch1_step4.pt"
    alias.symlink_to(target)
    weights = child / "pretrained.pt"
    weights.touch()
    config = child / "config.yaml"
    config.touch()
    for name in (str(outside), f"../{outside.name}", alias.name, config.name, weights.name):
        manager._rotate_checkpoint(name, child / "new.pt")
    assert all(p.exists() for p in (outside, alias, target, config, weights))
    local = child / "epoch1_step5.pt"
    local.touch()
    manager._rotate_checkpoint(local.name, child / "new.pt")
    assert not local.exists()


@pytest.mark.parametrize("entry", ["pipeline", "runner"])
@pytest.mark.parametrize("name", ["parent", "alias", "absolute"])
def test_same_directory_is_side_effect_free(tmp_path, monkeypatch, entry, name):
    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "parent"
    parent.mkdir()
    (tmp_path / "alias").symlink_to(parent, target_is_directory=True)
    for file in ("checkpoint.pt", "config_ckprecover.yaml", "metrics.jsonl", "train.log"):
        (parent / file).write_text("untouched")
    before = _snapshot(parent)
    args = _args(parent=parent / "checkpoint.pt")
    args.log_dir = str(parent) if name == "absolute" else name
    with (
        patch("qqtools.plugins.qpipeline.runner.runner.qLogger") as logger,
        patch("qqtools.plugins.qpipeline.runner.runner.MetricsJsonlLogger") as metrics,
    ):
        with pytest.raises(ValueError, match="different save directory"):
            if entry == "pipeline":
                qPipeline.prepare_env(args)
            else:
                _run(args.log_dir, args)
        logger.assert_not_called()
        metrics.assert_not_called()
    assert _snapshot(parent) == before


@pytest.mark.parametrize("phases", [None, CONSTANT])
@pytest.mark.parametrize("missing", [None, "missing.pt", ""])
def test_missing_fork_file(tmp_path, phases, missing):
    args = _args(phases, missing)
    args.runner.resume_mode = "fork"
    args.log_dir = str(tmp_path / "child")
    for start in (qPipeline.prepare_env, lambda config: _run(config.log_dir, config)):
        with pytest.raises(FileNotFoundError, match="ckp_file"):
            start(args)
    assert not (tmp_path / "child").exists()


@pytest.mark.parametrize("directory", [None, ""])
def test_invalid_fork_directory(tmp_path, directory):
    parent = tmp_path / "parent.pt"
    parent.touch()
    args = _args(parent=parent)
    args.log_dir = directory
    with pytest.raises(ValueError, match="Fork requires a valid save_dir"):
        qPipeline.prepare_env(args)


def test_dsl_epoch_suffix_and_warning(tmp_path):
    args = _args()
    args.optim.scheduler = "warmup(1epoch) -> stable(2)"
    args.optim.scheduler_params = {"target": "unused"}
    with patch("qqtools.plugins.qpipeline.runner.runner.verify_ddp_startup_agreement") as agreement:
        _run(tmp_path, args, 6)
    descriptor = agreement.call_args.args[0]
    runner_controls = descriptor[-1]
    assert descriptor[0][0] == "plan" and descriptor[0][3] is True and descriptor[7] is True and descriptor[-2] is True
    assert isinstance(runner_controls, dict)
    assert runner_controls["print_freq"] == 10
    assert runner_controls["ddp_eval_dedup"] is True
    assert runner_controls["task_cache"] == (False, False)
    assert runner_controls["best"] == ("val_metric", "min", 0.0)
    assert (
        "Phased optimization ignores root optim.scheduler_params and optim.warmup_params."
        in (tmp_path / "debug.log").read_text()
    )


def test_wsd_truncated_fork(tmp_path, monkeypatch):
    warmup = {"scheduler": "linear", "steps": 10, "scheduler_params": {"start_factor": 0.0}}
    parent = _args()
    parent.optim.scheduler = "warmup(10) -> stable(50)"
    source, child = tmp_path / "source", tmp_path / "child"
    _run(source, parent, 60, interval=30)
    path = _checkpoint(source, 30)
    saved = torch.load(path, weights_only=True)
    phases = {
        "warmup": warmup,
        "stable": {"scheduler": "constant", "steps": 20},
        "cooldown": {
            "scheduler": "cosine",
            "steps": 20,
            "ema_decay": 0.99,
            "optimizer_params": {"weight_decay": 0.001},
        },
    }
    seen = []

    def inspect(plugin, runtime):
        seen.append(runtime.controller.phase_index)
        assert runtime.optimizer.param_groups[0]["weight_decay"] == 0.001
        assert plugin.ema_model.avg_fn.keywords["decay"] == 0.99
        torch.testing.assert_close(runtime.optimizer.state_dict()["state"], saved["optimizer_state_dict"]["state"])
        torch.testing.assert_close(plugin.ema_model.state_dict(), saved["ema_state_dict"])

    _observe_start(monkeypatch, inspect)
    _run(child, _args(phases, path), 50)
    assert seen == [2]
    after = torch.load(_checkpoint(child, 31), weights_only=True)
    assert after["optimizer_state_dict"]["param_groups"][0]["lr"] < 0.02
    assert after["optimizer_state_dict"]["state"][0]["step"] == 31
    assert after["ema_state_dict"]["n_averaged"] == 31
    for name, value in after["model_state_dict"].items():
        key = f"module.{name}"
        torch.testing.assert_close(after["ema_state_dict"][key], saved["ema_state_dict"][key].lerp(value, 0.01))


def _transition(action):
    tail = {"scheduler": "constant"}
    if action == "reset":
        tail["reset_optimizer"] = True
    if action == "switch":
        tail.update(optimizer="sgd", optimizer_params={"lr": 0.01, "momentum": 0.9})
    return {"first": {"scheduler": "constant", "steps": 2}, "tail": tail}


@pytest.mark.parametrize("parent", ["keep", "switch", "reset"])
@pytest.mark.parametrize("child", ["keep", "switch", "reset"])
def test_committed_action_matrix(tmp_path, monkeypatch, parent, child):
    source = tmp_path / "source"
    _run(source, _args(_transition(parent)))
    path = _checkpoint(source, 2)
    before = path.read_bytes()
    args = _args(_transition(child), path)
    seen = []

    def inspect(plugin, runtime):
        seen.append(type(runtime.optimizer))
        if child == "keep":
            assert all(item["step"] == 2 for item in runtime.optimizer.state.values())
            assert runtime.optimizer.state
        else:
            assert not runtime.optimizer.state

    _observe_start(monkeypatch, inspect)
    if parent != "keep" and parent != child:
        with pytest.raises(ValueError, match="committed optimizer action"):
            _run(tmp_path / "child", args)
        assert not seen
    else:
        _run(tmp_path / "child", args)
        assert seen == [torch.optim.SGD if child == "switch" else torch.optim.AdamW]
    assert path.read_bytes() == before


def test_zero_step_cross_type(tmp_path, monkeypatch):
    source = tmp_path / "source"

    def save_initial(plugin, runtime):
        plugin.checkpoint_manager.save(
            plugin.state,
            plugin.model,
            plugin.task,
            ema_model=plugin.ema_model,
            optim_runtime=runtime,
        )

    with monkeypatch.context() as context:
        _observe_start(context, save_initial)
        _run(source, _args(CONSTANT))
    args = _args(CONSTANT, _checkpoint(source, 0))
    args.optim.optimizer = "sgd"
    args.optim.optimizer_params.momentum = 0.9
    _run(tmp_path / "child", args)
    saved = torch.load(_checkpoint(tmp_path / "child", 1), weights_only=True)
    assert set(saved["optimizer_state_dict"]["state"][0]) == {"momentum_buffer"}


@pytest.mark.parametrize("phases", [None, CONSTANT])
def test_disabled_early_stop(tmp_path, phases):
    source = tmp_path / "source"
    _run(source, _args(phases), 15, interval=2)
    path = _checkpoint(source, 4)
    assert torch.load(path, weights_only=True)["earlystop_state_dict"]["counters"]["val_metric"] > 0
    with (
        patch.object(EarlyStopper, "load_state_dict", side_effect=AssertionError),
        patch("qqtools.plugins.qpipeline.runner.runner.EarlyStopController", side_effect=AssertionError),
    ):
        for mode in ("resume", "fork"):
            args = _args(phases, path)
            args.runner.resume_mode = mode
            del args.runner["checkpoint"]
            args.runner.early_stop = qt.qDict({"enabled": False})
            if mode == "fork":
                args.runner.early_stop.update(target="invalid", mode="max", min_delta=15)
            directory = tmp_path / mode
            _run(directory, args, 15)
            assert len(list(directory.glob("epoch*.pt"))) == 1
            saved = torch.load(_checkpoint(directory, 15), weights_only=True)
            assert "earlystop_state_dict" not in saved
            best = saved["best_model_state_dict"]
            assert (best["target"], best["mode"], best["min_delta"]) == ("val_metric", "min", 0)
            assert best["best_step"] == (5 if mode == "fork" else 2)
            if mode == "fork":
                assert (directory / saved["state"]["best_ckp_file"]).is_file()


def test_policy_and_typed_config(tmp_path):
    assert EarlyStopConfig(5) == EarlyStopConfig(patience=5)
    assert RunnerConfig(EarlyStopConfig(enabled=False)).resume_mode == "resume"
    for bad in (0, True, None, 1.5):
        with pytest.raises(ValueError, match="patience"):
            EarlyStopConfig(bad)
    for bad in (None, 1, "false"):
        with pytest.raises(ValueError, match="enabled"):
            EarlyStopConfig(5, enabled=bad)
        with pytest.raises(ValueError, match="resume_mode"):
            CheckpointPolicy(1, None, False, True, resume_mode=bad)
        args = _args()
        args.runner.resume_mode = bad
        with pytest.raises(ValueError, match="resume_mode"):
            qPipeline.prepare_env(args)
        args.runner.resume_mode = "resume"
        args.runner.early_stop.enabled = bad
        with pytest.raises(ValueError, match="enabled"):
            _run(tmp_path, args)


def test_arrow_mode_selection_and_exclusions():
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import _compile_optim_plan

    args = _args()
    args.optim.scheduler = "warmup(1epoch) -> stable(5)"
    compiled = _compile_optim_plan(args.optim, total_steps=6, steps_per_epoch=1)
    params = (FlatTask(), "step", 1, 1, None)
    setup = OptimSession(args)
    setup.resolve_intervals(*params)
    assert setup.runtime_kind == "plan" and compiled.uses_phase_epoch_suffix and compiled.plan.plan_digest
    with pytest.raises(ValueError, match="Cannot inject"):
        OptimSession(args, scheduler=object()).resolve_intervals(*params)
    args.optim.phases = qt.qDict(CONSTANT)
    with pytest.raises(ValueError, match="optim.phases"):
        OptimSession(args).resolve_intervals(*params)


def _rank_startup(rank, root):
    dist.init_process_group(
        "gloo", init_method=(root / "gloo").as_uri(), world_size=2, rank=rank, timeout=timedelta(seconds=30)
    )
    try:
        parent = root / "parent.pt"
        child = root / "child"
        for phases in (None, CONSTANT):
            for missing in (None, root / "missing.pt"):
                args = _args(phases, missing if rank else parent)
                args.runner.resume_mode = "fork"
                args.rank = rank
                with pytest.raises(BoundaryDispatchError, match="rank 1: FileNotFoundError"):
                    _run(child, args, distributed=True)
            directory = root / ("phased" if phases else "standard")
            args = _args(phases, directory / f"parent{rank}.pt")
            args.rank = rank
            with pytest.raises(RuntimeError, match="startup_descriptor mismatch") as mismatch:
                _run(child, args, distributed=True)
            assert all(str(directory / f"parent{i}.pt") in str(mismatch.value) for i in range(2))
            for field in ("enabled", "resume_mode"):
                args = _args(phases, parent)
                args.rank = rank
                if field == "enabled":
                    args.runner.early_stop.enabled = bool(rank)
                elif rank:
                    args.runner.resume_mode = "resume"
                with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
                    _run(child, args, distributed=True)

        args = _args(parent=parent)
        args.ddp_detect = True
        args.distributed = True
        args.rank = rank
        args.log_dir = str(root if rank else child)
        with (
            patch.object(qt.qdist, "init_distributed_mode"),
            pytest.raises(BoundaryDispatchError, match="checkpoint restore validation failed on rank 1: ValueError"),
        ):
            qPipeline.prepare_env(args)
        with pytest.raises(BoundaryDispatchError, match="rank 1: ValueError"):
            _run(args.log_dir, args, distributed=True)
        args.runner.resume_mode = "fork" if rank else "resume"
        args.log_dir = str(child if rank else root)
        with (
            patch.object(qt.qdist, "init_distributed_mode"),
            pytest.raises(RuntimeError, match="fork environment mismatch"),
        ):
            qPipeline.prepare_env(args)

        # Both parents allow the requested reset, but they committed different actions.
        action = "reset" if rank else "keep"
        checkpoint = torch.load(_checkpoint(root / action, 2), weights_only=True)
        args = _args(_transition("reset"), _checkpoint(root / "keep", 2))
        args.rank = rank
        with (
            patch.object(CheckpointManager, "read_checkpoint", return_value=checkpoint),
            pytest.raises(RuntimeError, match="restore_descriptor mismatch") as caught,
        ):
            _run(root / "restore", args, distributed=True)
        assert "'fork'" in str(caught.value)
        assert "reset:adamw" in str(caught.value)
    finally:
        dist.destroy_process_group()


def test_gloo_startup_agreement_and_settlement(tmp_path):
    (tmp_path / "parent.pt").touch()
    recovery = tmp_path / "config_ckprecover.yaml"
    recovery.write_text("untouched")
    before = recovery.stat().st_mtime_ns
    for phases in (None, CONSTANT):
        directory = tmp_path / ("phased" if phases else "standard")
        _run(directory, _args(phases))
        data = torch.load(_checkpoint(directory, 2), weights_only=True)
        torch.save(data, directory / "parent0.pt")
        data["model_state_dict"]["weight"].add_(1)
        torch.save(data, directory / "parent1.pt")
    for action in ("keep", "reset"):
        _run(tmp_path / action, _args(_transition(action)))
    torch.multiprocessing.spawn(_rank_startup, args=(tmp_path,), nprocs=2)
    assert not (tmp_path / "child").exists()
    assert recovery.read_text() == "untouched" and recovery.stat().st_mtime_ns == before


@pytest.mark.parametrize("phases", [None, CONSTANT])
def test_fork_requires_ema_history(tmp_path, phases):
    source = tmp_path / "parent"
    _run(source, _args(phases))
    path = _checkpoint(source, 2)
    data = torch.load(path, weights_only=True)
    del data["ema_state_dict"]
    torch.save(data, path)
    with pytest.raises(ValueError, match="ema_state_dict"):
        _run(tmp_path / "child", _args(phases, path))
