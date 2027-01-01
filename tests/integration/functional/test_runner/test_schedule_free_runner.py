"""Runner, lifecycle, checkpoint, fork, qPipeline, and direct-agent integration tests for ScheduleFreeAdamW."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler
from qqtools.plugins.qpipeline.qconfig import (
    DataLoaderConfig,
    EarlyStopConfig,
    EmaParamsConfig,
    OptimConfig,
    RunnerConfig,
    ScheduleFreeAdamWParamsConfig,
    TaskConfig,
    qConfig,
)
from qqtools.plugins.qpipeline.qpipeline import qPipeline
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode, RunningState
from qqtools.torch.optim import HybridMuon, ScheduleFreeAdamW
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


class _TinySFModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

    def no_decay(self):
        return ["fc1.bias", "fc2.bias"]


class _RecordingEvalTask(TinyTask):
    """TinyTask that snapshots live model weights during every validation forward."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.eval_weight_snapshots: list[torch.Tensor] = []

    def batch_forward(self, model, batch_data):
        if not model.training:
            self.eval_weight_snapshots.append(model.fc1.weight.detach().clone())
        return super().batch_forward(model, batch_data)


def _sf_args(
    *,
    lr: float = 0.01,
    weight_decay: float = 0.01,
    warmup_steps: int = 2,
    ckp_file: str | None = None,
    resume_mode: str = "resume",
    max_steps: int | None = 6,
    max_epochs: int | None = None,
    eval_interval: int = 2,
    save_interval: int = 2,
    completion_eval: bool = False,
    completion_save: bool = False,
    early_stop_enabled: bool = False,
    early_stop_patience: int = 1,
    ema: bool = False,
    log_dir: str | None = None,
):
    return qt.qDict(
        {
            "seed": 0,
            "device": "cpu",
            "rank": 0,
            "local_rank": 0,
            "distributed": False,
            "ddp_detect": False,
            "log_dir": log_dir,
            "print_freq": 10,
            "ckp_file": ckp_file,
            "init_file": None,
            "config_file": None,
            "render_type": "plain",
            "optim": {
                "loss": "mse",
                "optimizer": "schedule_free_adamw",
                "optimizer_params": {
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "warmup_steps": warmup_steps,
                },
                "scheduler": None,
                "ema_params": {"ema": ema},
            },
            "runner": {
                "run_mode": "step",
                "max_steps": max_steps,
                "max_epochs": max_epochs,
                "eval_interval": eval_interval,
                "save_interval": save_interval,
                "clip_grad": None,
                "accum_grad": None,
                "resume_mode": resume_mode,
                "checkpoint": {"regular_latest_only": False, "target": "val_metric", "mode": "min", "min_delta": 0.0},
                "completion": {"eval": completion_eval, "save": completion_save},
                "early_stop": {"enabled": early_stop_enabled, "patience": early_stop_patience, "target": "val_metric"},
            },
        }
    )


def test_yaml_and_three_line_parity_coincident_saves_and_bidirectional_fork(tmp_path: Path) -> None:
    # 1. Pure YAML run (steps 0 -> 4) with coincident eval + best + regular save at step 2 and 4.
    torch.manual_seed(0)
    m_yaml = _TinySFModel()
    t_yaml = _RecordingEvalTask(num_samples=32, num_features=8)
    args_yaml = _sf_args(max_steps=4, eval_interval=2, save_interval=2, completion_eval=True, completion_save=True)
    res_yaml = train_runner(
        m_yaml,
        t_yaml,
        nn.MSELoss(),
        args=args_yaml,
        logger=Mock(),
        save_dir=str(tmp_path / "yaml_run"),
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        log_granularity=None,
        observation_plugins=(),
    )
    assert res_yaml["terminal_event"]["status"] == "finished"
    assert res_yaml["final_step"] == 4

    reg_step4 = torch.load(tmp_path / "yaml_run" / "epoch1_step4.pt", map_location="cpu")
    assert reg_step4["optim_runtime_kind"] == "plan"
    assert reg_step4["scheduler_state_dict"] is None
    assert "ema_state_dict" not in reg_step4
    assert all(g["train_mode"] is False and g["k"] == 4 for g in reg_step4["optimizer_state_dict"]["param_groups"])
    # Post-fit model weights MUST match final saved checkpoint bitwise (no redundant x -> y -> x round trip).
    assert torch.equal(m_yaml.fc1.weight, reg_step4["model_state_dict"]["fc1.weight"])
    # Coincident best + regular checkpoint at the same step MUST capture bitwise-identical x.
    best_matches = sorted((tmp_path / "yaml_run").glob("best_epoch*_step*.pt"))
    assert best_matches, "Expected at least one best checkpoint during run"
    best_path = best_matches[-1]
    reg_counterpart = tmp_path / "yaml_run" / best_path.name.removeprefix("best_")
    assert reg_counterpart.is_file()
    best_ckp = torch.load(best_path, map_location="cpu")
    reg_ckp = torch.load(reg_counterpart, map_location="cpu")
    assert torch.equal(best_ckp["model_state_dict"]["fc1.weight"], reg_ckp["model_state_dict"]["fc1.weight"])
    assert torch.equal(best_ckp["model_state_dict"]["fc2.weight"], reg_ckp["model_state_dict"]["fc2.weight"])

    # 2. 3-line run (prepare_optimizer + prepare_scheduler + train_runner) matches Pure YAML bitwise.
    torch.manual_seed(0)
    m_3line = _TinySFModel()
    t_3line = _RecordingEvalTask(num_samples=32, num_features=8)
    args_3line = _sf_args(max_steps=4, eval_interval=2, save_interval=2, completion_eval=True, completion_save=True)
    opt_3line = prepare_optimizer(args_3line, m_3line)
    sched_3line = prepare_scheduler(args_3line, opt_3line)
    train_runner(
        m_3line,
        t_3line,
        nn.MSELoss(),
        optimizer=opt_3line,
        scheduler=sched_3line,
        args=args_3line,
        logger=Mock(),
        save_dir=str(tmp_path / "three_line_run"),
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        log_granularity=None,
        observation_plugins=(),
    )
    assert torch.equal(m_3line.fc1.weight, m_yaml.fc1.weight)
    assert torch.equal(m_3line.fc2.weight, m_yaml.fc2.weight)

    # 3. Uninterrupted 8-step baseline (evaluating/saving at step 4 and 8) vs 4 -> 8 horizon-extension fork!
    torch.manual_seed(0)
    m_unint = _TinySFModel()
    t_unint = TinyTask(num_samples=32, num_features=8)
    train_runner(
        m_unint,
        t_unint,
        nn.MSELoss(),
        args=_sf_args(max_steps=8, eval_interval=4, save_interval=4, completion_eval=True, completion_save=True),
        logger=Mock(),
        save_dir=str(tmp_path / "unint_8"),
        run_mode="step",
        max_steps=8,
        eval_interval=4,
        save_interval=4,
        log_granularity=None,
        observation_plugins=(),
    )

    # Fork YAML checkpoint (at completed step 4) into 3-line 8-step run (YAML -> 3-line bidirectional fork!).
    torch.manual_seed(0)
    m_fork_y2t = _TinySFModel()
    t_fork_y2t = TinyTask(num_samples=32, num_features=8)
    args_fork = _sf_args(
        max_steps=8,
        eval_interval=4,
        save_interval=4,
        completion_eval=True,
        completion_save=True,
        ckp_file=str(tmp_path / "yaml_run" / "epoch1_step4.pt"),
        resume_mode="fork",
    )
    opt_fork = prepare_optimizer(args_fork, m_fork_y2t)
    sched_fork = prepare_scheduler(args_fork, opt_fork)
    train_runner(
        m_fork_y2t,
        t_fork_y2t,
        nn.MSELoss(),
        optimizer=opt_fork,
        scheduler=sched_fork,
        args=args_fork,
        logger=Mock(),
        save_dir=str(tmp_path / "fork_y2t"),
        run_mode="step",
        max_steps=8,
        eval_interval=4,
        save_interval=4,
        log_granularity=None,
        observation_plugins=(),
    )
    # Next-step parity at identical boundary (allow tiny FP32 ULP tolerance from single x->y at step 4).
    assert torch.allclose(m_fork_y2t.fc1.weight, m_unint.fc1.weight, atol=1e-5, rtol=1e-5)

    # Reverse fork: 3-line checkpoint -> Pure YAML 8-step run.
    torch.manual_seed(0)
    m_fork_t2y = _TinySFModel()
    t_fork_t2y = TinyTask(num_samples=32, num_features=8)
    train_runner(
        m_fork_t2y,
        t_fork_t2y,
        nn.MSELoss(),
        args=_sf_args(
            max_steps=8,
            eval_interval=4,
            save_interval=4,
            completion_eval=True,
            completion_save=True,
            ckp_file=str(tmp_path / "three_line_run" / "epoch1_step4.pt"),
            resume_mode="fork",
        ),
        logger=Mock(),
        save_dir=str(tmp_path / "fork_t2y"),
        run_mode="step",
        max_steps=8,
        eval_interval=4,
        save_interval=4,
        log_granularity=None,
        observation_plugins=(),
    )
    assert torch.equal(m_fork_t2y.fc1.weight, m_fork_y2t.fc1.weight)

    # Already-stepped PlanScheduler (both standalone-stepped and runner-bound-stepped) MUST be rejected on recovery.
    bad_sched = prepare_scheduler(args_fork, prepare_optimizer(args_fork, _TinySFModel()), total_steps=8)
    bad_sched.step()
    with pytest.raises(ValueError, match="already-stepped"):
        train_runner(
            _TinySFModel(),
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            optimizer=bad_sched.optimizer,
            scheduler=bad_sched,
            args=args_fork,
            logger=Mock(),
            save_dir=str(tmp_path / "fork_bad_sched"),
            run_mode="step",
            max_steps=8,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )
    # Reuse of runner-stepped sched_3line (completed_steps == 4, _completed_steps == 0) MUST also be rejected!
    assert sched_3line.completed_steps == 4
    with pytest.raises(ValueError, match="already-stepped"):
        train_runner(
            _TinySFModel(),
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            optimizer=opt_3line,
            scheduler=sched_3line,
            args=args_fork,
            logger=Mock(),
            save_dir=str(tmp_path / "fork_reused_runner_sched"),
            run_mode="step",
            max_steps=8,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )

    # Unstepped PlanScheduler already bound to model A MUST be rejected when reused on model B.
    m_a = _TinySFModel()
    m_b = _TinySFModel()
    args_bind = _sf_args(max_steps=2, eval_interval=2, save_interval=2)
    opt_a = prepare_optimizer(args_bind, m_a)
    sched_a = prepare_scheduler(args_bind, opt_a)
    sched_a.bind(model=m_a, total_steps=2, steps_per_epoch=4)
    with pytest.raises(ValueError, match="different model"):
        train_runner(
            m_b,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=opt_a,
            scheduler=sched_a,
            args=args_bind,
            logger=Mock(),
            save_dir=str(tmp_path / "reused_other_model"),
            run_mode="step",
            max_steps=2,
            eval_interval=2,
            save_interval=2,
            log_granularity=None,
            observation_plugins=(),
        )

    # Already-bound unstepped PlanScheduler whose live weight_decay was mutated MUST be rejected by train_runner.
    m_mut = _TinySFModel()
    opt_mut = prepare_optimizer(args_bind, m_mut)
    sched_mut = prepare_scheduler(args_bind, opt_mut)
    sched_mut.bind(model=m_mut, total_steps=2, steps_per_epoch=4)
    opt_mut.param_groups[0]["weight_decay"] = 0.25
    with pytest.raises(ValueError, match="weight_decay mismatch"):
        train_runner(
            m_mut,
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=opt_mut,
            scheduler=sched_mut,
            args=args_bind,
            logger=Mock(),
            save_dir=str(tmp_path / "bound_mutated_wd"),
            run_mode="step",
            max_steps=2,
            eval_interval=2,
            save_interval=2,
            log_granularity=None,
            observation_plugins=(),
        )

    # Cross-entry resume (YAML checkpoint at step 2 resumed via 3-line into same 4-step budget) matches YAML run.
    torch.manual_seed(0)
    m_res_3line = _TinySFModel()
    args_res_3line = _sf_args(
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        completion_eval=True,
        completion_save=True,
        ckp_file=str(tmp_path / "yaml_run" / "epoch0_step2.pt"),
        resume_mode="resume",
    )
    opt_res = prepare_optimizer(args_res_3line, m_res_3line)
    sched_res = prepare_scheduler(args_res_3line, opt_res)
    res_3line_resume = train_runner(
        m_res_3line,
        TinyTask(num_samples=32, num_features=8),
        nn.MSELoss(),
        optimizer=opt_res,
        scheduler=sched_res,
        args=args_res_3line,
        logger=Mock(),
        save_dir=str(tmp_path / "yaml_run"),
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        log_granularity=None,
        observation_plugins=(),
    )
    assert res_3line_resume["final_step"] == 4
    assert torch.allclose(m_res_3line.fc1.weight, m_yaml.fc1.weight, atol=1e-5, rtol=1e-5)

    # Recovery (resume/fork) MUST reject an unbound PlanScheduler prepared for another model or with mismatched betas.
    m_other = _TinySFModel()
    opt_other_model = prepare_optimizer(args_fork, m_other)
    sched_other_model = prepare_scheduler(args_fork, opt_other_model)
    with pytest.raises(ValueError, match="model layout"):
        train_runner(
            _TinySFModel(),
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            optimizer=opt_other_model,
            scheduler=sched_other_model,
            args=args_fork,
            logger=Mock(),
            save_dir=str(tmp_path / "fork_wrong_model_sched"),
            run_mode="step",
            max_steps=8,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )

    m_bad_betas = _TinySFModel()
    opt_bad_betas = ScheduleFreeAdamW(
        [
            {"params": [m_bad_betas.fc1.weight, m_bad_betas.fc2.weight], "weight_decay": 0.01},
            {"params": [m_bad_betas.fc1.bias, m_bad_betas.fc2.bias], "weight_decay": 0.0},
        ],
        lr=0.01,
        betas=(0.8, 0.99),
        warmup_steps=2,
    )
    sched_bad_betas = prepare_scheduler(args_fork, opt_bad_betas)
    with pytest.raises(ValueError, match="betas mismatch"):
        train_runner(
            m_bad_betas,
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            optimizer=opt_bad_betas,
            scheduler=sched_bad_betas,
            args=args_fork,
            logger=Mock(),
            save_dir=str(tmp_path / "fork_bad_betas_sched"),
            run_mode="step",
            max_steps=8,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )

    # Plan-mode save rejects even a 1-ULP live LR perturbation (matching restore exactness).
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import OptimController, ParamGroupLayout, compile_optim_plan
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import PlanRuntime

    m_ulp = _TinySFModel()
    plan_ulp = compile_optim_plan(_sf_args(max_steps=4).optim, total_steps=4)
    ctrl_ulp = OptimController.from_fresh(plan_ulp, ParamGroupLayout.from_model(m_ulp))
    ctrl_ulp.optimizer.param_groups[0]["lr"] = 0.010000000000000002
    with pytest.raises(RuntimeError, match=r"\.lr mismatch"):
        PlanRuntime(ctrl_ulp).validate_before_save(m_ulp, expected_step=0)

    # Terminal save-only boundary (eval_interval=4, max_steps=5, completion_save=True, completion_eval=False)
    # performs ZERO redundant eval->train->eval and keeps post-fit weights bitwise equal to saved checkpoint.
    torch.manual_seed(2)
    m_term = _TinySFModel()
    train_runner(
        m_term,
        TinyTask(num_samples=32, num_features=8),
        nn.MSELoss(),
        args=_sf_args(max_steps=5, eval_interval=4, save_interval=5, completion_eval=False, completion_save=True),
        logger=Mock(),
        save_dir=str(tmp_path / "term_save_only"),
        run_mode="step",
        max_steps=5,
        eval_interval=4,
        save_interval=5,
        log_granularity=None,
        observation_plugins=(),
    )
    term_ckp_files = sorted((tmp_path / "term_save_only").glob("epoch*_step5.pt"))
    assert term_ckp_files
    term_ckp = torch.load(term_ckp_files[0], map_location="cpu")
    assert torch.equal(m_term.fc1.weight, term_ckp["model_state_dict"]["fc1.weight"])
    assert torch.equal(m_term.fc2.weight, term_ckp["model_state_dict"]["fc2.weight"])


def test_positive_step_fork_rejects_option_change_and_step0_fork_allows_structural_change(tmp_path: Path) -> None:
    torch.manual_seed(0)
    m = _TinySFModel()
    t = TinyTask(num_samples=32, num_features=8)
    train_runner(
        m,
        t,
        nn.MSELoss(),
        args=_sf_args(max_steps=4, eval_interval=4, save_interval=4),
        logger=Mock(),
        save_dir=str(tmp_path / "parent"),
        run_mode="step",
        max_steps=4,
        eval_interval=4,
        save_interval=4,
        log_granularity=None,
        observation_plugins=(),
    )
    parent_ckp = str(tmp_path / "parent" / "epoch1_step4.pt")

    # Positive-step fork changing lr or warmup_steps MUST be rejected.
    with pytest.raises(ValueError, match="executed history"):
        train_runner(
            _TinySFModel(),
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            args=_sf_args(lr=0.005, max_steps=8, ckp_file=parent_ckp, resume_mode="fork"),
            logger=Mock(),
            save_dir=str(tmp_path / "fork_bad_lr"),
            run_mode="step",
            max_steps=8,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )

    # Step-0 checkpoint fork validates parent SF state and allows structural change (new lr or adamw).
    step0_ckp = tmp_path / "parent" / "step0.pt"
    m0 = _TinySFModel()
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import OptimController, ParamGroupLayout, compile_optim_plan
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import PlanRuntime

    plan0 = compile_optim_plan(_sf_args(max_steps=4).optim, total_steps=4)
    ctrl0 = OptimController.from_fresh(plan0, ParamGroupLayout.from_model(m0))
    mgr = CheckpointManager(str(tmp_path / "parent"))
    saved0 = mgr.save(RunningState(), m0, TinyTask(num_samples=32, num_features=8), optim_runtime=PlanRuntime(ctrl0))
    assert Path(saved0).is_file()

    # Step-0 fork into new lr succeeds!
    res0 = train_runner(
        _TinySFModel(),
        TinyTask(num_samples=32, num_features=8),
        nn.MSELoss(),
        args=_sf_args(lr=0.005, weight_decay=0.05, max_steps=4, ckp_file=saved0, resume_mode="fork"),
        logger=Mock(),
        save_dir=str(tmp_path / "fork_step0_ok"),
        run_mode="step",
        max_steps=4,
        eval_interval=4,
        save_interval=4,
        log_granularity=None,
        observation_plugins=(),
    )
    assert res0["final_step"] == 4

    # Step-0 native AdamW checkpoint with NaN weight forked into ScheduleFree rejects BEFORE mutating destination model.
    adamw_args = qt.qDict(
        {
            "optim": {
                "loss": "mse",
                "optimizer": "adamw",
                "optimizer_params": {"lr": 0.001},
                "scheduler": None,
                "ema_params": {"ema": False},
            }
        }
    )
    m_adamw_nan = _TinySFModel()
    m_adamw_nan.fc1.weight.data[0, 0] = float("nan")
    plan_adamw = compile_optim_plan(adamw_args.optim, total_steps=4)
    ctrl_adamw = OptimController.from_fresh(plan_adamw, ParamGroupLayout.from_model(m_adamw_nan))
    adamw_step0 = CheckpointManager(str(tmp_path / "parent_adamw_nan")).save(
        RunningState(), m_adamw_nan, TinyTask(num_samples=32, num_features=8), optim_runtime=PlanRuntime(ctrl_adamw)
    )
    m_fork_dst = _TinySFModel()
    w_fork_dst_before = m_fork_dst.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="non-finite"):
        train_runner(
            m_fork_dst,
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            args=_sf_args(lr=0.005, max_steps=4, ckp_file=adamw_step0, resume_mode="fork"),
            logger=Mock(),
            save_dir=str(tmp_path / "fork_adamw_nan_to_sf"),
            run_mode="step",
            max_steps=4,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )
    assert torch.equal(m_fork_dst.fc1.weight, w_fork_dst_before)

    # Corrupt step-0 parent SF checkpoint (train_mode=True) MUST be rejected before rebuilding fresh!
    corrupt0 = torch.load(saved0, map_location="cpu")
    corrupt0["optimizer_state_dict"]["param_groups"][0]["train_mode"] = True
    torch.save(corrupt0, step0_ckp)
    with pytest.raises(ValueError, match="train_mode"):
        train_runner(
            _TinySFModel(),
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            args=_sf_args(lr=0.005, max_steps=4, ckp_file=str(step0_ckp), resume_mode="fork"),
            logger=Mock(),
            save_dir=str(tmp_path / "fork_step0_corrupt"),
            run_mode="step",
            max_steps=4,
            eval_interval=4,
            save_interval=4,
            log_granularity=None,
            observation_plugins=(),
        )


def test_bound_runtime_injection_fork_lr_clock_and_direct_eval_apis(tmp_path: Path) -> None:
    # 1. Optimizer-only injection (custom per-group LR) -> BoundRuntime save, resume, and fork.
    torch.manual_seed(0)
    m = _TinySFModel()
    sf = ScheduleFreeAdamW(
        [
            {"params": [m.fc1.weight, m.fc2.weight], "lr": 0.01, "weight_decay": 0.01},
            {"params": [m.fc1.bias, m.fc2.bias], "lr": 0.005, "weight_decay": 0.0},
        ],
        warmup_steps=2,
    )
    res = train_runner(
        m,
        TinyTask(num_samples=32, num_features=8),
        nn.MSELoss(),
        optimizer=sf,
        args=_sf_args(max_steps=4, eval_interval=2, save_interval=2),
        logger=Mock(),
        save_dir=str(tmp_path / "bound_run"),
        run_mode="step",
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        log_granularity=None,
        observation_plugins=(),
    )
    assert res["final_step"] == 4
    assert sf.is_training is False
    bound_ckp = tmp_path / "bound_run" / "epoch1_step4.pt"
    payload = torch.load(bound_ckp, map_location="cpu")
    assert payload["optim_runtime_kind"] == "bound"
    assert "optimizer_param_group_names_hash" in payload

    # Bound fork with matching LR extends budget cleanly.
    m_fork = _TinySFModel()
    sf_fork = ScheduleFreeAdamW(
        [
            {"params": [m_fork.fc1.weight, m_fork.fc2.weight], "lr": 0.01, "weight_decay": 0.01},
            {"params": [m_fork.fc1.bias, m_fork.fc2.bias], "lr": 0.005, "weight_decay": 0.0},
        ],
        warmup_steps=2,
    )
    res_fork = train_runner(
        m_fork,
        TinyTask(num_samples=32, num_features=8),
        nn.MSELoss(),
        optimizer=sf_fork,
        args=_sf_args(max_steps=6, ckp_file=str(bound_ckp), resume_mode="fork"),
        logger=Mock(),
        save_dir=str(tmp_path / "bound_fork_ok"),
        run_mode="step",
        max_steps=6,
        eval_interval=2,
        save_interval=2,
        log_granularity=None,
        observation_plugins=(),
    )
    assert res_fork["final_step"] == 6
    assert sf_fork.step_count == 6

    # Bound fork changing group LR (even slightly) MUST be rejected.
    m_bad_lr = _TinySFModel()
    sf_bad_lr = ScheduleFreeAdamW(
        [
            {"params": [m_bad_lr.fc1.weight, m_bad_lr.fc2.weight], "lr": 0.010000000000000002, "weight_decay": 0.01},
            {"params": [m_bad_lr.fc1.bias, m_bad_lr.fc2.bias], "lr": 0.005, "weight_decay": 0.0},
        ],
        warmup_steps=2,
    )
    with pytest.raises(ValueError, match=r"\.lr"):
        train_runner(
            m_bad_lr,
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            optimizer=sf_bad_lr,
            args=_sf_args(max_steps=6, ckp_file=str(bound_ckp), resume_mode="fork"),
            logger=Mock(),
            save_dir=str(tmp_path / "bound_fork_bad_lr"),
            run_mode="step",
            max_steps=6,
            eval_interval=2,
            save_interval=2,
            log_granularity=None,
            observation_plugins=(),
        )

    # Empty-grad step -> k == 1 passed to fresh runner (global_step=0) MUST fail upfront.
    m_k1 = _TinySFModel()
    sf_k1 = ScheduleFreeAdamW(m_k1.parameters(), lr=0.01)
    sf_k1.train()
    sf_k1.step()  # k == 1 with empty state
    sf_k1.eval()
    with pytest.raises(ValueError, match="global_step"):
        train_runner(
            m_k1,
            TinyTask(num_samples=32, num_features=8),
            nn.MSELoss(),
            optimizer=sf_k1,
            args=_sf_args(max_steps=4),
            logger=Mock(),
            save_dir=str(tmp_path / "bound_k1"),
            run_mode="step",
            max_steps=4,
            log_granularity=None,
            observation_plugins=(),
        )

    # Direct RunningAgent: rejects EMA, rejects foreign-model optimizer upfront, rejects evaluate(use_ema=True),
    # evaluates x on live model & leaves independent model alone!
    m_ag = _TinySFModel()
    sf_ag = ScheduleFreeAdamW(m_ag.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="EMA"):
        RunningAgent(
            m_ag, TinyTask(num_samples=16, num_features=8), nn.MSELoss(), optimizer=sf_ag, ema_model=qEMA(m_ag, 0.9)
        )
    with pytest.raises(ValueError, match="not belonging to model"):
        RunningAgent(
            _TinySFModel(),
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optimizer=sf_ag,
        )
    # Direct PlanRuntime with foreign-model controller also fails immediately at admission.
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import OptimController, ParamGroupLayout, compile_optim_plan
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import PlanRuntime

    plan_foreign = compile_optim_plan(_sf_args(max_steps=2).optim, total_steps=2)
    ctrl_foreign = OptimController.from_fresh(plan_foreign, ParamGroupLayout.from_model(m_ag))
    with pytest.raises(RuntimeError, match="no longer matches current model parameter"):
        RunningAgent(
            _TinySFModel(),
            TinyTask(num_samples=16, num_features=8),
            nn.MSELoss(),
            optim_runtime=PlanRuntime(ctrl_foreign),
        )

    task_ag = _RecordingEvalTask(num_samples=16, num_features=8)
    agent = RunningAgent(
        m_ag,
        task_ag,
        nn.MSELoss(),
        optimizer=sf_ag,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=2, eval_interval=10, device=torch.device("cpu")),
    )
    # Run 2 manual train steps so c < 1 and x != y.
    sf_ag.train()
    for _ in range(2):
        sf_ag.zero_grad()
        loss = nn.MSELoss()(m_ag(torch.randn(4, 8)), torch.randn(4, 1))
        loss.backward()
        sf_ag.step()
    y_snap = m_ag.fc1.weight.detach().clone()
    sf_ag.eval()
    x_snap = m_ag.fc1.weight.detach().clone()
    assert not torch.allclose(x_snap, y_snap)
    sf_ag.train()

    # evaluate(use_ema=True) MUST be rejected even when ema_model is None.
    with pytest.raises(ValueError, match="EMA evaluation"):
        agent.evaluate(use_ema=True)

    # Direct evaluate(), evaluate_all_models(), evaluate_loader() evaluate x and restore y!
    task_ag.eval_weight_snapshots.clear()
    agent.evaluate()
    assert sf_ag.is_training is True
    assert torch.allclose(task_ag.eval_weight_snapshots[0], x_snap)

    task_ag.eval_weight_snapshots.clear()
    agent.evaluate_all_models()
    assert sf_ag.is_training is True
    assert torch.allclose(task_ag.eval_weight_snapshots[0], x_snap)

    task_ag.eval_weight_snapshots.clear()
    agent.evaluate_loader(task_ag.val_loader)
    assert sf_ag.is_training is True
    assert torch.allclose(task_ag.eval_weight_snapshots[0], x_snap)

    # Independent external model leaves live optimizer untouched!
    other_model = _TinySFModel()
    other_w = other_model.fc1.weight.detach().clone()
    task_ag.eval_weight_snapshots.clear()
    agent.evaluate(model=other_model)
    assert sf_ag.is_training is True
    assert torch.equal(task_ag.eval_weight_snapshots[0], other_w)


def test_direct_checkpoint_admission_bidirectional_kind_and_invalidation(tmp_path: Path) -> None:
    m = _TinySFModel()
    t = TinyTask(num_samples=16, num_features=8)
    sf = ScheduleFreeAdamW(m.parameters(), lr=0.01)
    mgr = CheckpointManager(str(tmp_path / "direct"))

    # Direct save in train_mode=True MUST fail without mutating weights.
    sf.train()
    w_before = m.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="train_mode"):
        mgr.save(RunningState(), m, t, optimizer=sf)
    assert sf.is_training is True
    assert torch.equal(m.fc1.weight, w_before)

    # Direct save with ema_model MUST fail.
    sf.eval()
    with pytest.raises(ValueError, match="ema_model"):
        mgr.save(RunningState(), m, t, optimizer=sf, ema_model=qEMA(m, 0.9))

    # Direct save with foreign parameter MUST fail (names_hash is None).
    foreign = nn.Parameter(torch.ones(2))
    sf_foreign = ScheduleFreeAdamW([*m.parameters(), foreign], lr=0.01)
    with pytest.raises(ValueError, match="not belonging to model"):
        mgr.save(RunningState(), m, t, optimizer=sf_foreign)

    # Valid save -> test bidirectional optimizer_kind + qqtools_kind rejection and envelope EMA rejection.
    good_path = mgr.save(RunningState(), m, t, optimizer=sf)
    with pytest.raises(ValueError, match="optimizer_kind"):
        mgr.load(good_path, torch.device("cpu"), m, t, optimizer=torch.optim.AdamW(m.parameters(), lr=0.01))
    hm = HybridMuon([{"params": list(m.parameters()), "use_muon": False}], lr=0.01)
    with pytest.raises(ValueError, match="optimizer_kind"):
        mgr.load(good_path, torch.device("cpu"), m, t, optimizer=hm)

    # Strip optimizer_kind: SF checkpoint -> AdamW/HybridMuon rejected via qqtools_kind;
    # SF checkpoint without optimizer_kind -> SF also rejected via optimizer_kind;
    # AdamW checkpoint without optimizer_kind -> SF rejected via optimizer_kind.
    no_kind = torch.load(good_path, map_location="cpu")
    no_kind.pop("optimizer_kind", None)
    no_kind_path = tmp_path / "direct" / "no_opt_kind.pt"
    torch.save(no_kind, no_kind_path)
    with pytest.raises(ValueError, match="qqtools_kind"):
        mgr.load(str(no_kind_path), torch.device("cpu"), m, t, optimizer=torch.optim.AdamW(m.parameters(), lr=0.01))
    with pytest.raises(ValueError, match="qqtools_kind"):
        mgr.load(str(no_kind_path), torch.device("cpu"), m, t, optimizer=hm)
    with pytest.raises(ValueError, match="optimizer_kind"):
        mgr.load(str(no_kind_path), torch.device("cpu"), m, t, optimizer=sf)

    adamw_mgr = CheckpointManager(str(tmp_path / "direct_adamw"))
    adamw_path = adamw_mgr.save(RunningState(), m, t, optimizer=torch.optim.AdamW(m.parameters(), lr=0.01))
    adamw_no_kind = torch.load(adamw_path, map_location="cpu")
    adamw_no_kind.pop("optimizer_kind", None)
    adamw_no_kind_path = tmp_path / "direct_adamw" / "adamw_no_kind.pt"
    torch.save(adamw_no_kind, adamw_no_kind_path)
    with pytest.raises(ValueError, match="optimizer_kind"):
        mgr.load(str(adamw_no_kind_path), torch.device("cpu"), m, t, optimizer=sf)

    # Direct save rejects non-int state.global_step (e.g. float 0.0 or None).
    for bad_step in (0.0, None):
        bad_state = RunningState()
        bad_state.global_step = bad_step  # type: ignore[assignment]
        with pytest.raises(ValueError, match="global_step"):
            mgr.save(bad_state, m, t, optimizer=sf)

    # Unexpected ema_state_dict on SF checkpoint rejected in preflight.
    tampered = torch.load(good_path, map_location="cpu")
    tampered["ema_state_dict"] = {"dummy": 1}
    tampered_path = tmp_path / "direct" / "tampered_ema.pt"
    torch.save(tampered, tampered_path)
    with pytest.raises(ValueError, match="ema_state_dict"):
        mgr.load(str(tampered_path), torch.device("cpu"), m, t, optimizer=sf)

    # Non-finite model weights rejected both on save and on cold restore before mutating target model.
    nan_ckp = torch.load(good_path, map_location="cpu")
    nan_ckp["model_state_dict"]["fc1.weight"][0, 0] = float("nan")
    nan_ckp_path = tmp_path / "direct" / "nan_weights.pt"
    torch.save(nan_ckp, nan_ckp_path)
    m_target = _TinySFModel()
    w_target_before = m_target.fc1.weight.detach().clone()
    sf_target = ScheduleFreeAdamW(m_target.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="non-finite"):
        mgr.load(str(nan_ckp_path), torch.device("cpu"), m_target, t, optimizer=sf_target)
    assert torch.equal(m_target.fc1.weight, w_target_before)

    m_nan_live = _TinySFModel()
    sf_nan_live = ScheduleFreeAdamW(m_nan_live.parameters(), lr=0.01)
    m_nan_live.fc1.weight.data[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        mgr.save(RunningState(), m_nan_live, t, optimizer=sf_nan_live)

    # Invalidated optimizer MUST be rejected even when wrapped in a brand-new CheckpointManager.save.
    sf._mark_invalidated()
    with pytest.raises(RuntimeError, match="invalidated"):
        mgr.save(RunningState(), m, t, optimizer=sf)

    # Non-finite frozen param, non-finite persistent buffer, non-finite complex buffer, and FP64->FP32 overflow
    # MUST be rejected on both save and restore before mutating target model.
    class _RichStateModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 1)
            self.frozen = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=False)
            self.register_buffer("scale_buf", torch.ones(2, dtype=torch.float32))
            self.register_buffer("phase_buf", torch.ones(2, dtype=torch.complex64))

        def forward(self, x):
            return self.fc(x)

    rich_mgr = CheckpointManager(str(tmp_path / "rich_state"))
    m_rich = _RichStateModel()
    sf_rich = ScheduleFreeAdamW([p for p in m_rich.parameters() if p.requires_grad], lr=0.01)
    rich_good = rich_mgr.save(RunningState(), m_rich, t, optimizer=sf_rich)

    for attr, bad_val in (
        ("frozen", torch.tensor([float("nan"), 1.0], dtype=torch.float32)),
        ("scale_buf", torch.tensor([float("inf"), 1.0], dtype=torch.float32)),
        ("phase_buf", torch.tensor([complex(1.0, float("nan")), complex(1.0, 0.0)], dtype=torch.complex64)),
    ):
        m_bad_live = _RichStateModel()
        sf_bad_live = ScheduleFreeAdamW([p for p in m_bad_live.parameters() if p.requires_grad], lr=0.01)
        getattr(m_bad_live, attr).data.copy_(bad_val)
        with pytest.raises(ValueError, match="non-finite"):
            rich_mgr.save(RunningState(), m_bad_live, t, optimizer=sf_bad_live)

        bad_ckp = torch.load(rich_good, map_location="cpu")
        bad_ckp["model_state_dict"][attr] = bad_val.clone()
        bad_ckp_path = tmp_path / "rich_state" / f"bad_{attr}.pt"
        torch.save(bad_ckp, bad_ckp_path)
        m_dst = _RichStateModel()
        fc_before = m_dst.fc.weight.detach().clone()
        sf_dst = ScheduleFreeAdamW([p for p in m_dst.parameters() if p.requires_grad], lr=0.01)
        with pytest.raises(ValueError, match="non-finite"):
            rich_mgr.load(str(bad_ckp_path), torch.device("cpu"), m_dst, t, optimizer=sf_dst)
        assert torch.equal(m_dst.fc.weight, fc_before)

    # FP64 finite 1e100 overflowing FP32 destination parameter AND int64 100000 overflowing FP16 buffer rejected pre-write;
    # valid conjugate complex buffer accepted cleanly.
    ov_ckp = torch.load(rich_good, map_location="cpu")
    ov_ckp["model_state_dict"]["fc.weight"] = torch.full_like(
        ov_ckp["model_state_dict"]["fc.weight"], 1e100, dtype=torch.float64
    )
    ov_ckp_path = tmp_path / "rich_state" / "fp64_overflow.pt"
    torch.save(ov_ckp, ov_ckp_path)
    m_ov_dst = _RichStateModel()
    fc_ov_before = m_ov_dst.fc.weight.detach().clone()
    sf_ov_dst = ScheduleFreeAdamW([p for p in m_ov_dst.parameters() if p.requires_grad], lr=0.01)
    with pytest.raises(ValueError, match="overflows destination dtype"):
        rich_mgr.load(str(ov_ckp_path), torch.device("cpu"), m_ov_dst, t, optimizer=sf_ov_dst)
    assert torch.equal(m_ov_dst.fc.weight, fc_ov_before)

    class _Fp16BufModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 1)
            self.register_buffer("half_buf", torch.ones(2, dtype=torch.float16))
            self.register_buffer("conj_buf", torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64).conj())

        def forward(self, x):
            return self.fc(x)

    fp16_mgr = CheckpointManager(str(tmp_path / "fp16_buf"))
    m_fp16 = _Fp16BufModel()
    sf_fp16 = ScheduleFreeAdamW(m_fp16.parameters(), lr=0.01)
    fp16_good = fp16_mgr.save(RunningState(), m_fp16, t, optimizer=sf_fp16)
    int_ov = torch.load(fp16_good, map_location="cpu")
    int_ov["model_state_dict"]["half_buf"] = torch.tensor([-(2**63), 1], dtype=torch.int64)
    int_ov_path = tmp_path / "fp16_buf" / "int_overflow.pt"
    torch.save(int_ov, int_ov_path)
    m_fp16_dst = _Fp16BufModel()
    sf_fp16_dst = ScheduleFreeAdamW(m_fp16_dst.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="overflows destination dtype"):
        fp16_mgr.load(str(int_ov_path), torch.device("cpu"), m_fp16_dst, t, optimizer=sf_fp16_dst)

    # Boolean buffer -> FP16 destination restores cleanly without NotImplementedError.
    bool_ok = torch.load(fp16_good, map_location="cpu")
    bool_ok["model_state_dict"]["half_buf"] = torch.tensor([True, False], dtype=torch.bool)
    bool_ok_path = tmp_path / "fp16_buf" / "bool_ok.pt"
    torch.save(bool_ok, bool_ok_path)
    fp16_mgr.load(str(bool_ok_path), torch.device("cpu"), m_fp16_dst, t, optimizer=sf_fp16_dst)
    assert torch.equal(m_fp16_dst.half_buf, torch.tensor([1.0, 0.0], dtype=torch.float16))


def test_qpipeline_end_to_end_ema_pre_alloc_rejection_early_stop_and_accum_grad(tmp_path: Path) -> None:
    class _SFPipeline(qPipeline):
        @staticmethod
        def prepare_task(args):
            return TinyTask(num_samples=20, num_features=8)

        @staticmethod
        def prepare_model(args):
            return _TinySFModel()

    # 1. qPipeline.init_for_train MUST reject ema: true BEFORE allocating qEMA.
    args_bad_ema = _sf_args(ema=True, log_dir=str(tmp_path / "pipe_bad_ema"))
    with pytest.raises(ValueError, match="EMA"):
        _SFPipeline(args_bad_ema, mode="train")

    # 2. End-to-end qPipeline fit (with accum_grad=2 partial flush & clip_grad), then test/evaluate_once/infer.
    args_ok = _sf_args(
        max_steps=5,
        eval_interval=2,
        save_interval=2,
        completion_eval=True,
        completion_save=True,
        log_dir=str(tmp_path / "pipe_ok"),
    )
    args_ok.runner.accum_grad = 2
    args_ok.runner.clip_grad = 1.0
    pipe = _SFPipeline(args_ok, mode="train")
    result = pipe.fit()
    assert result["terminal_event"]["status"] == "finished"
    assert result["final_step"] == 5

    ckp_files = sorted((tmp_path / "pipe_ok").glob("epoch*_step5.pt"))
    assert ckp_files
    args_test = copy.deepcopy(args_ok)
    args_test.ckp_file = str(ckp_files[0])
    pipe_test = _SFPipeline(args_test, mode="test")
    eval_res = pipe_test.evaluate_once(pipe_test.task.val_loader)
    assert eval_res.models and eval_res.models[0].stages
    infer_res = pipe_test.infer(pipe_test.task.test_loader)
    assert infer_res is not None

    # 3. Already-exhausted resume exits cleanly at x without stepping.
    args_done = _sf_args(max_steps=5, ckp_file=str(ckp_files[0]), log_dir=str(tmp_path / "pipe_done"))
    args_done.runner.accum_grad = 2
    res_done = train_runner(
        _TinySFModel(),
        TinyTask(num_samples=20, num_features=8),
        nn.MSELoss(),
        args=args_done,
        logger=Mock(),
        save_dir=str(tmp_path / "pipe_done"),
        run_mode="step",
        max_steps=5,
        accum_grad=2,
        log_granularity=None,
        observation_plugins=(),
    )
    assert res_done["final_step"] == 5
    assert res_done["terminal_event"]["status"] == "finished"

    # 4. Early stop exits cleanly at x.
    m_es = _TinySFModel()
    sf_es = ScheduleFreeAdamW(m_es.parameters(), lr=0.01)
    args_es = _sf_args(max_steps=20, eval_interval=1, save_interval=10, early_stop_enabled=True, early_stop_patience=1)
    res_es = train_runner(
        m_es,
        TinyTask(num_samples=32, num_features=8),
        nn.MSELoss(),
        optimizer=sf_es,
        args=args_es,
        logger=Mock(),
        save_dir=str(tmp_path / "early_stop"),
        run_mode="step",
        max_steps=20,
        eval_interval=1,
        save_interval=10,
        log_granularity=None,
        observation_plugins=(),
    )
    assert sf_es.is_training is False
    assert res_es["terminal_event"]["status"] == "finished"


def test_typed_qconfig_drives_schedule_free_train_runner(tmp_path: Path) -> None:
    typed_args = qConfig(
        seed=0,
        log_dir=str(tmp_path / "typed_run"),
        optim=OptimConfig(
            loss="mse",
            optimizer="schedule_free_adamw",
            optimizer_params=ScheduleFreeAdamWParamsConfig(lr=0.0025, warmup_steps=500),
            scheduler=None,
            ema_params=EmaParamsConfig(ema=False),
        ),
        runner=RunnerConfig(
            early_stop=EarlyStopConfig(enabled=False),
            run_mode="step",
            max_steps=2,
            eval_interval=2,
            save_interval=2,
        ),
        task=TaskConfig(dataset="toy", dataloader=DataLoaderConfig(batch_size=4)),
    )
    typed_args.device = "cpu"
    typed_args.rank = 0
    typed_model = nn.Sequential(nn.Linear(8, 1))
    typed_res = train_runner(
        typed_model,
        TinyTask(num_samples=16, num_features=8),
        nn.MSELoss(),
        args=typed_args,
        save_dir=str(tmp_path / "typed_run"),
        run_mode="step",
        max_steps=2,
        eval_interval=2,
        save_interval=2,
        log_granularity=None,
        observation_plugins=(),
    )
    assert typed_res["final_step"] == 2


def test_lazy_torch_free_package_imports_and_qconfig_exports() -> None:
    import subprocess
    import sys

    code = (
        "import sys, qqtools, qqtools.torch, qqtools.torch.optim\n"
        "from qqtools.plugins.qpipeline import qConfig, ScheduleFreeAdamWParamsConfig\n"
        "assert 'torch' not in sys.modules\n"
        "assert qConfig is not None and ScheduleFreeAdamWParamsConfig is not None\n"
        "assert 'ScheduleFreeAdamW' in qqtools.torch.optim.__all__\n"
        "assert 'ScheduleFreeAdamW' in dir(qqtools.torch.optim)\n"
        "assert not hasattr(qqtools, 'ScheduleFreeAdamW')\n"
        "assert not hasattr(qqtools.torch, 'ScheduleFreeAdamW')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
