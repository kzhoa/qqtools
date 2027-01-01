"""Unit tests for metric-driven PlateauSpec/PlateauPolicy, PlanScheduler, OptimSession, and 1.6.0 checkpoint envelopes."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.optim_plan import OptimController, ParamGroupLayout, compile_optim_plan
from qqtools.plugins.qpipeline.entry_utils.scheduler import (
    SCHEDULER_STEP_ON_OPTIMIZER_STEP,
    SCHEDULER_STEP_ON_VALID_END,
    PlanScheduler,
    PlateauPolicy,
    PlateauSpec,
    is_disabled_scheduler_name,
    prepare_scheduler,
    resolve_scheduler_step_on,
)
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession, PlanRuntime
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState
from qqtools.version import __version__


def _make_sgd(lrs=(1.0,)):
    params = [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs]
    return torch.optim.SGD(params)


class _DummyTask:
    def has_implemented(self, name: str) -> bool:
        return False


def test_is_disabled_and_resolve_step_on() -> None:
    assert is_disabled_scheduler_name(None) is True
    assert is_disabled_scheduler_name("") is True
    assert is_disabled_scheduler_name("cosine") is False

    assert resolve_scheduler_step_on("plateau", None) == SCHEDULER_STEP_ON_VALID_END
    assert resolve_scheduler_step_on("PLATEAU", "valid_end") == SCHEDULER_STEP_ON_VALID_END
    with pytest.raises(ValueError, match="valid_end"):
        resolve_scheduler_step_on("plateau", "optimizer_step")

    assert resolve_scheduler_step_on("cosine", None) == SCHEDULER_STEP_ON_OPTIMIZER_STEP
    assert resolve_scheduler_step_on("step", "optimizer_step") == SCHEDULER_STEP_ON_OPTIMIZER_STEP
    with pytest.raises(ValueError, match="optimizer_step"):
        resolve_scheduler_step_on("cosine", "valid_end")
    with pytest.raises(ValueError, match="Invalid step_on"):
        resolve_scheduler_step_on("cosine", "batch_end")


def test_plateau_spec_validation_and_round_trip() -> None:
    spec = PlateauSpec(
        target="val_loss",
        mode="max",
        factor=0.5,
        patience=3,
        threshold=1e-3,
        threshold_mode="abs",
        cooldown=2,
        min_lr=1e-6,
        eps=1e-9,
        base_lr=0.05,
        warmup_steps=4,
        warmup_factor=0.25,
    )
    data = spec.to_dict()
    assert json.loads(json.dumps(data)) == data
    restored = PlateauSpec.from_dict(data)
    assert restored == spec
    assert restored.spec_digest == spec.spec_digest

    with pytest.raises(ValueError, match="factor"):
        PlateauSpec(factor=1.0)
    with pytest.raises(ValueError, match="factor"):
        PlateauSpec(factor=0.0)
    with pytest.raises(ValueError, match="patience"):
        PlateauSpec(patience=-1)
    with pytest.raises(ValueError, match="warmup_factor"):
        PlateauSpec(warmup_steps=2, warmup_factor=0.0)
    with pytest.raises(ValueError, match="Invalid PlateauSpec keys"):
        PlateauSpec.from_dict({**data, "extra": 1})


def test_plateau_spec_from_optim_config_and_rejects_bad_keys() -> None:
    spec = PlateauSpec.from_optim_config(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.01},
            "scheduler": "plateau",
            "scheduler_params": {"mode": "min", "factor": 0.5, "patience": 2, "target": "val_mae"},
            "warmup_params": {"warmup_steps": "1epoch", "warmup_factor": 0.2},
        },
        steps_per_epoch=5,
    )
    assert spec.target == "val_mae"
    assert spec.base_lr == 0.01
    assert spec.warmup_steps == 5
    assert spec.warmup_factor == 0.2

    with pytest.raises(ValueError, match="Unsupported optim.scheduler_params"):
        PlateauSpec.from_optim_config(
            {"optimizer_params": {"lr": 0.01}, "scheduler_params": {"T_max": 10}},
        )
    with pytest.raises(ValueError, match="valid_end"):
        PlateauSpec.from_optim_config(
            {"optimizer_params": {"lr": 0.01}, "scheduler_params": {"step_on": "optimizer_step"}},
        )


def test_plateau_policy_warmup_step_and_state_round_trip() -> None:
    opt = _make_sgd((0.1, 0.1))
    spec = PlateauSpec(
        mode="min",
        factor=0.5,
        patience=1,
        threshold=1e-4,
        threshold_mode="rel",
        cooldown=1,
        min_lr=0.02,
        eps=1e-8,
        base_lr=0.1,
        warmup_steps=2,
        warmup_factor=0.5,
    )
    policy = PlateauPolicy(opt, spec)
    assert policy.step_on == SCHEDULER_STEP_ON_VALID_END
    assert policy.is_plateau is True
    assert policy.get_last_lr() == pytest.approx([0.05, 0.05])

    assert policy.step(1.0, completed_steps=1) is False
    assert policy.step(None, completed_steps=5) is False

    policy.apply_warmup_step(1)
    assert policy.get_last_lr() == pytest.approx([0.075, 0.075])
    policy.apply_warmup_step(2)
    assert policy.get_last_lr() == pytest.approx([0.1, 0.1])

    assert policy.step(1.0, completed_steps=2) is True
    assert policy.step(1.0, completed_steps=3) is True
    assert policy.get_last_lr() == pytest.approx([0.1, 0.1])
    assert policy.step(1.0, completed_steps=4) is True
    assert policy.get_last_lr() == pytest.approx([0.05, 0.05])

    policy.apply_warmup_step(5)
    assert policy.get_last_lr() == pytest.approx([0.05, 0.05])

    saved = policy.state_dict()
    assert json.loads(json.dumps(saved)) == saved

    opt2 = _make_sgd((0.1, 0.1))
    policy2 = PlateauPolicy(opt2, spec)
    policy2.load_state_dict(saved)
    assert policy2.get_last_lr() == pytest.approx([0.05, 0.05])
    assert policy2.state_dict() == saved

    other_spec = PlateauSpec(base_lr=0.1, patience=5)
    policy_other = PlateauPolicy(_make_sgd((0.1, 0.1)), other_spec)
    with pytest.raises(ValueError, match="matching PlateauSpec"):
        policy_other.load_state_dict(saved, require_spec_match=True)
    policy_other.load_state_dict(saved, require_spec_match=False)
    assert policy_other.get_last_lr() == pytest.approx([0.05, 0.05])


def test_prepare_scheduler_plan_and_plateau() -> None:
    opt = _make_sgd((0.1,))
    args_cos = qt.qDict(
        {
            "optim": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.1},
                "scheduler": "cosine",
                "scheduler_params": {"eta_min": 0.0},
                "warmup_params": {"warmup_steps": 2, "warmup_factor": 0.5},
            }
        }
    )
    sched = prepare_scheduler(args_cos, opt, total_steps=6)
    assert isinstance(sched, PlanScheduler)
    assert sched.step_on == SCHEDULER_STEP_ON_OPTIMIZER_STEP
    assert sched.is_plateau is False
    assert sched.get_last_lr() == pytest.approx([0.05])
    sched.step()
    assert sched.get_last_lr() == pytest.approx([0.075])
    saved = sched.state_dict()
    opt2 = _make_sgd((0.1,))
    sched2 = prepare_scheduler(args_cos, opt2, total_steps=6)
    sched2.load_state_dict(saved)
    assert sched2.get_last_lr() == pytest.approx([0.075])
    for _ in range(5):
        sched.step()
    assert sched.get_last_lr() == pytest.approx([0.0])
    with pytest.raises(RuntimeError, match="exhausted"):
        sched.step()

    opt_p = _make_sgd((0.02,))
    args_p = qt.qDict(
        {
            "optim": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.02},
                "scheduler": "plateau",
                "scheduler_params": {"patience": 0, "factor": 0.5},
            }
        }
    )
    plat = prepare_scheduler(args_p, opt_p)
    assert isinstance(plat, PlateauPolicy)
    plat.step(1.0)
    plat.step(1.0)
    assert plat.get_last_lr() == pytest.approx([0.01])

    # Unbound constant PlanScheduler requires budget for standalone stepping (or binding via train_runner).
    opt_d = _make_sgd((0.05,))
    sched_d = prepare_scheduler(qt.qDict({"optim": {"scheduler": None}}), opt_d)
    assert isinstance(sched_d, PlanScheduler)
    with pytest.raises(ValueError, match="requires total_steps"):
        sched_d.step()
    sched_d_bound = prepare_scheduler(qt.qDict({"optim": {"scheduler": None}}), opt_d, total_steps=4)
    sched_d_bound.step()
    assert sched_d_bound.get_last_lr() == pytest.approx([0.05])


def test_optim_session_seam_classification() -> None:
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    other_opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(other_opt, step_size=1)
    task = SimpleNamespace(train_loader=[0, 1, 2])

    # Scheduler without optimizer rejected.
    session = OptimSession(qt.qDict({"optim": {"scheduler": None}}), optimizer=None, scheduler=sched)
    with pytest.raises(ValueError, match="without also injecting optimizer"):
        session.resolve_intervals(task, "step", 1, 1, None)

    # Optimizer alone with declarative YAML auto-creates PlanScheduler -> "plan".
    for optim_cfg in (
        {"optimizer": "sgd", "optimizer_params": {"lr": 0.01}, "scheduler": "cosine"},
        {"optimizer": "sgd", "optimizer_params": {"lr": 0.01}, "phases": {"main": {"scheduler": "constant"}}},
        {"optimizer": "sgd", "optimizer_params": {"lr": 0.01}, "warmup_params": {"warmup_steps": 2}},
    ):
        session = OptimSession(qt.qDict({"optim": optim_cfg}), optimizer=opt, scheduler=None)
        session.resolve_intervals(task, "step", 1, 1, None)
        assert session.runtime_kind == "plan"
        assert isinstance(session._resolved_scheduler, PlanScheduler)

    # Mismatched scheduler.optimizer rejected.
    session = OptimSession(qt.qDict({"optim": {"scheduler": None}}), optimizer=opt, scheduler=sched)
    with pytest.raises(ValueError, match="bound to the provided optimizer"):
        session.resolve_intervals(task, "step", 1, 1, None)

    # Plateau + phases rejected.
    session = OptimSession(
        qt.qDict({"optim": {"scheduler": "plateau", "phases": {"a": {"scheduler": "constant"}}}}),
    )
    with pytest.raises(ValueError, match="cannot be combined with optim.scheduler='plateau'"):
        session.resolve_intervals(task, "step", 1, 1, None)


def test_checkpoint_manager_unified_160_envelope_and_legacy_rejection(tmp_path) -> None:
    model = nn.Linear(2, 1)
    task = _DummyTask()
    state = RunningState(epoch=0, global_step=1, batch_idx_in_epoch=1)
    mgr = CheckpointManager(str(tmp_path))

    # 1. Plan checkpoint envelope (2 kinds only, single clock in state)
    plan = compile_optim_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 0.01}, "scheduler": "constant"},
        total_steps=4,
    )
    ctrl = OptimController.from_fresh(plan, ParamGroupLayout.from_model(model))
    model(torch.ones(2)).sum().backward()
    ctrl.step()
    ctrl.step_once()
    plan_rt = PlanRuntime(ctrl)
    plan_path = mgr.save(state, model, task, optim_runtime=plan_rt)
    saved_plan = mgr.read_checkpoint(plan_path)
    assert saved_plan["qqtools_version"] == __version__
    assert saved_plan["optim_runtime_kind"] == "plan"
    assert saved_plan["scheduler_state_dict"] is None
    assert "global_step" not in saved_plan
    assert "epoch" not in saved_plan
    assert "optim_plan_state" in saved_plan
    assert "version" not in saved_plan["optim_plan_state"]
    assert "completed_steps" not in saved_plan["optim_plan_state"]

    # Forward patch version loads cleanly
    saved_plan["qqtools_version"] = "1.6.99"
    assert mgr.preflight_training_state(saved_plan, model=model, ema_model=None, expected_runtime_kind="plan") == "plan"

    # Cross-kind mismatch rejected
    with pytest.raises(ValueError, match="does not match configured runtime kind"):
        mgr.preflight_training_state(saved_plan, model=model, ema_model=None, expected_runtime_kind="bound")

    # Legacy checkpoint missing optim_runtime_kind rejected immediately with init_file hint
    legacy = dict(saved_plan)
    del legacy["optim_runtime_kind"]
    with pytest.raises(ValueError, match="init_file"):
        mgr.preflight_training_state(legacy, model=model, ema_model=None, expected_runtime_kind="plan")

    # 2. Bound (PlateauPolicy) checkpoint envelope & round-trip
    opt_p = torch.optim.AdamW(model.parameters(), lr=0.01)
    plat = PlateauPolicy(opt_p, PlateauSpec(base_lr=0.01, patience=1))
    plat.step(1.0)
    plat_path = mgr.save(state, model, task, opt_p, plat)
    saved_plat = mgr.read_checkpoint(plat_path)
    assert saved_plat["optim_runtime_kind"] == "bound"
    assert saved_plat["qqtools_version"] == __version__
    assert "global_step" not in saved_plat
    assert "optim_plan_state" not in saved_plat
    mgr.load(plat_path, torch.device("cpu"), model, task, opt_p, plat, state=RunningState())
