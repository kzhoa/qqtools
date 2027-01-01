"""Focused regression tests for unified optim plan, checkpoint, and bound runtime contracts."""

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from qqtools.plugins.qpipeline.entry_utils.optim_plan import (
    OptimController,
    ParamGroupLayout,
    _duration,
    compile_optim_plan,
)
from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
from qqtools.plugins.qpipeline.entry_utils.scheduler import (
    SCHEDULER_STEP_ON_OPTIMIZER_STEP,
    SCHEDULER_STEP_ON_VALID_END,
    PlanScheduler,
    PlateauPolicy,
    PlateauSpec,
    prepare_scheduler,
)
from qqtools.plugins.qpipeline.qpipeline import qPipeline
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.contracts import EvaluationResult, TaskValidationContext
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import (
    BoundRuntime,
    OptimSession,
    PlanRuntime,
    validate_optimizer_state_envelope,
)
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunMode, RunningState
from qqtools.torch.optim import HybridMuon


class _DummyTask:
    def has_implemented(self, name: str) -> bool:
        return False

    def post_metrics_to_value(self, result):
        return None

    def batch_forward(self, model, batch_data):
        return model(batch_data)

    def batch_metric(self, model_output, batch_data):
        return {}

    @property
    def train_loader(self):
        return [None, None, None, None]


class _SilentLogger:
    def info(self, msg: str) -> None:
        pass

    def debug(self, msg: str) -> None:
        pass


def _make_hybrid_muon(model: nn.Module, *, lr: float = 1e-3, weight_decay: float = 0.0, _partition=None) -> HybridMuon:
    from qqtools.plugins.qpipeline.entry_utils.no_decay import build_hybrid_param_groups, partition_hybrid_params

    partition = partition_hybrid_params(model) if _partition is None else _partition
    groups = build_hybrid_param_groups(partition, {"lr": lr, "weight_decay": weight_decay})
    return HybridMuon(groups, lr=lr, weight_decay=weight_decay)


def test_direct_checkpoint_manager_load_rejects_plan_before_mutation(tmp_path: Path):
    model = nn.Linear(4, 2)
    initial_w = model.weight.detach().clone()
    plan = compile_optim_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 1e-2}, "scheduler": "constant"},
        total_steps=4,
    )
    groups = ParamGroupLayout.from_model(model)
    ctrl = OptimController.from_fresh(plan, groups)
    mgr = CheckpointManager(str(tmp_path))
    state = RunningState(epoch=0, global_step=0, batch_idx_in_epoch=0)
    ckpt_path = mgr.save(state, model, _DummyTask(), optim_runtime=PlanRuntime(ctrl))

    with torch.no_grad():
        model.weight.fill_(99.0)
    live_state = RunningState(epoch=3, global_step=7, batch_idx_in_epoch=2)
    with pytest.raises(ValueError, match="OptimController.from_checkpoint"):
        mgr.load(ckpt_path, torch.device("cpu"), model, _DummyTask(), state=live_state)
    assert torch.equal(model.weight, torch.full_like(initial_w, 99.0))
    assert (live_state.epoch, live_state.global_step, live_state.batch_idx_in_epoch) == (3, 7, 2)


def test_plan_runtime_save_validates_live_optimizer_integrity(tmp_path: Path):
    model = nn.Linear(4, 2)
    plan = compile_optim_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 1e-2}, "scheduler": "constant"},
        total_steps=4,
    )
    ctrl = OptimController.from_fresh(plan, ParamGroupLayout.from_model(model))
    mgr = CheckpointManager(str(tmp_path))
    state = RunningState(epoch=0, global_step=0, batch_idx_in_epoch=0)

    ctrl.optimizer.param_groups[0]["eps"] = 1e-4
    with pytest.raises(RuntimeError, match="eps mismatch"):
        mgr.save(state, model, _DummyTask(), optim_runtime=PlanRuntime(ctrl))


def test_plateau_validate_state_dict_and_missing_scheduler_state(tmp_path: Path):
    model = nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    spec = PlateauSpec(base_lr=1e-2, cooldown=2, warmup_steps=4, warmup_factor=0.25)
    policy = PlateauPolicy(opt, spec)

    with pytest.raises(ValueError, match="non-None mapping"):
        policy.validate_state_dict(None)

    bad_cooldown = {**policy.state_dict(), "cooldown_counter": 3}
    with pytest.raises(ValueError, match="cooldown_counter"):
        policy.validate_state_dict(bad_cooldown)

    with pytest.raises(ValueError, match="warmup LR mismatch"):
        policy.validate_state_dict(policy.state_dict(), completed_steps=2)

    mgr = CheckpointManager(str(tmp_path))
    rt = BoundRuntime(opt, policy)
    ckpt = {
        "qqtools_version": "1.6.0",
        "optim_runtime_kind": "bound",
        "state": {"epoch": 0, "global_step": 0, "batch_idx_in_epoch": 0},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": None,
    }
    with pytest.raises(ValueError, match="scheduler_state_dict"):
        mgr.restore_training_state(
            ckpt,
            model=model,
            task=_DummyTask(),
            state=RunningState(),
            ema_model=None,
            device=torch.device("cpu"),
            optim_runtime=rt,
        )


def test_load_state_dict_file_strips_ddp_module_prefix(tmp_path: Path):
    model = nn.Linear(4, 2)
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    ddp_state = {f"module.{k}": v for k, v in expected.items()}
    ckpt_file = tmp_path / "ddp_weights.pt"
    torch.save({"model_state_dict": ddp_state}, ckpt_file)

    fresh = nn.Linear(4, 2)
    with torch.no_grad():
        fresh.weight.zero_()
    pipe = object.__new__(qPipeline)
    pipe.model = fresh
    pipe.logger = _SilentLogger()
    pipe._load_state_dict_file(str(ckpt_file), description="init")
    assert torch.equal(fresh.weight, expected["weight"])

    bad_file = tmp_path / "bad_weights.pt"
    torch.save({"model_state_dict": {"module.other": torch.zeros(1)}}, bad_file)
    with pytest.raises(RuntimeError):
        pipe._load_state_dict_file(str(bad_file), description="init")


def test_bound_scheduler_override_and_binding():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

    # Explicit (optimizer, torch scheduler) overrides YAML optim cleanly.
    yaml_args = SimpleNamespace(optim={"scheduler": "cosine", "optimizer": "sgd"})
    session = OptimSession(
        yaml_args, optimizer=opt, scheduler=sched, scheduler_step_on=SCHEDULER_STEP_ON_OPTIMIZER_STEP
    )
    session.resolve_intervals(_DummyTask(), "step", 1, 1, None)
    assert session.runtime_kind == "bound"

    clean_args = SimpleNamespace(optim={})
    session_missing_step_on = OptimSession(clean_args, optimizer=opt, scheduler=sched)
    with pytest.raises(ValueError, match="explicit scheduler_step_on"):
        session_missing_step_on.resolve_intervals(_DummyTask(), "step", 1, 1, None)

    session_ok = OptimSession(clean_args, optimizer=opt, scheduler=sched, scheduler_step_on=SCHEDULER_STEP_ON_VALID_END)
    session_ok.resolve_intervals(_DummyTask(), "step", 1, 1, None)
    assert session_ok.scheduler_target is None

    rt = BoundRuntime(opt, sched, step_on=SCHEDULER_STEP_ON_VALID_END, target=None, logger=_SilentLogger())
    ctx = TaskValidationContext(
        epoch=0,
        global_step=1,
        evaluation=EvaluationResult(models=()),
        is_best=False,
        previous_best=None,
        lr=1e-2,
    )
    action = rt.on_validation_end(ctx)
    assert action is not None and action[0] == "step"

    agent = RunningAgent(model=model, task=_DummyTask(), loss_fn=None, optimizer=opt, scheduler=sched)
    assert agent._optim_runtime is not None
    assert agent._optim_runtime.scheduler_step_on == SCHEDULER_STEP_ON_OPTIMIZER_STEP

    rlp = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
    agent_rlp = RunningAgent(model=model, task=_DummyTask(), loss_fn=None, optimizer=opt, scheduler=rlp)
    assert agent_rlp._optim_runtime is not None
    assert agent_rlp._optim_runtime.scheduler_step_on == SCHEDULER_STEP_ON_VALID_END


def test_plateau_nonfinite_first_metric_does_not_poison_best():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    policy = PlateauPolicy(opt, PlateauSpec(base_lr=1e-2, patience=1, factor=0.5))
    policy.step(float("nan"))
    assert policy._best is None
    assert math.isclose(policy.get_last_lr()[0], 1e-2)
    policy.step(float("inf"))
    assert policy._best is None
    assert math.isclose(policy.get_last_lr()[0], 5e-3)


def test_plan_scheduler_standalone_and_rebuild_boundary():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    args = SimpleNamespace(
        optim={
            "optimizer": "sgd",
            "optimizer_params": {"lr": 0.1},
            "scheduler": "step",
            "scheduler_params": {"step_size": "1epoch", "gamma": 0.5},
        },
        runner={"run_mode": "epoch", "max_epochs": 3},
    )
    sched = prepare_scheduler(args, opt, batches_per_epoch=2)
    assert isinstance(sched, PlanScheduler)
    assert sched.plan.budget == 6
    assert sched.get_last_lr() == pytest.approx([0.1])
    sched.step()
    sched.step()
    assert sched.get_last_lr() == pytest.approx([0.05])

    # Standalone stepping rejects plans without budget and rejects optimizer rebuild boundaries.
    unbound = prepare_scheduler(SimpleNamespace(optim={"scheduler": "cosine"}, runner={}), opt)
    with pytest.raises(ValueError, match="requires total_steps"):
        unbound.step()

    switch_args = SimpleNamespace(
        optim={
            "optimizer": "sgd",
            "optimizer_params": {"lr": 0.1},
            "phases": {
                "p1": {"steps": 1, "scheduler": "constant"},
                "p2": {"steps": 2, "optimizer": "adamw", "optimizer_params": {"lr": 1e-3}, "scheduler": "constant"},
            },
        },
        runner={"run_mode": "step", "max_steps": 3},
    )
    switch_sched = prepare_scheduler(switch_args, torch.optim.SGD(model.parameters(), lr=0.1))
    with pytest.raises(RuntimeError, match="rebuild/switch boundary"):
        switch_sched.step()


def test_plateau_fork_cooldown_reset_and_handoff():
    model = nn.Linear(4, 2)
    opt_sgd = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    spec_sgd = PlateauSpec(
        base_lr=0.1,
        patience=0,
        cooldown=3,
        factor=0.5,
        warmup_steps=2,
        warmup_factor=0.5,
    )
    policy_sgd = PlateauPolicy(opt_sgd, spec_sgd)
    policy_sgd.apply_warmup_step(2)
    policy_sgd.step(1.0, completed_steps=2)
    policy_sgd.step(1.1, completed_steps=2)
    assert math.isclose(policy_sgd.get_last_lr()[0], 0.05)
    assert policy_sgd._cooldown_counter == 3
    saved = policy_sgd.state_dict()
    policy_sgd.validate_state_dict(saved, completed_steps=2)

    spec_sgd_fork = PlateauSpec(
        base_lr=0.1,
        patience=0,
        cooldown=1,
        factor=0.5,
        warmup_steps=2,
        warmup_factor=0.5,
    )
    child_policy = PlateauPolicy(torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9), spec_sgd_fork)
    child_policy.load_state_dict(saved, require_spec_match=False)
    assert math.isclose(child_policy.get_last_lr()[0], 0.05)
    assert child_policy._best is None
    assert child_policy._bad_epochs == 0
    assert child_policy._cooldown_counter == 0


def test_direct_checkpoint_bound_envelope_and_global_state_keys(tmp_path: Path):
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    policy = PlateauPolicy(opt, PlateauSpec(base_lr=0.05))
    mgr = CheckpointManager(str(tmp_path))
    state = RunningState(epoch=0, global_step=1, batch_idx_in_epoch=1)

    plateau_path = mgr.save(state, model, _DummyTask(), opt, scheduler=policy)
    ckpt = mgr.read_checkpoint(plateau_path)
    assert ckpt["optim_runtime_kind"] == "bound"
    assert "global_step" not in ckpt

    # Reversed parameter IDs rejected before mutating model.
    ckpt_bad_ids = copy.deepcopy(ckpt)
    ckpt_bad_ids["optimizer_state_dict"]["param_groups"][0]["params"] = [1, 0]
    orig_w = model.weight.detach().clone()
    with pytest.raises(ValueError, match="sequential integer parameter ID"):
        mgr.restore_training_state(
            ckpt_bad_ids,
            model=model,
            task=_DummyTask(),
            state=state,
            ema_model=None,
            device=torch.device("cpu"),
            optim_runtime=BoundRuntime(opt, policy),
        )
    assert torch.equal(model.weight, orig_w)

    # Non-int global optimizer state keys are permitted; bool and out-of-range int IDs are rejected.
    valid_global = copy.deepcopy(opt.state_dict())
    valid_global["state"]["global_meta"] = {"counter": 1}
    validate_optimizer_state_envelope(opt, valid_global)

    for bad_key in (True, -1, 99):
        bad_env = copy.deepcopy(opt.state_dict())
        bad_env["state"][bad_key] = {}
        with pytest.raises(ValueError, match="orphan"):
            validate_optimizer_state_envelope(opt, bad_env)


def test_bound_plateau_and_reduce_lr_on_plateau_binding():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    p_sched = PlateauPolicy(opt, PlateauSpec(target="train_metric", base_lr=0.1, warmup_steps=4, warmup_factor=0.25))
    session_ok = OptimSession(SimpleNamespace(optim={}), optimizer=opt, scheduler=p_sched)
    session_ok.resolve_intervals(_DummyTask(), "step", 1, 1, None)
    assert session_ok.scheduler_target == "train_metric"
    rt = BoundRuntime(opt, p_sched)
    rt.after_update(2)
    assert math.isclose(rt.current_lr(), 0.0625)

    with pytest.raises(ValueError, match="cannot use step_on='optimizer_step'"):
        BoundRuntime(opt, p_sched, step_on=SCHEDULER_STEP_ON_OPTIMIZER_STEP)

    rlp = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
    with pytest.raises(ValueError, match="cannot use step_on='optimizer_step'"):
        BoundRuntime(opt, rlp, step_on=SCHEDULER_STEP_ON_OPTIMIZER_STEP)


def test_load_state_dict_preserves_metadata_on_module_prefix_strip(tmp_path: Path):
    qlinear = torch.ao.quantization.quantize_dynamic(nn.Sequential(nn.Linear(4, 2)), {nn.Linear}, dtype=torch.qint8)
    raw = qlinear.state_dict()
    prefixed = type(raw)((f"module.{k}", v) for k, v in raw.items())
    if hasattr(raw, "_metadata"):
        prefixed._metadata = {f"module.{k}" if k else "": v for k, v in raw._metadata.items()}
    ckpt_file = tmp_path / "qlinear_ddp.pt"
    torch.save({"model_state_dict": prefixed}, ckpt_file)

    fresh = torch.ao.quantization.quantize_dynamic(nn.Sequential(nn.Linear(4, 2)), {nn.Linear}, dtype=torch.qint8)
    pipe = object.__new__(qPipeline)
    pipe.model = fresh
    pipe.logger = _SilentLogger()
    pipe._load_state_dict_file(str(ckpt_file), description="init")


def test_hybrid_muon_bound_runtime_step_no_extra_item_calls(monkeypatch):
    from qqtools.plugins.qpipeline.entry_utils.no_decay import build_hybrid_param_groups, partition_hybrid_params

    model = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
    part = partition_hybrid_params(model)
    opt = HybridMuon(build_hybrid_param_groups(part, {"lr": 0.01}, lr=0.01), lr=0.01)
    rt = BoundRuntime(opt, None)
    x = torch.randn(2, 8)
    model(x).sum().backward()

    item_calls = 0
    orig_item = torch.Tensor.item

    def _counting_item(self):
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    def _forbid_integrity(*args, **kwargs):
        raise AssertionError("BoundRuntime.step() must not call validate_live_integrity()")

    monkeypatch.setattr(opt, "validate_live_integrity", _forbid_integrity)
    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    opt.step()
    direct_item_calls = item_calls

    item_calls = 0
    model(x).sum().backward()
    rt.step()
    assert item_calls == direct_item_calls


def test_oneshot_hooks_not_reinvoked_during_adopt_and_save(tmp_path: Path):
    import qqtools as qt

    class _OneShotModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(8, 8)
            self.calls = 0

        def no_decay(self):
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("no_decay() must not be re-invoked during adopt or save")
            return ["w.bias"]

    model = _OneShotModel()
    args = qt.qDict(
        {
            "optim": {
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01},
                "scheduler": "cosine",
            }
        }
    )
    opt = prepare_optimizer(args, model)
    assert model.calls == 1
    sched = prepare_scheduler(args, opt)
    ctrl = sched.bind(model=model, total_steps=4, steps_per_epoch=2)
    assert model.calls == 1

    mgr = CheckpointManager(str(tmp_path))
    mgr.save(RunningState(), model, _DummyTask(), optim_runtime=PlanRuntime(ctrl))
    assert model.calls == 1


def test_prepare_scheduler_epoch_enum_and_plateau_validation():
    model = nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    args_epoch = SimpleNamespace(
        optim={"scheduler": "cosine"},
        runner={"run_mode": RunMode.EPOCH, "max_epochs": 2},
    )
    sched = prepare_scheduler(args_epoch, opt, batches_per_epoch=5)
    assert sched.plan.budget == 10

    args_combo = SimpleNamespace(
        optim={"scheduler": "plateau", "phases": {"a": {"steps": 5, "scheduler": "constant"}}},
        runner={"run_mode": "step", "max_steps": 10},
    )
    with pytest.raises(ValueError, match="plateau"):
        prepare_scheduler(args_combo, opt, batches_per_epoch=5)

    args_warmup = SimpleNamespace(
        optim={"scheduler": "plateau", "warmup_params": {"warmup_steps": 10}},
        runner={"run_mode": "step", "max_steps": 10},
    )
    with pytest.raises(ValueError, match="warmup_steps"):
        prepare_scheduler(args_warmup, opt, batches_per_epoch=5)


def test_checkpoint_manager_save_load_binding_and_kind(tmp_path: Path):
    m = nn.Linear(4, 2)
    opt_a = torch.optim.SGD(m.parameters(), lr=0.01)
    opt_b = torch.optim.SGD(nn.Linear(4, 2).parameters(), lr=0.01)
    sched_b = torch.optim.lr_scheduler.StepLR(opt_b, step_size=2)
    mgr = CheckpointManager(str(tmp_path))
    task = _DummyTask()
    state = RunningState(epoch=0, global_step=0, batch_idx_in_epoch=0)

    with pytest.raises(ValueError, match="bound"):
        mgr.save(state, m, task, optimizer=opt_a, scheduler=sched_b)

    path = mgr.save(state, m, task, optimizer=opt_a, scheduler=None)
    with pytest.raises(ValueError, match="without an optimizer"):
        mgr.load(path, torch.device("cpu"), m, task, optimizer=None, scheduler=sched_b)

    plat = PlateauPolicy(opt_a, PlateauSpec(base_lr=0.01))
    plat_path = mgr.save(state, m, task, optimizer=opt_a, scheduler=plat)
    assert mgr.read_checkpoint(plat_path)["optim_runtime_kind"] == "bound"
    mgr.load(plat_path, torch.device("cpu"), m, task, optimizer=opt_a, scheduler=plat)


def test_standalone_hybrid_muon_heterogeneous_lr_roundtrip():
    m = nn.Linear(8, 8)
    opt = _make_hybrid_muon(m, lr=0.1)
    assert len(opt.param_groups) >= 2
    opt.param_groups[1]["lr"] = 0.02
    saved = copy.deepcopy(opt.state_dict())
    opt.param_groups[0]["lr"] = 0.5
    opt.param_groups[1]["lr"] = 0.5
    opt.load_state_dict(saved)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1)
    assert opt.param_groups[1]["lr"] == pytest.approx(0.02)


def test_duration_case_sensitive_and_rmsprop_bounds():
    with pytest.raises(ValueError):
        _duration("2Epoch", 10, "T_max")
    with pytest.raises(ValueError):
        _duration("2EPOCH", 10, "T_max")
    assert _duration("2epoch", 10, "T_max") == (20, True)

    with pytest.raises(ValueError, match="lr must be > 0"):
        compile_optim_plan(
            {"optimizer": "rmsprop", "optimizer_params": {"lr": 0.0}, "scheduler": "constant"},
            total_steps=4,
        )
    with pytest.raises(ValueError, match="eps must be > 0"):
        compile_optim_plan(
            {"optimizer": "rmsprop", "optimizer_params": {"lr": 1e-3, "eps": 0.0}, "scheduler": "constant"},
            total_steps=4,
        )
    for bad_alpha in (1.0, 1.1):
        with pytest.raises(ValueError, match="alpha must be in"):
            compile_optim_plan(
                {"optimizer": "rmsprop", "optimizer_params": {"lr": 1e-3, "alpha": bad_alpha}, "scheduler": "constant"},
                total_steps=4,
            )


def test_bound_hybrid_save_validates_once_plan_compiles_once_and_agent_inherits_warmup_reset(tmp_path: Path):
    from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
    from qqtools.plugins.qpipeline.runner.agent import RunningAgent
    from qqtools.plugins.qpipeline.runner.hooks import RunnerBoundaryContext
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointPlugin, CheckpointPolicy
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode

    # 1. Bound HybridMuon save runs validate_live_integrity exactly once (no double scan).
    m = nn.Linear(8, 8)
    hm = _make_hybrid_muon(m, lr=0.02)
    orig_validate = hm.validate_live_integrity
    calls = 0

    def _counting_validate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_validate(*args, **kwargs)

    hm.validate_live_integrity = _counting_validate  # type: ignore[method-assign]
    rt = BoundRuntime(hm)
    state = RunningState(epoch=0, global_step=1, batch_idx_in_epoch=1)
    plugin = CheckpointPlugin.from_runtime(
        optim_runtime=rt,
        checkpoint_manager=CheckpointManager(str(tmp_path / "hm_save")),
        model=m,
        task=_DummyTask(),
        state=state,
        policy=CheckpointPolicy(
            save_interval=1,
            completion_save=False,
            restore_path=None,
            keep_only_latest_regular=False,
        ),
    )
    plugin.at_boundary_cursor(
        RunnerBoundaryContext(
            run_mode=RunMode.STEP,
            global_step=1,
            epoch=0,
            is_epoch_end=False,
            did_optimizer_step=True,
            terminal_candidate=False,
            latest_train_loss=0.1,
        )
    )
    assert calls == 1

    # 2. PlanScheduler.bind reuses session.plan (no second compile with diverging EMA precedence).
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer

    m_plan = nn.Linear(4, 2)
    sched_args = SimpleNamespace(
        optim={
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-3},
            "scheduler": "constant",
            "ema_params": {"ema": True, "ema_decay": 0.99},
        },
        runner=SimpleNamespace(run_mode="step", max_steps=4, max_epochs=None),
    )
    opt_plan = prepare_optimizer(sched_args, m_plan)
    runner_args = SimpleNamespace(
        optim={
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-3},
            "scheduler": "constant",
            "ema_params": {"ema": True, "ema_decay": 0.95},
        },
        runner=SimpleNamespace(run_mode="step", max_steps=4, max_epochs=None),
    )
    ps = prepare_scheduler(sched_args, opt_plan)
    session = OptimSession(runner_args, optimizer=opt_plan, scheduler=ps)
    task = _DummyTask()
    session.resolve_intervals(task, "step", 2, 2, 1)
    cfg = RunConfig(run_mode="step", max_steps=4, eval_interval=2, use_ema=True)
    ema = qEMA(m_plan, decay=0.99)
    session.startup_descriptor(
        config=cfg,
        task=task,
        model=m_plan,
        restore_path=None,
        save_interval=2,
        completion_save=False,
        uses_epoch_suffix=False,
        inferred_steps=False,
        ema_model=ema,
    )
    plan_rt, _ = session.build_runtime(
        model=m_plan, logger=SimpleNamespace(info=lambda *a, **k: None), config=cfg, ema_model=ema
    )
    assert isinstance(plan_rt, PlanRuntime)
    assert session.plan is not None
    assert plan_rt.controller._plan is session.plan
    assert plan_rt.controller._plan.phases[0].ema_decay == pytest.approx(0.99)

    # 3. Direct RunningAgent(optimizer, PlateauPolicy-with-warmup) inherits warmup_reset_step from optim_runtime.
    from qqtools.plugins.qpipeline.task.qtask import qTaskBase

    class _MinimalTask(qTaskBase):
        def __init__(self):
            super().__init__()
            self.train_loader = [1, 2, 3, 4]
            self.val_loader = [1]
            self.test_loader = [1]

        def batch_forward(self, model, batch_data):
            return model(batch_data)

        def batch_loss(self, out, batch_data, loss_fn):
            return loss_fn(out, batch_data)

        def batch_metric(self, out, batch_data):
            return {"val_metric": 0.0}

        def post_metrics_to_value(self, result):
            return 0.0

    m_agent = nn.Linear(4, 2)
    opt_agent = torch.optim.SGD(m_agent.parameters(), lr=0.1)
    plat = PlateauPolicy(opt_agent, PlateauSpec(base_lr=0.1, warmup_steps=3, warmup_factor=0.5))
    agent = RunningAgent(
        model=m_agent,
        task=_MinimalTask(),
        loss_fn=nn.MSELoss(),
        optimizer=opt_agent,
        scheduler=plat,
        config=RunConfig(run_mode="step", max_steps=6),
    )
    assert agent._warmup_reset_step == 3
    assert agent._should_reset_avg_after_warmup is True

    # 4. Unbound deferred PlateauPolicy: rejected by direct RunningAgent before any weight update,
    # never mutates state on failed step/load_state_dict, and survives failed restore without losing deferred config.
    deferred_args = SimpleNamespace(
        optim={
            "optimizer": "sgd",
            "optimizer_params": {"lr": 0.1},
            "scheduler": "plateau",
            "scheduler_params": {"patience": 0, "factor": 0.5},
            "warmup_params": {"warmup_epochs": 1, "warmup_factor": 0.5},
        },
        runner=SimpleNamespace(run_mode="epoch", max_epochs=2, max_steps=None),
    )
    m_def = nn.Linear(4, 2)
    opt_def = torch.optim.SGD(m_def.parameters(), lr=0.1)
    unbound_plat = prepare_scheduler(deferred_args, opt_def)
    assert isinstance(unbound_plat, PlateauPolicy)
    with pytest.raises(ValueError, match="Unbound PlateauPolicy"):
        RunningAgent(
            model=m_def,
            task=_MinimalTask(),
            loss_fn=nn.MSELoss(),
            optimizer=opt_def,
            scheduler=unbound_plat,
            config=RunConfig(run_mode="epoch", max_epochs=2),
        )
    with pytest.raises(ValueError, match="steps_per_epoch"):
        unbound_plat.step(1.0)
    assert unbound_plat._best is None
    assert unbound_plat._bad_epochs == 0
    fake_state = {
        "spec": PlateauSpec(base_lr=0.1, warmup_steps=2, warmup_factor=0.5).to_dict(),
        "lr": 0.025,
        "best": 1.0,
        "bad_epochs": 0,
        "cooldown_counter": 0,
    }
    with pytest.raises(ValueError, match="steps_per_epoch"):
        unbound_plat.load_state_dict(fake_state, require_spec_match=False)
    assert unbound_plat._lr == pytest.approx(0.1)
    assert opt_def.param_groups[0]["lr"] == pytest.approx(0.1)

    # Pure resolve_spec + failed restore validation leaves deferred policy intact for retry with new loader length.
    pending_spec = unbound_plat.resolve_spec(steps_per_epoch=4, total_steps=8)
    restore_rt = BoundRuntime(opt_def, unbound_plat, _pending_plateau_spec=pending_spec)
    bad_ckpt = {
        "optimizer_state_dict": opt_def.state_dict(),
        "scheduler_state_dict": fake_state,  # warmup_steps=2 != resolved 4 -> spec mismatch
    }
    with pytest.raises(ValueError, match="matching PlateauSpec"):
        restore_rt.validate_and_prepare_restore(bad_ckpt, model=m_def, resume_mode="resume", saved_step=2)
    assert unbound_plat._spec is None
    assert opt_def.param_groups[0]["lr"] == pytest.approx(0.1)
    # Retry fresh with a different steps_per_epoch=3 binds cleanly and writes initial warmup LR 0.05.
    bound_spec = unbound_plat.bind(steps_per_epoch=3, total_steps=6, write_lr=True)
    assert bound_spec.warmup_steps == 3
    assert opt_def.param_groups[0]["lr"] == pytest.approx(0.05)

    # 5. PlanScheduler.bind(plan=...) rejects mismatched budget and mismatched already-bound plan digest.
    two_step_plan = compile_optim_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 1e-3}, "scheduler": "constant"}, total_steps=2
    )
    other_four_step_plan = compile_optim_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 2e-3}, "scheduler": "constant"}, total_steps=4
    )
    m_ps2 = nn.Linear(4, 2)
    o_ps2 = prepare_optimizer(sched_args, m_ps2)
    ps2 = prepare_scheduler(sched_args, o_ps2)
    with pytest.raises(ValueError, match="budget"):
        ps2.bind(model=m_ps2, total_steps=8, steps_per_epoch=2, plan=two_step_plan)
    with pytest.raises(ValueError, match="already bound to a different OptimPlan"):
        ps.bind(model=m_plan, total_steps=4, steps_per_epoch=2, plan=other_four_step_plan)
