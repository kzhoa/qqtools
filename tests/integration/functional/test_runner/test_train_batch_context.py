from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import qqtools as qt
from qqtools.plugins.qpipeline import (
    BatchContext,
    OptimController,
    OptimPhaseInfo,
    ParamGroupLayout,
    Stage,
    compile_optim_plan,
    qTaskBase,
)
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import PlanRuntime
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode, RunningState


def _make_dataset(size: int = 14) -> TensorDataset:
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(size, 4, generator=gen, dtype=torch.double)
    y = (x @ torch.tensor([1.5, -0.7, 0.4, 2.0], dtype=torch.double)) + 0.5
    return TensorDataset(x, y)


class _PhasedLossTask(qTaskBase):
    LOSS_BY_PHASE = {
        "main": "smooth_l1",
        "warmup": "smooth_l1",
        "stable": "smooth_l1",
        "decay": "l1",
    }

    def __init__(self, *, size: int = 14, batch_size: int = 2):
        super().__init__()
        ds = _make_dataset(size)
        self.train_loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        self.val_loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        self.test_loader = None
        self.records: list[tuple[BatchContext, str]] = []

    def batch_forward(self, model, batch_data):
        x, _ = batch_data
        return {"pred": model(x).squeeze(-1)}

    def batch_metric(self, out, batch_data):
        _, y = batch_data
        mae = torch.nn.functional.l1_loss(out["pred"].detach(), y)
        return {"mae": (mae, y.shape[0])}

    def batch_loss(self, out, batch_data, loss_fn, *, ctx: BatchContext):
        _, y = batch_data
        key = "smooth_l1" if ctx.optim_phase is None else self.LOSS_BY_PHASE[ctx.optim_phase.name]
        self.records.append((ctx, key))
        loss = loss_fn[key](out["pred"], y)
        return {"loss": (loss, y.shape[0])}

    def post_metrics_to_value(self, result, *, stage):
        return result["mae"]


def _loss_dict():
    return {
        "smooth_l1": nn.SmoothL1Loss(beta=0.5),
        "l1": nn.L1Loss(),
    }


def _args(log_dir: Path, phases=None, *, ckp_file=None, resume_mode="resume", accum_grad=None):
    optim = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.05, "weight_decay": 0.0},
        "scheduler": None,
        "ema_params": {"ema": False},
    }
    if phases is not None:
        optim["phases"] = phases
    return qt.qDict(
        {
            "device": torch.device("cpu"),
            "rank": 0,
            "distributed": False,
            "log_dir": str(log_dir),
            "ckp_file": None if ckp_file is None else str(ckp_file),
            "render_type": "plain",
            "optim": optim,
            "runner": {
                "run_mode": "step",
                "resume_mode": resume_mode,
                "accum_grad": accum_grad,
                "early_stop": {"enabled": False},
                "checkpoint": {"target": "val_metric", "mode": "min", "regular_latest_only": False},
                "completion": {"eval": False, "save": True},
            },
            "task": {},
        }
    )


def _fresh_model() -> nn.Module:
    torch.manual_seed(123)
    return nn.Linear(4, 1).double()


def test_phased_loss_switching_exact_reproducibility_across_full_boundary_and_mid_epoch_resume(tmp_path):
    phases = {
        "warmup": {"scheduler": "linear", "steps": 2, "scheduler_params": {"start_factor": 0.5}},
        "stable": {"scheduler": "constant", "steps": 3},
        "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.005}},
    }

    full_dir = tmp_path / "full"
    full_model = _fresh_model()
    full_task = _PhasedLossTask(size=14, batch_size=2)  # 7 batches/epoch
    train_runner(
        model=full_model,
        task=full_task,
        loss_fn=_loss_dict(),
        args=_args(full_dir, phases),
        run_mode="step",
        max_steps=7,
        eval_interval=10,
        save_interval=1,
        save_dir=str(full_dir),
        print_freq=100,
    )

    assert len(full_task.records) == 7
    assert [ctx.global_step for ctx, _ in full_task.records] == [0, 1, 2, 3, 4, 5, 6]
    assert [ctx.batch_index for ctx, _ in full_task.records] == [0, 1, 2, 3, 4, 5, 6]
    assert all(ctx.epoch == 0 and ctx.total_batches == 7 for ctx, _ in full_task.records)
    assert [(ctx.optim_phase.index, ctx.optim_phase.name, key) for ctx, key in full_task.records] == [
        (0, "warmup", "smooth_l1"),
        (0, "warmup", "smooth_l1"),
        (1, "stable", "smooth_l1"),
        (1, "stable", "smooth_l1"),
        (1, "stable", "smooth_l1"),
        (2, "decay", "l1"),
        (2, "decay", "l1"),
    ]

    full_final_ckp = torch.load(full_dir / "epoch0_step7.pt", map_location="cpu", weights_only=True)

    # Verify both mid-phase mid-epoch resume (step 3, step 6) and exact phase-boundary resume (step 5).
    for resume_step in (3, 5, 6):
        res_dir = tmp_path / f"resume_{resume_step}"
        res_model = _fresh_model()
        res_task = _PhasedLossTask(size=14, batch_size=2)
        train_runner(
            model=res_model,
            task=res_task,
            loss_fn=_loss_dict(),
            args=_args(res_dir, phases, ckp_file=full_dir / f"epoch0_step{resume_step}.pt"),
            run_mode="step",
            max_steps=7,
            eval_interval=10,
            save_interval=10,
            save_dir=str(res_dir),
            print_freq=100,
        )
        assert res_task.records == full_task.records[resume_step:]
        torch.testing.assert_close(res_model.state_dict(), full_model.state_dict(), rtol=0, atol=0)
        res_final_ckp = torch.load(res_dir / "epoch0_step7.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(
            res_final_ckp["optimizer_state_dict"]["state"],
            full_final_ckp["optimizer_state_dict"]["state"],
            rtol=0,
            atol=0,
        )
        assert [g["lr"] for g in res_final_ckp["optimizer_state_dict"]["param_groups"]] == pytest.approx(
            [g["lr"] for g in full_final_ckp["optimizer_state_dict"]["param_groups"]], rel=0, abs=0
        )


def test_phased_loss_accum_grad_window_consistency_and_partial_flush(tmp_path):
    phases = {
        "warmup": {"scheduler": "constant", "steps": 1},
        "stable": {"scheduler": "constant", "steps": 1},
        "decay": {"scheduler": "constant", "steps": 2},
    }
    run_dir = tmp_path / "accum"
    task = _PhasedLossTask(size=14, batch_size=2)  # 7 batches/epoch; accum_grad=4 -> 2 updates/epoch (4 + 3 flush)
    train_runner(
        model=_fresh_model(),
        task=task,
        loss_fn=_loss_dict(),
        args=_args(run_dir, phases, accum_grad=4),
        run_mode="step",
        max_steps=4,
        accum_grad=4,
        eval_interval=10,
        save_interval=10,
        save_dir=str(run_dir),
        print_freq=100,
    )

    # Epoch 0: batches 0..3 -> step 0 (warmup); batches 4..6 (partial flush) -> step 1 (stable)
    # Epoch 1: batches 0..3 -> step 2 (decay); batches 4..6 (partial flush) -> step 3 (decay)
    expected = (
        [(0, 0, b, "warmup", "smooth_l1") for b in range(4)]
        + [(0, 1, b, "stable", "smooth_l1") for b in range(4, 7)]
        + [(1, 2, b, "decay", "l1") for b in range(4)]
        + [(1, 3, b, "decay", "l1") for b in range(4, 7)]
    )
    actual = [(ctx.epoch, ctx.global_step, ctx.batch_index, ctx.optim_phase.name, key) for ctx, key in task.records]
    assert actual == expected


def test_checkpoint_fork_enters_decay_on_first_child_batch(tmp_path):
    parent_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "stable": {"scheduler": "constant", "steps": 4},
    }
    parent_dir = tmp_path / "parent"
    parent_task = _PhasedLossTask(size=14, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=parent_task,
        loss_fn=_loss_dict(),
        args=_args(parent_dir, parent_phases),
        run_mode="step",
        max_steps=6,
        eval_interval=10,
        save_interval=3,
        save_dir=str(parent_dir),
        print_freq=100,
    )
    assert all(key == "smooth_l1" for _, key in parent_task.records)

    child_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "stable": {"scheduler": "constant", "steps": 1},
        "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
    }
    child_dir = tmp_path / "child"
    child_task = _PhasedLossTask(size=14, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=child_task,
        loss_fn=_loss_dict(),
        args=_args(child_dir, child_phases, ckp_file=parent_dir / "epoch0_step3.pt", resume_mode="fork"),
        run_mode="step",
        max_steps=5,
        eval_interval=10,
        save_interval=10,
        save_dir=str(child_dir),
        print_freq=100,
    )
    assert [(ctx.global_step, ctx.optim_phase, key) for ctx, key in child_task.records] == [
        (3, OptimPhaseInfo(index=2, name="decay"), "l1"),
        (4, OptimPhaseInfo(index=2, name="decay"), "l1"),
    ]


def test_standard_mode_passes_none_optim_phase(tmp_path):
    run_dir = tmp_path / "standard"
    task = _PhasedLossTask(size=6, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=task,
        loss_fn=_loss_dict(),
        args=_args(run_dir, phases=None),
        run_mode="step",
        max_steps=3,
        eval_interval=10,
        save_interval=10,
        save_dir=str(run_dir),
        print_freq=100,
    )
    assert [(ctx.epoch, ctx.global_step, ctx.batch_index, ctx.optim_phase) for ctx, _ in task.records] == [
        (0, 0, 0, OptimPhaseInfo(index=0, name="main")),
        (0, 1, 1, OptimPhaseInfo(index=0, name="main")),
        (0, 2, 2, OptimPhaseInfo(index=0, name="main")),
    ]


def test_direct_running_agent_with_controller_fresh_restored_and_step_mismatch():
    phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "decay": {"scheduler": "constant", "steps": 2},
    }
    plan = compile_optim_plan(
        {"optimizer": "adamw", "optimizer_params": {"lr": 0.05}, "phases": phases},
        total_steps=4,
    )

    # Fresh direct RunningAgent gets accurate optim_phase without train_runner.
    model = _fresh_model()
    groups = ParamGroupLayout.from_model(model)
    controller = OptimController.from_fresh(plan, groups)
    task = _PhasedLossTask(size=8, batch_size=2)
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=_loss_dict(),
        optim_runtime=PlanRuntime(controller),
        config=RunConfig(run_mode=RunMode.STEP, max_steps=4, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    agent.run()
    assert [(ctx.global_step, ctx.optim_phase.name, key) for ctx, key in task.records] == [
        (0, "warmup", "smooth_l1"),
        (1, "warmup", "smooth_l1"),
        (2, "decay", "l1"),
        (3, "decay", "l1"),
    ]

    # Restored controller at step 2 with matching RunningState starts directly in decay.
    model2 = _fresh_model()
    groups2 = ParamGroupLayout.from_model(model2)
    fresh2 = OptimController.from_fresh(plan, groups2)
    for step_idx in range(1, 3):
        fresh2.zero_grad()
        model2(torch.ones(2, 4, dtype=torch.double)).sum().backward()
        fresh2.step()
        fresh2.after_update(step_idx)
    restored = OptimController.from_checkpoint(
        plan,
        groups2,
        optimizer_state=copy.deepcopy(fresh2.optimizer.state_dict()),
        plan_state=fresh2.plan_state_dict(),
        global_step=2,
    )

    # Mismatched state.global_step=0 vs controller.completed_steps=2 fails fast.
    with pytest.raises(ValueError, match="completed_steps must match RunningState.global_step"):
        RunningAgent(
            model=model2,
            task=_PhasedLossTask(size=8, batch_size=2),
            loss_fn=_loss_dict(),
            optim_runtime=PlanRuntime(restored),
            state=RunningState(epoch=0, global_step=0, batch_idx_in_epoch=0),
            config=RunConfig(run_mode=RunMode.STEP, max_steps=4, eval_interval=10, device=torch.device("cpu")),
            device=torch.device("cpu"),
        )

    task2 = _PhasedLossTask(size=8, batch_size=2)
    agent2 = RunningAgent(
        model=model2,
        task=task2,
        loss_fn=_loss_dict(),
        optim_runtime=PlanRuntime(restored),
        state=RunningState(epoch=0, global_step=2, batch_idx_in_epoch=2),
        config=RunConfig(run_mode=RunMode.STEP, max_steps=4, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    agent2.run()
    assert [(ctx.global_step, ctx.optim_phase.name, key) for ctx, key in task2.records] == [
        (2, "decay", "l1"),
        (3, "decay", "l1"),
    ]


def test_non_opt_in_task_avoids_context_allocation_allows_post_init_monkeypatch_and_ignores_var_kwargs():
    class MetaTask(qTaskBase):
        def __init__(self):
            super().__init__()
            ds = _make_dataset(4)
            self.train_loader = DataLoader(ds, batch_size=2, shuffle=False)
            self.val_loader = None
            self.test_loader = None
            self.meta_keys: list[set[str]] = []

        def batch_forward(self, model, batch_data):
            x, _ = batch_data
            return {"pred": model(x).squeeze(-1)}

        def batch_metric(self, out, batch_data):
            _, y = batch_data
            return {"mae": (torch.nn.functional.l1_loss(out["pred"].detach(), y), y.shape[0])}

        def batch_loss(self, out, batch_data, loss_fn, **meta):
            _, y = batch_data
            self.meta_keys.append(set(meta))
            return {"loss": (loss_fn(out["pred"], y), y.shape[0])}

        def post_metrics_to_value(self, result, *, stage):
            return result["mae"]

    model = _fresh_model()
    plan = compile_optim_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.05},
            "phases": {"warmup": {"scheduler": "constant", "steps": 2}},
        },
        total_steps=2,
    )
    controller = OptimController.from_fresh(plan, ParamGroupLayout.from_model(model))
    task = MetaTask()
    plan_rt = PlanRuntime(controller)
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=nn.MSELoss(),
        optim_runtime=plan_rt,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=2, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    assert agent._optim_runtime is plan_rt

    # Post-init compatible monkeypatch remains effective because only the opt-in boolean is cached.
    patched_calls = 0
    original_loss = task.batch_loss

    def wrapped_loss(out, batch_data, loss_fn, **meta):
        nonlocal patched_calls
        patched_calls += 1
        return original_loss(out, batch_data, loss_fn, **meta)

    task.batch_loss = wrapped_loss

    with patch("qqtools.plugins.qpipeline.runner.agent.BatchContext", side_effect=AssertionError("must not build")):
        agent.run()

    assert patched_calls == 2
    assert task.meta_keys == [set(), set()]


def test_user_type_error_inside_batch_loss_propagates_without_retry():
    class TypeErrorTask(_PhasedLossTask):
        def batch_loss(self, out, batch_data, loss_fn, *, ctx: BatchContext):
            raise TypeError("user batch_loss type error")

    model = _fresh_model()
    agent = RunningAgent(
        model=model,
        task=TypeErrorTask(size=4, batch_size=2),
        loss_fn=_loss_dict(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        config=RunConfig(run_mode=RunMode.STEP, max_steps=1, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    with pytest.raises(TypeError, match="user batch_loss type error"):
        agent.run()


def test_same_digest_renamed_phase_resume_uses_requested_plan_name(tmp_path):
    original_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
    }
    renamed_phases = {
        "warmup": {"scheduler": "constant", "steps": 2},
        "cooldown": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
    }

    base_dir = tmp_path / "base"
    train_runner(
        model=_fresh_model(),
        task=_PhasedLossTask(size=8, batch_size=2),
        loss_fn=_loss_dict(),
        args=_args(base_dir, original_phases),
        run_mode="step",
        max_steps=4,
        eval_interval=10,
        save_interval=2,
        save_dir=str(base_dir),
        print_freq=100,
    )

    class RenamedTask(_PhasedLossTask):
        LOSS_BY_PHASE = {"warmup": "smooth_l1", "cooldown": "l1"}

    res_dir = tmp_path / "renamed"
    res_task = RenamedTask(size=8, batch_size=2)
    train_runner(
        model=_fresh_model(),
        task=res_task,
        loss_fn=_loss_dict(),
        args=_args(res_dir, renamed_phases, ckp_file=base_dir / "epoch0_step2.pt"),
        run_mode="step",
        max_steps=4,
        eval_interval=10,
        save_interval=10,
        save_dir=str(res_dir),
        print_freq=100,
    )
    assert [(ctx.global_step, ctx.optim_phase, key) for ctx, key in res_task.records] == [
        (2, OptimPhaseInfo(index=1, name="cooldown"), "l1"),
        (3, OptimPhaseInfo(index=1, name="cooldown"), "l1"),
    ]


def test_single_rank_train_runner_inspects_batch_forward_and_loss_signatures_once(tmp_path, monkeypatch):
    import qqtools.plugins.qpipeline.runner.runner_utils.hook_binding as hook_binding

    original_signature = hook_binding.inspect.signature
    counts = {"batch_forward": 0, "batch_loss": 0}

    def counted_signature(fn):
        name = getattr(fn, "__name__", None)
        if name in counts:
            counts[name] += 1
        return original_signature(fn)

    monkeypatch.setattr(hook_binding.inspect, "signature", counted_signature)
    run_dir = tmp_path / "single"
    train_runner(
        model=_fresh_model(),
        task=_PhasedLossTask(size=6, batch_size=2),
        loss_fn=_loss_dict(),
        args=_args(run_dir, {"warmup": {"scheduler": "constant", "steps": 2}}),
        run_mode="step",
        max_steps=2,
        eval_interval=10,
        save_interval=10,
        save_dir=str(run_dir),
        print_freq=100,
    )
    assert counts == {"batch_forward": 1, "batch_loss": 1}


@pytest.mark.parametrize(
    ("forward_opt_in", "loss_opt_in"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_batch_context_all_four_opt_in_combinations(forward_opt_in, loss_opt_in):
    plan = compile_optim_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.05},
            "phases": {"warmup": {"scheduler": "constant", "steps": 2}},
        },
        total_steps=2,
    )

    class _ComboTask(qTaskBase):
        def __init__(self):
            super().__init__()
            ds = _make_dataset(4)
            self.train_loader = DataLoader(ds, batch_size=2, shuffle=False)
            self.val_loader = DataLoader(ds, batch_size=2, shuffle=False)
            self.test_loader = None
            self.fwd_ctxs: list[BatchContext] = []
            self.loss_ctxs: list[BatchContext] = []
            self.fwd_kw_keys: list[set[str]] = []
            self.loss_kw_keys: list[set[str]] = []

        def batch_metric(self, out, batch_data):
            _, y = batch_data
            return {"mae": (torch.nn.functional.l1_loss(out["pred"].detach(), y), y.shape[0])}

        def post_metrics_to_value(self, result, *, stage):
            return result["mae"]

        if forward_opt_in:

            def batch_forward(self, model, batch_data, *, ctx: BatchContext):
                self.fwd_ctxs.append(ctx)
                x, _ = batch_data
                return {"pred": model(x).squeeze(-1)}
        else:

            def batch_forward(self, model, batch_data, **kwargs):
                self.fwd_kw_keys.append(set(kwargs))
                x, _ = batch_data
                return {"pred": model(x).squeeze(-1)}

        if loss_opt_in:

            def batch_loss(self, out, batch_data, loss_fn, *, ctx: BatchContext):
                self.loss_ctxs.append(ctx)
                _, y = batch_data
                return {"loss": (loss_fn(out["pred"], y), y.shape[0])}
        else:

            def batch_loss(self, out, batch_data, loss_fn, **kwargs):
                self.loss_kw_keys.append(set(kwargs))
                _, y = batch_data
                return {"loss": (loss_fn(out["pred"], y), y.shape[0])}

    task = _ComboTask()

    model = _fresh_model()
    ctrl = OptimController.from_fresh(plan, ParamGroupLayout.from_model(model))
    plan_rt = PlanRuntime(ctrl)
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=nn.MSELoss(),
        optim_runtime=plan_rt,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=2, eval_interval=10, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    expect_ctx = forward_opt_in or loss_opt_in
    expected_calls = 2 if expect_ctx else 0
    with (
        patch("qqtools.plugins.qpipeline.runner.agent.BatchContext", wraps=BatchContext) as ctx_ctor,
        patch.object(plan_rt, "phase_info", wraps=plan_rt.phase_info) as phase_lookup,
    ):
        agent.run()
        assert ctx_ctor.call_count == expected_calls
        assert phase_lookup.call_count == expected_calls

    expected_coords = [
        (Stage.TRAIN, 0, 0, 0, 2, OptimPhaseInfo(index=0, name="warmup")),
        (Stage.TRAIN, 0, 1, 1, 2, OptimPhaseInfo(index=0, name="warmup")),
    ]
    if forward_opt_in:
        assert [
            (c.stage, c.epoch, c.global_step, c.batch_index, c.total_batches, c.optim_phase) for c in task.fwd_ctxs
        ] == expected_coords
    else:
        assert task.fwd_kw_keys == [set(), set()]
    if loss_opt_in:
        assert [
            (c.stage, c.epoch, c.global_step, c.batch_index, c.total_batches, c.optim_phase) for c in task.loss_ctxs
        ] == expected_coords
    else:
        assert task.loss_kw_keys == [set(), set()]
    if forward_opt_in and loss_opt_in:
        assert all(f is loss_ctx for f, loss_ctx in zip(task.fwd_ctxs, task.loss_ctxs))

    if not forward_opt_in:
        with patch("qqtools.plugins.qpipeline.runner.agent.BatchContext", side_effect=AssertionError("must not build")):
            agent.evaluate()


def test_in_loop_eval_masks_training_fields_and_supports_ema_multiloader_and_eval_only():
    class EvalCtxTask(qTaskBase):
        def __init__(self):
            super().__init__()
            train_ds = _make_dataset(4)
            self.train_loader = DataLoader(train_ds, batch_size=2, shuffle=False)
            self.val_loader = {
                "a": DataLoader(_make_dataset(4), batch_size=2, shuffle=False),
                "b": DataLoader(_make_dataset(2), batch_size=2, shuffle=False),
            }
            self.test_loader = DataLoader(_make_dataset(6), batch_size=2, shuffle=False)
            self.ctxs: list[BatchContext] = []

        def batch_forward(self, model, batch_data, *, ctx: BatchContext):
            self.ctxs.append(ctx)
            x, _ = batch_data
            return {"pred": model(x).squeeze(-1)}

        def batch_metric(self, out, batch_data):
            _, y = batch_data
            return {"mae": (torch.nn.functional.l1_loss(out["pred"].detach(), y), y.shape[0])}

        def batch_loss(self, out, batch_data, loss_fn):
            _, y = batch_data
            return {"loss": (loss_fn(out["pred"], y), y.shape[0])}

        def post_metrics_to_value(self, result, *, stage):
            if "mae" in result:
                return result["mae"]
            return next(iter(result.values()))["mae"]

    model = _fresh_model()
    ema = qEMA(model, decay=0.9, device=torch.device("cpu"))
    plan = compile_optim_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.05},
            "ema_params": {"ema": True, "ema_decay": 0.9},
            "phases": {"warmup": {"scheduler": "constant", "steps": 2}},
        },
        total_steps=2,
    )
    ctrl = OptimController.from_fresh(plan, ParamGroupLayout.from_model(model), set_ema_decay=ema.set_decay)
    task = EvalCtxTask()
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=nn.MSELoss(),
        optim_runtime=PlanRuntime(ctrl),
        ema_model=ema,
        config=RunConfig(
            run_mode=RunMode.STEP,
            max_steps=2,
            eval_interval=2,
            use_ema=True,
            device=torch.device("cpu"),
        ),
        device=torch.device("cpu"),
    )
    agent.run()

    eval_ctxs = [c for c in task.ctxs if c.stage != Stage.TRAIN]
    # Standard + EMA, each evaluates val["a"](2), val["b"](1), test(3) = 6 batches -> 12 total eval ctxs.
    assert len(eval_ctxs) == 12
    for ctx in eval_ctxs:
        assert ctx.epoch is None
        assert ctx.global_step is None
        assert ctx.optim_phase is None
    expected_pairs = [
        (Stage.VAL, 0, 2),
        (Stage.VAL, 1, 2),
        (Stage.VAL, 0, 1),
        (Stage.TEST, 0, 3),
        (Stage.TEST, 1, 3),
        (Stage.TEST, 2, 3),
    ] * 2
    assert [(c.stage, c.batch_index, c.total_batches) for c in eval_ctxs] == expected_pairs

    # Eval-only RunningAgent (loss_fn=None) with opt-in batch_forward works without touching batch_loss.
    task.val_loader = DataLoader(_make_dataset(4), batch_size=2, shuffle=False)
    task.test_loader = None
    task.ctxs.clear()
    task.batch_loss = object()  # Non-callable sentinel: fails immediately if inspected.
    with patch(
        "qqtools.plugins.qpipeline.runner.runner_utils.hook_binding.resolve_batch_loss_accepts_ctx",
        side_effect=AssertionError("resolve_batch_loss_accepts_ctx must not be called in eval-only mode"),
    ):
        eval_only_agent = RunningAgent(
            model=_fresh_model(),
            task=task,
            loss_fn=None,
            config=RunConfig(device=torch.device("cpu")),
            device=torch.device("cpu"),
        )
        eval_only_agent.evaluate()
    assert [(c.stage, c.batch_index, c.total_batches, c.epoch, c.global_step, c.optim_phase) for c in task.ctxs] == [
        (Stage.VAL, 0, 2, None, None, None),
        (Stage.VAL, 1, 2, None, None, None),
    ]


@pytest.mark.parametrize("bad_stage", [Stage.TRAIN, Stage.INFER, "train", "infer", "invalid"])
def test_agent_eval_methods_reject_invalid_stages_before_mutating_model_training(bad_stage):
    model = _fresh_model()
    model.train(True)
    loader = DataLoader(_make_dataset(4), batch_size=2, shuffle=False)
    task = _PhasedLossTask(size=4, batch_size=2)
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=None,
        config=RunConfig(device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    with (
        patch.object(model, "eval", side_effect=AssertionError("model.eval must not be called")),
        patch(
            "qqtools.plugins.qpipeline.runner.agent.prepare_eval_loader_for_ddp",
            side_effect=AssertionError("prepare_eval_loader_for_ddp must not be called"),
        ),
    ):
        with pytest.raises(ValueError, match="Unsupported evaluation stage"):
            agent.evaluate_loader(loader, stage=bad_stage)
        assert model.training is True

        with pytest.raises(ValueError, match="Unsupported evaluation stage"):
            agent._evaluate_loader(model, loader, stage=bad_stage)
        assert model.training is True


def test_pre_and_post_batch_forward_compose_with_ctx_in_train_and_eval():
    raw_ds = _make_dataset(4)
    expected_scaled_batches = [raw_ds.tensors[1][:2] * 2.0, raw_ds.tensors[1][2:4] * 2.0]

    class HookComposeTask(qTaskBase):
        def __init__(self):
            super().__init__()
            self.train_loader = DataLoader(raw_ds, batch_size=2, shuffle=False)
            self.val_loader = DataLoader(raw_ds, batch_size=2, shuffle=False)
            self.test_loader = None
            self.stages: list[Stage] = []
            self.fwd_targets: list[torch.Tensor] = []
            self.metric_targets: list[torch.Tensor] = []
            self.loss_targets: list[torch.Tensor] = []
            self.seen_post_flag: list[bool] = []

        def pre_batch_forward(self, batch_data):
            x, y = batch_data
            return (x, y * 2.0)

        def batch_forward(self, model, batch_data, *, ctx: BatchContext):
            self.stages.append(ctx.stage)
            x, y = batch_data
            self.fwd_targets.append(y.detach().clone())
            return {"pred": model(x).squeeze(-1), "target": y}

        def post_batch_forward(self, out, batch_data):
            _, y = batch_data
            assert torch.equal(out["target"], y)
            return {**out, "post_applied": True}

        def batch_metric(self, out, batch_data):
            _, y = batch_data
            self.metric_targets.append(y.detach().clone())
            self.seen_post_flag.append(bool(out.get("post_applied")))
            return {"mae": (torch.nn.functional.l1_loss(out["pred"].detach(), y), y.shape[0])}

        def batch_loss(self, out, batch_data, loss_fn):
            _, y = batch_data
            self.loss_targets.append(y.detach().clone())
            assert out.get("post_applied") is True
            return {"loss": (loss_fn(out["pred"], y), y.shape[0])}

        def post_metrics_to_value(self, result, *, stage):
            return result["mae"]

    model = _fresh_model()
    task = HookComposeTask()
    agent = RunningAgent(
        model=model,
        task=task,
        loss_fn=nn.MSELoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        config=RunConfig(run_mode=RunMode.STEP, max_steps=2, eval_interval=2, device=torch.device("cpu")),
        device=torch.device("cpu"),
    )
    agent.run()
    assert task.stages == [Stage.TRAIN, Stage.TRAIN, Stage.VAL, Stage.VAL]
    assert task.seen_post_flag == [True, True, True, True]
    for got, exp in zip(task.fwd_targets, expected_scaled_batches * 2, strict=True):
        assert torch.equal(got, exp)
    for got, exp in zip(task.metric_targets, expected_scaled_batches * 2, strict=True):
        assert torch.equal(got, exp)
    for got, exp in zip(task.loss_targets, expected_scaled_batches, strict=True):
        assert torch.equal(got, exp)
