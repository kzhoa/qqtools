"""Real CPU/Gloo startup failures, checkpoint resumption and training collectives."""

import copy
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import qqtools as qt
from qqtools.plugins.qpipeline import BatchContext
from qqtools.plugins.qpipeline.entry_utils.no_decay import unwrap_logical_model
from qqtools.plugins.qpipeline.entry_utils.optim_plan import OptimController
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.agent import RunningAgent
from qqtools.plugins.qpipeline.runner.contracts import BoundaryDispatchError
from qqtools.plugins.qpipeline.runner.runner import train_runner
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


class _Task(TinyTask):
    def __init__(self, samples):
        super().__init__(num_samples=samples)
        self.steps = []

    def on_train_batch_end(self, context):
        if context.did_optimizer_step:
            self.steps.append((context.global_step, context.lr))


def _args(rank, phased=True, restore=None):
    args = qt.qDict(
        {
            "device": "cpu",
            "rank": rank,
            "ckp_file": str(restore) if restore else None,
            "render_type": "plain",
            "runner": {"checkpoint": {"regular_latest_only": False}},
            "optim": {"optimizer": "adamw", "optimizer_params": {"lr": 0.01}, "scheduler": ""},
        }
    )
    if phased:
        args.optim.phases = qt.qDict(
            {
                "first": {"scheduler": "constant", "steps": 2},
                "second": {"scheduler": "cosine"},
            }
        )
    return args


def _run(root, args, model, task, **options):
    return train_runner(
        model,
        task,
        options.pop("loss_fn", nn.MSELoss()),
        args=args,
        logger=Mock(),
        save_dir=str(root),
        distributed=True,
        run_mode="step",
        eval_interval=options.pop("eval_interval", 99),
        save_interval=options.pop("save_interval", 2),
        log_granularity=None,
        observation_plugins=options.pop("observation_plugins", ()),
        **options,
    )


_SAVE_COLLECTIVES = ["all_gather_object", "broadcast_object_list", "all_gather_object"]
# Each fresh or resumed runner agrees the loss keys once. Every step reduces
# counts before backward. With 19 examples the third step ends the epoch.
_LOSS_SCHEMA = ["all_gather_object"]
_LOSS_COUNTS = ["all_reduce"]
_EPOCH_END = ["all_reduce"] * 2 + ["all_gather_object"]
_LAST_TWO_STEPS = _LOSS_COUNTS + _EPOCH_END + _LOSS_COUNTS + _SAVE_COLLECTIVES
_RESUMED_TRACE = _LOSS_SCHEMA + _LAST_TWO_STEPS
_FOUR_STEP_TRACE = _LOSS_SCHEMA + _LOSS_COUNTS * 2 + _SAVE_COLLECTIVES + _LAST_TWO_STEPS


def _assert_startup_descriptor(descriptor, *, expected_mode: str = "plan") -> None:
    assert isinstance(descriptor[0], tuple) and descriptor[0][0] == expected_mode
    if expected_mode == "plan":
        assert isinstance(descriptor[0][3], bool)
    runner_controls = descriptor[-1]
    assert isinstance(runner_controls, dict)
    assert set(runner_controls) == {"clip_grad", "print_freq", "ddp_eval_dedup", "task_cache", "best", "early_stop"}


def _check_failures(rank, root, model):
    for case in (
        "mode",
        "plan",
        "runner_suffix",
        "scheduler_suffix",
        "phase_suffix",
        "profiler",
        "print_freq",
        "clip_grad",
        "ddp_eval_dedup",
        "ema_offload",
        "ema_decay",
        "standard_length",
        "task_cache",
        "best_policy",
        "early_stop_policy",
        "standard_progress",
        "observation",
        "agent",
        "loss",
        "compile",
        "length",
        "accum",
        "groups",
        "restore_requested",
        "effective",
        "missing",
        "standard_one_missing",
        "standard_missing",
        "best_metric",
        "progress",
        "parent",
    ):
        phased = case not in (
            "scheduler_suffix",
            "runner_suffix",
            "standard_length",
            "ema_offload",
            "ema_decay",
            "standard_progress",
            "standard_one_missing",
            "standard_missing",
        ) and not (case == "mode" and rank == 0)
        args = _args(rank, phased)
        task = _Task(50 if case in ("length", "standard_length") and rank else 32)
        options = {"max_steps": 4}
        local_model = model
        error, match = RuntimeError, "startup_descriptor"
        if case == "mode" and not rank:
            args.optim.warmup_params = qt.qDict({"warmup_steps": "1epoch"})
        if case == "plan" and rank:
            args.optim.optimizer_params.lr = 0.2
        if case == "runner_suffix":
            options["eval_interval"] = "1epoch" if rank else 3
        if case == "scheduler_suffix":
            options = {"max_epochs": 2}
            args.optim.scheduler = "cosine"
            args.optim.scheduler_params = qt.qDict({"T_max": "1epoch" if rank else 3})
        if case == "phase_suffix":
            assert len(task.train_loader) == 3
            args.optim.phases.first.steps = 3 if rank else "1epoch"
        if case == "profiler" and rank:
            options["use_profiler"] = True
        if case == "ema_offload":
            args.optim.ema_params = qt.qDict({"ema": True, "ema_decay": 0.99})
            options.update(ema_model=qEMA(unwrap_logical_model(model)), auto_offload=bool(rank))
        if case == "ema_decay":
            decay = 0.9 if rank else 0.5
            args.optim.ema_params = qt.qDict({"ema": True, "ema_decay": decay})
            options.update(ema_model=qEMA(unwrap_logical_model(model), decay=decay))
        if case == "clip_grad":
            options["clip_grad"] = 10.0 if rank else 0.01
        if case == "print_freq" and rank:
            options["print_freq"] = 2
        if case == "ddp_eval_dedup" and rank:
            args.runner.ddp_eval_dedup = False
        if case == "task_cache" and rank:
            task._opt_impl.add("batch_cache")
        if case == "best_policy" and rank:
            args.runner.checkpoint.mode = "max"
        if case == "early_stop_policy" and rank:
            args.runner.early_stop = qt.qDict({"enabled": True, "patience": 3, "target": "val_metric"})
        if case == "standard_progress":
            args.ckp_file = str(root / "standard" / ("epoch1_step4.pt" if rank else "epoch0_step2.pt"))
            match = "restore_descriptor"
        if case == "observation":
            error, match = BoundaryDispatchError, "training observation setup failed on rank 1"
            if rank:
                options["observation_plugins"] = (None,)
        if case == "agent":
            error, match = BoundaryDispatchError, "training agent setup failed on rank 1: ValueError: Unsupported qTask"
            if rank:
                task.post_metrics_to_value = lambda unknown: None
        if case == "loss":
            error, match = BoundaryDispatchError, "startup preparation failed on rank 1: ValueError: .*non-null loss_fn"
            if rank:
                options["loss_fn"] = None
        if case == "compile":
            error, match = BoundaryDispatchError, "startup preparation failed on rank 1"
            if rank:
                args.optim.phases.first.steps = -1
        if case == "accum":
            options["accum_grad"] = rank + 1
        if case == "groups" and rank:
            local_model = nn.Sequential(nn.Linear(6, 1))
        if case == "restore_requested":
            args.ckp_file = None if rank else str(root / "epoch0_step2.pt")
        if case in ("effective", "missing", "standard_one_missing", "standard_missing"):
            existing = root / ("standard/epoch0_step2.pt" if "standard" in case else "epoch0_step2.pt")
            both_missing = case in ("missing", "standard_missing")
            args.ckp_file = str(root / "missing.pt" if (rank or both_missing) else existing)
            error, match = BoundaryDispatchError, "FileNotFoundError"
        if case == "best_metric":
            args.ckp_file = str(root / ("metric.pt" if rank else "epoch0_step2.pt"))
            match = "restore_descriptor.*best_metric"
        if case == "progress":
            args.ckp_file = str(root / ("epoch1_step4.pt" if rank else "epoch0_step2.pt"))
            match = "restore_descriptor"
        if case == "parent":
            args.ckp_file = str(root / ("different.pt" if rank else "epoch0_step2.pt"))
            error, match = BoundaryDispatchError, "matching optimization plan"
        before = copy.deepcopy(args)
        with pytest.raises(error, match=match):
            _run(root, args, local_model, task, **options)
        assert args == before, case
        assert not task.steps, case


def _check_profiler_failure(rank, root, model):
    failure = RuntimeError("profiler start failed") if rank == 1 else None
    with (
        patch.object(torch.profiler.profile, "start", side_effect=failure) as start,
        patch.object(torch.profiler.profile, "stop"),
        patch.object(torch.profiler.profile, "key_averages"),
        patch.object(RunningAgent, "run") as run,
        pytest.raises(
            BoundaryDispatchError,
            match="training profiler startup failed on rank 1: RuntimeError: profiler start failed",
        ),
    ):
        _run(root, _args(rank), model, _Task(32), max_steps=4, use_profiler=True)
    start.assert_called_once()
    run.assert_not_called()


def _check_save_failure(rank, root, model):
    original = OptimController.plan_state_dict

    def mismatched_groups(controller):
        if rank == 1:
            controller.optimizer.param_groups.pop()
        return original(controller)

    with (
        patch.object(OptimController, "plan_state_dict", mismatched_groups),
        patch.object(dist, "broadcast_object_list", side_effect=AssertionError("unexpected save broadcast")),
    ):
        with pytest.raises(
            RuntimeError, match="plan validation failed on rank 1: RuntimeError: Optimizer param_groups count mismatch"
        ):
            _run(root, _args(rank), model, _Task(32), max_steps=4)
    assert not list(root.glob("*.pt"))

    # Rank-0 atomic write failure broadcasts cleanly to all ranks and leaves no temp dirs or partial files.
    atomic_dir = root / "atomic_fail"
    atomic_dir.mkdir(parents=True, exist_ok=True)
    existing = atomic_dir / "epoch0_step2.pt"
    if rank == 0:
        existing.write_bytes(b"existing-good")
    dist.barrier()

    def failing_save(obj, f, *a, **kw):
        f.write(b"partial-bytes")
        raise OSError("simulated disk full")

    with patch.object(torch, "save", side_effect=failing_save):
        expected_exc = OSError if rank == 0 else RuntimeError
        with pytest.raises(expected_exc, match="simulated disk full"):
            _run(atomic_dir, _args(rank, phased=False), model, _Task(32), max_steps=4)
    dist.barrier()
    assert existing.read_bytes() == b"existing-good"
    assert [p.name for p in atomic_dir.iterdir() if p.is_dir()] == []


@contextmanager
def _trace_collectives(calls):
    def trace(name, method):
        def record(*a, **kw):
            calls.append(name)
            return method(*a, **kw)

        return record

    with ExitStack() as stack:
        for name in ("all_reduce", "all_gather", "all_gather_object", "broadcast_object_list"):
            stack.enter_context(patch.object(dist, name, trace(name, getattr(dist, name))))
        yield


def _trajectory(rank, root, phased, restore=None, phases=None):
    torch.manual_seed(99 + rank)
    model = DistributedDataParallel(nn.Linear(6, 1))
    task = _Task(32)
    args = _args(rank, phased, restore)
    if phases is not None:
        args.optim.phases = qt.qDict(phases)
    calls = []
    descriptors = []
    original_loop = RunningAgent._training_loop
    original_gather = dist.all_gather_object

    def gather(output, value, *a, **kw):
        if (
            isinstance(value, tuple)
            and len(value) == 7
            and value[0] in ("fresh", "resume", "fork")
            and isinstance(value[5], tuple)
            and value[5][0] in ("plan", "bound")
        ):
            assert isinstance(value[6], dict) and "best_metric" in value[6]
            descriptors.append(value)
        elif isinstance(value, tuple) and value and isinstance(value[0], tuple) and value[0][0] in ("plan", "bound"):
            descriptors.append(value)
        return original_gather(output, value, *a, **kw)

    def traced_loop(agent):
        with _trace_collectives(calls):
            return original_loop(agent)

    with patch.object(RunningAgent, "_training_loop", traced_loop), patch.object(dist, "all_gather_object", gather):
        result = _run(root, args, model, task, max_steps=4)
    assert result["final_step"] == 4
    assert len(descriptors) == 2
    _assert_startup_descriptor(descriptors[0], expected_mode="plan")
    assert descriptors[1][0] == ("resume" if restore else "fresh")
    if restore:
        assert descriptors[1][2:5] == (0, 2, 2)
        assert descriptors[1][5][2] == 1
    return model, task.steps, calls


def _check_standard_suffix_restore_retry(rank, root):
    seed_dir = root / "suffix_seed"
    torch.manual_seed(123)
    seed_model = DistributedDataParallel(nn.Linear(6, 1))
    seed_args = _args(rank, phased=False)
    seed_args.optim.scheduler = "cosine"
    seed_args.optim.scheduler_params = qt.qDict({"T_max": "1epoch"})
    assert _run(seed_dir, seed_args, seed_model, _Task(32), max_steps=4, save_interval=2)["final_step"] == 4
    valid_ckp = seed_dir / "epoch0_step2.pt"
    corrupt_ckp = root / "suffix_corrupt.pt"
    if rank == 0:
        payload = torch.load(valid_ckp, map_location="cpu", weights_only=True)
        payload.pop("optim_plan_state")
        torch.save(payload, corrupt_ckp)
    dist.barrier()

    retry_args = _args(rank, phased=False, restore=valid_ckp)
    retry_args.optim.scheduler = "cosine"
    retry_args.optim.scheduler_params = qt.qDict({"T_max": "1epoch"})
    if rank == 1:
        retry_args.ckp_file = str(corrupt_ckp)

    with pytest.raises(BoundaryDispatchError, match="training checkpoint restore failed on rank 1"):
        _run(root / "suffix_retry_fail", retry_args, DistributedDataParallel(nn.Linear(6, 1)), _Task(32), max_steps=4)
    assert retry_args.optim.scheduler_params["T_max"] == "1epoch"

    retry_args.ckp_file = str(valid_ckp)
    result = _run(
        root / "suffix_retry_ok", retry_args, DistributedDataParallel(nn.Linear(6, 1)), _Task(32), max_steps=4
    )
    assert result["final_step"] == 4
    assert retry_args.optim.scheduler_params["T_max"] == "1epoch"


def _worker(rank, directory):
    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        _, _, standard = _trajectory(rank, root / "standard", False)
        model, steps, phased = _trajectory(rank, root, True)
        assert standard == _FOUR_STEP_TRACE
        assert phased == standard
        assert unwrap_logical_model(torch.compile(model, backend="eager")) is model.module
        assert (
            unwrap_logical_model(DistributedDataParallel(torch.compile(model.module, backend="eager"))) is model.module
        )
        boundary = root / "epoch0_step2.pt"
        resumed, tail, resumed_calls = _trajectory(rank, root / "resumed", True, boundary)
        assert resumed_calls == _RESUMED_TRACE
        assert tail == steps[2:] and len(tail) == 2
        torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=0, atol=0)
        if rank == 0:

            def read(path):
                return torch.load(path, map_location="cpu", weights_only=True)

            final = read(root / "epoch1_step4.pt")
            restored = read(root / "resumed" / "epoch1_step4.pt")
            torch.testing.assert_close(final["optimizer_state_dict"], restored["optimizer_state_dict"], rtol=0, atol=0)
            assert final["optim_plan_state"] == restored["optim_plan_state"]
            metric = read(boundary)
            metric["best_model_state_dict"]["best_metric"] = 0.125
            metric["state"]["best_monitored_metric"] = 0.125
            metric["state"]["best_monitored_key"] = metric["best_model_state_dict"]["target"]
            torch.save(metric, root / "metric.pt")
            parent = read(boundary)
            parent["optim_plan_state"]["plan"]["phases"][1]["end_lr"] = 0.001
            torch.save(parent, root / "different.pt")
        dist.barrier()
        _check_failures(rank, root, model)
        _check_profiler_failure(rank, root, model)
        _check_save_failure(rank, root / "failed", model)
        _check_standard_suffix_restore_retry(rank, root)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_two_rank_agreement_resume_and_collective_trace(tmp_path):
    processes = mp.spawn(_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank optimization exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def _curve_and_expr_worker(rank, directory):
    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous_curves'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        _, _, standard = _trajectory(rank, root / "standard", False)
        assert standard == _FOUR_STEP_TRACE

        for label, phases in [
            (
                "one_minus_sqrt",
                {
                    "first": {"scheduler": "constant", "steps": 2},
                    "second": {"scheduler": "one_minus_sqrt", "steps": 2, "scheduler_params": {"eta_min": 0.001}},
                },
            ),
            (
                "expr",
                {
                    "first": {"scheduler": "constant", "steps": 2},
                    "second": {"scheduler": "expr", "steps": 2, "scheduler_params": {"expr": "1 / sqrt(1 + 9 * u)"}},
                },
            ),
        ]:
            run_dir = root / label
            model, steps, calls = _trajectory(rank, run_dir, True, phases=phases)
            assert calls == standard
            gathered = [None, None]
            dist.all_gather_object(gathered, steps)
            assert gathered[0] == gathered[1]
            boundary = run_dir / "epoch0_step2.pt"
            resumed, tail, resumed_calls = _trajectory(rank, root / f"{label}_resumed", True, boundary, phases=phases)
            assert resumed_calls == _RESUMED_TRACE
            assert tail == steps[2:] and len(tail) == 2
            torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=0, atol=0)

        # Runtime unsampled expr failure occurs identically on both ranks with zero extra collectives.
        fail_dir = root / "runtime_fail"
        torch.manual_seed(777)
        fail_model = DistributedDataParallel(nn.Linear(6, 1))
        fail_task = _Task(2)
        fail_args = _args(rank, phased=True)
        fail_args.optim.phases = qt.qDict(
            {
                "hold": {"scheduler": "constant", "steps": 1},
                "fail_expr": {"scheduler": "expr", "steps": 3, "scheduler_params": {"expr": "1 / abs(2 / 3 - u)"}},
            }
        )
        fail_calls = []
        original_loop = RunningAgent._training_loop

        def traced_fail_loop(agent):
            with _trace_collectives(fail_calls):
                return original_loop(agent)

        with patch.object(RunningAgent, "_training_loop", traced_fail_loop):
            with pytest.raises(ValueError) as caught:
                _run(fail_dir, fail_args, fail_model, fail_task, max_steps=4, eval_interval=9999, save_interval=9999)
        message = str(caught.value)
        for token in ("fail_expr", "3", str(2 / 3)):
            assert token in message, message
        # Verify zero extra collectives (same per-epoch pattern as standard mode) up to step 3 failure.
        assert fail_calls == _LOSS_SCHEMA + (_LOSS_COUNTS + _EPOCH_END) * 2 + _LOSS_COUNTS, (
            len(fail_calls),
            fail_calls,
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_one_minus_sqrt_expr_and_runtime_failure(tmp_path):
    processes = mp.spawn(_curve_and_expr_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank curve/expr DDP test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def _standard_warmup_and_restore_worker(rank, directory):
    from qqtools.plugins.qpipeline.entry_utils.scheduler import PlateauPolicy, PlateauSpec
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import BoundRuntime, verify_ddp_restore_agreement
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous_std'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        # 1. Startup catches mismatched warmup_epochs loader lengths across ranks without hanging
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(11 + rank)
        model = DistributedDataParallel(nn.Linear(6, 1))
        task = _Task(16)
        n_batches = 4 if rank == 0 else 6
        task.train_loader = DataLoader(
            TensorDataset(torch.randn(n_batches * 2, 6), torch.randn(n_batches * 2, 1)),
            batch_size=2,
            shuffle=False,
        )
        assert len(task.train_loader) == n_batches
        args = _args(rank, phased=False)
        args.optim.scheduler = "cosine"
        args.optim.scheduler_params = qt.qDict({"T_max": 4})
        args.optim.warmup_params = qt.qDict({"warmup_epochs": 1, "warmup_factor": 0.5})
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            _run(root / "warmup_len_mismatch", args, model, task, max_steps=10)

        # 2. Polymorphic restore agreement catches divergent plateau spec digest, dynamic state,
        #    group LR, bound scheduler type, step_on, target, and parameter-group layout hash.
        base_state = RunningState(epoch=1, global_step=1, batch_idx_in_epoch=1)
        best_state = {"best_metric": 1.0}

        def _make_bound_runtime(
            *,
            use_plateau: bool = False,
            sched_kind: str = "step",
            step_on: str | None = "optimizer_step",
            target: str = "val_metric",
            patience: int = 2,
            reverse_params: bool = False,
        ) -> tuple[nn.Module, BoundRuntime]:
            m = nn.Linear(4, 1)
            params = list(reversed(list(m.parameters()))) if reverse_params else list(m.parameters())
            opt = torch.optim.SGD(params, lr=0.01)
            if use_plateau:
                spec = PlateauSpec(base_lr=0.01, patience=patience, target=target)
                return m, BoundRuntime(opt, PlateauPolicy(opt, spec), step_on="valid_end", target=target)
            sched = (
                torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
                if sched_kind == "cosine"
                else torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
            )
            return m, BoundRuntime(opt, sched, step_on=step_on, target=target)

        # 2a. Scheduler type mismatch
        m_type, rt_type = _make_bound_runtime(sched_kind="cosine" if rank == 0 else "step")
        with pytest.raises(RuntimeError, match="restore_descriptor mismatch"):
            verify_ddp_restore_agreement(
                rt_type, base_state, m_type, resume_mode="resume", best_model_state=best_state, distributed=True
            )

        # 2b. PlateauSpec digest mismatch
        m_plat, rt_plat = _make_bound_runtime(use_plateau=True, patience=2 if rank == 0 else 5)
        with pytest.raises(RuntimeError, match="restore_descriptor mismatch"):
            verify_ddp_restore_agreement(
                rt_plat, base_state, m_plat, resume_mode="resume", best_model_state=best_state, distributed=True
            )

        # 2b2. Plateau dynamic state & group-LR disagreement across ranks
        m_dyn, rt_plat_dyn = _make_bound_runtime(use_plateau=True, patience=2)
        if rank == 1:
            rt_plat_dyn.scheduler._bad_epochs = 1
        with pytest.raises(RuntimeError, match="restore_descriptor mismatch"):
            verify_ddp_restore_agreement(
                rt_plat_dyn, base_state, m_dyn, resume_mode="resume", best_model_state=best_state, distributed=True
            )

        m_lr, rt_plat_lr = _make_bound_runtime(use_plateau=True, patience=2)
        if rank == 1:
            for grp in rt_plat_lr.optimizer.param_groups:
                grp["lr"] = 0.005
        with pytest.raises(RuntimeError, match="restore_descriptor mismatch"):
            verify_ddp_restore_agreement(
                rt_plat_lr, base_state, m_lr, resume_mode="resume", best_model_state=best_state, distributed=True
            )

        # 2c. step_on mismatch
        m_so, rt_step_on = _make_bound_runtime(step_on="optimizer_step" if rank == 0 else "valid_end")
        with pytest.raises(RuntimeError, match="restore_descriptor mismatch"):
            verify_ddp_restore_agreement(
                rt_step_on, base_state, m_so, resume_mode="resume", best_model_state=best_state, distributed=True
            )

        # 2d. scheduler_target mismatch
        m_tgt, rt_target = _make_bound_runtime(
            step_on="valid_end",
            target="val_metric" if rank == 0 else "val_loss",
        )
        with pytest.raises(RuntimeError, match="restore_descriptor mismatch"):
            verify_ddp_restore_agreement(
                rt_target, base_state, m_tgt, resume_mode="resume", best_model_state=best_state, distributed=True
            )

        # 2e. optimizer parameter-group layout hash mismatch across ranks
        m_ord, rt_ord = _make_bound_runtime(reverse_params=(rank == 1))
        with pytest.raises(RuntimeError, match="restore_descriptor mismatch"):
            verify_ddp_restore_agreement(
                rt_ord, base_state, m_ord, resume_mode="resume", best_model_state=best_state, distributed=True
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_two_rank_standard_warmup_epochs_and_restore_agreement(tmp_path):
    processes = mp.spawn(_standard_warmup_and_restore_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank standard scheduler DDP test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


class _CtxTask(_Task):
    def __init__(self, samples: int = 32):
        super().__init__(samples)
        self.phases: list[tuple[int, str | None]] = []

    def batch_loss(self, out, batch_data, loss_fn, *, ctx: BatchContext):
        self.phases.append((ctx.global_step, None if ctx.optim_phase is None else ctx.optim_phase.name))
        loss = (
            torch.nn.functional.l1_loss(out["pred"], out["target"])
            if ctx.optim_phase is not None and ctx.optim_phase.name == "decay"
            else torch.nn.functional.smooth_l1_loss(out["pred"], out["target"])
        )
        return {"loss": (loss, out["pred"].shape[0])}


class _FwdCtxTask(_Task):
    def __init__(self, samples: int = 32):
        super().__init__(samples)
        self.eval_ctxs: list[BatchContext] = []

    def batch_forward(self, model, batch_data, *, ctx: BatchContext):
        if ctx.stage.value != "train":
            self.eval_ctxs.append(ctx)
        return {"pred": model(batch_data["x"]), "target": batch_data["y"]}


def _ctx_ddp_worker(rank, directory):
    from torch.utils.data import DataLoader, TensorDataset

    from qqtools.plugins.qpipeline.runner.eval_runner import evaluate_runner
    from qqtools.plugins.qpipeline.types import Stage

    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        # 1. Both ranks opt into ctx with matching phase names: succeeds with zero added training collectives.
        torch.manual_seed(99 + rank)
        model = DistributedDataParallel(nn.Linear(6, 1))
        task = _CtxTask(32)
        args = _args(rank, True)
        args.optim.phases = qt.qDict(
            {
                "warmup": {"scheduler": "constant", "steps": 2},
                "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
            }
        )
        calls = []
        original_loop = RunningAgent._training_loop

        def traced_loop(agent):
            with _trace_collectives(calls):
                return original_loop(agent)

        with patch.object(RunningAgent, "_training_loop", traced_loop):
            result = _run(root / "ctx_ok", args, model, task, max_steps=4)
        assert result["final_step"] == 4
        assert task.phases == [(0, "warmup"), (1, "warmup"), (2, "decay"), (3, "decay")]
        assert calls == _FOUR_STEP_TRACE

        def _renamed_args():
            cfg = _args(rank, True)
            cfg.optim.phases = qt.qDict(
                {
                    "warmup": {"scheduler": "constant", "steps": 2},
                    ("decay" if rank == 0 else "cooldown"): {
                        "scheduler": "cosine",
                        "steps": 2,
                        "scheduler_params": {"eta_min": 0.01},
                    },
                }
            )
            return cfg

        # 2. Non-opt-in tasks keep name-agnostic startup agreement (no phase-name tuple attached).
        captured_descriptors = []
        original_all_gather_object = dist.all_gather_object

        def capture_descriptor(output, obj, *a, **kw):
            if isinstance(obj, tuple) and obj and isinstance(obj[0], tuple) and obj[0][0] in ("plan", "bound"):
                captured_descriptors.append(obj)
            return original_all_gather_object(output, obj, *a, **kw)

        torch.manual_seed(99 + rank)
        plain_model = DistributedDataParallel(nn.Linear(6, 1))
        with patch.object(dist, "all_gather_object", side_effect=capture_descriptor):
            assert (
                _run(root / "plain_rename_ok", _renamed_args(), plain_model, _Task(32), max_steps=4)["final_step"] == 4
            )
        assert len(captured_descriptors) == 1
        _assert_startup_descriptor(captured_descriptors[0], expected_mode="plan")

        # 3. Opt-in tasks reject mismatched phase names across ranks even when plan_digest matches.
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            _run(
                root / "ctx_rename_fail",
                _renamed_args(),
                DistributedDataParallel(nn.Linear(6, 1)),
                _CtxTask(32),
                max_steps=4,
            )

        # 3b. Opted-in forward-only ranks disagreeing on phase_names also raise RuntimeError.
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            _run(
                root / "ctx_fwd_rename_fail",
                _renamed_args(),
                DistributedDataParallel(nn.Linear(6, 1)),
                _FwdCtxTask(32),
                max_steps=4,
            )

        # 4. Divergent opt-in status across ranks (rank 0 opts in, rank 1 does not) fails fast.
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            _run(
                root / "ctx_optin_mismatch",
                _args(rank, True),
                DistributedDataParallel(nn.Linear(6, 1)),
                _CtxTask(32) if rank == 0 else _Task(32),
                max_steps=4,
            )

        # 4b. Asymmetric opt-in mismatch (rank 0 forward-only vs rank 1 loss-only) fails in phased AND standard mode.
        for phased in (True, False):
            with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
                _run(
                    root / f"ctx_asym_{'phased' if phased else 'standard'}",
                    _args(rank, phased),
                    DistributedDataParallel(nn.Linear(6, 1)),
                    _FwdCtxTask(32) if rank == 0 else _CtxTask(32),
                    max_steps=4,
                )

        # 4c. Rank-local invalid batch_forward signature during startup preparation settles as BoundaryDispatchError.
        bad_fwd_task = _Task(32)
        if rank == 1:
            bad_fwd_task.batch_forward = lambda model, batch_data, extra_required: None
        with pytest.raises(BoundaryDispatchError, match="startup preparation failed on rank 1"):
            _run(
                root / "ctx_bad_fwd_sig",
                _args(rank, True),
                DistributedDataParallel(nn.Linear(6, 1)),
                bad_fwd_task,
                max_steps=4,
            )

        # 5. Post-restore load_state_dict flipping batch_loss ctx opt-in on one rank settles cleanly across ranks.
        class _MutatingCtxTask(_CtxTask):
            def state_dict(self):
                return {"v": 1}

            def load_state_dict(self, state):
                if rank == 1:
                    self.batch_loss = lambda out, batch_data, loss_fn: {
                        "loss": (torch.nn.functional.l1_loss(out["pred"], out["target"]), out["pred"].shape[0])
                    }

        flip_args = _args(rank, True, root / "ctx_ok" / "epoch0_step2.pt")
        flip_args.optim.phases = qt.qDict(
            {
                "warmup": {"scheduler": "constant", "steps": 2},
                "decay": {"scheduler": "cosine", "steps": 2, "scheduler_params": {"eta_min": 0.01}},
            }
        )
        with pytest.raises(BoundaryDispatchError, match="BatchContext opt-in contract changed"):
            _run(
                root / "ctx_post_restore_flip",
                flip_args,
                DistributedDataParallel(nn.Linear(6, 1)),
                _MutatingCtxTask(32),
                max_steps=4,
            )

        # 5b. Post-restore load_state_dict flipping (False, False) -> (True, False) settles as BoundaryDispatchError.
        class _MutatingPlainToFwdTask(_Task):
            def state_dict(self):
                return {"v": 1}

            def load_state_dict(self, state):
                if rank == 1:

                    def new_fwd(model, batch_data, *, ctx: BatchContext):
                        return {"pred": model(batch_data["x"]), "target": batch_data["y"]}

                    self.batch_forward = new_fwd

        with pytest.raises(BoundaryDispatchError, match="opt-in contract changed"):
            _run(
                root / "ctx_post_restore_ff_to_tf",
                flip_args,
                DistributedDataParallel(nn.Linear(6, 1)),
                _MutatingPlainToFwdTask(32),
                max_steps=4,
            )

        # 6. Real DDP eval dedup with unequal per-rank sampler batch counts (rank 0: 2 batches, rank 1: 1 batch):
        #    both agent.evaluate_loader and standalone evaluate_runner pad the shorter rank to 2 forwards,
        #    mask BatchContext coordinates to the prepared loader's total_batches, and exclude duplicates from
        #    metrics and rank-0 returned outputs.
        class _ManualBatchSampler:
            def __init__(self, batches):
                self._batches = batches

            def __iter__(self):
                return iter(self._batches)

            def __len__(self):
                return len(self._batches)

        all_x = torch.arange(30, dtype=torch.float32).reshape(5, 6) / 10.0
        all_y = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
        base_dedup_model = nn.Linear(6, 1)
        with torch.no_grad():
            base_dedup_model.weight.fill_(0.5)
            base_dedup_model.bias.fill_(0.25)
            ref_pred = base_dedup_model(all_x)
            ref_mse = torch.nn.functional.mse_loss(ref_pred, all_y).item()
        dedup_model = DistributedDataParallel(base_dedup_model)

        rank_batches = [[0, 1], [4]] if rank == 0 else [[2, 3]]
        raw_loader = DataLoader(TensorDataset(all_x, all_y), batch_sampler=_ManualBatchSampler(rank_batches))
        expected_raw_len = 2 if rank == 0 else 1
        assert len(raw_loader) == expected_raw_len

        dedup_task = _FwdCtxTask(32)
        dedup_agent = RunningAgent(
            model=dedup_model,
            task=dedup_task,
            loss_fn=None,
            config=qt.qDict(
                {
                    "device": torch.device("cpu"),
                    "distributed": True,
                    "ddp_eval_dedup": True,
                    "print_freq": 10,
                }
            ),
            device=torch.device("cpu"),
        )
        agent_eval_result = dedup_agent.evaluate_loader(raw_loader, stage=Stage.VAL)
        assert [
            (c.stage, c.batch_index, c.total_batches, c.epoch, c.global_step, c.optim_phase)
            for c in dedup_task.eval_ctxs
        ] == [
            (Stage.VAL, 0, 2, None, None, None),
            (Stage.VAL, 1, 2, None, None, None),
        ]
        if rank == 1:
            assert len(raw_loader) != dedup_task.eval_ctxs[0].total_batches
        assert agent_eval_result.models[0].stages[0].loaders[0].metrics["mse"] == pytest.approx(ref_mse, rel=1e-5)

        runner_task = _FwdCtxTask(32)
        runner_args = qt.qDict(
            {
                "device": torch.device("cpu"),
                "rank": rank,
                "distributed": True,
                "print_freq": 10,
                "runner": {"ddp_eval_dedup": True},
            }
        )
        runner_eval_result = evaluate_runner(
            model=dedup_model,
            task=runner_task,
            dataloader=raw_loader,
            args=runner_args,
            return_outputs=True,
            stage=Stage.TEST,
        )
        assert [
            (c.stage, c.batch_index, c.total_batches, c.epoch, c.global_step, c.optim_phase)
            for c in runner_task.eval_ctxs
        ] == [
            (Stage.TEST, 0, 2, None, None, None),
            (Stage.TEST, 1, 2, None, None, None),
        ]
        if rank == 0:
            assert runner_eval_result is not None
            loader_eval = runner_eval_result.models[0].stages[0].loaders[0]
            assert loader_eval.metrics["mse"] == pytest.approx(ref_mse, rel=1e-5)
            outputs = loader_eval.outputs
            assert outputs is not None
            assert outputs["pred"].shape == (5, 1)
            assert outputs["labels"].shape == (5, 1)
            order = torch.argsort(outputs["labels"].squeeze(-1))
            assert torch.allclose(outputs["pred"][order], ref_pred, atol=1e-5)
            assert torch.allclose(outputs["labels"][order], all_y, atol=1e-5)
        else:
            assert runner_eval_result is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_two_rank_train_batch_context_ddp_agreement(tmp_path):
    processes = mp.spawn(_ctx_ddp_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank BatchContext DDP test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def _ema_accum_dtype_ddp_worker(rank, directory):
    from qqtools.plugins.qpipeline.entry_utils.qema import qEMA

    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous_ema'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        torch.manual_seed(7 + rank)
        model = DistributedDataParallel(nn.Linear(6, 1))
        ema_model = qEMA(
            model.module,
            decay=0.99,
            device=torch.device("cpu"),
            accum_dtype=torch.float64 if rank == 0 else None,
        )
        args = _args(rank, phased=False)
        args.optim.ema_params = qt.qDict({"ema": True, "ema_decay": 0.99})
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            _run(root / "ema_mismatch", args, model, _Task(32), max_steps=2, ema_model=ema_model)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_two_rank_ema_accum_dtype_ddp_mismatch(tmp_path):
    processes = mp.spawn(_ema_accum_dtype_ddp_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank EMA accum_dtype DDP test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def _eval_cleanup_ddp_worker(rank, directory):
    from torch.utils.data import DataLoader, TensorDataset

    from qqtools.plugins.qpipeline.runner.eval_runner import infer_runner
    from qqtools.plugins.qpipeline.types import Stage

    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous_eval_cleanup'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        # 1. infer_runner(..., distributed=True) with args.distributed=False and ddp_eval_dedup=True
        all_x = torch.arange(30, dtype=torch.float32).reshape(5, 6) / 10.0
        all_y = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
        base_model = nn.Linear(6, 1)
        with torch.no_grad():
            base_model.weight.fill_(0.5)
            base_model.bias.fill_(0.25)
            ref_pred = base_model(all_x)
        ddp_model = DistributedDataParallel(base_model)
        ddp_model.train(True)

        rank_batches = [[0, 1], [4]] if rank == 0 else [[2, 3]]
        raw_loader = DataLoader(TensorDataset(all_x, all_y), batch_sampler=rank_batches)
        infer_args = qt.qDict(
            {
                "device": torch.device("cpu"),
                "rank": rank,
                "distributed": False,
                "render_type": "plain",
                "runner": {"ddp_eval_dedup": True},
            }
        )
        infer_task = _FwdCtxTask(samples=8)
        infer_result = infer_runner(
            model=ddp_model,
            task=infer_task,
            dataloader=raw_loader,
            args=infer_args,
            distributed=True,
        )
        assert [
            (c.stage, c.batch_index, c.total_batches, c.epoch, c.global_step, c.optim_phase)
            for c in infer_task.eval_ctxs
        ] == [
            (Stage.INFER, 0, 2, None, None, None),
            (Stage.INFER, 1, 2, None, None, None),
        ]
        assert ddp_model.training is True
        if rank == 0:
            assert infer_result is not None
            assert infer_result["pred"].shape == (5, 1)
            assert infer_result["labels"].shape == (5, 1)
            order = torch.argsort(infer_result["labels"].squeeze(-1))
            assert torch.allclose(infer_result["pred"][order], ref_pred, atol=1e-5)
            assert torch.allclose(infer_result["labels"][order], all_y, atol=1e-5)
        else:
            assert infer_result is None

        # 2. RunningAgent validates batch counts on every eval pass when ddp_eval_dedup=False
        task = TinyTask(num_samples=8)
        equal_loader = DataLoader(TensorDataset(all_x[:4], all_y[:4]), batch_size=2, shuffle=False)
        task.val_loader = equal_loader
        task.test_loader = None
        agent = RunningAgent(
            model=ddp_model,
            task=task,
            loss_fn=nn.MSELoss(),
            config=qt.qDict(
                {
                    "device": torch.device("cpu"),
                    "distributed": True,
                    "ddp_eval_dedup": False,
                    "print_freq": 10,
                }
            ),
            device=torch.device("cpu"),
        )
        first_eval = agent.evaluate()
        assert first_eval is not None

        forward_calls = 0
        original_forward = task.batch_forward

        def counting_forward(model, batch_data):
            nonlocal forward_calls
            forward_calls += 1
            return original_forward(model, batch_data)

        task.batch_forward = counting_forward
        task.val_loader = raw_loader
        with pytest.raises(RuntimeError, match="DDP evaluation loader batch-count mismatch"):
            agent.evaluate()
        assert forward_calls == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_two_rank_eval_cleanup_ddp_behaviors(tmp_path):
    processes = mp.spawn(_eval_cleanup_ddp_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank eval cleanup DDP test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def _control_and_accum_worker(rank, directory):
    from qqtools.plugins.qpipeline.entry_utils.loss import DDPMeanReducedLoss, bind_training_loss
    from qqtools.plugins.qpipeline.runner.contracts import TaskValidationContext
    from qqtools.plugins.qpipeline.runner.hooks import LoopDirective, RunnerHooks
    from qqtools.plugins.qpipeline.runner.runner_utils.best_model import BestModelTracker
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import (
        CheckpointManager,
        CheckpointPlugin,
        CheckpointPolicy,
    )
    from qqtools.plugins.qpipeline.runner.runner_utils.earlystop import EarlyStopController, EarlyStopper
    from qqtools.plugins.qpipeline.runner.runner_utils.evaluation import (
        EvaluationResult,
        LoaderEvaluation,
        ModelEvaluation,
        StageEvaluation,
    )
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode
    from qqtools.plugins.qpipeline.task.qtask import qTaskBase
    from qqtools.plugins.qpipeline.types import Stage

    root = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous_p2'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        # 1. Validation control divergence caught in pre-control settlement BEFORE CheckpointPlugin._save().
        class DivergentScoreTask(_Task):
            def post_metrics_to_value(self, result, *, stage: Stage):
                if stage is Stage.VAL:
                    return 0.2 if rank == 0 else 0.9
                return 0.5

        div_model = DistributedDataParallel(nn.Linear(6, 1))
        div_task = DivergentScoreTask(16)
        div_hooks = RunnerHooks()
        div_save_called = []

        class SpyManager(CheckpointManager):
            def save(self, *a, **kw):
                div_save_called.append(rank)
                return super().save(*a, **kw)

        div_mgr = SpyManager(str(root / "div_val"), rank=rank, distributed=True)
        div_tracker = BestModelTracker(target="val_metric", mode="min")
        div_opt = torch.optim.SGD(div_model.parameters(), lr=0.01)
        div_agent = RunningAgent(
            model=div_model,
            task=div_task,
            loss_fn=nn.MSELoss(),
            optimizer=div_opt,
            config=RunConfig(
                run_mode=RunMode.STEP, max_steps=1, eval_interval=1, distributed=True, rank=rank, device="cpu"
            ),
            device=torch.device("cpu"),
            best_model_tracker=div_tracker,
            hooks=div_hooks,
        )
        CheckpointPlugin(
            div_mgr,
            div_model,
            div_task,
            div_agent.state,
            CheckpointPolicy(99, None, False, False),
            optimizer=div_opt,
            best_model_tracker=div_tracker,
        ).register(div_hooks)
        div_hooks.freeze()
        with pytest.raises(BoundaryDispatchError, match="validation listener/scheduler dispatch diverged across ranks"):
            div_agent.run()
        assert div_save_called == []

        # 2. EarlyStopController divergence raises synchronized RuntimeError.
        es_stopper = EarlyStopper(
            patiences={"val_metric": 2}, mode={"val_metric": "min"}, min_delta={"val_metric": 0.0}
        )
        if rank == 1:
            es_stopper.counters["val_metric"] = 1
            es_stopper.extremums["val_metric"] = 0.1
        es_ctrl = EarlyStopController(es_stopper, target="val_metric")
        es_ctx = TaskValidationContext(
            epoch=0,
            global_step=1,
            evaluation=EvaluationResult(
                models=(
                    ModelEvaluation(
                        variant="standard",
                        stages=(
                            StageEvaluation(
                                stage=Stage.VAL,
                                loaders=(LoaderEvaluation(name=None, metrics={"mse": 0.5}),),
                                score=0.5,
                            ),
                        ),
                    ),
                )
            ),
            is_best=False,
            previous_best=None,
            lr=0.01,
        )
        with pytest.raises(RuntimeError, match="early-stop control diverged across ranks"):
            es_ctrl.decide(es_ctx, distributed=True)

        # 3. CheckpointManager(distributed=False) inside initialized process group executes 0 collectives.
        local_model = nn.Linear(6, 1)
        local_task = _Task(16)
        local_calls = []
        with _trace_collectives(local_calls):
            local_path = CheckpointManager(str(root / f"local_r{rank}"), rank=0, distributed=False).save(
                div_agent.state, local_model, local_task, optimizer=torch.optim.SGD(local_model.parameters(), lr=0.01)
            )
        assert Path(local_path).is_file()
        assert local_calls == []

        # 4. Fresh standard scheduler mismatch caught at setup agreement (warmup and schedule params).
        sched_args = _args(rank, phased=False)
        sched_args.optim.scheduler = "cosine"
        sched_args.optim.scheduler_params = qt.qDict({"T_max": 2})
        sched_args.optim.warmup_params = qt.qDict({"warmup_steps": 1 if rank == 0 else 2})
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            _run(root / "sched_mismatch", sched_args, DistributedDataParallel(nn.Linear(6, 1)), _Task(32), max_steps=4)

        tmax_args = _args(rank, phased=False)
        tmax_args.optim.scheduler = "cosine"
        tmax_args.optim.scheduler_params = qt.qDict({"T_max": 3 if rank == 0 else 4})
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            _run(root / "tmax_mismatch", tmax_args, DistributedDataParallel(nn.Linear(6, 1)), _Task(32), max_steps=4)

        # 5. Non-terminal LoopDirective(end_epoch=True): matching rollover succeeds, divergent fails synchronously.
        class RolloverSampler(torch.utils.data.SequentialSampler):
            def __init__(self, data_source):
                super().__init__(data_source)
                self.epochs = []

            def set_epoch(self, epoch: int) -> None:
                self.epochs.append(epoch)

        def _make_four_batch_task():
            t = _Task(16)
            ds = torch.utils.data.TensorDataset(torch.ones(4, 6), torch.zeros(4, 1))
            s = RolloverSampler(ds)
            t.train_loader = torch.utils.data.DataLoader(ds, batch_size=1, sampler=s)
            return t, s

        roll_task, roll_sampler = _make_four_batch_task()
        roll_hooks = RunnerHooks()
        roll_hooks.set_optimizer_step_end_hook(
            lambda ctx: LoopDirective(end_epoch=(ctx.epoch == 0 and ctx.global_step == 2)),
            provider_id="test.ddp_rollover",
        )
        roll_hooks.freeze()
        roll_model = DistributedDataParallel(nn.Linear(6, 1))
        roll_agent = RunningAgent(
            model=roll_model,
            task=roll_task,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.SGD(roll_model.parameters(), lr=0.01),
            config=RunConfig(
                run_mode=RunMode.EPOCH, max_epochs=2, eval_interval=99, distributed=True, rank=rank, device="cpu"
            ),
            device=torch.device("cpu"),
            hooks=roll_hooks,
        )
        roll_agent.run()
        assert roll_agent.state.epoch == 2
        assert roll_agent.state.global_step == 6
        assert roll_sampler.epochs == [0, 1]

        div_roll_task, _ = _make_four_batch_task()
        div_roll_hooks = RunnerHooks()
        div_roll_hooks.set_optimizer_step_end_hook(
            lambda ctx: LoopDirective(end_epoch=(rank == 0 and ctx.global_step == 2)),
            provider_id="test.ddp_rollover_div",
        )
        div_roll_hooks.freeze()
        div_roll_model = DistributedDataParallel(nn.Linear(6, 1))
        div_roll_agent = RunningAgent(
            model=div_roll_model,
            task=div_roll_task,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.SGD(div_roll_model.parameters(), lr=0.01),
            config=RunConfig(
                run_mode=RunMode.EPOCH, max_epochs=2, eval_interval=99, distributed=True, rank=rank, device="cpu"
            ),
            device=torch.device("cpu"),
            hooks=div_roll_hooks,
        )
        with pytest.raises(BoundaryDispatchError, match="optimizer_step_end hook dispatch diverged across ranks"):
            div_roll_agent.run()

        # 6. DDP accum_grad > 1 exact gradient math against single-process global-sample reference.
        class VariableBatchTask(qTaskBase):
            def __init__(self, batches):
                super().__init__()
                self.train_loader = batches
                self.val_loader = None
                self.test_loader = None

            def batch_forward(self, model, batch_data):
                x, _ = batch_data
                return {"pred": model(x)}

            def batch_metric(self, out, batch_data):
                return {}

            def batch_loss(self, out, batch_data, loss_fn):
                x, y = batch_data
                return {"loss": (loss_fn(out["pred"], y), x.shape[0])}

            def post_metrics_to_value(self, result, *, stage: Stage):
                return 0.0

        raw_ddp_loss = DDPMeanReducedLoss(nn.MSELoss(reduction="sum"))
        sample = torch.ones(2, 3)
        bound_dict = bind_training_loss({"a": raw_ddp_loss}, distributed=True)
        assert bound_dict["a"](sample, torch.zeros_like(sample)).item() == 1.0
        assert raw_ddp_loss.local_mean is False

        scenarios = [
            ("unequal_windows", [1, 2], [3, 4], 2),
            ("equal_sum_skewed", [1, 3], [3, 1], 2),
            ("tail_flush", [2, 1, 3, 2], [1, 4, 2, 1], 3),
        ]
        for sc_idx, (sc_name, r0_counts, r1_counts, accum_grad) in enumerate(scenarios):
            gen = torch.Generator().manual_seed(1000 + sc_idx)
            r0_batches = [(torch.randn(n, 4, generator=gen), torch.randn(n, 1, generator=gen)) for n in r0_counts]
            r1_batches = [(torch.randn(n, 4, generator=gen), torch.randn(n, 1, generator=gen)) for n in r1_counts]
            local_batches = r0_batches if rank == 0 else r1_batches

            torch.manual_seed(500 + sc_idx)
            ref_model = nn.Linear(4, 1)
            ref_opt = torch.optim.SGD(ref_model.parameters(), lr=0.1)
            for start in range(0, len(r0_counts), accum_grad):
                xs = [b[0] for b in r0_batches[start : start + accum_grad]] + [
                    b[0] for b in r1_batches[start : start + accum_grad]
                ]
                ys = [b[1] for b in r0_batches[start : start + accum_grad]] + [
                    b[1] for b in r1_batches[start : start + accum_grad]
                ]
                ref_opt.zero_grad()
                nn.MSELoss(reduction="mean")(ref_model(torch.cat(xs, dim=0)), torch.cat(ys, dim=0)).backward()
                ref_opt.step()

            for loss_label, loss_obj in (
                ("plain_mse", nn.MSELoss(reduction="mean")),
                ("ddp_mean_reduced", DDPMeanReducedLoss(nn.MSELoss(reduction="sum"))),
            ):
                torch.manual_seed(500 + sc_idx)
                ddp_model = DistributedDataParallel(nn.Linear(4, 1))
                ddp_opt = torch.optim.SGD(ddp_model.parameters(), lr=0.1)
                ddp_agent = RunningAgent(
                    model=ddp_model,
                    task=VariableBatchTask(local_batches),
                    loss_fn=loss_obj,
                    optimizer=ddp_opt,
                    config=RunConfig(
                        run_mode=RunMode.EPOCH,
                        max_epochs=1,
                        eval_interval=99,
                        accum_grad=accum_grad,
                        distributed=True,
                        rank=rank,
                        device="cpu",
                    ),
                    device=torch.device("cpu"),
                )
                ddp_agent.run()
                for ref_p, ddp_p in zip(ref_model.parameters(), ddp_model.module.parameters()):
                    torch.testing.assert_close(ddp_p, ref_p, rtol=1e-5, atol=1e-6, msg=f"{sc_name}:{loss_label}")

        # 7. Zero local count on rank 0 (positive global count) succeeds; zero global count raises on both ranks.
        gen_z = torch.Generator().manual_seed(9001)
        r1_only = [(torch.randn(2, 4, generator=gen_z), torch.randn(2, 1, generator=gen_z))] * 2
        r0_zero = [(torch.zeros(0, 4), torch.zeros(0, 1))] * 2
        torch.manual_seed(700)
        z_ref = nn.Linear(4, 1)
        z_ref_opt = torch.optim.SGD(z_ref.parameters(), lr=0.1)
        z_ref_opt.zero_grad()
        nn.MSELoss(reduction="mean")(
            z_ref(torch.cat([b[0] for b in r1_only], dim=0)),
            torch.cat([b[1] for b in r1_only], dim=0),
        ).backward()
        z_ref_opt.step()

        torch.manual_seed(700)
        z_ddp = DistributedDataParallel(nn.Linear(4, 1))
        z_agent = RunningAgent(
            model=z_ddp,
            task=VariableBatchTask(r0_zero if rank == 0 else r1_only),
            loss_fn=DDPMeanReducedLoss(nn.MSELoss(reduction="sum")),
            optimizer=torch.optim.SGD(z_ddp.parameters(), lr=0.1),
            config=RunConfig(
                run_mode=RunMode.EPOCH,
                max_epochs=1,
                eval_interval=99,
                accum_grad=2,
                distributed=True,
                rank=rank,
                device="cpu",
            ),
            device=torch.device("cpu"),
        )
        z_agent.run()
        for ref_p, ddp_p in zip(z_ref.parameters(), z_ddp.module.parameters()):
            torch.testing.assert_close(ddp_p, ref_p, rtol=1e-5, atol=1e-6)

        torch.manual_seed(701)
        zg_ddp = DistributedDataParallel(nn.Linear(4, 1))
        zg_agent = RunningAgent(
            model=zg_ddp,
            task=VariableBatchTask(r0_zero),
            loss_fn=DDPMeanReducedLoss(nn.MSELoss(reduction="sum")),
            optimizer=torch.optim.SGD(zg_ddp.parameters(), lr=0.1),
            config=RunConfig(
                run_mode=RunMode.EPOCH,
                max_epochs=1,
                eval_interval=99,
                accum_grad=2,
                distributed=True,
                rank=rank,
                device="cpu",
            ),
            device=torch.device("cpu"),
        )
        with pytest.raises(ValueError, match="positive sample count|finite non-negative sample count"):
            zg_agent.run()

        # 8. Negative, NaN, and +Inf local counts are rejected synchronously even if other rank has positive count.
        class CustomCountTask(VariableBatchTask):
            def __init__(self, batches, bad_count):
                super().__init__(batches)
                self._bad_count = bad_count

            def batch_loss(self, out, batch_data, loss_fn):
                x, y = batch_data
                return {"loss": (loss_fn(out["pred"], y), self._bad_count if rank == 0 else x.shape[0])}

        for bad_count in (-1.0, float("nan"), float("inf")):
            torch.manual_seed(702)
            bad_ddp = DistributedDataParallel(nn.Linear(4, 1))
            before_w = bad_ddp.module.weight.detach().clone()
            bad_agent = RunningAgent(
                model=bad_ddp,
                task=CustomCountTask(r1_only, bad_count),
                loss_fn=nn.MSELoss(reduction="mean"),
                optimizer=torch.optim.SGD(bad_ddp.parameters(), lr=0.1),
                config=RunConfig(
                    run_mode=RunMode.EPOCH,
                    max_epochs=1,
                    eval_interval=99,
                    accum_grad=2,
                    distributed=True,
                    rank=rank,
                    device="cpu",
                ),
                device=torch.device("cpu"),
            )
            with pytest.raises(ValueError, match="finite non-negative sample count"):
                bad_agent.run()
            torch.testing.assert_close(bad_ddp.module.weight.detach(), before_w, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_two_rank_control_agreement_and_accum_grad(tmp_path):
    processes = mp.spawn(_control_and_accum_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Two-rank control/accum DDP test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def _stage_dsl_epoch_suffix_worker(rank: int, root_str: str) -> None:
    root = Path(root_str)
    dist.init_process_group(
        "gloo",
        init_method=(root / "stage_dsl_gloo").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import (
            OptimSession,
            verify_ddp_startup_agreement,
        )
        from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode

        # Tiny 4-batch loader with accum_grad=1 => steps_per_epoch=4.
        # Both ranks pass uses_epoch_suffix=True (e.g. from runner interval).
        # Rank 0 uses a stage-internal epoch suffix ("0.5epoch" == 2 steps),
        # while Rank 1 uses the equivalent literal integer (2 steps).
        # The compiled plans have identical plan_digest, yet independent
        # uses_phase_epoch_suffix MUST trigger DDP startup_descriptor mismatch.
        stage_sched = "warmup(0.5epoch) -> cosine(2)" if rank == 0 else "warmup(2) -> cosine(2)"
        args = qt.qDict(
            {
                "optim": {
                    "optimizer": "adamw",
                    "optimizer_params": {"lr": 1e-2},
                    "scheduler": None,
                    "phases": {"s1": {"scheduler": stage_sched}},
                }
            }
        )
        task = type("DummyTask", (), {"train_loader": [0, 1, 2, 3]})()
        model = nn.Linear(4, 1)
        cfg = RunConfig(
            run_mode=RunMode.STEP,
            max_steps=4,
            eval_interval=1,
            accum_grad=1,
            distributed=True,
            rank=rank,
            device="cpu",
        )
        setup = OptimSession(args)
        desc = setup.startup_descriptor(
            config=cfg,
            task=task,
            model=model,
            restore_path=None,
            save_interval=1,
            completion_save=False,
            uses_epoch_suffix=True,
            inferred_steps=False,
        )
        assert setup.plan is not None
        assert desc[0][0] == "plan"
        assert desc[0][3] is (rank == 0)
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            verify_ddp_startup_agreement(desc, distributed=True)

        # Compact stage-DSL vs equivalent flat config MUST agree on BatchContext leaf phase names.
        compact_args = qt.qDict(
            {
                "optim": {
                    "optimizer": "adamw",
                    "optimizer_params": {"lr": 1e-2},
                    "scheduler": None,
                    "phases": {
                        "s1": {"scheduler": "warmup(1) -> stable() -> cosine(1)"},
                    },
                }
            }
        )
        flat_args = qt.qDict(
            {
                "optim": {
                    "optimizer": "adamw",
                    "optimizer_params": {"lr": 1e-2},
                    "scheduler": None,
                    "phases": {
                        "s1_0_warmup": {"steps": 1, "scheduler": "linear", "scheduler_params": {"start_factor": 0.0}},
                        "s1_1_stable": {"steps": 2, "scheduler": "constant"},
                        "s1_2_cosine": {"steps": 1, "scheduler": "cosine", "scheduler_params": {"eta_min": 0.0}},
                    },
                }
            }
        )
        agree_setup = OptimSession(compact_args if rank == 0 else flat_args)
        agree_desc = agree_setup.startup_descriptor(
            config=cfg,
            task=task,
            model=model,
            restore_path=None,
            save_interval=1,
            completion_save=False,
            uses_epoch_suffix=False,
            inferred_steps=False,
        )
        phase_names = tuple(p.name for p in agree_setup.plan.phases)
        verify_ddp_startup_agreement(agree_desc, distributed=True, batch_ctx_agreement=((True, True), phase_names))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_stage_dsl_epoch_suffix_and_batch_ctx_ddp_agreement(tmp_path):
    processes = mp.spawn(_stage_dsl_epoch_suffix_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Stage DSL DDP agreement test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def _injected_scheduler_settlement_and_digest_worker(rank: int, root_str: str) -> None:
    from qqtools.plugins.qpipeline.entry_utils.scheduler import PlanScheduler, prepare_scheduler
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession, verify_ddp_startup_agreement
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode

    root = Path(root_str)
    dist.init_process_group(
        "gloo",
        init_method=(root / "injected_sched_gloo").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        # 1. Divergent 3-line PlanScheduler (step_size=1 vs step_size=2) is adopted into "plan" and
        #    caught by startup_descriptor agreement.
        model_div = nn.Linear(6, 1)
        opt_div = torch.optim.SGD(model_div.parameters(), lr=0.1)
        sched_args = _args(rank, phased=False)
        sched_args.optim.scheduler = "step"
        sched_args.optim.scheduler_params = qt.qDict({"step_size": 1 if rank == 0 else 2, "gamma": 0.5})
        sched_args.runner = qt.qDict({"run_mode": "step", "max_steps": 4})
        sched_div = prepare_scheduler(sched_args, opt_div, batches_per_epoch=4)
        assert isinstance(sched_div, PlanScheduler)

        injected_session = OptimSession(sched_args, optimizer=opt_div, scheduler=sched_div)
        injected_session.resolve_intervals(_Task(8), "step", 1, 1, None)
        assert injected_session.runtime_kind == "plan"
        cfg = RunConfig(
            run_mode=RunMode.STEP,
            max_steps=4,
            eval_interval=1,
            accum_grad=1,
            distributed=True,
            rank=rank,
            device="cpu",
        )
        desc = injected_session.startup_descriptor(
            config=cfg,
            task=_Task(8),
            model=model_div,
            restore_path=None,
            save_interval=1,
            completion_save=False,
            uses_epoch_suffix=False,
            inferred_steps=False,
        )
        with pytest.raises(RuntimeError, match="startup_descriptor mismatch"):
            verify_ddp_startup_agreement(desc, distributed=True)

        # 2. Rank-local exception raised inside a bound optimizer_step scheduler
        #    settles cleanly across both ranks via 1-int all_reduce without hanging.
        class _RankLocalFailScheduler:
            step_on = "optimizer_step"

            def __init__(self, optimizer: torch.optim.Optimizer, should_fail: bool) -> None:
                self.optimizer = optimizer
                self._should_fail = should_fail

            def step(self) -> None:
                if self._should_fail:
                    raise RuntimeError("rank-local scheduler boom")

            def state_dict(self) -> dict[str, object]:
                return {}

            def load_state_dict(self, state: dict[str, object]) -> None:
                del state

            def get_last_lr(self) -> list[float]:
                return [float(g["lr"]) for g in self.optimizer.param_groups]

        torch.manual_seed(7 + rank)
        ddp_model = DistributedDataParallel(nn.Linear(6, 1))
        opt_fail = torch.optim.SGD(ddp_model.parameters(), lr=0.05)
        sched_fail = _RankLocalFailScheduler(opt_fail, should_fail=(rank == 1))
        run_args = _args(rank, phased=False)
        expected_msg = "rank-local scheduler boom" if rank == 1 else "DDP bound scheduler step failed on another rank"
        with pytest.raises(RuntimeError, match=expected_msg):
            _run(
                root / "sched_fail_settle",
                run_args,
                ddp_model,
                _Task(8),
                max_steps=2,
                optimizer=opt_fail,
                scheduler=sched_fail,
                scheduler_step_on="optimizer_step",
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU/Gloo integration")
def test_two_rank_injected_scheduler_settlement_and_plan_digest_mismatch(tmp_path):
    processes = mp.spawn(
        _injected_scheduler_settlement_and_digest_worker,
        args=(str(tmp_path),),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + 60
    try:
        while not processes.join(timeout=1):
            assert time.monotonic() < deadline, "Injected scheduler DDP test exceeded its deadline"
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)
