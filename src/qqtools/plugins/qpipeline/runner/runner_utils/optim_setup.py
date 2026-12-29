"""Runner-side optimization composition and distributed startup agreement."""

import copy
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch import nn

from qqtools.torch.nn import DoNothing

from ...entry_utils.optimizer import prepare_optimizer
from ...entry_utils.phased_optim import OptimPhaseController, OptimPhasePlan, ParamGroupLayout, compile_optim_phase_plan
from ...entry_utils.scheduler import SCHEDULER_STEP_ON_VALID_END, prepare_scheduler, qWarmupScheduler
from ...qlogger import qLogger
from ...task.qtask import qTaskBase
from ..contracts import TaskValidationContext
from .epoch_suffix import standardize_epoch_suffixes
from .types import RunConfig, RunMode, RunningState


class OptimUpdates(Protocol):
    @property
    def optimizer(self) -> torch.optim.Optimizer: ...
    def zero_grad(self) -> None: ...
    def step(self) -> Any: ...
    def current_lr(self) -> float: ...

    after_update: Callable[[], None] | None


class StandardOptimRuntime:
    def __init__(self, optimizer: torch.optim.Optimizer, scheduler: qWarmupScheduler | None) -> None:
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.zero_grad = optimizer.zero_grad
        self.step = optimizer.step
        self.after_update = scheduler.step_after_optimizer_update if scheduler is not None else None

    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


def unwrap_logical_model(model: nn.Module) -> nn.Module:
    try:
        from torch._dynamo.eval_frame import OptimizedModule
    except ImportError:
        OptimizedModule = None

    while True:
        if isinstance(model, nn.parallel.DistributedDataParallel):
            model = model.module
        elif OptimizedModule is not None and isinstance(model, OptimizedModule):
            model = model._orig_mod
        else:
            return model


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def validate_checkpoint_restore(ckp_file: str | Path | None, save_dir: str | Path | None, resume_mode: str) -> None:
    if ckp_file is None:
        if resume_mode == "fork":
            raise FileNotFoundError("Fork requires an existing ckp_file: None")
        return
    is_valid_file = isinstance(ckp_file, (str, Path)) and bool(str(ckp_file)) and Path(ckp_file).is_file()
    if not is_valid_file:
        if resume_mode == "fork":
            raise FileNotFoundError(f"Fork requires an existing ckp_file: {ckp_file}")
        raise FileNotFoundError(f"Checkpoint file not found: {ckp_file!r}")
    if resume_mode == "fork":
        if not save_dir or not isinstance(save_dir, (str, Path)):
            raise ValueError("Fork requires a valid save_dir")
        if Path(ckp_file).resolve().parent == Path(save_dir).resolve():
            raise ValueError("Fork requires a different save directory from the parent checkpoint")


def _has_phase_epoch_suffix(optim: Mapping[str, Any]) -> bool:
    scheduler = optim.get("scheduler")
    if isinstance(scheduler, str) and "->" in scheduler:
        return bool(re.search(r"[0-9]epoch\b", scheduler, re.I))
    return any(
        isinstance(value, str) and value.lower().endswith("epoch")
        for phase in optim["phases"].values()
        for value in (phase.get("steps"), phase.get("until"))
    )


def leftover_root_warning(optim: Mapping[str, Any]) -> str | None:
    warmup = optim.get("warmup_params") or {}
    if optim.get("scheduler_params") or warmup.get("warmup_steps") or warmup.get("warmup_epochs"):
        return "Phased optimization ignores root optim.scheduler_params and optim.warmup_params."
    return None


@dataclass
class OptimSetup:
    args: Any
    optimizer: torch.optim.Optimizer | None = None
    scheduler: qWarmupScheduler | torch.optim.lr_scheduler.LRScheduler | None = None
    resolved_args: Any = None
    plan: OptimPhasePlan | None = None
    groups: ParamGroupLayout | None = None
    restore_requested: bool = False
    restore_effective: bool = False
    scheduler_target: str = "val_metric"

    @property
    def phased(self) -> bool:
        optim = _field(self.args, "optim")
        scheduler = _field(optim, "scheduler")
        return _field(optim, "phases") is not None or (isinstance(scheduler, str) and "->" in scheduler)

    def resolve_intervals(
        self,
        task: qTaskBase,
        run_mode: RunMode | str,
        eval_interval: int | str | None,
        save_interval: int | str | None,
        accum_grad: int | None,
    ) -> tuple[int | None, int | None, list[str]]:
        optim = _field(self.args, "optim")
        scheduler = _field(optim, "scheduler")
        if _field(optim, "phases") is not None and isinstance(scheduler, str) and "->" in scheduler:
            raise ValueError("Combining optim.scheduler with -> and optim.phases is unsupported")
        if self.phased:
            if self.optimizer is not None or self.scheduler is not None:
                raise ValueError("Phased optimization cannot use a pre-built optimizer or scheduler")
        else:
            if self.scheduler is not None and self.optimizer is None:
                raise ValueError(
                    "Cannot pass scheduler without optimizer. A scheduler must be bound to the optimizer it was created with."
                )
            self.resolved_args = copy.deepcopy(self.args)
            self.scheduler_target = _field(_field(optim, "scheduler_params"), "target") or "val_metric"
        return standardize_epoch_suffixes(
            args=self.resolved_args,
            task=task,
            run_mode=run_mode,
            eval_interval=eval_interval,
            save_interval=save_interval,
            accum_grad=accum_grad,
            distributed=False,
        )

    def commit_suffixes(self) -> None:
        if self.resolved_args is None:
            return
        original = _field(self.args, "optim")
        resolved = _field(self.resolved_args, "optim")
        fields = {"scheduler_params": ("T_max", "step_size", "T_0", "milestones"), "warmup_params": ("warmup_steps",)}
        for section, keys in fields.items():
            target, source = _field(original, section), _field(resolved, section)
            if source is None:
                continue
            for key in keys:
                before, after = _field(target, key), _field(source, key)
                if isinstance(before, (str, list, tuple)) and before != after:
                    if isinstance(target, dict):
                        target[key] = after
                    else:
                        setattr(target, key, after)
        self.resolved_args = None

    def startup_descriptor(
        self,
        *,
        config: RunConfig,
        task: qTaskBase,
        model: nn.Module,
        restore_path: str | None,
        save_interval: int,
        completion_save: bool,
        uses_epoch_suffix: bool,
        inferred_steps: bool,
        resume_mode: str = "resume",
        early_stop_enabled: bool = True,
    ) -> tuple[Any, ...]:
        self.restore_requested = restore_path is not None
        self.restore_effective = self.restore_requested
        phased = self.phased
        length = len(task.train_loader) if phased or uses_epoch_suffix or inferred_steps else None
        accumulation = config.accum_grad or 1
        if phased:
            if length is None or length <= 0:
                raise ValueError("Phased optimization requires a non-empty train_loader")
            steps_per_epoch = math.ceil(length / accumulation)
            limits = []
            if config.max_steps is not None:
                limits.append(config.max_steps)
            if config.max_epochs is not None:
                limits.append(config.max_epochs * steps_per_epoch)
            optim = _field(self.args, "optim")
            mapping = optim.to_dict() if callable(getattr(optim, "to_dict", None)) else optim
            try:
                self.plan = compile_optim_phase_plan(
                    mapping, effective_budget=min(limits), steps_per_epoch=steps_per_epoch
                )
            except ValueError as error:
                if mapping.get("phases") is not None:
                    raise
                raise ValueError(f"Invalid or unsupported optim.scheduler pipeline: {error}") from error
            uses_epoch_suffix = uses_epoch_suffix or _has_phase_epoch_suffix(mapping)
            if config.use_ema != (self.plan.phases[0].ema_decay is not None):
                raise ValueError("EMA model presence must match optim.ema_params.ema")
            self.groups = ParamGroupLayout.from_model(unwrap_logical_model(model), optim_model=model)
        return (
            "phased" if phased else "standard",
            self.restore_requested,
            self.restore_effective,
            resume_mode,
            config.run_mode.value,
            config.max_steps,
            config.max_epochs,
            accumulation,
            uses_epoch_suffix,
            length,
            config.eval_interval,
            save_interval,
            config.completion_eval,
            completion_save,
            config.use_ema,
            early_stop_enabled,
            self.plan.plan_digest if self.plan else None,
            self.groups.param_group_names_hash if self.groups else None,
        )

    def build_standard(self, model: nn.Module, logger: qLogger) -> tuple[torch.optim.Optimizer, qWarmupScheduler]:
        optimizer = self.optimizer
        if optimizer is None:
            optimizer = prepare_optimizer(self.args, model, logger=logger)
        scheduler = self.scheduler
        if isinstance(scheduler, qWarmupScheduler):
            return optimizer, scheduler
        if scheduler is None:
            if _field(_field(self.args, "optim"), "scheduler"):
                return optimizer, prepare_scheduler(self.args, optimizer)
            logger.info("[Scheduler] Learning rate scheduler is disabled")
            scheduler = DoNothing()
        return optimizer, qWarmupScheduler(
            optimizer=optimizer, warmup_steps=0, warmup_factor=1.0, main_scheduler=scheduler
        )


def _verify_agreement(name: str, descriptor: tuple[Any, ...], distributed: bool) -> None:
    if distributed and dist.is_available() and dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, descriptor)
        if any(item != gathered[0] for item in gathered[1:]):
            details = "; ".join(f"rank {i}: {item!r}" for i, item in enumerate(gathered))
            raise RuntimeError(f"DDP {name} mismatch across ranks: {details}")


def verify_ddp_fork_env_agreement(args, distributed: bool) -> None:
    mode = (args.get("runner") or {}).get("resume_mode", "resume")
    parent = str(Path(args.ckp_file).resolve()) if mode == "fork" else None
    directory = str(Path(args.log_dir).resolve()) if mode == "fork" else None
    _verify_agreement("fork environment", (mode, parent, directory), distributed)


def verify_ddp_startup_agreement(
    descriptor: tuple[Any, ...], distributed: bool, *, fork_parent_path=None, use_profiler=False
) -> None:
    if fork_parent_path is not None or use_profiler:
        descriptor = (descriptor, fork_parent_path, use_profiler)
    _verify_agreement("startup_descriptor", descriptor, distributed)


def verify_ddp_standard_restore_agreement(resume_mode, state, best_model_state, distributed) -> None:
    progress = (resume_mode, state.epoch, state.global_step, state.batch_idx_in_epoch, best_model_state)
    _verify_agreement("standard_restore", progress, distributed)


def verify_ddp_restore_agreement(
    setup: OptimSetup,
    state: RunningState,
    controller: OptimPhaseController,
    saved_plan_digest: str | None,
    distributed: bool,
    best_model_state: Mapping[str, Any] | None = None,
    resume_mode: str = "resume",
) -> None:
    plan, groups = setup.plan, setup.groups
    if plan is None or groups is None:
        raise ValueError("Phased restore requires a plan and parameter groups")
    descriptor = (
        resume_mode if setup.restore_requested else "fresh",
        saved_plan_digest,
        plan.plan_digest,
        state.epoch,
        state.global_step,
        state.batch_idx_in_epoch,
        controller.phase_index,
        plan.phases[controller.phase_index].optimizer,
        plan.action_at(state.global_step),
        controller.current_lr(),
        groups.param_group_names_hash,
    )
    _verify_agreement("restore_descriptor", (descriptor, best_model_state), distributed)


def build_validation_scheduler_step(
    runtime: StandardOptimRuntime | OptimPhaseController,
    scheduler_target: str,
    logger: qLogger,
) -> Callable[[TaskValidationContext], None] | None:
    if isinstance(runtime, OptimPhaseController):
        return None
    effective_scheduler = runtime.scheduler

    def _step_validation_scheduler(context: TaskValidationContext) -> None:
        if effective_scheduler is None or effective_scheduler.step_on != SCHEDULER_STEP_ON_VALID_END:
            return
        metric = context.evaluation.target_value(scheduler_target)
        if metric is None:
            logger.debug(
                "Plateau scheduler skipped: target=%r default=skip_metric_step epoch=%s step=%s.",
                scheduler_target,
                context.epoch,
                context.global_step,
            )
            return
        effective_scheduler.step_main(metrics=metric)

    return _step_validation_scheduler


def validate_phased_restore(
    checkpoint: Mapping[str, Any],
    *,
    total_batches: int,
    accum_grad: int,
    ema_enabled: bool,
    max_epochs: int | None = None,
    max_steps: int | None = None,
    plan_budget: int | None = None,
) -> int:
    if "optim_phase_state" not in checkpoint:
        raise ValueError("Cannot restore a standard checkpoint in phased optimization mode.")
    if "scheduler_state_dict" not in checkpoint or checkpoint["scheduler_state_dict"] is not None:
        raise ValueError("Phased checkpoints require scheduler_state_dict=None")
    if checkpoint.get("optimizer_state_dict") is None:
        raise ValueError("Missing optimizer_state_dict in phased checkpoint")
    if ema_enabled and checkpoint.get("ema_state_dict") is None:
        raise ValueError("EMA is enabled but checkpoint does not contain ema_state_dict")
    for key in ("model_state_dict", "state", "optim_phase_state"):
        if not isinstance(checkpoint.get(key), Mapping):
            raise ValueError(f"Checkpoint {key} must be a mapping")
    state = checkpoint["state"]
    step = checkpoint.get("global_step")
    steps = (step, state.get("global_step"), checkpoint["optim_phase_state"].get("completed_steps"))
    if any(type(s) is not int or s < 0 or s != step for s in steps):
        raise ValueError(
            "Checkpoint global_step, state.global_step and completed_steps must match as non-negative integers"
        )
    epoch = state.get("epoch")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Checkpoint state.epoch must be a non-negative integer")
    cursor = state.get("batch_idx_in_epoch")
    if type(cursor) is not int or not 0 <= cursor <= total_batches or (cursor != total_batches and cursor % accum_grad):
        raise ValueError(f"Checkpoint batch_idx_in_epoch={cursor!r} is not on an accumulation boundary")
    if max_epochs is not None and plan_budget is not None:
        epoch, cursor = (epoch + 1, 0) if cursor == total_batches else (epoch, cursor)
        if epoch < max_epochs:
            steps_per_epoch = math.ceil(total_batches / accum_grad)
            remaining = math.ceil((total_batches - cursor) / accum_grad) + (max_epochs - epoch - 1) * steps_per_epoch
            projected = step + remaining
            if max_steps is not None:
                projected = min(projected, max_steps)
            if projected > plan_budget:
                raise ValueError("Restored epoch progress requires more updates than optim.phases budget")
    return step
