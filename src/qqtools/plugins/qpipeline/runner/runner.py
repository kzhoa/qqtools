"""
Unified Training Runner

Config
State
Agent
Special Features
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader

import qqtools as qt
from qqtools.torch.optim import HybridMuon

from ..entry_utils.no_decay import compute_optimizer_param_group_names_hash, unwrap_logical_model
from ..entry_utils.optimizer import log_hybrid_partition_summary
from ..entry_utils.phased_optim import (
    OptimPhaseController,
    OptimPhasePlan,
    format_plan_summary,
    validate_phase_checkpoint_state,
)
from ..entry_utils.qema import qEMA
from ..entry_utils.scheduler import qWarmupScheduler
from ..entry_utils.type_qconfig import CheckpointConfig, EarlyStopConfig, qConfig
from ..qlogger import ConsoleLogger, qLogger
from ..task.qtask import TASK_LIFECYCLE_HOOKS, qTaskBase
from ..types import Stage
from .agent import NaNDetectedError, RunningAgent
from .contracts import EventListenerBindings, ObserverBindings, dispatch_protected_boundary, normalize_comparable
from .hooks import RunnerHooks
from .observation_plugins import (
    ObservationContext,
    ObservationPluginFactory,
    install_observation_plugins,
    validate_observation_plugin_factories,
)
from .runner_utils.best_model import BestModelTracker
from .runner_utils.ckp_manager import CheckpointManager, CheckpointPlugin, CheckpointPolicy
from .runner_utils.common import _getattr_or_default, _is_periodic_trigger, move_batch_to_device
from .runner_utils.earlystop import EarlyStopController, EarlyStopper
from .runner_utils.eval_formatter import EvalSummaryObserver
from .runner_utils.evaluation import EvaluationResult
from .runner_utils.hook_binding import BatchContextUsage, resolve_batch_context_usage
from .runner_utils.metrics_jsonl import MetricsJsonlLogger, MetricsJsonlObserver
from .runner_utils.optim_setup import (
    OptimSetup,
    StandardHybridExpectation,
    StandardOptimRuntime,
    build_standard_optimizer_descriptor,
    build_standard_restore_scheduler_descriptor,
    build_validation_scheduler_step,
    leftover_root_warning,
    validate_checkpoint_restore,
    validate_phased_restore,
    verify_ddp_restore_agreement,
    verify_ddp_standard_restore_agreement,
    verify_ddp_standard_scheduler_agreement,
    verify_ddp_startup_agreement,
)
from .runner_utils.progress import ProgressTracker
from .runner_utils.types import RunConfig, RunMode, RunningState, TerminalEvent, TerminalReason, TrainRunnerResult

__all__ = ["train_runner", "MetricsJsonlObserver"]

TerminalCause = Literal[
    "normal_finish",
    "early_stop",
    "user_interrupt",
    "exception",
    "nan_detected",
    "logger_failure",
]


def _qconfig_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_oom_exception(exception: BaseException) -> bool:
    if isinstance(exception, torch.cuda.OutOfMemoryError):
        return True

    exception_message = str(exception).lower()
    oom_markers = (
        "out of memory",
        "cuda out of memory",
        "mps backend out of memory",
    )
    return any(marker in exception_message for marker in oom_markers)


def _build_terminal_event(
    *,
    status: Literal["finished", "stopped", "failed"],
    reason: TerminalReason,
    epoch: int,
    step: int,
    exception: Optional[BaseException] = None,
) -> TerminalEvent:
    terminal_event: TerminalEvent = {
        "status": status,
        "reason": reason,
        "text": f"Training {status}: reason={reason}",
        "epoch": epoch,
        "step": step,
    }
    if exception is not None:
        terminal_event["exception_type"] = type(exception).__name__
    return terminal_event


def _build_terminal_event_for_cause(
    *,
    terminal_cause: TerminalCause,
    state: RunningState,
    run_config: RunConfig,
    exception: Optional[BaseException] = None,
) -> TerminalEvent:
    if terminal_cause == "user_interrupt":
        return _build_terminal_event(
            status="stopped",
            reason="user_interrupt",
            epoch=state.epoch,
            step=state.global_step,
        )

    if terminal_cause == "exception":
        if exception is None:
            raise ValueError("exception must be provided when terminal_cause='exception'")
        return _build_terminal_event(
            status="failed",
            reason="oom" if _is_oom_exception(exception) else "exception",
            epoch=state.epoch,
            step=state.global_step,
            exception=exception,
        )

    if terminal_cause == "nan_detected":
        return _build_terminal_event(
            status="failed",
            reason="nan_detected",
            epoch=state.epoch,
            step=state.global_step,
        )

    if terminal_cause == "logger_failure":
        return _build_terminal_event(
            status="failed",
            reason="logger_failure",
            epoch=state.epoch,
            step=state.global_step,
            exception=exception,
        )

    if terminal_cause == "early_stop":
        return _build_terminal_event(
            status="finished",
            reason="early_stop",
            epoch=state.epoch,
            step=state.global_step,
        )

    if terminal_cause == "normal_finish":
        if run_config.max_steps is not None and state.global_step >= run_config.max_steps:
            return _build_terminal_event(
                status="finished",
                reason="max_steps",
                epoch=state.epoch,
                step=state.global_step,
            )

        if run_config.max_epochs is not None and state.epoch >= run_config.max_epochs:
            return _build_terminal_event(
                status="finished",
                reason="max_epochs",
                epoch=state.epoch,
                step=state.global_step,
            )

    raise RuntimeError(
        "Unable to classify training terminal state "
        f"(epoch={state.epoch}, step={state.global_step}, terminal_cause={terminal_cause}, "
        f"max_steps={run_config.max_steps}, max_epochs={run_config.max_epochs})."
    )


def _emit_terminal_event(
    logger: qLogger,
    terminal_event: TerminalEvent,
) -> None:
    log_method = logger.error if terminal_event["status"] == "failed" else logger.info
    log_kwargs: Dict[str, Any] = {"extra": {"terminal_event": terminal_event}}
    log_method(terminal_event["text"], **log_kwargs)


def _finalize_profiler(logger, profiler) -> None:
    if profiler is not None:
        profiler.stop()
        if isinstance(profiler, profile):
            logger.info("Profiler results:")
            logger.info(profiler.key_averages().table(sort_by="cuda_time_total", row_limit=10))


def _finalize_progress(logger, progress_tracker) -> None:
    try:
        if progress_tracker is not None:
            progress_tracker.on_run_end()
    except Exception as progress_cleanup_error:
        logger.debug(
            "ProgressTracker cleanup failed: %s",
            progress_cleanup_error,
            exc_info=True,
        )


def _close_runner_logger(logger: qLogger, owns_logger: bool) -> None:
    if owns_logger:
        logger.close()
        logging.shutdown()


def _normalize_training_cursor(state: RunningState, total_batches: int) -> None:
    """Interpret consumed-batch progress before starting a restored training session."""
    cursor = state.batch_idx_in_epoch
    if isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor <= total_batches:
        raise ValueError(
            f"Invalid checkpoint batch cursor: batch_idx_in_epoch={cursor!r}, len(train_loader)={total_batches}."
        )
    if cursor == total_batches:
        state.epoch += 1
        state.batch_idx_in_epoch = 0


@dataclass
class _TrainingStartup:
    config: RunConfig
    state: RunningState
    checkpoint_manager: CheckpointManager
    checkpoint_policy: CheckpointPolicy
    early_stopper: EarlyStopper | None
    best_model_tracker: BestModelTracker
    early_stop_target: str
    node_aligned_output_keys: tuple[str, ...]
    descriptor: tuple[Any, ...]
    logs: list[str]
    warnings: list[str]
    batch_ctx_usage: BatchContextUsage | None = None


def _prepare_training_session(
    *,
    config: RunConfig,
    logger: qLogger,
    state: RunningState,
    task: qTaskBase,
    model: nn.Module,
    device: torch.device,
    checkpoint_manager: CheckpointManager,
    checkpoint_policy: CheckpointPolicy,
    optim_setup: OptimSetup,
    ema_model: Optional[qEMA],
    early_stopper: EarlyStopper | None,
    best_model_tracker: BestModelTracker,
) -> StandardOptimRuntime | OptimPhaseController:
    runtime: StandardOptimRuntime | OptimPhaseController
    saved_digest = None
    standard_scheduler_descriptor = None
    resume_mode = checkpoint_policy.resume_mode
    fork = resume_mode == "fork"

    def restore_training_progress() -> None:
        nonlocal runtime, saved_digest, standard_scheduler_descriptor
        total_batches = len(task.train_loader)
        if total_batches <= 0:
            raise ValueError(f"Training requires a non-empty train_loader; len(train_loader)={total_batches}.")
        path = checkpoint_policy.restore_path
        plan, groups = optim_setup.plan, optim_setup.groups
        phased = plan is not None
        is_restoring = optim_setup.restore_requested or fork
        checkpoint = checkpoint_manager.read_checkpoint(path, map_location="cpu") if is_restoring else None
        optimizer = scheduler = None

        if is_restoring:
            if phased:
                step = validate_phased_restore(
                    checkpoint,
                    total_batches=total_batches,
                    accum_grad=config.accum_grad or 1,
                    max_epochs=config.max_epochs,
                    max_steps=config.max_steps,
                    plan_budget=plan.budget,
                )
            checkpoint_manager.preflight_training_state(
                checkpoint,
                model=model,
                ema_model=ema_model,
                phased=phased,
                checkpoint_path=path,
                best_model_tracker=best_model_tracker,
                early_stopper=early_stopper,
                resume_mode=resume_mode,
            )

        if phased:
            if not is_restoring:
                runtime = OptimPhaseController.from_fresh(
                    plan, groups, set_ema_decay=None if ema_model is None else ema_model.set_decay
                )
            else:
                phase_state = checkpoint["optim_phase_state"]
                restore_groups = groups
                saved_plan_preview = (
                    OptimPhasePlan.from_dict(phase_state["plan"])
                    if isinstance(phase_state, Mapping) and "plan" in phase_state
                    else None
                )
                if (
                    saved_plan_preview is not None
                    and saved_plan_preview.has_hybrid_muon
                    and restore_groups.hybrid is None
                ):
                    restore_groups = restore_groups.with_hybrid(unwrap_logical_model(model), optim_model=model)
                validated_saved_plan = validate_phase_checkpoint_state(
                    requested_plan=plan,
                    param_group_names_hash=restore_groups.param_group_names_hash,
                    phase_state=phase_state,
                    global_step=step,
                    allow_future_edit=fork,
                    hybrid_layout_hash=restore_groups.hybrid_layout_hash,
                    _saved_plan=saved_plan_preview,
                )
                if config.distributed:
                    saved_digest = validated_saved_plan.plan_digest
                runtime = OptimPhaseController.from_checkpoint(
                    plan,
                    restore_groups,
                    optimizer_state=checkpoint["optimizer_state_dict"],
                    phase_state=phase_state,
                    global_step=step,
                    allow_future_edit=fork,
                    set_ema_decay=None if ema_model is None else ema_model.set_decay,
                    _validated_saved_plan=validated_saved_plan,
                )
            if plan.has_hybrid_muon and groups.hybrid is not None:
                first_hybrid_phase = next(p for p in plan.phases if p.optimizer == "hybrid_muon")
                log_hybrid_partition_summary(groups.hybrid, first_hybrid_phase.optimizer_params, logger=logger)
        else:
            optimizer, scheduler = optim_setup.build_standard(model, logger)

        standard_hybrid_expectation = (
            StandardHybridExpectation.from_optimizer(optimizer, model=model)
            if (not phased and isinstance(optimizer, HybridMuon))
            else None
        )

        if is_restoring:
            if not phased:
                saved_state = checkpoint.get("state")
                if isinstance(saved_state, Mapping) and "batch_idx_in_epoch" in saved_state:
                    saved_cursor = saved_state["batch_idx_in_epoch"]
                    if (
                        isinstance(saved_cursor, bool)
                        or not isinstance(saved_cursor, int)
                        or not 0 <= saved_cursor <= total_batches
                    ):
                        raise ValueError(
                            f"Invalid checkpoint batch cursor: batch_idx_in_epoch={saved_cursor!r}, "
                            f"len(train_loader)={total_batches}."
                        )
                    if fork and saved_cursor != total_batches and saved_cursor % (config.accum_grad or 1):
                        raise ValueError("Fork batch_idx_in_epoch is not on an accumulation boundary")
            restore_kwargs: dict[str, Any] = {}
            if standard_hybrid_expectation is not None:
                restore_kwargs["hybrid_expectation"] = standard_hybrid_expectation
            checkpoint_manager.restore_training_state(
                checkpoint,
                model=model,
                task=task,
                state=state,
                ema_model=ema_model,
                device=device,
                optimizer=optimizer,
                scheduler=scheduler,
                early_stopper=early_stopper,
                best_model_tracker=best_model_tracker,
                resume_mode=resume_mode,
                **restore_kwargs,
            )
            _normalize_training_cursor(state, total_batches)
            if fork:
                if state.batch_idx_in_epoch % (config.accum_grad or 1):
                    raise ValueError("Fork batch_idx_in_epoch is not on an accumulation boundary")
                logger.info(f"Forked from parent checkpoint {path} at step {state.global_step}")
            else:
                logger.info(f"Loaded checkpoint from {path}")
            del checkpoint

        if not phased:
            runtime = StandardOptimRuntime(
                optimizer,
                scheduler,
                hybrid_expectation=standard_hybrid_expectation,
                model=model,
            )
            if config.distributed:
                standard_scheduler_descriptor = build_standard_restore_scheduler_descriptor(scheduler)

    dispatch_protected_boundary(
        restore_training_progress,
        distributed=config.distributed,
        requires_settlement=config.distributed,
        boundary_name="training checkpoint restore",
    )

    if config.distributed and optim_setup.plan is None:
        standard_optimizer_descriptor = (
            build_standard_optimizer_descriptor(model, runtime.optimizer)
            if isinstance(runtime.optimizer, HybridMuon)
            else None
        )
        if optim_setup.restore_requested:
            verify_ddp_standard_restore_agreement(
                resume_mode,
                state,
                best_model_tracker.state_dict(),
                config.distributed,
                standard_scheduler_descriptor,
                compute_optimizer_param_group_names_hash(model, runtime.optimizer),
                standard_optimizer_descriptor,
            )
        else:
            verify_ddp_standard_scheduler_agreement(
                standard_scheduler_descriptor,
                optim_setup.scheduler_target,
                config.distributed,
                standard_optimizer_descriptor,
            )
    elif config.distributed and isinstance(runtime, OptimPhaseController):
        verify_ddp_restore_agreement(
            optim_setup, state, runtime, saved_digest, config.distributed, best_model_tracker.state_dict(), resume_mode
        )
    optim_setup.commit_suffixes()
    return runtime


def _resolve_train_runner_policy(
    run_mode: Union[str, RunMode],
    max_epochs: Optional[int],
    max_steps: Optional[int],
    eval_interval: int,
    save_interval: Optional[int],
) -> Tuple[RunMode, int, int, Optional[int], Optional[int], List[str]]:
    """Resolve train-runner-owned policy fields into effective runtime values."""

    if run_mode is None:
        raise ValueError("run_mode cannot be None")

    if not _is_positive_int(eval_interval):
        raise ValueError("eval_interval must be a positive integer")

    resolved_run_mode = RunMode(run_mode)
    effective_save_interval = save_interval if save_interval is not None else eval_interval
    if not _is_positive_int(effective_save_interval):
        raise ValueError("save_interval must be a positive integer")

    policy_warnings: List[str] = []
    effective_max_epochs: Optional[int] = None
    effective_max_steps: Optional[int] = None

    if resolved_run_mode == RunMode.EPOCH:
        if max_epochs is None:
            raise ValueError("max_epochs must be specified when run_mode='epoch'")
        if not _is_positive_int(max_epochs):
            raise ValueError("max_epochs must be a positive integer when run_mode='epoch'.")
        effective_max_epochs = max_epochs
        if max_steps is not None:
            policy_warnings.append(
                f"[run_mode=EPOCH] max_steps={max_steps} is ignored by mutual-exclusion policy; "
                f"training will be controlled by max_epochs={max_epochs}."
            )
    else:  # RunMode.STEP
        if max_steps is None:
            raise ValueError("max_steps must be specified when run_mode='step'")
        if not _is_positive_int(max_steps):
            raise ValueError("max_steps must be a positive integer when run_mode='step'.")
        effective_max_steps = max_steps
        if max_epochs is not None:
            if not _is_positive_int(max_epochs):
                raise ValueError("max_epochs must be a positive integer when specified in run_mode='step'.")
            effective_max_epochs = max_epochs
            policy_warnings.append(
                f"[run_mode=STEP] max_epochs={max_epochs} is enabled as a secondary stopping boundary; "
                f"training will stop when max_steps={max_steps} or max_epochs={max_epochs} is reached first."
            )

    return (
        resolved_run_mode,
        eval_interval,
        effective_save_interval,
        effective_max_epochs,
        effective_max_steps,
        policy_warnings,
    )


def _resolve_step_mode_max_steps(
    run_mode: Union[str, RunMode],
    task: qTaskBase,
    max_epochs: Optional[int],
    max_steps: Optional[int],
    accum_grad: Optional[int],
) -> Tuple[Optional[int], Optional[int], List[str]]:
    if run_mode is None or RunMode(run_mode) != RunMode.STEP:
        return max_steps, max_epochs, []

    if max_steps is not None:
        return max_steps, max_epochs, []

    if max_epochs is None:
        return None, max_epochs, []

    if not _is_positive_int(max_epochs):
        raise ValueError(
            f"max_epochs={max_epochs!r} is not a positive integer; cannot infer max_steps when run_mode='step'."
        )

    effective_accum_grad = 1 if accum_grad is None else accum_grad
    if not _is_positive_int(effective_accum_grad):
        raise ValueError(
            f"accum_grad={accum_grad!r} is not a positive integer; cannot infer max_steps when run_mode='step'."
        )

    try:
        train_loader_length = len(task.train_loader)
    except (AttributeError, TypeError):
        train_loader_length = None

    if not _is_positive_int(train_loader_length):
        raise ValueError(
            "max_steps cannot be inferred when run_mode='step'; "
            "provide max_steps explicitly or ensure len(task.train_loader) is available as a positive integer."
        )

    optimizer_steps_per_epoch = (train_loader_length + effective_accum_grad - 1) // effective_accum_grad
    inferred_max_steps = optimizer_steps_per_epoch * max_epochs
    return (
        inferred_max_steps,
        max_epochs,
        [
            f"[run_mode=STEP] max_steps is not provided; inferred max_steps={inferred_max_steps} "
            f"from len(task.train_loader)={train_loader_length}, accum_grad={effective_accum_grad}, "
            f"and max_epochs={max_epochs}."
        ],
    )


# Design Rationale: Boundary Policy Ownership
# The orchestration layer (train_runner) owns the business policy for run
# boundaries:
# - EPOCH mode keeps max_epochs and ignores max_steps
# - STEP mode requires a concrete max_steps and may also keep max_epochs as a secondary cap
#
# RunningAgent remains policy-agnostic and simply stops based on the concrete
# boundaries passed in via RunConfig.
def train_runner(
    model: nn.Module,
    task: qTaskBase,
    loss_fn: Callable,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[qWarmupScheduler] = None,
    args: Optional[qConfig] = None,
    logger: Optional[qLogger] = None,
    max_epochs: Optional[int] = None,
    max_steps: Optional[int] = None,
    clip_grad: Optional[float] = None,
    distributed: bool = False,
    save_dir: str = "./logs",
    print_freq: int = 10,
    extra_ckp_caches: Optional[Dict[str, Any]] = None,  # QQTOOLS-COMPAT-0046
    use_profiler: bool = False,
    ema_model: Optional[qEMA] = None,
    run_mode: Union[str, RunMode] = "epoch",
    eval_interval: Union[int, str, None] = 1,
    save_interval: Optional[Union[int, str]] = None,
    accum_grad: Optional[int] = None,
    log_granularity: Optional[List[Literal["eval", "batch"]]] = ["eval"],
    auto_offload: bool = False,
    *,
    observation_plugins: Sequence[ObservationPluginFactory] | None = None,
) -> TrainRunnerResult:
    """
    Self-contained training runner.

    When called from QPipeline, optimizer/scheduler/logger are typically None
    and will be created internally from args. Independent callers may pass in
    pre-built instances to override the defaults.

    Args:
        model: Model
        task: Task instance
        loss_fn: Loss function
        optimizer: Optimizer. If None, created from args.optim config.
        scheduler: Learning rate scheduler. If None, created from args.optim config.
                   If a plain LRScheduler (non-qWarmupScheduler), it will be wrapped.
                   If already a qWarmupScheduler, used directly without re-wrapping.
        args: Object containing command-line arguments and other configurations.
              It is the single source for settings like device, rank, checkpoint, etc.
        logger: Optional logger instance. If None, a new qLogger is created for save_dir.
        max_epochs: Maximum number of epochs.
        max_steps: Maximum number of optimizer steps.
        clip_grad: Gradient clipping
        distributed: Whether to use distributed training
        save_dir: Directory to save checkpoints
        print_freq: Frequency of printing logs
        extra_ckp_caches: Retired and unsupported; passing any non-None value raises RuntimeError
            until removal in 1.6.0. Persist custom metadata via qTaskBase.state_dict()
            (saved in checkpoint["task_state_dict"]) or model state_dict() instead.
        use_profiler: Whether to use profiler
        ema_model: EMA model
        run_mode: Running mode ("epoch" or "step")
        eval_interval: Evaluation interval. Epoch-suffix strings are converted to optimizer steps.
        save_interval: Checkpoint interval. Epoch-suffix strings are converted to optimizer steps.
        accum_grad: Optional gradient accumulation factor. `None` disables accumulation.
        auto_offload: Back up training values to CPU and evaluate EMA in place on the training device.

    Returns:
        Structured training result with terminal contract fields
    """
    optim_setup = OptimSetup(args, optimizer, scheduler)
    startup: _TrainingStartup

    def prepare_startup() -> None:
        nonlocal startup
        if extra_ckp_caches is not None:  # QQTOOLS-COMPAT-0046
            raise RuntimeError(
                "train_runner(extra_ckp_caches=...) is no longer supported and will be removed in 1.6.0; "
                "checkpoint persistence for extra_ckp_caches has been retired. Implement state_dict() "
                "(and optionally load_state_dict()) on your qTaskBase subclass to persist metadata in "
                "checkpoint['task_state_dict'], or store model-coupled metadata in the model's state_dict()."
            )
        if loss_fn is None:
            raise ValueError("RunningAgent.run() requires a non-null loss_fn for training mode")
        # Handle compatibility parameters
        if args is None:
            raise ValueError("The 'args' parameter is required to configure the runner.")
        if accum_grad is not None:
            if isinstance(accum_grad, bool) or not isinstance(accum_grad, int):
                raise ValueError("accum_grad must be an integer when specified")
            if accum_grad < 1:
                raise ValueError("accum_grad must be a positive integer when specified")

        # Extract configuration from args
        device = _getattr_or_default(
            args, "device", lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        rank = _getattr_or_default(args, "rank", 0)
        runner_config = _getattr_or_default(args, "runner")
        if runner_config is None:
            raise AttributeError("args.runner is required")

        checkpoint_config: CheckpointConfig = _getattr_or_default(runner_config, "checkpoint", dict)
        early_stop_config: EarlyStopConfig = _getattr_or_default(runner_config, "early_stop", dict)
        completion_config = _getattr_or_default(runner_config, "completion", dict)
        task_config = _getattr_or_default(args, "task", dict)
        ckp_file = _getattr_or_default(args, "ckp_file")
        render_type = _getattr_or_default(args, "render_type", "auto")

        if checkpoint_config is None:
            checkpoint_config = {}
        early_stop_enabled = _qconfig_get(early_stop_config, "enabled", True)
        if not isinstance(early_stop_enabled, bool):
            raise ValueError("runner.early_stop.enabled must be a boolean")
        if isinstance(early_stop_config, EarlyStopConfig):
            early_stop_config = vars(early_stop_config)
        early_stop_config = dict(early_stop_config) if early_stop_enabled else {}
        if completion_config is None:
            completion_config = {}

        resolved_eval, resolved_save, epoch_suffix_logs = optim_setup.resolve_intervals(
            task, run_mode, eval_interval, save_interval, accum_grad
        )

        effective_input_max_steps, effective_input_max_epochs, inferred_max_step_warnings = (
            _resolve_step_mode_max_steps(
                run_mode=run_mode,
                task=task,
                max_epochs=max_epochs,
                max_steps=max_steps,
                accum_grad=accum_grad,
            )
        )

        (
            resolved_run_mode,
            effective_eval_interval,
            effective_save_interval,
            effective_max_epochs,
            effective_max_steps,
            boundary_policy_warnings,
        ) = _resolve_train_runner_policy(
            run_mode=run_mode,
            max_epochs=effective_input_max_epochs,
            max_steps=effective_input_max_steps,
            eval_interval=1 if resolved_eval is None else resolved_eval,
            save_interval=resolved_save,
        )
        boundary_policy_warnings = [*inferred_max_step_warnings, *boundary_policy_warnings]
        # Configuration fallback logic
        if not checkpoint_config:
            checkpoint_config = {
                "target": _qconfig_get(early_stop_config, "target", "val_metric"),
                "mode": _qconfig_get(early_stop_config, "mode", "min"),
                "min_delta": _qconfig_get(early_stop_config, "min_delta", 0.0),
                "regular_latest_only": True,
            }

        if _qconfig_get(early_stop_config, "target") is None:
            early_stop_config["target"] = "val_metric"
        if _qconfig_get(early_stop_config, "mode") is None:
            early_stop_config["mode"] = "min"

        # Create run configuration
        completion_eval = _qconfig_get(completion_config, "eval", False)
        completion_save = _qconfig_get(completion_config, "save", False)
        if not isinstance(completion_eval, bool) or not isinstance(completion_save, bool):
            raise ValueError("runner.completion.eval and runner.completion.save must be booleans")

        checkpoint_target = _qconfig_get(checkpoint_config, "target", "val_metric")
        checkpoint_mode = _qconfig_get(checkpoint_config, "mode", "min")
        checkpoint_min_delta = _qconfig_get(checkpoint_config, "min_delta", 0.0)
        checkpoint_keep_only_latest_regular = _qconfig_get(checkpoint_config, "regular_latest_only", True)
        if not isinstance(checkpoint_keep_only_latest_regular, bool):
            raise ValueError("runner.checkpoint.regular_latest_only must be a boolean")
        checkpoint_policy = CheckpointPolicy(
            save_interval=effective_save_interval,
            restore_path=ckp_file,
            completion_save=completion_save,
            keep_only_latest_regular=checkpoint_keep_only_latest_regular,
            resume_mode=_qconfig_get(runner_config, "resume_mode", "resume"),
        )
        validate_checkpoint_restore(ckp_file, save_dir, checkpoint_policy.resume_mode)
        node_aligned_output_keys = tuple(_qconfig_get(task_config, "node_aligned_output_keys", ()) or ())
        ddp_eval_dedup = _qconfig_get(runner_config, "ddp_eval_dedup", True)
        if not isinstance(ddp_eval_dedup, bool):
            raise ValueError("runner.ddp_eval_dedup must be a boolean")

        config = RunConfig(
            run_mode=resolved_run_mode,
            eval_interval=effective_eval_interval,
            completion_eval=completion_eval,
            max_epochs=effective_max_epochs,
            max_steps=effective_max_steps,
            clip_grad=clip_grad,
            accum_grad=accum_grad,
            distributed=distributed,
            rank=rank,
            save_dir=save_dir,
            print_freq=print_freq,
            use_profiler=use_profiler,
            use_ema=ema_model is not None,
            render_type=render_type,
            device=device,
            ddp_eval_dedup=ddp_eval_dedup,
        )
        batch_ctx_usage = resolve_batch_context_usage(task, include_loss=True) if distributed else None
        descriptor = optim_setup.startup_descriptor(
            config=config,
            task=task,
            model=model,
            restore_path=ckp_file,
            save_interval=effective_save_interval,
            completion_save=completion_save,
            uses_epoch_suffix=bool(epoch_suffix_logs),
            inferred_steps=bool(inferred_max_step_warnings),
            resume_mode=checkpoint_policy.resume_mode,
            early_stop_enabled=early_stop_enabled,
            ema_model=ema_model,
            auto_offload=auto_offload,
        )
        early_stop_target = _qconfig_get(early_stop_config, "target", "val_metric")
        EvaluationResult.validate_target(checkpoint_target)
        if early_stop_enabled:
            EvaluationResult.validate_target(early_stop_target)
        if optim_setup.plan is None:
            EvaluationResult.validate_target(optim_setup.scheduler_target)
        else:
            warning = leftover_root_warning(args.optim)
            if warning:
                boundary_policy_warnings.append(warning)
            epoch_suffix_logs.append(format_plan_summary(optim_setup.plan))
        checkpoint_manager = CheckpointManager(
            config.save_dir,
            config.rank if config.distributed else 0,
            keep_only_latest_regular=checkpoint_policy.keep_only_latest_regular,
            distributed=config.distributed,
        )
        early_stopper = EarlyStopper.from_config(early_stop_config) if early_stop_enabled else None
        best_model_tracker = BestModelTracker(
            target=checkpoint_target,
            mode=checkpoint_mode,
            min_delta=checkpoint_min_delta,
        )
        resolved_early_stop_policy = (
            None
            if early_stopper is None
            else (
                tuple(sorted(early_stopper.patiences.items())),
                tuple(sorted(early_stopper.modes.items())),
                tuple(sorted(early_stopper.min_delta.items())),
                tuple(sorted(early_stopper.lower_bounds.items())),
                tuple(sorted(early_stopper.upper_bounds.items())),
            )
        )
        runner_controls = {
            "clip_grad": None if config.clip_grad is None else normalize_comparable(float(config.clip_grad)),
            "print_freq": config.print_freq,
            "ddp_eval_dedup": config.ddp_eval_dedup,
            "task_cache": (
                task.has_implemented("batch_cache"),
                task.has_implemented("epoch_metric"),
            ),
            "best": (
                best_model_tracker.target,
                best_model_tracker.mode,
                best_model_tracker.min_delta,
            ),
            "early_stop": resolved_early_stop_policy,
        }
        descriptor = (*descriptor, runner_controls)
        startup = _TrainingStartup(
            config,
            RunningState(),
            checkpoint_manager,
            checkpoint_policy,
            early_stopper,
            best_model_tracker,
            early_stop_target,
            node_aligned_output_keys,
            descriptor,
            epoch_suffix_logs,
            boundary_policy_warnings,
            batch_ctx_usage,
        )

    dispatch_protected_boundary(
        prepare_startup,
        distributed=distributed,
        requires_settlement=distributed,
        boundary_name="training startup preparation",
    )
    config, state = startup.config, startup.state
    checkpoint_manager, checkpoint_policy = startup.checkpoint_manager, startup.checkpoint_policy
    parent = str(Path(checkpoint_policy.restore_path).resolve()) if checkpoint_policy.resume_mode == "fork" else None
    batch_ctx_agreement = None
    if startup.batch_ctx_usage is not None and (startup.batch_ctx_usage.forward or startup.batch_ctx_usage.loss):
        phase_names = tuple(phase.name for phase in optim_setup.plan.phases) if optim_setup.plan is not None else ()
        batch_ctx_agreement = ((startup.batch_ctx_usage.forward, startup.batch_ctx_usage.loss), phase_names)
    verify_ddp_startup_agreement(
        startup.descriptor,
        distributed,
        fork_parent_path=parent,
        use_profiler=config.use_profiler,
        batch_ctx_agreement=batch_ctx_agreement,
    )
    early_stopper, best_model_tracker = startup.early_stopper, startup.best_model_tracker
    device = config.device

    owns_logger = logger is None
    metrics_logger = observation_lifecycle = progress_tracker = profiler = None
    hooks = event_listeners = observers = early_stop_controller = agent = None
    primary_exception: BaseException | None = None
    terminal_cause: TerminalCause = "exception"

    def setup_observation() -> None:
        nonlocal logger, metrics_logger, observation_lifecycle, progress_tracker
        nonlocal hooks, event_listeners, observers, early_stop_controller
        if observation_plugins is None:
            from ..integrations.observation import default_observation_plugins

            observation_factories = default_observation_plugins()
        else:
            observation_factories = validate_observation_plugin_factories(observation_plugins)

        if logger is None:
            logger = qLogger(save_dir, console=True)

        for log_line in startup.logs:
            logger.info(log_line)

        if log_granularity and config.rank == 0:
            metrics_file = Path(save_dir) / "metrics.jsonl"
            metrics_logger = MetricsJsonlLogger(metrics_file)
        for warning_msg in startup.warnings:
            logger.warning(warning_msg)

        hooks = RunnerHooks()
        event_listeners = EventListenerBindings()
        observers = ObserverBindings(logger=logger)
        for hook_name, binding_name in (
            ("on_epoch_start", "epoch_start"),
            ("on_train_batch_end", "train_boundary"),
            ("on_validation_end", "validation"),
            ("on_epoch_end", "epoch_end"),
        ):
            if task.has_implemented(hook_name):
                event_listeners.bind(binding_name, getattr(task, hook_name))

        if task.has_implemented("on_early_stop"):
            observers.bind("early_stop", task.on_early_stop, policy="settled_fatal")

        observation_lifecycle = install_observation_plugins(
            observation_factories,
            ObservationContext(rank=config.rank, max_steps=config.max_steps, max_epochs=config.max_epochs),
            observers,
        )
        progress_tracker = ProgressTracker(logger, config.print_freq, render_type=config.render_type, rank=config.rank)
        observers.bind("epoch_started", progress_tracker.on_epoch_start)
        observers.bind("progress_tick", progress_tracker.on_progress_tick)
        observers.bind("table_update", progress_tracker.on_table_update)
        observers.bind("epoch_committed", progress_tracker.on_epoch_end)
        observers.bind("evaluation_started", progress_tracker.on_eval_start)
        observers.bind("evaluation_committed", progress_tracker.on_eval_end)

        eval_summary_observer = EvalSummaryObserver(
            logger=logger,
            target_key=best_model_tracker.target,
        )
        observers.bind("evaluation_committed", eval_summary_observer.on_evaluation_committed)
        if log_granularity and metrics_logger is not None:
            metrics_observer = MetricsJsonlObserver(
                logger=metrics_logger,
                run_config=config,
                log_granularity=log_granularity,
            )
            if "eval" in log_granularity:
                observers.bind("evaluation_committed", metrics_observer.on_evaluation_committed)
            if "batch" in log_granularity:
                observers.bind("train_boundary", metrics_observer.on_train_boundary)

        if early_stopper is not None:
            early_stop_controller = EarlyStopController(
                early_stopper=early_stopper,
                target=startup.early_stop_target,
                logger=logger,
            )
        event_listeners.freeze()
        observers.freeze()

    def setup_agent() -> None:
        nonlocal agent
        batch_ctx_usage = resolve_batch_context_usage(task, include_loss=True)
        if config.distributed and batch_ctx_usage != startup.batch_ctx_usage:
            raise RuntimeError(
                "task BatchContext opt-in contract changed between startup validation and agent setup "
                f"(startup={startup.batch_ctx_usage}, agent={batch_ctx_usage})."
            )
        agent = RunningAgent(
            model=model,
            task=task,
            loss_fn=loss_fn,
            state=state,
            optim_updates=runtime,
            config=config,
            device=device,
            ema_model=ema_model,
            auto_offload=auto_offload,
            logger=logger,
            best_model_tracker=best_model_tracker,
            hooks=hooks,
            event_listeners=event_listeners,
            observers=observers,
            early_stop_controller=early_stop_controller,
            validation_scheduler_step=build_validation_scheduler_step(runtime, optim_setup.scheduler_target, logger),
            node_aligned_output_keys=startup.node_aligned_output_keys,
            batch_context_usage=batch_ctx_usage,
        )

        checkpoint_plugin = CheckpointPlugin.from_runtime(
            checkpoint_manager=checkpoint_manager,
            model=model,
            task=task,
            state=state,
            policy=checkpoint_policy,
            optim_runtime=runtime,
            ema_model=ema_model,
            early_stopper=early_stopper,
            best_model_tracker=best_model_tracker,
            logger=logger,
            event_logger=metrics_logger,
        )
        checkpoint_plugin.register(hooks)
        hooks.freeze()

    def start_profiler():
        nonlocal profiler
        profiler = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(Path(save_dir) / "profiler")),
            record_shapes=True,
        )
        profiler.start()

    def finalize(action, *args, cause: TerminalCause = "exception", **kwargs):
        nonlocal primary_exception, terminal_cause
        try:
            return action(*args, **kwargs)
        except BaseException as error:
            if primary_exception is None:
                primary_exception, terminal_cause = error, cause
            else:
                primary_exception.add_note(f"Runner cleanup failed: {error!r}")

    try:
        dispatch_protected_boundary(
            setup_observation,
            distributed=config.distributed,
            requires_settlement=config.distributed,
            boundary_name="training observation setup",
        )
        runtime = _prepare_training_session(
            config=config,
            logger=logger,
            state=state,
            task=task,
            model=model,
            device=device,
            checkpoint_manager=checkpoint_manager,
            checkpoint_policy=checkpoint_policy,
            optim_setup=optim_setup,
            ema_model=ema_model,
            early_stopper=early_stopper,
            best_model_tracker=best_model_tracker,
        )
        dispatch_protected_boundary(
            setup_agent,
            distributed=config.distributed,
            requires_settlement=config.distributed,
            boundary_name="training agent setup",
        )
        hooks.validate_distributed_plan(config.distributed)
        if config.use_profiler:
            dispatch_protected_boundary(
                start_profiler,
                distributed=config.distributed,
                requires_settlement=config.distributed,
                boundary_name="training profiler startup",
            )
        agent_stop = agent.run()
        terminal_cause = "early_stop" if agent_stop == "early_stop" else "normal_finish"

    except KeyboardInterrupt:
        terminal_cause = "user_interrupt"

    except NaNDetectedError:
        terminal_cause = "nan_detected"

    except BaseException as error:
        primary_exception = error
    finally:
        finalize(_finalize_profiler, logger, profiler)
        finalize(_finalize_progress, logger, progress_tracker)
        if observation_lifecycle is not None:
            finalize(observation_lifecycle.close)
        if metrics_logger is not None:
            success = terminal_cause in {"normal_finish", "early_stop"}
            finalize(metrics_logger.close if success else metrics_logger.abort, cause="logger_failure")
        terminal_event = finalize(
            _build_terminal_event_for_cause,
            terminal_cause=terminal_cause,
            state=state,
            run_config=config,
            exception=primary_exception,
        )
        if logger is not None:
            if terminal_event is not None:
                finalize(_emit_terminal_event, logger, terminal_event)
            finalize(_close_runner_logger, logger, owns_logger)

    if primary_exception is not None:
        raise primary_exception

    return {
        "best_epoch": state.best_epoch,
        "best_step": state.best_step,
        "best_monitored_key": state.best_monitored_key,
        "best_monitored_metric": state.best_monitored_metric,
        "best_model_metrics_snapshot": state.best_model_metrics_snapshot,
        "final_epoch": state.epoch,
        "final_step": state.global_step,
        "total_train_time": state.total_train_time,
        "early_stopped": terminal_event["reason"] == "early_stop",
        "terminal_event": terminal_event,
    }
