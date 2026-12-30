import copy
import math
import re
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Self, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from qqtools.utils.atomic_file import atomic_output_file

from ...entry_utils.no_decay import compute_optimizer_param_group_names_hash
from ...entry_utils.phased_optim import OptimPhaseController, OptimPhasePlan
from ...entry_utils.qema import qEMA, validate_ema_state_dict
from ...entry_utils.scheduler import qSafeExprLR, qWarmupScheduler
from ...task.qtask import qTaskBase
from ..hooks import RunnerBoundaryContext, RunnerHooks, ValidationHookContext
from .common import _is_periodic_trigger
from .optim_setup import StandardOptimRuntime, validate_checkpoint_restore
from .types import RunningState


def _move_to_device(value: Any, device: torch.device) -> Any:
    memo: dict[int, Any] = {}

    def move(item):
        if id(item) in memo:
            return memo[id(item)]
        if isinstance(item, torch.Tensor):
            memo[id(item)] = item.to(device)
            return memo[id(item)]
        if isinstance(item, list):
            memo[id(item)] = result = type(item)()
            result.extend(map(move, item))
            return result
        if isinstance(item, MutableMapping):
            memo[id(item)] = result = copy.copy(item)
            result.clear()
            for key, value in item.items():
                result[move(key)] = move(value)
            return result
        if isinstance(item, Mapping):
            return type(item)({move(key): move(value) for key, value in item.items()})
        if isinstance(item, tuple) and hasattr(item, "_fields"):
            return type(item)(*map(move, item))
        if isinstance(item, tuple):
            return type(item)(map(move, item))
        return item

    return move(value)


def _move_extra_state(state_dict: Mapping[str, Any], device: torch.device) -> Mapping[str, Any]:
    extra_keys = [k for k in state_dict if isinstance(k, str) and (k == "_extra_state" or k.endswith("._extra_state"))]
    if not extra_keys:
        return state_dict
    copied = copy.copy(state_dict)
    for key in extra_keys:
        copied[key] = _move_to_device(copied[key], device)
    return copied


def _preflight_state_dict(module, state_dict, label):
    expected = module.state_dict()
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if expected.keys() != state_dict.keys():
        raise ValueError(f"{label} key mismatch: {expected.keys() ^ state_dict.keys()}")
    for key, target in expected.items():
        value = state_dict[key]
        if isinstance(target, torch.Tensor):
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{label}.{key} tensor type mismatch")
            for attr in ("shape", "layout", "is_meta", "is_quantized"):
                if getattr(value, attr) != getattr(target, attr):
                    raise ValueError(f"{label}.{key} tensor {attr} mismatch")
        elif type(value) is not type(target):
            raise ValueError(f"{label}.{key} type mismatch")


def _validate_resume_mode(mode: str) -> None:
    if type(mode) is not str or mode not in ("resume", "fork"):
        raise ValueError("runner.resume_mode must be 'resume' or 'fork'")


def _extract_fork_cursor(checkpoint: Mapping[str, Any]) -> dict[str, int]:
    progress = checkpoint.get("state")
    if not isinstance(progress, Mapping):
        raise ValueError("Fork requires checkpoint state")
    cursor: dict[str, int] = {}
    for key in ("epoch", "global_step", "batch_idx_in_epoch"):
        value = progress.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"Checkpoint state.{key} must be a non-negative integer")
        cursor[key] = value
    return cursor


@dataclass(frozen=True)
class CheckpointPolicy:
    """Resolved checkpoint settings owned by the checkpoint capability."""

    save_interval: int
    restore_path: Optional[str]
    completion_save: bool
    keep_only_latest_regular: bool
    resume_mode: Literal["resume", "fork"] = "resume"

    def __post_init__(self) -> None:
        _validate_resume_mode(self.resume_mode)
        if isinstance(self.save_interval, bool) or not isinstance(self.save_interval, int):
            raise ValueError("checkpoint save_interval must be an integer")
        if self.save_interval < 1:
            raise ValueError("checkpoint save_interval must be a positive integer")
        if self.restore_path is not None and not isinstance(self.restore_path, str):
            raise ValueError("checkpoint restore_path must be a string or None")
        if not isinstance(self.completion_save, bool):
            raise ValueError("checkpoint completion_save must be a boolean")
        if not isinstance(self.keep_only_latest_regular, bool):
            raise ValueError("checkpoint keep_only_latest_regular must be a boolean")


def generate_checkpoint_filename(epoch: int, global_step: int, is_best: bool = False) -> str:
    prefix = "best_" if is_best else ""
    return f"{prefix}epoch{epoch}_step{global_step}.pt"


class CheckpointManager:
    def __init__(self, save_dir: str, rank: int = 0, keep_only_latest_regular: bool = False):
        self.save_dir = Path(save_dir)
        self.rank = rank
        self.keep_only_latest_regular = keep_only_latest_regular
        self.latest_regular_ckp_file: Optional[str] = None

    def save(
        self,
        state: RunningState,
        model: nn.Module,
        task: qTaskBase,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        ema_model: Optional[qEMA] = None,
        early_stopper: Optional[Any] = None,
        best_model_tracker: Optional[Any] = None,
        best_model_manager: Optional[Any] = None,
        is_best: bool = False,
        *,
        optim_phase_state: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Save on the owner and return its path on every participating rank."""
        is_distributed = dist.is_available() and dist.is_initialized()
        outcome = {"path": None, "error_type": None, "error_message": None}
        owner_error: Optional[BaseException] = None

        if self.rank == 0:
            try:
                if best_model_tracker is None:
                    best_model_tracker = best_model_manager
                previous_best_ckp_file = state.best_ckp_file
                state_for_save = copy.copy(state)
                filename = generate_checkpoint_filename(
                    state_for_save.epoch,
                    state_for_save.global_step,
                    is_best,
                )
                if is_best:
                    state_for_save.best_ckp_file = filename
                checkpoint = self._create_checkpoint_dict(
                    state_for_save,
                    model,
                    task,
                    optimizer,
                    scheduler,
                    ema_model,
                    early_stopper,
                    best_model_tracker,
                    filename=filename,
                    is_best=is_best,
                    optim_phase_state=optim_phase_state,
                )
                save_path = self.save_dir / filename
                save_path.parent.mkdir(parents=True, exist_ok=True)
                with atomic_output_file(save_path) as staged, staged.open("wb") as fh:
                    torch.save(checkpoint, fh)
                if is_best:
                    self._rotate_checkpoint(previous_best_ckp_file, save_path)
                elif self.keep_only_latest_regular:
                    previous_regular_ckp_file = self.latest_regular_ckp_file
                    self.latest_regular_ckp_file = filename
                    self._rotate_checkpoint(previous_regular_ckp_file, save_path)
                outcome["path"] = str(save_path)
            except Exception as error:
                owner_error = error
                outcome["error_type"] = type(error).__name__
                outcome["error_message"] = str(error)

        if is_distributed:
            outcome_box = [outcome]
            dist.broadcast_object_list(outcome_box, src=0)
            outcome = outcome_box[0]

        if outcome["error_type"] is not None:
            if owner_error is not None:
                raise owner_error
            raise RuntimeError(
                f"Checkpoint persistence failed on owner: {outcome['error_type']}: {outcome['error_message']}"
            )
        checkpoint_path = outcome["path"]
        if not isinstance(checkpoint_path, str) or not checkpoint_path:
            raise RuntimeError("Checkpoint persistence completed without an owner checkpoint path.")
        return checkpoint_path

    def _rotate_checkpoint(self, old_ckp_file_or_path: Optional[str], new_ckp_path: Path):
        """Delete the old checkpoint file as best-effort post-publication cleanup."""
        try:
            if not isinstance(old_ckp_file_or_path, (str, Path)) or not old_ckp_file_or_path:
                return
            # Handle both absolute and relative paths for the old checkpoint
            old_ckp_path = Path(old_ckp_file_or_path)
            if not old_ckp_path.is_absolute():
                old_ckp_path = self.save_dir / old_ckp_path

            # Avoid deleting the file we just saved if names happen to collide
            resolved = old_ckp_path.resolve()
            if resolved.parent != self.save_dir.resolve() or old_ckp_path.is_symlink():
                return
            if not re.fullmatch(r"(?:best_)?epoch[0-9]+_step[0-9]+\.pt", resolved.name):
                return
            if resolved.is_file() and resolved != new_ckp_path.resolve():
                old_ckp_path.unlink()
        except Exception:
            # Silently fail cleanup after the new checkpoint is already published
            pass

    def load(
        self,
        checkpoint_path: str,
        device: torch.device,
        model: nn.Module,
        task: qTaskBase,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        ema_model: Optional[qEMA] = None,
        state: Optional[RunningState] = None,
        early_stopper: Optional[Any] = None,
        best_model_tracker: Optional[Any] = None,
        best_model_manager: Optional[Any] = None,
        *,
        resume_mode: Literal["resume", "fork"] = "resume",
    ):
        """Load checkpoint"""
        _validate_resume_mode(resume_mode)
        validate_checkpoint_restore(checkpoint_path, self.save_dir, resume_mode)
        if checkpoint_path is None:
            raise FileNotFoundError("Checkpoint file not found: None")
        if best_model_tracker is None:
            best_model_tracker = best_model_manager
        checkpoint = self.read_checkpoint(checkpoint_path, map_location="cpu")
        self.preflight_training_state(
            checkpoint, model=model, ema_model=ema_model, phased=False, checkpoint_path=checkpoint_path
        )
        self.restore_training_state(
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
        )
        return checkpoint

    def read_checkpoint(self, path: str, *, map_location: torch.device | str = "cpu") -> dict[str, Any]:
        if not isinstance(path, (str, Path)) or not str(path) or not Path(path).is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        payload = torch.load(path, map_location=map_location)
        if not isinstance(payload, Mapping):
            raise ValueError("Checkpoint payload must be a mapping.")
        return payload

    def preflight_training_state(
        self,
        checkpoint: Any,
        *,
        model: nn.Module,
        ema_model: Optional[qEMA],
        phased: bool = False,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        if not phased and "optim_phase_state" in checkpoint:
            raise ValueError("Cannot restore a phased optimization checkpoint in standard mode.")
        if ema_model is not None and checkpoint.get("ema_state_dict") is None:
            location = f"checkpoint '{checkpoint_path}'" if checkpoint_path is not None else "checkpoint"
            raise ValueError(
                f"EMA is enabled for checkpoint resume, but {location} "
                "does not contain 'ema_state_dict'. Disable EMA to resume this checkpoint, "
                "or use 'init_file' to start a new EMA run from its model weights."
            )
        if not phased:
            location = f"Checkpoint '{checkpoint_path}'" if checkpoint_path is not None else "Checkpoint"
            for required_key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
                if required_key not in checkpoint:
                    raise ValueError(f"{location} is missing required key: {required_key!r}")
        else:
            _preflight_state_dict(model, checkpoint["model_state_dict"], "model_state_dict")
        if ema_model is not None:
            validate_ema_state_dict(ema_model, checkpoint["ema_state_dict"], require_complete=True)

    def restore_training_state(
        self,
        checkpoint: Mapping[str, Any],
        *,
        model: nn.Module,
        task: qTaskBase,
        state: Optional[RunningState],
        ema_model: Optional[qEMA],
        device: torch.device,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        early_stopper: Optional[Any] = None,
        best_model_tracker: Optional[Any] = None,
        resume_mode: Literal["resume", "fork"] = "resume",
    ) -> None:
        """Apply CPU-staged state after module preflight and optimization validation."""
        _validate_resume_mode(resume_mode)
        fork_cursor = None
        if resume_mode == "fork":
            for component, key in ((optimizer, "optimizer_state_dict"), (scheduler, "scheduler_state_dict")):
                if component is not None and checkpoint.get(key) is None:
                    raise ValueError(f"Fork requires {key}")
            fork_cursor = _extract_fork_cursor(checkpoint)

        scheduler_state = checkpoint.get("scheduler_state_dict")
        if scheduler_state is not None and isinstance(scheduler, (qWarmupScheduler, qSafeExprLR)):
            scheduler._validate_state_dict(scheduler_state)

        optimizer_state = checkpoint.get("optimizer_state_dict")
        if "optimizer_param_group_names_hash" in checkpoint and optimizer_state is not None and optimizer is not None:
            saved_hash = checkpoint["optimizer_param_group_names_hash"]
            if not isinstance(saved_hash, str) or not saved_hash:
                raise ValueError("Checkpoint 'optimizer_param_group_names_hash' must be a non-empty string.")
            current_hash = compute_optimizer_param_group_names_hash(model, optimizer)
            if current_hash is None:
                raise ValueError(
                    "Cannot verify optimizer parameter-group layout against checkpoint: "
                    "optimizer contains parameters not belonging to model."
                )
            if current_hash != saved_hash:
                raise ValueError(
                    "Checkpoint optimizer parameter-group layout mismatch: "
                    "parameter names, grouping, or order differ from the checkpoint."
                )

        model.load_state_dict(_move_extra_state(checkpoint["model_state_dict"], device))
        if optimizer_state is not None and optimizer is not None:
            optimizer.load_state_dict(optimizer_state)
        if scheduler_state is not None and scheduler is not None:
            scheduler.load_state_dict(_move_to_device(scheduler_state, device))
        if ema_model is not None:
            ema_model.load_state_dict(_move_extra_state(checkpoint["ema_state_dict"], device))

        if resume_mode == "fork":
            if state is not None:
                state.from_dict(vars(RunningState(**fork_cursor)))
            self.latest_regular_ckp_file = None
        else:
            if "state" in checkpoint and state is not None:
                state.from_dict(checkpoint["state"])
            if "earlystop_state_dict" in checkpoint and early_stopper is not None:
                early_stopper.load_state_dict(checkpoint["earlystop_state_dict"])
            if "best_model_state_dict" in checkpoint and best_model_tracker is not None:
                best_model_tracker.load_state_dict(checkpoint["best_model_state_dict"])
            if "latest_regular_ckp_file" in checkpoint and self.keep_only_latest_regular:
                self.latest_regular_ckp_file = checkpoint["latest_regular_ckp_file"]

        if "task_state_dict" in checkpoint and task.has_implemented("load_state_dict"):
            task.load_state_dict(_move_to_device(checkpoint["task_state_dict"], device))

    def _create_checkpoint_dict(
        self,
        state: RunningState,
        model: nn.Module,
        task: qTaskBase,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        ema_model: Optional[qEMA],
        early_stopper: Optional[Any],
        best_model_tracker: Optional[Any],
        filename: str,
        is_best: bool,
        *,
        optim_phase_state: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create checkpoint dictionary with current model state."""
        checkpoint = {
            "epoch": state.epoch,
            "global_step": state.global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler and optim_phase_state is None else None,
            "state": state.to_dict(),
        }

        if optim_phase_state is None and optimizer is not None:
            names_hash = compute_optimizer_param_group_names_hash(model, optimizer)
            if names_hash is not None:
                checkpoint["optimizer_param_group_names_hash"] = names_hash

        if optim_phase_state is not None:
            if optimizer is None:
                raise ValueError("Phased checkpoints require an optimizer")
            if not isinstance(optim_phase_state, Mapping):
                raise ValueError("optim_phase_state must be a mapping")
            steps = optim_phase_state.get("completed_steps")
            if type(steps) is not int or steps < 0 or type(state.global_step) is not int or steps != state.global_step:
                raise ValueError("optim_phase_state.completed_steps must equal global_step")
            if set(optim_phase_state) != {"version", "completed_steps", "param_group_names_hash", "plan"}:
                raise ValueError("Invalid optim_phase_state keys")
            version = optim_phase_state["version"]
            if type(version) is not int or version != 1:
                raise ValueError("Unsupported optim_phase_state.version")
            names_hash = optim_phase_state["param_group_names_hash"]
            if not isinstance(names_hash, str) or not names_hash:
                raise ValueError("Expected a non-empty param_group_names_hash")
            saved_plan = OptimPhasePlan.from_dict(optim_phase_state["plan"])
            if steps > saved_plan.budget:
                raise ValueError("completed_steps exceeds plan budget")
            checkpoint["optim_phase_state"] = dict(optim_phase_state)

        if early_stopper is not None:
            checkpoint["earlystop_state_dict"] = early_stopper.state_dict()

        if best_model_tracker is not None:
            checkpoint["best_model_state_dict"] = best_model_tracker.state_dict()

        if ema_model is not None:
            checkpoint["ema_state_dict"] = ema_model.state_dict()

        if self.keep_only_latest_regular:
            if not is_best:
                checkpoint["latest_regular_ckp_file"] = filename
            else:
                checkpoint["latest_regular_ckp_file"] = self.latest_regular_ckp_file

        # Save task-specific state
        if task.has_implemented("state_dict"):
            checkpoint["task_state_dict"] = task.state_dict()

        return checkpoint


class CheckpointPlugin:
    """Runner-composed checkpoint capability.

    The plugin owns checkpoint policy, persistence invocation, live checkpoint state and its
    projection.  The Agent only invokes lifecycle slots and never receives a checkpoint path.
    """

    def __init__(
        self,
        checkpoint_manager: CheckpointManager,
        model: nn.Module,
        task: qTaskBase,
        state: RunningState,
        policy: CheckpointPolicy,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        ema_model: Optional[qEMA] = None,
        early_stopper: Optional[Any] = None,
        best_model_tracker: Optional[Any] = None,
        logger: Optional[Any] = None,
        event_logger: Optional[Any] = None,
    ) -> None:
        if checkpoint_manager is None:
            raise ValueError("checkpoint_manager is required")
        self.checkpoint_manager = checkpoint_manager
        self.model = model
        self.task = task
        self.state = state
        self.policy = policy
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.ema_model = ema_model
        self.early_stopper = early_stopper
        self.best_model_tracker = best_model_tracker
        self.logger = logger
        self.event_logger = event_logger
        self._optim_runtime: StandardOptimRuntime | OptimPhaseController | None = None

    @classmethod
    def from_runtime(cls, *, optim_runtime: StandardOptimRuntime | OptimPhaseController, **kwargs) -> Self:
        plugin = cls(**kwargs)
        plugin._optim_runtime = optim_runtime
        return plugin

    def register(self, hooks: RunnerHooks) -> None:
        hooks.set_hook_bundle(
            (
                ("after_validation", self.after_validation),
                ("boundary_cursor", self.at_boundary_cursor),
            ),
            provider_id="checkpoint.v1",
        )

    def restore_if_requested(self, device: torch.device) -> bool:
        """Restore the composed checkpoint when a checkpoint path is configured."""
        checkpoint_file = self.policy.restore_path
        validate_checkpoint_restore(checkpoint_file, self.checkpoint_manager.save_dir, self.policy.resume_mode)
        if checkpoint_file is None:
            return False

        self.checkpoint_manager.load(
            checkpoint_file,
            device,
            self.model,
            self.task,
            self.optimizer,
            self.scheduler,
            self.ema_model,
            self.state,
            self.early_stopper,
            self.best_model_tracker,
            **({"resume_mode": "fork"} if self.policy.resume_mode == "fork" else {}),
        )
        if self.logger is not None:
            self.logger.info(f"Loaded checkpoint from {checkpoint_file}")
        return True

    def after_validation(self, context: ValidationHookContext) -> None:
        if context.is_best:
            self._save("best", self.state.current_train_loss)

    def at_boundary_cursor(self, context: RunnerBoundaryContext) -> None:
        is_due = _is_periodic_trigger(
            run_mode=context.run_mode,
            interval=self.policy.save_interval,
            global_step=context.global_step,
            epoch=context.epoch,
            is_epoch_end=context.is_epoch_end,
        )
        completion_save = context.terminal_candidate and self.policy.completion_save
        if not (is_due or completion_save):
            return
        self._save("regular", context.latest_train_loss)

    def _guard_save_nan(self, latest_train_loss: Optional[float]):
        local_nan = latest_train_loss is not None and math.isnan(latest_train_loss)
        phase_state = error = None
        if isinstance(self._optim_runtime, OptimPhaseController):
            try:
                phase_state = self._optim_runtime.phase_state_dict()
            except Exception as exc:
                error = (type(exc).__name__, str(exc))
        reports = _gather_reports((local_nan, error))
        source_ranks = [rank for rank, (nan, _) in enumerate(reports) if nan]
        if source_ranks:
            raise RuntimeError(f"NaN detected before checkpoint persistence on ranks={source_ranks}.")
        for rank, (_, error) in enumerate(reports):
            if error is not None:
                raise RuntimeError(f"Checkpoint phase validation failed on rank {rank}: {error[0]}: {error[1]}")
        return phase_state

    def _save(self, checkpoint_type: str, latest_train_loss: Optional[float]) -> None:
        phase_state = self._guard_save_nan(latest_train_loss)
        runtime = self._optim_runtime
        optimizer, scheduler = self.optimizer, self.scheduler
        extra = {}
        if isinstance(runtime, OptimPhaseController):
            optimizer, scheduler = runtime.optimizer, None
            extra["optim_phase_state"] = phase_state
        elif runtime is not None:
            optimizer, scheduler = runtime.optimizer, runtime.scheduler
        checkpoint_path = self.checkpoint_manager.save(
            self.state,
            self.model,
            self.task,
            optimizer,
            scheduler,
            self.ema_model,
            self.early_stopper,
            self.best_model_tracker,
            is_best=(checkpoint_type == "best"),
            **extra,
        )
        if checkpoint_type == "best":
            self.state.best_ckp_file = Path(checkpoint_path).name
        self._write_checkpoint_record(checkpoint_type, checkpoint_path)

    def _write_checkpoint_record(self, checkpoint_type: str, checkpoint_path: str) -> None:
        local_error = None
        if self.checkpoint_manager.rank == 0:
            try:
                path = str(Path(checkpoint_path).resolve())
                if self.logger is not None:
                    self.logger.info(f"[Checkpoint Saved] type={checkpoint_type} path={path}")
                if self.event_logger is not None:
                    self.event_logger.write(
                        {
                            "event": "checkpoint_saved",
                            "epoch": self.state.epoch,
                            "global_step": self.state.global_step,
                            "type": checkpoint_type,
                            "path": path,
                        }
                    )
            except Exception as error:
                local_error = (type(error).__name__, str(error))
        for rank, error in enumerate(_gather_reports(local_error)):
            if error is not None:
                raise RuntimeError(f"Checkpoint logging failed on rank {rank}: {error[0]}: {error[1]}")


def _gather_reports(local):
    if not (dist.is_available() and dist.is_initialized()):
        return [local]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return gathered
