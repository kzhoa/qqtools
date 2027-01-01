import copy
import math
import re
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Self

import torch
import torch.distributed as dist
import torch.nn as nn

from qqtools.torch.optim.schedule_free_adamw import SCHEDULE_FREE_ADAMW_KIND, _any_non_finite
from qqtools.utils.atomic_file import atomic_output_file
from qqtools.version import __version__

from ...entry_utils.qema import qEMA, validate_ema_state_dict
from ...task.qtask import qTaskBase
from ..hooks import RunnerBoundaryContext, RunnerHooks, ValidationHookContext
from .common import _is_periodic_trigger
from .optim_runtime import (
    OPTIM_RUNTIME_KINDS,
    BoundRuntime,
    OptimRuntime,
    PlanRuntime,
    RuntimeKind,
    _move_to_device,
    validate_checkpoint_restore,
)
from .types import RunningState


def _move_extra_state(state_dict: Mapping[str, Any], device: torch.device) -> Mapping[str, Any]:
    extra_keys = [k for k in state_dict if isinstance(k, str) and (k == "_extra_state" or k.endswith("._extra_state"))]
    if not extra_keys:
        return state_dict
    copied = copy.copy(state_dict)
    for key in extra_keys:
        copied[key] = _move_to_device(copied[key], device)
    return copied


def _preflight_state_dict(module: nn.Module, state_dict: Any, label: str) -> None:
    expected = module.state_dict()
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"{label} must be a mapping")
    optional_bn_keys = {
        f"{name}.num_batches_tracked" if name else "num_batches_tracked"
        for name, submodule in module.named_modules()
        if isinstance(submodule, nn.modules.batchnorm._BatchNorm)
    } & expected.keys()
    extra_keys = state_dict.keys() - expected.keys()
    missing_keys = expected.keys() - state_dict.keys() - optional_bn_keys
    if extra_keys or missing_keys:
        raise ValueError(f"{label} key mismatch: {extra_keys | missing_keys}")
    for key, target in expected.items():
        if key not in state_dict:
            continue
        value = state_dict[key]
        if isinstance(target, torch.Tensor):
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{label}.{key} tensor type mismatch")
            for attr in ("shape", "layout", "is_meta", "is_quantized"):
                if getattr(value, attr) != getattr(target, attr):
                    raise ValueError(f"{label}.{key} tensor {attr} mismatch")
        elif type(value) is not type(target):
            raise ValueError(f"{label}.{key} type mismatch")


def _exact_value_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, float) and isinstance(right, float) and math.isnan(left) and math.isnan(right):
        return True
    return left == right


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


def _checkpoint_is_schedule_free(checkpoint: Mapping[str, Any]) -> bool:
    opt_state = checkpoint.get("optimizer_state_dict")
    if isinstance(opt_state, Mapping):
        groups = opt_state.get("param_groups")
        if isinstance(groups, list) and any(
            isinstance(g, Mapping) and g.get("qqtools_kind") == SCHEDULE_FREE_ADAMW_KIND for g in groups
        ):
            return True
    plan_state = checkpoint.get("optim_plan_state")
    if isinstance(plan_state, Mapping):
        plan = plan_state.get("plan")
        if isinstance(plan, Mapping):
            phases = plan.get("phases")
            if isinstance(phases, list) and any(
                isinstance(p, Mapping) and p.get("optimizer") == SCHEDULE_FREE_ADAMW_KIND for p in phases
            ):
                return True
    return False


def _validate_schedule_free_model_state(
    state_dict: Mapping[str, Any],
    *,
    target_model: nn.Module | None = None,
    location: str = "Checkpoint",
) -> None:
    """Validate finiteness and destination dtype representability of all model tensors."""
    tensors: list[torch.Tensor] = []
    cast_pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    target_state = target_model.state_dict() if target_model is not None else None
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        if value.is_floating_point() or value.is_complex():
            tensors.append(value.resolve_conj() if value.is_complex() else value)
        if target_state is not None and key in target_state:
            dst = target_state[key]
            if (
                isinstance(dst, torch.Tensor)
                and (dst.is_floating_point() or dst.is_complex())
                and dst.dtype != value.dtype
                and value.numel() > 0
            ):
                cast_pairs.append((key, value, dst))
    if tensors and _any_non_finite(tensors):
        raise ValueError(f"{location} model_state_dict contains non-finite values for ScheduleFreeAdamW.")
    for key, value, dst in cast_pairs:
        dst_real_dtype = dst.real.dtype if dst.is_complex() else dst.dtype
        if value.is_complex():
            src_real = torch.view_as_real(value.resolve_conj())
        elif value.is_floating_point():
            src_real = value
        else:
            src_real = value.to(torch.float64)
        if float(src_real.abs().amax().item()) > float(torch.finfo(dst_real_dtype).max):
            raise ValueError(
                f"{location} model_state_dict[{key!r}] overflows destination dtype {dst.dtype} for ScheduleFreeAdamW."
            )


def _validate_runtime_kind(checkpoint: Mapping[str, Any], *, expected_runtime_kind: str | None) -> RuntimeKind:
    if "optim_runtime_kind" not in checkpoint:
        saved_ver = checkpoint.get("qqtools_version") or "<1.6.0 (unversioned)"
        raise ValueError(
            f"Incompatible training checkpoint from qqtools {saved_ver} (missing 'optim_runtime_kind'; "
            f"current qqtools {__version__}). Finish legacy runs on qqtools 1.5.6, or start a new 1.6.0 "
            "run from its model weights using 'init_file'."
        )
    ckpt_kind = checkpoint["optim_runtime_kind"]
    if not isinstance(ckpt_kind, str) or ckpt_kind not in OPTIM_RUNTIME_KINDS:
        raise ValueError(
            f"Unsupported checkpoint optim_runtime_kind={ckpt_kind!r}; expected one of {sorted(OPTIM_RUNTIME_KINDS)}."
        )
    if expected_runtime_kind is not None and ckpt_kind != expected_runtime_kind:
        raise ValueError(
            f"Checkpoint optim_runtime_kind={ckpt_kind!r} does not match configured runtime kind "
            f"{expected_runtime_kind!r}."
        )
    return ckpt_kind  # type: ignore[return-value]


def _coerce_bound_runtime(
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    *,
    step_on: Optional[str] = None,
    distributed: bool = False,
) -> Optional[BoundRuntime]:
    if optimizer is None:
        if scheduler is not None:
            raise ValueError("Cannot bind a scheduler without an optimizer.")
        return None
    if step_on is None and scheduler is not None:
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            step_on = "valid_end"
        else:
            step_on = getattr(scheduler, "step_on", None) or "optimizer_step"
    return BoundRuntime(optimizer, scheduler, step_on=step_on, distributed=distributed)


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


_UNSET = object()


class CheckpointManager:
    def __init__(
        self,
        save_dir: str,
        rank: int = 0,
        keep_only_latest_regular: bool = False,
        *,
        distributed: bool = False,
    ):
        self.save_dir = Path(save_dir)
        self.rank = rank
        self.keep_only_latest_regular = keep_only_latest_regular
        self.distributed = bool(distributed)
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
        optim_runtime: Optional[OptimRuntime] = None,
        _prevalidated_optim: Any = _UNSET,
    ) -> str:
        """Save on the owner and return its path on every participating rank."""
        is_distributed = self.distributed and dist.is_available() and dist.is_initialized()
        outcome = {"path": None, "error_type": None, "error_message": None}
        owner_error: Optional[BaseException] = None

        if self.rank == 0:
            try:
                if best_model_tracker is None:
                    best_model_tracker = best_model_manager
                if optim_runtime is not None and (optimizer is not None or scheduler is not None):
                    raise ValueError("CheckpointManager.save() cannot combine optim_runtime with optimizer/scheduler.")
                runtime = optim_runtime if optim_runtime is not None else _coerce_bound_runtime(optimizer, scheduler)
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
                    runtime,
                    ema_model,
                    early_stopper,
                    best_model_tracker,
                    filename=filename,
                    is_best=is_best,
                    prevalidated_optim=_prevalidated_optim,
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

    def _rotate_checkpoint(self, old_ckp_file_or_path: Optional[str], new_ckp_path: Path) -> None:
        """Delete the old checkpoint file as best-effort post-publication cleanup."""
        try:
            if not isinstance(old_ckp_file_or_path, (str, Path)) or not old_ckp_file_or_path:
                return
            old_ckp_path = Path(old_ckp_file_or_path)
            if not old_ckp_path.is_absolute():
                old_ckp_path = self.save_dir / old_ckp_path
            resolved = old_ckp_path.resolve()
            if resolved.parent != self.save_dir.resolve() or old_ckp_path.is_symlink():
                return
            if not re.fullmatch(r"(?:best_)?epoch[0-9]+_step[0-9]+\.pt", resolved.name):
                return
            if resolved.is_file() and resolved != new_ckp_path.resolve():
                old_ckp_path.unlink()
        except Exception:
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
        optim_runtime: Optional[OptimRuntime] = None,
    ):
        """Load bound checkpoints after validating envelope and runtime invariants."""
        _validate_resume_mode(resume_mode)
        validate_checkpoint_restore(checkpoint_path, self.save_dir, resume_mode)
        if checkpoint_path is None:
            raise FileNotFoundError("Checkpoint file not found: None")
        if optim_runtime is not None and (optimizer is not None or scheduler is not None):
            raise ValueError("CheckpointManager.load() cannot combine optim_runtime with optimizer/scheduler.")
        if isinstance(optim_runtime, PlanRuntime):
            raise ValueError(
                "Plan checkpoints ('optim_runtime_kind=\"plan\"') must be restored via "
                "OptimController.from_checkpoint() or train_runner(), not direct CheckpointManager.load()."
            )
        runtime = optim_runtime if optim_runtime is not None else _coerce_bound_runtime(optimizer, scheduler)
        if best_model_tracker is None:
            best_model_tracker = best_model_manager
        checkpoint = self.read_checkpoint(checkpoint_path, map_location="cpu")

        if checkpoint.get("optim_runtime_kind") == "plan":
            raise ValueError(
                "Plan checkpoints ('optim_runtime_kind=\"plan\"') must be restored via "
                "OptimController.from_checkpoint() or train_runner(), not direct CheckpointManager.load()."
            )
        self.preflight_training_state(
            checkpoint,
            model=model,
            ema_model=ema_model,
            expected_runtime_kind="bound",
            checkpoint_path=checkpoint_path,
            best_model_tracker=best_model_tracker,
            early_stopper=early_stopper,
            resume_mode=resume_mode,
            require_finite_model_state=bool(runtime is not None and runtime.uses_schedule_free),
        )
        self.restore_training_state(
            checkpoint,
            model=model,
            task=task,
            state=state,
            ema_model=ema_model,
            device=device,
            optim_runtime=runtime,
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
        expected_runtime_kind: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        best_model_tracker: Optional[Any] = None,
        early_stopper: Optional[Any] = None,
        resume_mode: Literal["resume", "fork"] = "resume",
        require_finite_model_state: bool = False,
    ) -> RuntimeKind:
        _validate_resume_mode(resume_mode)
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Checkpoint payload must be a mapping.")
        ckpt_kind = _validate_runtime_kind(checkpoint, expected_runtime_kind=expected_runtime_kind)
        location = f"Checkpoint '{checkpoint_path}'" if checkpoint_path is not None else "Checkpoint"
        saved_state = checkpoint.get("state")
        if not isinstance(saved_state, Mapping):
            raise ValueError(f"{location} is missing mapping 'state'.")
        for clock_key in ("epoch", "global_step", "batch_idx_in_epoch"):
            clock_val = saved_state.get(clock_key)
            if type(clock_val) is not int or clock_val < 0:
                raise ValueError(f"{location} state.{clock_key} must be a non-negative integer, got {clock_val!r}.")

        if ckpt_kind == "plan":
            if "optim_plan_state" not in checkpoint or not isinstance(checkpoint["optim_plan_state"], Mapping):
                raise ValueError(f"{location} with optim_runtime_kind='plan' requires mapping 'optim_plan_state'.")
            if "scheduler_state_dict" not in checkpoint or checkpoint["scheduler_state_dict"] is not None:
                raise ValueError(f"{location} with optim_runtime_kind='plan' requires scheduler_state_dict=None.")
            if checkpoint.get("optimizer_state_dict") is None:
                raise ValueError(f"{location} with optim_runtime_kind='plan' is missing 'optimizer_state_dict'.")
            if "model_state_dict" not in checkpoint:
                raise ValueError(f"{location} is missing required key: 'model_state_dict'")
            _preflight_state_dict(model, checkpoint["model_state_dict"], "model_state_dict")
        else:
            for required_key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
                if required_key not in checkpoint:
                    raise ValueError(f"{location} is missing required key: {required_key!r}")
            _preflight_state_dict(model, checkpoint["model_state_dict"], "model_state_dict")

        if _checkpoint_is_schedule_free(checkpoint):
            if ema_model is not None:
                raise ValueError(f"{location} uses ScheduleFreeAdamW and cannot be restored with EMA enabled.")
            if checkpoint.get("ema_state_dict") is not None:
                raise ValueError(f"{location} uses ScheduleFreeAdamW and must not contain 'ema_state_dict'.")
            if checkpoint.get("scheduler_state_dict") is not None:
                raise ValueError(f"{location} uses ScheduleFreeAdamW and requires scheduler_state_dict=None.")
            _validate_schedule_free_model_state(checkpoint["model_state_dict"], target_model=model, location=location)
        elif require_finite_model_state:
            _validate_schedule_free_model_state(checkpoint["model_state_dict"], target_model=model, location=location)

        if ema_model is not None and checkpoint.get("ema_state_dict") is None:
            raise ValueError(
                f"EMA is enabled for checkpoint resume, but {location.lower()} "
                "does not contain 'ema_state_dict'. Disable EMA to resume this checkpoint, "
                "or use 'init_file' to start a new EMA run from its model weights."
            )
        if ema_model is not None:
            validate_ema_state_dict(ema_model, checkpoint["ema_state_dict"], require_complete=True)

        if resume_mode == "resume":
            self._preflight_resume_trackers(checkpoint, best_model_tracker, early_stopper)

        return ckpt_kind

    @staticmethod
    def _preflight_resume_trackers(
        checkpoint: Mapping[str, Any],
        best_model_tracker: Optional[Any],
        early_stopper: Optional[Any],
    ) -> None:
        if best_model_tracker is not None and "best_model_state_dict" in checkpoint:
            saved_best = checkpoint["best_model_state_dict"]
            if not isinstance(saved_best, Mapping):
                raise ValueError("Checkpoint 'best_model_state_dict' must be a mapping.")
            required_best_keys = ("target", "mode", "min_delta", "best_metric", "best_epoch", "best_step")
            missing_best_keys = [key for key in required_best_keys if key not in saved_best]
            if missing_best_keys:
                raise ValueError(
                    f"Checkpoint 'best_model_state_dict' is missing required key(s): {missing_best_keys!r}."
                )
            saved_best_metric = saved_best["best_metric"]
            if saved_best_metric is not None and (
                isinstance(saved_best_metric, bool) or not isinstance(saved_best_metric, (int, float))
            ):
                raise ValueError(
                    f"Checkpoint 'best_model_state_dict.best_metric' must be numeric or None, got {saved_best_metric!r}."
                )
            for coord_key in ("best_epoch", "best_step"):
                coord_val = saved_best[coord_key]
                if isinstance(coord_val, bool) or not isinstance(coord_val, int) or coord_val < 0:
                    raise ValueError(
                        f"Checkpoint 'best_model_state_dict.{coord_key}' must be a non-negative integer, got {coord_val!r}."
                    )
            saved_policy = (saved_best["target"], saved_best["mode"], saved_best["min_delta"])
            current_policy = (best_model_tracker.target, best_model_tracker.mode, best_model_tracker.min_delta)
            if not all(_exact_value_equal(a, b) for a, b in zip(saved_policy, current_policy)):
                raise ValueError(
                    "Checkpoint best-model policy mismatch on resume: "
                    f"checkpoint={saved_policy!r}, configured={current_policy!r}. "
                    "Use runner.resume_mode='fork' to change checkpoint selection policy."
                )
            saved_state = checkpoint.get("state")
            if isinstance(saved_state, Mapping):
                expected_state_best = {
                    "best_monitored_metric": saved_best_metric,
                    "best_epoch": saved_best["best_epoch"],
                    "best_step": saved_best["best_step"],
                    "best_monitored_key": saved_best["target"] if saved_best_metric is not None else None,
                }
                mismatches = [
                    (field_name, saved_state[field_name], expected_val)
                    for field_name, expected_val in expected_state_best.items()
                    if field_name in saved_state and not _exact_value_equal(saved_state[field_name], expected_val)
                ]
                if mismatches:
                    raise ValueError(
                        f"Checkpoint state best fields contradict best_model_state_dict: mismatches={mismatches!r}."
                    )

        if early_stopper is not None and "earlystop_state_dict" in checkpoint:
            saved_early_stop = checkpoint["earlystop_state_dict"]
            if not isinstance(saved_early_stop, Mapping):
                raise ValueError("Checkpoint 'earlystop_state_dict' must be a mapping.")
            saved_counters = saved_early_stop.get("counters")
            saved_extremums = saved_early_stop.get("extremums")
            if not isinstance(saved_counters, Mapping) or not isinstance(saved_extremums, Mapping):
                raise ValueError("Checkpoint 'earlystop_state_dict' must contain 'counters' and 'extremums'.")
            expected_targets = set(early_stopper.patiences)
            if set(saved_counters) != expected_targets or set(saved_extremums) != expected_targets:
                raise ValueError(
                    "Checkpoint early-stop target mismatch on resume: "
                    f"checkpoint_counters={sorted(saved_counters)!r}, "
                    f"checkpoint_extremums={sorted(saved_extremums)!r}, "
                    f"configured={sorted(expected_targets)!r}. "
                    "Use runner.resume_mode='fork' to change early-stop target."
                )
            for target_key in sorted(expected_targets):
                counter_val = saved_counters[target_key]
                if isinstance(counter_val, bool) or not isinstance(counter_val, int) or counter_val < 0:
                    raise ValueError(
                        f"Checkpoint 'earlystop_state_dict.counters[{target_key!r}]' must be a non-negative integer, "
                        f"got {counter_val!r}."
                    )
                extremum_val = saved_extremums[target_key]
                if extremum_val is not None and (
                    isinstance(extremum_val, bool) or not isinstance(extremum_val, (int, float))
                ):
                    raise ValueError(
                        f"Checkpoint 'earlystop_state_dict.extremums[{target_key!r}]' must be numeric or None, "
                        f"got {extremum_val!r}."
                    )

    def restore_training_state(
        self,
        checkpoint: Mapping[str, Any],
        *,
        model: nn.Module,
        task: qTaskBase,
        state: Optional[RunningState],
        ema_model: Optional[qEMA],
        device: torch.device,
        optim_runtime: Optional[OptimRuntime] = None,
        early_stopper: Optional[Any] = None,
        best_model_tracker: Optional[Any] = None,
        resume_mode: Literal["resume", "fork"] = "resume",
    ) -> None:
        """Apply CPU-staged state after envelope preflight and runtime validation."""
        _validate_resume_mode(resume_mode)
        fork_cursor = _extract_fork_cursor(checkpoint) if resume_mode == "fork" else None

        saved_state_dict = checkpoint.get("state")
        saved_step = saved_state_dict.get("global_step") if isinstance(saved_state_dict, Mapping) else 0
        validated_hybrid = None
        if isinstance(optim_runtime, BoundRuntime):
            validated_hybrid = optim_runtime.validate_and_prepare_restore(
                checkpoint,
                model=model,
                resume_mode=resume_mode,
                saved_step=saved_step if type(saved_step) is int else 0,
            )

        model.load_state_dict(_move_extra_state(checkpoint["model_state_dict"], device))
        if isinstance(optim_runtime, BoundRuntime):
            optim_runtime.apply_restored_state(
                checkpoint,
                device=device,
                resume_mode=resume_mode,
                validated_hybrid=validated_hybrid,
            )
        if ema_model is not None:
            ema_model.load_state_dict(_move_extra_state(checkpoint["ema_state_dict"], device))

        if resume_mode == "fork":
            if state is not None:
                assert fork_cursor is not None
                state.from_dict(vars(RunningState(**fork_cursor)))
            self.latest_regular_ckp_file = None
        else:
            if "state" in checkpoint and state is not None:
                state.from_dict(checkpoint["state"])
            if "earlystop_state_dict" in checkpoint and early_stopper is not None:
                early_stopper.load_state_dict(checkpoint["earlystop_state_dict"])
            if "best_model_state_dict" in checkpoint and best_model_tracker is not None:
                best_model_tracker.load_state_dict(checkpoint["best_model_state_dict"])
            if best_model_tracker is not None and state is not None:
                state.project_best(best_model_tracker)
            if "latest_regular_ckp_file" in checkpoint and self.keep_only_latest_regular:
                self.latest_regular_ckp_file = checkpoint["latest_regular_ckp_file"]

        if "task_state_dict" in checkpoint and task.has_implemented("load_state_dict"):
            task.load_state_dict(_move_to_device(checkpoint["task_state_dict"], device))

    def _create_checkpoint_dict(
        self,
        state: RunningState,
        model: nn.Module,
        task: qTaskBase,
        optim_runtime: Optional[OptimRuntime],
        ema_model: Optional[qEMA],
        early_stopper: Optional[Any],
        best_model_tracker: Optional[Any],
        filename: str,
        is_best: bool,
        *,
        prevalidated_optim: Any = _UNSET,
    ) -> Dict[str, Any]:
        """Create checkpoint dictionary with uniform 1.6.0 envelope metadata and single clock in ``state``."""
        checkpoint: Dict[str, Any] = {
            "qqtools_version": __version__,
            "model_state_dict": model.state_dict(),
            "state": state.to_dict(),
        }
        if optim_runtime is not None:
            if optim_runtime.uses_schedule_free:
                if type(state.global_step) is not int or state.global_step < 0:
                    raise ValueError(
                        f"ScheduleFreeAdamW save requires non-negative int state.global_step, got {state.global_step!r}."
                    )
                if ema_model is not None:
                    raise ValueError("Cannot save ScheduleFreeAdamW checkpoint with ema_model.")
                _validate_schedule_free_model_state(checkpoint["model_state_dict"], location="Live")
            if prevalidated_optim is _UNSET:
                prevalidated_optim = optim_runtime.validate_before_save(model, expected_step=state.global_step)
            checkpoint.update(optim_runtime.checkpoint_payload(model, prevalidated=prevalidated_optim))
        else:
            checkpoint["optim_runtime_kind"] = "bound"
            checkpoint["optimizer_state_dict"] = None
            checkpoint["scheduler_state_dict"] = None

        if early_stopper is not None:
            checkpoint["earlystop_state_dict"] = early_stopper.state_dict()
        if best_model_tracker is not None:
            checkpoint["best_model_state_dict"] = best_model_tracker.state_dict()
        if ema_model is not None:
            checkpoint["ema_state_dict"] = ema_model.state_dict()
        if self.keep_only_latest_regular:
            checkpoint["latest_regular_ckp_file"] = filename if not is_best else self.latest_regular_ckp_file
        if task.has_implemented("state_dict"):
            checkpoint["task_state_dict"] = task.state_dict()

        return checkpoint


class CheckpointPlugin:
    """Runner-composed checkpoint capability."""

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
        *,
        optim_runtime: Optional[OptimRuntime] = None,
    ) -> None:
        if checkpoint_manager is None:
            raise ValueError("checkpoint_manager is required")
        if optim_runtime is not None and (optimizer is not None or scheduler is not None):
            raise ValueError("CheckpointPlugin cannot combine optim_runtime with optimizer/scheduler.")
        self.checkpoint_manager = checkpoint_manager
        self.model = model
        self.task = task
        self.state = state
        self.policy = policy
        self.ema_model = ema_model
        self.early_stopper = early_stopper
        self.best_model_tracker = best_model_tracker
        self.logger = logger
        self.event_logger = event_logger
        self._optim_runtime: Optional[OptimRuntime] = (
            optim_runtime
            if optim_runtime is not None
            else _coerce_bound_runtime(optimizer, scheduler, distributed=checkpoint_manager.distributed)
        )

    @classmethod
    def from_runtime(cls, *, optim_runtime: OptimRuntime, **kwargs) -> Self:
        return cls(optim_runtime=optim_runtime, **kwargs)

    def register(self, hooks: RunnerHooks) -> None:
        hooks.set_hook_bundle(
            (
                ("after_validation", self.after_validation),
                ("boundary_cursor", self.at_boundary_cursor),
            ),
            provider_id="checkpoint.v1",
        )

    def after_validation(self, context: ValidationHookContext) -> None:
        if context.is_best:
            self._save("best", context.latest_train_loss)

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
        prevalidated = error = None
        if self._optim_runtime is not None:
            try:
                prevalidated = self._optim_runtime.validate_before_save(
                    self.model, expected_step=self.state.global_step
                )
            except Exception as exc:
                error = (type(exc).__name__, str(exc))
        reports = _gather_reports((local_nan, error), distributed=self.checkpoint_manager.distributed)
        source_ranks = [rank for rank, (nan, _) in enumerate(reports) if nan]
        if source_ranks:
            raise RuntimeError(f"NaN detected before checkpoint persistence on ranks={source_ranks}.")
        label = "plan" if isinstance(self._optim_runtime, PlanRuntime) else "optimizer"
        for rank, (_, err) in enumerate(reports):
            if err is not None:
                raise RuntimeError(f"Checkpoint {label} validation failed on rank {rank}: {err[0]}: {err[1]}")
        return prevalidated

    def _guard_save_nan_loss(self, latest_train_loss: Optional[float]) -> None:
        local_nan = latest_train_loss is not None and math.isnan(latest_train_loss)
        reports = _gather_reports(local_nan, distributed=self.checkpoint_manager.distributed)
        source_ranks = [rank for rank, nan in enumerate(reports) if nan]
        if source_ranks:
            raise RuntimeError(f"NaN detected before checkpoint persistence on ranks={source_ranks}.")

    def _guard_save_optim(self):
        prevalidated = error = None
        if self._optim_runtime is not None:
            try:
                prevalidated = self._optim_runtime.validate_before_save(
                    self.model, expected_step=self.state.global_step
                )
            except Exception as exc:
                error = (type(exc).__name__, str(exc))
        reports = _gather_reports(error, distributed=self.checkpoint_manager.distributed)
        label = "plan" if isinstance(self._optim_runtime, PlanRuntime) else "optimizer"
        for rank, err in enumerate(reports):
            if err is not None:
                raise RuntimeError(f"Checkpoint {label} validation failed on rank {rank}: {err[0]}: {err[1]}")
        return prevalidated

    def _save(self, checkpoint_type: str, latest_train_loss: Optional[float]) -> None:
        uses_sf = bool(self._optim_runtime is not None and self._optim_runtime.uses_schedule_free)
        if not uses_sf:
            prevalidated = self._guard_save_nan(latest_train_loss)
            save_ctx = nullcontext()
        else:
            assert self._optim_runtime is not None
            self._guard_save_nan_loss(latest_train_loss)
            save_ctx = self._optim_runtime.eval_mode()
        with save_ctx:
            if uses_sf:
                prevalidated = self._guard_save_optim()
            checkpoint_path = self.checkpoint_manager.save(
                self.state,
                self.model,
                self.task,
                ema_model=self.ema_model,
                early_stopper=self.early_stopper,
                best_model_tracker=self.best_model_tracker,
                is_best=(checkpoint_type == "best"),
                optim_runtime=self._optim_runtime,
                _prevalidated_optim=prevalidated,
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
        for rank, error in enumerate(_gather_reports(local_error, distributed=self.checkpoint_manager.distributed)):
            if error is not None:
                raise RuntimeError(f"Checkpoint logging failed on rank {rank}: {error[0]}: {error[1]}")


def _gather_reports(local, *, distributed: bool = False):
    if not (distributed and dist.is_available() and dist.is_initialized()):
        return [local]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return gathered
