import copy
import math
import re
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Self, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn

from qqtools.torch.optim import HybridMuon
from qqtools.torch.optim.hybrid_muon import (
    HYBRID_MUON_KIND,
    HYBRID_MUON_REQUIRED_OPTION_KEYS,
    validate_hybrid_state_entry,
)
from qqtools.utils.atomic_file import atomic_output_file

from ...entry_utils.no_decay import compute_optimizer_param_group_names_hash
from ...entry_utils.optimizer import normalize_hybrid_muon_params
from ...entry_utils.phased_optim import (
    OptimPhaseController,
    OptimPhasePlan,
    expected_phase_state_keys,
    validate_phased_live_optimizer_state,
)
from ...entry_utils.qema import qEMA, validate_ema_state_dict
from ...entry_utils.scheduler import qSafeExprLR, qWarmupScheduler
from ...task.qtask import qTaskBase
from ..hooks import RunnerBoundaryContext, RunnerHooks, ValidationHookContext
from .common import _is_periodic_trigger
from .optim_setup import StandardHybridExpectation, StandardOptimRuntime, validate_checkpoint_restore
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


def _extract_strict_hybrid_global_step(checkpoint: Mapping[str, Any]) -> int:
    """Require complete progress cursor and matching global_step for standard HybridMuon recovery."""
    if "global_step" not in checkpoint:
        raise ValueError("HybridMuon checkpoint is missing top-level 'global_step'.")
    top_step = checkpoint["global_step"]
    if type(top_step) is not int or top_step < 0:
        raise ValueError(f"Checkpoint global_step must be a non-negative integer, got {top_step!r}.")
    saved_state = checkpoint.get("state")
    if not isinstance(saved_state, Mapping):
        raise ValueError("HybridMuon checkpoint is missing 'state' mapping.")
    for key in ("epoch", "global_step", "batch_idx_in_epoch"):
        if key not in saved_state:
            raise ValueError(f"HybridMuon checkpoint is missing 'state.{key}'.")
        val = saved_state[key]
        if type(val) is not int or val < 0:
            raise ValueError(f"Checkpoint state.{key} must be a non-negative integer, got {val!r}.")
    if top_step != saved_state["global_step"]:
        raise ValueError(
            f"Checkpoint global_step ({top_step}) disagrees with state.global_step ({saved_state['global_step']})."
        )
    return top_step


def _validate_standard_hybrid_pre_save(
    model: nn.Module,
    optimizer: HybridMuon,
    scheduler: Optional[Any],
    *,
    global_step: int,
    expectation: StandardHybridExpectation | None = None,
) -> str:
    """Validate live standard-mode HybridMuon optimizer, construction contract, model membership, and scheduler."""
    if type(global_step) is not int or global_step < 0:
        raise ValueError(f"Checkpoint global_step must be a non-negative integer, got {global_step!r}.")
    fresh_expected = global_step == 0
    optimizer.validate_live_integrity(fresh_expected=fresh_expected)
    names_hash = compute_optimizer_param_group_names_hash(model, optimizer)
    if names_hash is None:
        raise ValueError("Cannot save HybridMuon checkpoint: optimizer contains parameters not belonging to model.")

    for g_idx, group in enumerate(optimizer.param_groups):
        if "initial_lr" in group:
            raw_initial = group["initial_lr"]
            if (
                isinstance(raw_initial, bool)
                or not isinstance(raw_initial, (int, float))
                or not math.isfinite(float(raw_initial))
                or float(raw_initial) < 0.0
            ):
                raise ValueError(f"param_groups[{g_idx}].initial_lr must be a finite non-negative number.")

    if expectation is not None:
        if len(optimizer.param_groups) != len(expectation.group_params):
            raise ValueError(
                f"HybridMuon param_groups count ({len(optimizer.param_groups)}) does not match "
                f"construction count ({len(expectation.group_params)})."
            )
        if expectation.param_group_names_hash is not None and names_hash != expectation.param_group_names_hash:
            raise ValueError("HybridMuon parameter-group layout drifted from construction-time layout.")
        for g_idx, group in enumerate(optimizer.param_groups):
            expected_params = expectation.group_params[g_idx]
            live_params = group["params"]
            if len(live_params) != len(expected_params) or any(
                a is not b for a, b in zip(live_params, expected_params, strict=True)
            ):
                raise ValueError(f"param_groups[{g_idx}].params identity or order drifted from construction.")
            live_opts = normalize_hybrid_muon_params(
                {k: group[k] for k in HYBRID_MUON_REQUIRED_OPTION_KEYS if k in group},
                path=f"param_groups[{g_idx}]",
                require_min_root_lr=False,
            )
            for key, expected_val in expectation.group_options[g_idx].items():
                if live_opts[key] != expected_val:
                    raise ValueError(
                        f"param_groups[{g_idx}].{key} drifted from construction: "
                        f"live={live_opts[key]!r}, expected={expected_val!r}."
                    )
            if "initial_lr" in group:
                raw_initial = group["initial_lr"]
                if not math.isclose(float(raw_initial), expectation.initial_lrs[g_idx], rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(
                        f"param_groups[{g_idx}].initial_lr mismatch: live={raw_initial!r}, "
                        f"expected={expectation.initial_lrs[g_idx]!r}."
                    )

    if isinstance(scheduler, qWarmupScheduler):
        sched_state = scheduler.state_dict()
        init_lrs = (
            list(expectation.initial_lrs)
            if expectation is not None
            else [float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups]
        )
        scheduler.validate_strict_state_dict(
            sched_state,
            num_groups=len(optimizer.param_groups),
            expected_initial_lrs=init_lrs,
            saved_master_lr=float(optimizer.param_groups[0]["lr"]),
            global_step=global_step,
        )
    return names_hash


def _validate_standard_optimizer_restore(
    checkpoint: Mapping[str, Any],
    *,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    expectation: StandardHybridExpectation | None = None,
) -> str | None:
    """Validate bidirectional qqtools_kind and HybridMuon payload integrity before mutating model/optimizer."""
    if optimizer is None:
        return None
    optimizer_state = checkpoint.get("optimizer_state_dict")
    is_hybrid = isinstance(optimizer, HybridMuon)
    if not is_hybrid:
        if optimizer_state is None:
            return None
        if isinstance(optimizer_state, Mapping):
            saved_groups = optimizer_state.get("param_groups")
            if isinstance(saved_groups, Sequence) and not isinstance(saved_groups, (str, bytes)):
                for idx, group in enumerate(saved_groups):
                    if isinstance(group, Mapping) and "qqtools_kind" in group:
                        raise ValueError(
                            f"Checkpoint optimizer_state_dict.param_groups[{idx}] carries "
                            f"qqtools_kind={group['qqtools_kind']!r}, which cannot be restored into "
                            f"native optimizer {type(optimizer).__name__}."
                        )
        return None

    _preflight_state_dict(model, checkpoint["model_state_dict"], "model_state_dict")
    optimizer._validate_groups_and_capabilities()

    if optimizer_state is None:
        raise ValueError("Checkpoint is missing 'optimizer_state_dict' for HybridMuon restore.")
    if not isinstance(optimizer_state, Mapping):
        raise ValueError("Checkpoint 'optimizer_state_dict' must be a mapping for HybridMuon.")
    saved_state = optimizer_state.get("state")
    saved_groups = optimizer_state.get("param_groups")
    if not isinstance(saved_state, Mapping) or not isinstance(saved_groups, list):
        raise ValueError("Checkpoint 'optimizer_state_dict' must contain 'state' mapping and 'param_groups' list.")

    checkpoint_global_step = _extract_strict_hybrid_global_step(checkpoint)
    fresh_expected = checkpoint_global_step == 0

    if "optimizer_param_group_names_hash" not in checkpoint:
        raise ValueError("Checkpoint for HybridMuon requires 'optimizer_param_group_names_hash'.")
    saved_hash = checkpoint["optimizer_param_group_names_hash"]
    if not isinstance(saved_hash, str) or not saved_hash:
        raise ValueError("Checkpoint 'optimizer_param_group_names_hash' must be a non-empty string.")
    expected = (
        expectation if expectation is not None else StandardHybridExpectation.from_optimizer(optimizer, model=model)
    )
    current_hash = (
        expected.param_group_names_hash
        if expected.param_group_names_hash is not None
        else compute_optimizer_param_group_names_hash(model, optimizer)
    )
    if current_hash is None or current_hash != saved_hash:
        raise ValueError(
            "Checkpoint HybridMuon parameter-group layout mismatch: "
            "parameter names, grouping, or order differ from the checkpoint."
        )

    live_groups = optimizer.param_groups
    if len(saved_groups) != len(live_groups) or len(saved_groups) != len(expected.group_params):
        raise ValueError(
            f"Checkpoint HybridMuon param_groups count mismatch: saved={len(saved_groups)}, live={len(live_groups)}."
        )

    saved_master_lr: float | None = None
    flat_params: list[torch.Tensor] = []
    flat_use_muon: list[bool] = []
    flat_amsgrad: list[bool] = []
    saved_ids: list[int] = []

    for idx, (live_group, saved_group) in enumerate(zip(live_groups, saved_groups, strict=True)):
        path = f"optimizer_state_dict.param_groups[{idx}]"
        if not isinstance(saved_group, Mapping):
            raise ValueError(f"{path} must be a mapping.")
        if saved_group.get("qqtools_kind") != HYBRID_MUON_KIND:
            raise ValueError(
                f"{path}.qqtools_kind must be {HYBRID_MUON_KIND!r}, got {saved_group.get('qqtools_kind')!r}."
            )
        expected_use_muon, expected_decay_exempt = optimizer._expected_group_roles[idx]
        if saved_group.get("use_muon") is not expected_use_muon:
            raise ValueError(f"{path}.use_muon mismatch.")
        if "decay_exempt" not in saved_group or saved_group.get("decay_exempt") is not expected_decay_exempt:
            raise ValueError(f"{path}.decay_exempt mismatch.")
        pids = saved_group.get("params")
        if not isinstance(pids, list) or len(pids) != len(expected.group_params[idx]):
            raise ValueError(f"{path}.params count mismatch.")
        saved_ids.extend(pids)

        missing_keys = [k for k in HYBRID_MUON_REQUIRED_OPTION_KEYS if k not in saved_group]
        if missing_keys:
            raise ValueError(f"{path} is missing required HybridMuon option(s): {missing_keys}.")
        saved_opts = normalize_hybrid_muon_params(
            {k: saved_group[k] for k in HYBRID_MUON_REQUIRED_OPTION_KEYS},
            path=path,
            require_min_root_lr=False,
        )
        for key, expected_val in expected.group_options[idx].items():
            if saved_opts[key] != expected_val:
                raise ValueError(f"{path}.{key} mismatch: saved={saved_opts[key]!r}, live={expected_val!r}.")

        if saved_master_lr is None:
            saved_master_lr = saved_opts["lr"]
        elif not math.isclose(saved_opts["lr"], saved_master_lr, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"{path}.lr disagrees with master lr across HybridMuon groups.")

        live_initial = expected.initial_lrs[idx]
        if "initial_lr" in saved_group:
            saved_initial = saved_group["initial_lr"]
            if (
                isinstance(saved_initial, bool)
                or not isinstance(saved_initial, (int, float))
                or not math.isfinite(float(saved_initial))
                or float(saved_initial) < 0.0
            ):
                raise ValueError(f"{path}.initial_lr must be a finite non-negative number.")
            if not math.isclose(float(saved_initial), live_initial, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"{path}.initial_lr mismatch: saved={saved_initial!r}, live={live_initial!r}.")

        for param in live_group["params"]:
            flat_params.append(param)
            flat_use_muon.append(expected_use_muon)
            flat_amsgrad.append(expected.group_options[idx]["amsgrad"])

    if any(type(pid) is not int or pid != i for i, pid in enumerate(saved_ids)):
        raise ValueError("Checkpoint HybridMuon optimizer_state_dict requires sequential integer parameter IDs.")

    for pid, entry in saved_state.items():
        if type(pid) is not int or not 0 <= pid < len(flat_params):
            raise ValueError(f"Unknown parameter ID {pid!r} in HybridMuon optimizer_state_dict['state'].")
        validate_hybrid_state_entry(
            entry,
            flat_params[pid],
            use_muon=flat_use_muon[pid],
            amsgrad=flat_amsgrad[pid],
            path=f"optimizer_state_dict.state[{pid}]",
            check_device=False,
            check_finite=True,
            fresh_expected=fresh_expected,
        )

    assert saved_master_lr is not None
    scheduler_state = checkpoint.get("scheduler_state_dict")
    if isinstance(scheduler, qWarmupScheduler):
        if scheduler_state is None:
            if scheduler.main_scheduler is not None or scheduler.warmup_steps > 0:
                raise ValueError("Checkpoint is missing scheduler_state_dict for active scheduler.")
            if not math.isclose(saved_master_lr, expected.initial_lrs[0], rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(
                    f"Checkpoint saved master lr ({saved_master_lr!r}) disagrees with initial lr "
                    f"({expected.initial_lrs[0]!r}) while scheduler is disabled."
                )
        else:
            scheduler.validate_strict_state_dict(
                scheduler_state,
                num_groups=len(live_groups),
                expected_initial_lrs=expected.initial_lrs,
                saved_master_lr=saved_master_lr,
                global_step=checkpoint_global_step,
            )
    return current_hash


def generate_checkpoint_filename(epoch: int, global_step: int, is_best: bool = False) -> str:
    prefix = "best_" if is_best else ""
    return f"{prefix}epoch{epoch}_step{global_step}.pt"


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
        optim_phase_state: Optional[Mapping[str, Any]] = None,
        _validated_hybrid_names_hash: Optional[str] = None,
        _validated_phase_save: bool = False,
    ) -> str:
        """Save on the owner and return its path on every participating rank."""
        is_distributed = self.distributed and dist.is_available() and dist.is_initialized()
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
                    _validated_hybrid_names_hash=_validated_hybrid_names_hash,
                    _validated_phase_save=_validated_phase_save,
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
            checkpoint,
            model=model,
            ema_model=ema_model,
            phased=False,
            checkpoint_path=checkpoint_path,
            best_model_tracker=best_model_tracker,
            early_stopper=early_stopper,
            resume_mode=resume_mode,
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
        best_model_tracker: Optional[Any] = None,
        early_stopper: Optional[Any] = None,
        resume_mode: Literal["resume", "fork"] = "resume",
    ) -> None:
        _validate_resume_mode(resume_mode)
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

        if resume_mode == "resume":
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
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        early_stopper: Optional[Any] = None,
        best_model_tracker: Optional[Any] = None,
        resume_mode: Literal["resume", "fork"] = "resume",
        hybrid_expectation: Optional[StandardHybridExpectation] = None,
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

        validated_hybrid_hash = _validate_standard_optimizer_restore(
            checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            expectation=hybrid_expectation,
        )

        optimizer_state = checkpoint.get("optimizer_state_dict")
        if (
            validated_hybrid_hash is None
            and "optimizer_param_group_names_hash" in checkpoint
            and optimizer_state is not None
            and optimizer is not None
        ):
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
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        ema_model: Optional[qEMA],
        early_stopper: Optional[Any],
        best_model_tracker: Optional[Any],
        filename: str,
        is_best: bool,
        *,
        optim_phase_state: Optional[Mapping[str, Any]] = None,
        _validated_hybrid_names_hash: Optional[str] = None,
        _validated_phase_save: bool = False,
    ) -> Dict[str, Any]:
        """Create checkpoint dictionary with current model state."""
        standard_hybrid_names_hash: str | None = _validated_hybrid_names_hash
        if isinstance(optimizer, HybridMuon) and optim_phase_state is None and standard_hybrid_names_hash is None:
            standard_hybrid_names_hash = _validate_standard_hybrid_pre_save(
                model,
                optimizer,
                scheduler,
                global_step=state.global_step,
            )

        if optim_phase_state is not None and not _validated_phase_save:
            if optimizer is None:
                raise ValueError("Phased checkpoints require an optimizer")
            if not isinstance(optim_phase_state, Mapping):
                raise ValueError("optim_phase_state must be a mapping")
            steps = optim_phase_state.get("completed_steps")
            if type(steps) is not int or steps < 0 or type(state.global_step) is not int or steps != state.global_step:
                raise ValueError("optim_phase_state.completed_steps must equal global_step")
            base_keys = {"version", "completed_steps", "param_group_names_hash", "plan"}
            if not base_keys.issubset(optim_phase_state) or (
                set(optim_phase_state) - (base_keys | {"hybrid_layout_hash"})
            ):
                raise ValueError("Invalid optim_phase_state keys")
            version = optim_phase_state["version"]
            if type(version) is not int or version != 1:
                raise ValueError("Unsupported optim_phase_state.version")
            names_hash = optim_phase_state["param_group_names_hash"]
            if not isinstance(names_hash, str) or not names_hash:
                raise ValueError("Expected a non-empty param_group_names_hash")
            saved_plan = OptimPhasePlan.from_dict(optim_phase_state["plan"])
            if set(optim_phase_state) != expected_phase_state_keys(saved_plan):
                raise ValueError("Invalid optim_phase_state keys")
            if saved_plan.has_hybrid_muon:
                hybrid_hash = optim_phase_state["hybrid_layout_hash"]
                if not isinstance(hybrid_hash, str) or not hybrid_hash:
                    raise ValueError("Expected a non-empty hybrid_layout_hash")
            if steps > saved_plan.budget:
                raise ValueError("completed_steps exceeds plan budget")
            if compute_optimizer_param_group_names_hash(model, optimizer) is None:
                raise ValueError("Cannot save phased checkpoint: optimizer contains parameters not belonging to model.")
            fresh_expected = steps == 0 or saved_plan.action_at(steps) != "keep"
            active_phase = saved_plan.phases[saved_plan.phase_index_at(steps)]
            validate_phased_live_optimizer_state(optimizer, active_phase, fresh_expected=fresh_expected)

        checkpoint = {
            "epoch": state.epoch,
            "global_step": state.global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler and optim_phase_state is None else None,
            "state": state.to_dict(),
        }

        if optim_phase_state is None and optimizer is not None:
            names_hash = (
                standard_hybrid_names_hash
                if standard_hybrid_names_hash is not None
                else compute_optimizer_param_group_names_hash(model, optimizer)
            )
            if names_hash is not None:
                checkpoint["optimizer_param_group_names_hash"] = names_hash

        if optim_phase_state is not None:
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
        self._hybrid_expectation: StandardHybridExpectation | None = (
            StandardHybridExpectation.from_optimizer(optimizer, model=model)
            if isinstance(optimizer, HybridMuon)
            else None
        )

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
        phase_state = validated_hybrid_names_hash = error = None
        if isinstance(self._optim_runtime, OptimPhaseController):
            try:
                self._optim_runtime.validate_model_binding(self.model)
                phase_state = self._optim_runtime.phase_state_dict()
            except Exception as exc:
                error = (type(exc).__name__, str(exc))
        else:
            live_optimizer = self._optim_runtime.optimizer if self._optim_runtime is not None else self.optimizer
            live_scheduler = self._optim_runtime.scheduler if self._optim_runtime is not None else self.scheduler
            expectation = (
                self._optim_runtime.hybrid_expectation
                if isinstance(self._optim_runtime, StandardOptimRuntime)
                else self._hybrid_expectation
            )
            if isinstance(live_optimizer, HybridMuon):
                try:
                    validated_hybrid_names_hash = _validate_standard_hybrid_pre_save(
                        self.model,
                        live_optimizer,
                        live_scheduler,
                        global_step=self.state.global_step,
                        expectation=expectation,
                    )
                except Exception as exc:
                    error = (type(exc).__name__, str(exc))
        reports = _gather_reports((local_nan, error), distributed=self.checkpoint_manager.distributed)
        source_ranks = [rank for rank, (nan, _) in enumerate(reports) if nan]
        if source_ranks:
            raise RuntimeError(f"NaN detected before checkpoint persistence on ranks={source_ranks}.")
        label = "phase" if isinstance(self._optim_runtime, OptimPhaseController) else "optimizer"
        for rank, (_, error) in enumerate(reports):
            if error is not None:
                raise RuntimeError(f"Checkpoint {label} validation failed on rank {rank}: {error[0]}: {error[1]}")
        return phase_state, validated_hybrid_names_hash

    def _save(self, checkpoint_type: str, latest_train_loss: Optional[float]) -> None:
        phase_state, validated_hybrid_names_hash = self._guard_save_nan(latest_train_loss)
        runtime = self._optim_runtime
        optimizer, scheduler = self.optimizer, self.scheduler
        extra: dict[str, Any] = {}
        if isinstance(runtime, OptimPhaseController):
            optimizer, scheduler = runtime.optimizer, None
            extra["optim_phase_state"] = phase_state
            extra["_validated_phase_save"] = True
        elif runtime is not None:
            optimizer, scheduler = runtime.optimizer, runtime.scheduler
            if validated_hybrid_names_hash is not None:
                extra["_validated_hybrid_names_hash"] = validated_hybrid_names_hash
        elif validated_hybrid_names_hash is not None:
            extra["_validated_hybrid_names_hash"] = validated_hybrid_names_hash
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
        for rank, error in enumerate(_gather_reports(local_error, distributed=self.checkpoint_manager.distributed)):
            if error is not None:
                raise RuntimeError(f"Checkpoint logging failed on rank {rank}: {error[0]}: {error[1]}")


def _gather_reports(local, *, distributed: bool = False):
    if not (distributed and dist.is_available() and dist.is_initialized()):
        return [local]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return gathered
