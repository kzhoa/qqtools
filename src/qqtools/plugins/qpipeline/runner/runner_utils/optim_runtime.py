"""Unified runner-side optimization runtime (``plan`` and ``bound``) and DDP agreement."""

import copy
import hashlib
import json
import math
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
import torch.distributed as dist
from torch import nn

from qqtools.torch.optim import HybridMuon, ScheduleFreeAdamW
from qqtools.torch.optim.hybrid_muon import HYBRID_MUON_KIND, _resolve_ns_dtype, validate_hybrid_checkpoint_state
from qqtools.torch.optim.schedule_free_adamw import SCHEDULE_FREE_ADAMW_KIND, validate_schedule_free_checkpoint_state

from ...entry_utils.no_decay import HybridPartition, compute_optimizer_param_group_names_hash, unwrap_logical_model
from ...entry_utils.optim_plan import (
    _DEFAULTS,
    _OPTIMIZERS,
    OptimController,
    OptimPlan,
    ParamGroupLayout,
    _compile_optim_plan,
    _optimizer,
    _params,
    resolve_effective_budget,
    validate_plan_checkpoint_state,
)
from ...entry_utils.optimizer import (
    _to_plain_mapping,
    log_hybrid_partition_summary,
    normalize_hybrid_muon_params,
    prepare_optimizer,
    validate_schedule_free_optim_config,
)
from ...entry_utils.qema import accum_dtype_to_name, qEMA, resolve_ema_params, validate_and_classify_ema_placement
from ...entry_utils.scheduler import (
    SCHEDULER_STEP_ON_OPTIMIZER_STEP,
    SCHEDULER_STEP_ON_VALID_END,
    PlanScheduler,
    PlateauPolicy,
    PlateauSpec,
    _resolve_layout_for_optimizer,
    _warmup_uses_epoch_units,
    is_disabled_scheduler_name,
    prepare_scheduler,
)
from ...qlogger import qLogger
from ...task.qtask import qTaskBase
from ...types import OptimPhaseInfo
from ..contracts import TaskValidationContext, dispatch_protected_boundary, normalize_comparable
from .epoch_suffix import compute_steps_per_epoch, standardize_epoch_suffixes
from .types import RunConfig, RunMode, RunningState

RuntimeKind = Literal["plan", "bound"]
OPTIM_RUNTIME_KINDS = frozenset({"plan", "bound"})


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def _to_optim_mapping(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    normalized = _to_plain_mapping(obj)
    if normalized is not None:
        return normalized
    raise ValueError(f"Expected optim configuration mapping, got {type(obj).__name__}.")


def _has_active_warmup(raw_optim: Any) -> bool:
    warmup = _field(raw_optim, "warmup_params")
    if warmup is None:
        return False
    for key in ("warmup_steps", "warmup_epochs"):
        val = _field(warmup, key)
        if val is not None and val != 0 and val != 0.0:
            return True
    return False


def _yaml_declares_schedule(raw_optim: Any) -> bool:
    return (
        _field(raw_optim, "phases") is not None
        or not is_disabled_scheduler_name(_field(raw_optim, "scheduler"))
        or _has_active_warmup(raw_optim)
    )


def _compute_optim_recipe_digest(raw_optim: Mapping[str, Any], base_lr: float) -> str | None:
    """Compute a deterministic digest of the YAML optimizer recipe for bound resume validation."""
    raw_name = raw_optim.get("optimizer")
    if not isinstance(raw_name, str) or raw_name.lower() not in _DEFAULTS:
        return None
    opt_name = _optimizer(raw_name, "optim.optimizer")
    opt_params = _to_optim_mapping(raw_optim.get("optimizer_params"))
    merged = {**_DEFAULTS[opt_name], **opt_params, "lr": base_lr}
    normalized = _params(opt_name, merged, "optim.optimizer_params")
    normalized.pop("lr", None)
    payload = json.dumps({"optimizer": opt_name, "params": normalized}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _resolve_ns_dtypes_for_partition(partition: HybridPartition, ns_dtype: str) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(str(_resolve_ns_dtype(p, ns_dtype)) for p in params) if (use_muon or ns_dtype == "bfloat16") else ()
        for params, use_muon in zip(partition.groups, partition.group_use_muon, strict=True)
    )


def _normalize_param_groups_for_agreement(optimizer: torch.optim.Optimizer) -> tuple[Any, ...]:
    """Generic comparable descriptor of live optimizer param_groups (excluding parameter tensors)."""
    groups: list[tuple[Any, ...]] = []
    for group in optimizer.param_groups:
        items = tuple(
            (str(k), normalize_comparable(v))
            for k, v in sorted(group.items(), key=lambda kv: str(kv[0]))
            if k != "params" and not callable(v)
        )
        if isinstance(optimizer, HybridMuon) and group.get("use_muon"):
            resolved_ns = tuple(str(_resolve_ns_dtype(p, group["ns_dtype"])) for p in group["params"])
            items = (*items, ("_resolved_ns_dtype", resolved_ns))
        groups.append(items)
    return tuple(groups)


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
            for key, val in item.items():
                result[move(key)] = move(val)
            return result
        if isinstance(item, Mapping):
            return type(item)({move(key): move(val) for key, val in item.items()})
        if isinstance(item, tuple) and hasattr(item, "_fields"):
            return type(item)(*map(move, item))
        if isinstance(item, tuple):
            return type(item)(map(move, item))
        return item

    return move(value)


def _run_ddp_error_flag_settled(fn: Callable[[], Any], *, distributed: bool, boundary_name: str) -> Any:
    """Execute ``fn`` with a lightweight 1-int all_reduce error fence under DDP (no pickle)."""
    if not (distributed and dist.is_available() and dist.is_initialized()):
        return fn()
    local_error: BaseException | None = None
    result = None
    try:
        result = fn()
    except BaseException as exc:
        local_error = exc
    backend = dist.get_backend()
    flag_device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else torch.device("cpu")
    err_flag = torch.tensor([1 if local_error is not None else 0], dtype=torch.int32, device=flag_device)
    dist.all_reduce(err_flag, op=dist.ReduceOp.SUM)
    if int(err_flag.item()) > 0:
        if local_error is not None:
            raise local_error
        raise RuntimeError(f"DDP {boundary_name} failed on another rank.")
    return result


def validate_optimizer_state_envelope(
    optimizer: torch.optim.Optimizer,
    optimizer_state: Any,
) -> None:
    """Validate optimizer state_dict structure, group/param counts, sequential IDs, and state keys."""
    if not isinstance(optimizer_state, Mapping):
        raise ValueError("Checkpoint 'optimizer_state_dict' must be a mapping.")
    saved_state = optimizer_state.get("state")
    saved_groups = optimizer_state.get("param_groups")
    if not isinstance(saved_state, Mapping) or not isinstance(saved_groups, list):
        raise ValueError(
            "Checkpoint optimizer_state_dict['state'] must be a mapping and 'param_groups' must be a list."
        )
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"Checkpoint optimizer_state_dict has {len(saved_groups)} param_groups, "
            f"expected {len(optimizer.param_groups)}."
        )
    expected_pid = 0
    for g_idx, (saved_g, live_g) in enumerate(zip(saved_groups, optimizer.param_groups, strict=True)):
        if not isinstance(saved_g, Mapping) or not isinstance(saved_g.get("params"), list):
            raise ValueError(f"Checkpoint optimizer_state_dict.param_groups[{g_idx}].params must be a list.")
        if len(saved_g["params"]) != len(live_g["params"]):
            raise ValueError(
                f"Checkpoint optimizer_state_dict.param_groups[{g_idx}] has {len(saved_g['params'])} params, "
                f"expected {len(live_g['params'])}."
            )
        for p_idx, pid in enumerate(saved_g["params"]):
            if type(pid) is not int or pid != expected_pid:
                raise ValueError(
                    f"Checkpoint optimizer_state_dict.param_groups[{g_idx}].params[{p_idx}] "
                    f"expected sequential integer parameter ID {expected_pid}, got {pid!r}."
                )
            expected_pid += 1
    for state_key in saved_state:
        if isinstance(state_key, bool) or (isinstance(state_key, int) and not 0 <= state_key < expected_pid):
            raise ValueError(
                f"Checkpoint optimizer_state_dict['state'] contains invalid or orphan parameter ID {state_key!r}."
            )


class _ScheduleFreeLifecycle:
    """Shared DDP-symmetric train/eval mode controller for ScheduleFreeAdamW."""

    def __init__(self, optimizer: ScheduleFreeAdamW, *, distributed: bool = False) -> None:
        self.optimizer = optimizer
        self.distributed = bool(distributed)

    def _is_distributed_active(self) -> bool:
        return self.distributed and dist.is_available() and dist.is_initialized()

    def _settle(self, operation: Callable[[], Any], *, boundary_name: str) -> Any:
        active = self._is_distributed_active()
        return dispatch_protected_boundary(
            operation,
            distributed=active,
            requires_settlement=active,
            boundary_name=boundary_name,
        )

    def _transition(
        self,
        target_train_mode: bool,
        *,
        boundary_name: str,
        extra_descriptor_fn: Callable[[], Any] | None = None,
    ) -> bool:
        """Settle and apply one mode transition; return prior ``was_training`` flag."""
        did_local_transition = False
        was_training = False

        def _op() -> tuple[Any, ...]:
            nonlocal did_local_transition, was_training
            self.optimizer._require_valid()
            extra = extra_descriptor_fn() if extra_descriptor_fn is not None else None
            was_training = self.optimizer.is_training
            if was_training is not target_train_mode:
                if target_train_mode:
                    self.optimizer.train()
                else:
                    self.optimizer.eval()
                did_local_transition = True
            if extra_descriptor_fn is not None:
                return (SCHEDULE_FREE_ADAMW_KIND, was_training, extra)
            return (SCHEDULE_FREE_ADAMW_KIND, was_training)

        try:
            self._settle(_op, boundary_name=boundary_name)
        except BaseException:
            if did_local_transition and not self.optimizer.is_invalidated:
                try:
                    if target_train_mode:
                        self.optimizer.eval()
                    else:
                        self.optimizer.train()
                except BaseException:
                    pass
            self.optimizer._mark_invalidated()
            raise
        return was_training

    def enter_train_mode(self, extra_descriptor_fn: Callable[[], Any] | None = None) -> None:
        self._transition(
            True, boundary_name="ScheduleFreeAdamW train-mode entry", extra_descriptor_fn=extra_descriptor_fn
        )

    def enter_eval_mode(self) -> None:
        self._transition(False, boundary_name="ScheduleFreeAdamW eval-mode entry")

    @contextmanager
    def eval_mode(self, *, restore_predicate: Callable[[], bool] | None = None) -> Iterator[None]:
        was_training = self._transition(False, boundary_name="ScheduleFreeAdamW eval-mode scope entry")
        if not was_training:
            yield
            return

        body_exc: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            body_exc = exc
            raise
        finally:
            if body_exc is not None:
                if not self.optimizer.is_invalidated:
                    try:
                        self.optimizer.train()
                    except BaseException as restore_exc:
                        self.optimizer._mark_invalidated()
                        body_exc.add_note(f"ScheduleFreeAdamW local train-mode restoration failed: {restore_exc!r}")
            else:
                should_restore = True if restore_predicate is None else bool(restore_predicate())
                if should_restore:
                    self._transition(True, boundary_name="ScheduleFreeAdamW train-mode restoration")


class OptimRuntime(Protocol):
    """Unified execution & persistence contract implemented by ``PlanRuntime`` and ``BoundRuntime``."""

    kind: RuntimeKind
    warmup_reset_step: int | None

    @property
    def optimizer(self) -> torch.optim.Optimizer: ...
    @property
    def scheduler(self) -> Any | None: ...
    @property
    def uses_schedule_free(self) -> bool: ...

    def zero_grad(self) -> None: ...
    def step(self) -> Any: ...
    def current_lr(self) -> float: ...
    def enter_train_mode(self, model: nn.Module | None = None) -> None: ...
    def enter_eval_mode(self) -> None: ...
    def eval_mode(self, *, restore_predicate: Callable[[], bool] | None = None) -> AbstractContextManager[None]: ...
    def after_update(self, global_step: int) -> None: ...
    def on_validation_end(self, context: TaskValidationContext) -> tuple[Any, ...] | None: ...
    def phase_info(self) -> OptimPhaseInfo | None: ...
    def validate_initial_step(self, state: RunningState, *, model: nn.Module | None = None) -> None: ...
    def validate_before_save(self, model: nn.Module, *, expected_step: int | None = None) -> Any: ...
    def checkpoint_payload(self, model: nn.Module, *, prevalidated: Any = None) -> dict[str, Any]: ...
    def agreement_descriptor(self, model: nn.Module) -> tuple[Any, ...]: ...


class PlanRuntime:
    """Declarative ``plan`` runtime backed by a framework-owned :class:`OptimController`."""

    kind: RuntimeKind = "plan"

    def __init__(
        self,
        controller: OptimController,
        *,
        warmup_reset_step: int | None = None,
        distributed: bool = False,
    ) -> None:
        self.controller = controller
        self.warmup_reset_step = warmup_reset_step
        self.distributed = bool(distributed)
        self._sf_lifecycle = (
            _ScheduleFreeLifecycle(controller.optimizer, distributed=self.distributed)
            if isinstance(controller.optimizer, ScheduleFreeAdamW)
            else None
        )

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self.controller.optimizer

    @property
    def scheduler(self) -> Any | None:
        return None

    @property
    def uses_schedule_free(self) -> bool:
        return self._sf_lifecycle is not None

    def zero_grad(self) -> None:
        self.controller.zero_grad()

    def step(self) -> Any:
        return self.controller.step()

    def current_lr(self) -> float:
        return self.controller.current_lr()

    def enter_train_mode(self, model: nn.Module | None = None) -> None:
        if self._sf_lifecycle is not None:
            desc_fn = (lambda: self.agreement_descriptor(model)) if model is not None else None
            self._sf_lifecycle.enter_train_mode(extra_descriptor_fn=desc_fn)

    def enter_eval_mode(self) -> None:
        if self._sf_lifecycle is not None:
            self._sf_lifecycle.enter_eval_mode()

    def eval_mode(self, *, restore_predicate: Callable[[], bool] | None = None) -> AbstractContextManager[None]:
        if self._sf_lifecycle is not None:
            return self._sf_lifecycle.eval_mode(restore_predicate=restore_predicate)
        return nullcontext()

    def after_update(self, global_step: int) -> None:
        self.controller.after_update(global_step)

    def on_validation_end(self, context: TaskValidationContext) -> tuple[Any, ...] | None:
        del context
        return None

    def phase_info(self) -> OptimPhaseInfo | None:
        return OptimPhaseInfo(index=self.controller.phase_index, name=self.controller.phase_name)

    def validate_initial_step(self, state: RunningState, *, model: nn.Module | None = None) -> None:
        if model is not None:
            self.controller.validate_model_binding(model)
        if self.controller.completed_steps != state.global_step:
            raise ValueError(
                "OptimController.completed_steps must match RunningState.global_step at initialization "
                f"(completed_steps={self.controller.completed_steps}, global_step={state.global_step})."
            )
        if isinstance(self.optimizer, ScheduleFreeAdamW):
            self.optimizer.validate_live_integrity(
                fresh_expected=(state.global_step == 0),
                require_eval_mode=False,
                expected_step=state.global_step,
                require_uniform_lr=True,
            )

    def validate_before_save(self, model: nn.Module, *, expected_step: int | None = None) -> dict[str, Any]:
        if expected_step is not None and self.controller.completed_steps != expected_step:
            raise ValueError(
                "OptimController.completed_steps must match RunningState.global_step before save "
                f"(completed_steps={self.controller.completed_steps}, global_step={expected_step})."
            )
        self.controller.validate_model_binding(model)
        return self.controller.plan_state_dict()

    def checkpoint_payload(self, model: nn.Module, *, prevalidated: Any = None) -> dict[str, Any]:
        plan_state = prevalidated if prevalidated is not None else self.validate_before_save(model)
        return {
            "optim_runtime_kind": "plan",
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": None,
            "optim_plan_state": dict(plan_state),
        }

    def agreement_descriptor(self, model: nn.Module) -> tuple[Any, ...]:
        del model
        plan = self.controller._plan
        groups = self.controller._groups
        step = self.controller.completed_steps
        desc: tuple[Any, ...] = (
            "plan",
            plan.plan_digest,
            self.controller.phase_index,
            plan.phases[self.controller.phase_index].optimizer,
            plan.action_at(step),
            normalize_comparable(self.controller.current_lr()),
            groups.param_group_names_hash,
        )
        if plan.has_hybrid_muon:
            desc = (*desc, groups.hybrid_layout_hash)
        if isinstance(self.optimizer, ScheduleFreeAdamW):
            desc = (*desc, _normalize_param_groups_for_agreement(self.optimizer))
        return desc


class BoundRuntime:
    """Live-object ``bound`` runtime for YAML ``plateau`` and Python-injected optimizer/scheduler."""

    kind: RuntimeKind = "bound"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: PlateauPolicy | Any | None = None,
        *,
        step_on: str | None = None,
        target: str | None = None,
        distributed: bool = False,
        recipe_digest: str | None = None,
        logger: qLogger | None = None,
        _allow_unbound: bool = False,
        _pending_plateau_spec: PlateauSpec | None = None,
    ) -> None:
        if (
            scheduler is not None
            and hasattr(scheduler, "optimizer")
            and getattr(scheduler, "optimizer") is not optimizer
        ):
            raise ValueError("Bound scheduler must be bound to the provided optimizer.")
        if isinstance(scheduler, PlanScheduler):
            raise ValueError("PlanScheduler must be bound into PlanRuntime, not BoundRuntime.")
        if isinstance(optimizer, ScheduleFreeAdamW) and scheduler is not None:
            raise ValueError("ScheduleFreeAdamW does not support an external scheduler; pass scheduler=None.")

        resolved_step_on: str | None = None
        resolved_target: str | None = target
        active_plateau_spec: PlateauSpec | None = None
        if scheduler is not None:
            if step_on is None:
                if isinstance(scheduler, PlateauPolicy):
                    resolved_step_on = SCHEDULER_STEP_ON_VALID_END
                else:
                    raise ValueError(
                        "Injected custom scheduler requires explicit "
                        "scheduler_step_on=('optimizer_step' | 'valid_end')."
                    )
            else:
                resolved_step_on = step_on
            if resolved_step_on not in (SCHEDULER_STEP_ON_OPTIMIZER_STEP, SCHEDULER_STEP_ON_VALID_END):
                raise ValueError(
                    f"Invalid scheduler_step_on={resolved_step_on!r}. Expected 'optimizer_step' or 'valid_end'."
                )
            if resolved_step_on == SCHEDULER_STEP_ON_OPTIMIZER_STEP and isinstance(
                scheduler, (PlateauPolicy, torch.optim.lr_scheduler.ReduceLROnPlateau)
            ):
                raise ValueError(
                    f"Injected {type(scheduler).__name__} cannot use step_on='optimizer_step'; use step_on='valid_end'."
                )
            if isinstance(scheduler, PlateauPolicy):
                active_plateau_spec = _pending_plateau_spec if _pending_plateau_spec is not None else scheduler._spec
                if active_plateau_spec is None and not _allow_unbound:
                    raise ValueError(
                        "Unbound PlateauPolicy with epoch-based warmup must be bound via train_runner() "
                        "or constructed with batches_per_epoch before passing to BoundRuntime / RunningAgent."
                    )
                expected_target = active_plateau_spec.target if active_plateau_spec is not None else scheduler.target
                if resolved_target is not None and resolved_target != expected_target:
                    raise ValueError(
                        f"Conflicting scheduler_target={resolved_target!r} for PlateauPolicy with "
                        f"spec.target={expected_target!r}; configure target in PlateauSpec / "
                        "optim.scheduler_params.target."
                    )
                resolved_target = expected_target

        self._optimizer = optimizer
        self._scheduler = scheduler
        self._pending_plateau_spec = _pending_plateau_spec
        self.scheduler_step_on = resolved_step_on
        self.scheduler_target = resolved_target
        self.distributed = bool(distributed)
        self.recipe_digest = recipe_digest
        self._logger = logger
        self.warmup_reset_step: int | None = (
            active_plateau_spec.warmup_steps
            if active_plateau_spec is not None and active_plateau_spec.warmup_steps > 0
            else None
        )
        self._sf_lifecycle = (
            _ScheduleFreeLifecycle(optimizer, distributed=self.distributed)
            if isinstance(optimizer, ScheduleFreeAdamW)
            else None
        )

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self._optimizer

    @property
    def scheduler(self) -> Any | None:
        return self._scheduler

    @property
    def uses_schedule_free(self) -> bool:
        return self._sf_lifecycle is not None

    def zero_grad(self) -> None:
        self._optimizer.zero_grad()

    def step(self) -> Any:
        return self._optimizer.step()

    def current_lr(self) -> float:
        return float(self._optimizer.param_groups[0]["lr"])

    def enter_train_mode(self, model: nn.Module | None = None) -> None:
        if self._sf_lifecycle is not None:
            desc_fn = (lambda: self.agreement_descriptor(model)) if model is not None else None
            self._sf_lifecycle.enter_train_mode(extra_descriptor_fn=desc_fn)

    def enter_eval_mode(self) -> None:
        if self._sf_lifecycle is not None:
            self._sf_lifecycle.enter_eval_mode()

    def eval_mode(self, *, restore_predicate: Callable[[], bool] | None = None) -> AbstractContextManager[None]:
        if self._sf_lifecycle is not None:
            return self._sf_lifecycle.eval_mode(restore_predicate=restore_predicate)
        return nullcontext()

    def after_update(self, global_step: int) -> None:
        if isinstance(self._optimizer, ScheduleFreeAdamW):
            self._optimizer._require_valid()
            if self._optimizer.step_count != global_step:
                raise RuntimeError(
                    f"ScheduleFreeAdamW step counter k={self._optimizer.step_count} does not match "
                    f"global_step={global_step}."
                )
            return
        sched = self._scheduler
        if isinstance(sched, PlateauPolicy):
            if sched.spec.warmup_steps > 0:
                sched.apply_warmup_step(global_step)
            return
        if sched is not None and self.scheduler_step_on == SCHEDULER_STEP_ON_OPTIMIZER_STEP:
            _run_ddp_error_flag_settled(
                sched.step,
                distributed=self.distributed,
                boundary_name="bound scheduler step",
            )

    def on_validation_end(self, context: TaskValidationContext) -> tuple[Any, ...] | None:
        sched = self._scheduler
        if sched is None or self.scheduler_step_on != SCHEDULER_STEP_ON_VALID_END:
            return None
        is_plateau = isinstance(sched, PlateauPolicy)
        if is_plateau and context.global_step < sched.spec.warmup_steps:
            return ("skip",)
        uses_metric = (
            is_plateau
            or self.scheduler_target is not None
            or isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau)
        )
        if uses_metric:
            target = self.scheduler_target or "val_metric"
            metric = context.evaluation.target_value(target)
            if metric is None:
                if self._logger is not None:
                    label = "Plateau" if is_plateau else "Bound"
                    self._logger.debug(
                        f"{label} scheduler skipped: target=%r default=skip_metric_step epoch=%s step=%s.",
                        target,
                        context.epoch,
                        context.global_step,
                    )
                return ("skip",)
            if is_plateau:
                sched.step(metric, completed_steps=context.global_step)
            else:
                sched.step(metric)
            live_lrs = tuple(normalize_comparable(float(g["lr"])) for g in self._optimizer.param_groups)
            return ("plateau" if is_plateau else "metric", target, float(metric), live_lrs)

        sched.step()
        live_lrs = tuple(normalize_comparable(float(g["lr"])) for g in self._optimizer.param_groups)
        return ("step", live_lrs)

    def phase_info(self) -> OptimPhaseInfo | None:
        return None

    def validate_initial_step(self, state: RunningState, *, model: nn.Module | None = None) -> None:
        if isinstance(self._optimizer, ScheduleFreeAdamW):
            self._optimizer.validate_live_integrity(
                fresh_expected=(state.global_step == 0),
                require_eval_mode=False,
                expected_step=state.global_step,
                require_uniform_lr=False,
            )
            if model is not None and compute_optimizer_param_group_names_hash(model, self._optimizer) is None:
                raise ValueError("ScheduleFreeAdamW optimizer contains parameters not belonging to model.")

    def validate_before_save(self, model: nn.Module, *, expected_step: int | None = None) -> dict[str, Any]:
        names_hash = compute_optimizer_param_group_names_hash(model, self._optimizer)
        if isinstance(self._optimizer, HybridMuon):
            self._optimizer.validate_live_integrity(fresh_expected=False, require_uniform_lr=False)
            if names_hash is None:
                raise ValueError(
                    "Cannot save HybridMuon checkpoint: optimizer contains parameters not belonging to model."
                )
        elif isinstance(self._optimizer, ScheduleFreeAdamW):
            self._optimizer.validate_live_integrity(
                fresh_expected=(expected_step == 0) if expected_step is not None else False,
                require_eval_mode=True,
                expected_step=expected_step,
                require_uniform_lr=False,
            )
            if names_hash is None:
                raise ValueError(
                    "Cannot save ScheduleFreeAdamW checkpoint: optimizer contains parameters not belonging to model."
                )
        return {"names_hash": names_hash}

    def checkpoint_payload(self, model: nn.Module, *, prevalidated: Any = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "optim_runtime_kind": "bound",
            "optimizer_kind": type(self._optimizer).__name__,
            "optimizer_state_dict": self._optimizer.state_dict(),
            "scheduler_state_dict": self._scheduler.state_dict() if self._scheduler is not None else None,
        }
        names_hash = (
            prevalidated["names_hash"]
            if isinstance(prevalidated, Mapping) and "names_hash" in prevalidated
            else compute_optimizer_param_group_names_hash(model, self._optimizer)
        )
        if names_hash is not None:
            payload["optimizer_param_group_names_hash"] = names_hash
        if self.recipe_digest is not None:
            payload["optim_recipe_digest"] = self.recipe_digest
        return payload

    def validate_and_prepare_restore(
        self,
        checkpoint: Mapping[str, Any],
        *,
        model: nn.Module,
        resume_mode: Literal["resume", "fork"],
        saved_step: int,
    ) -> Any:
        """Validate bound checkpoint state before mutating model, optimizer, or scheduler."""
        optimizer_state = checkpoint.get("optimizer_state_dict")
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if optimizer_state is None:
            raise ValueError("Checkpoint is missing 'optimizer_state_dict' (value is None).")

        saved_opt_kind = checkpoint.get("optimizer_kind")
        live_opt_kind = type(self._optimizer).__name__
        if isinstance(self._optimizer, ScheduleFreeAdamW) and saved_opt_kind != live_opt_kind:
            raise ValueError(
                f"Checkpoint optimizer_kind={saved_opt_kind!r} does not match live optimizer {live_opt_kind!r}."
            )
        if saved_opt_kind is not None and saved_opt_kind != live_opt_kind:
            raise ValueError(
                f"Checkpoint optimizer_kind={saved_opt_kind!r} does not match live optimizer {live_opt_kind!r}."
            )

        if self.recipe_digest is not None and resume_mode == "resume":
            saved_recipe = checkpoint.get("optim_recipe_digest")
            if saved_recipe is not None and saved_recipe != self.recipe_digest:
                raise ValueError(
                    "Resume requires matching YAML optimizer recipe; use runner.resume_mode='fork' to change it."
                )

        if self._scheduler is not None:
            if scheduler_state is None:
                raise ValueError("Checkpoint 'scheduler_state_dict' is required (non-None) when a scheduler is bound.")
            if isinstance(self._scheduler, PlateauPolicy):
                self._scheduler.validate_state_dict(
                    scheduler_state,
                    require_spec_match=(resume_mode == "resume"),
                    completed_steps=saved_step,
                    _spec_override=self._pending_plateau_spec,
                )
            else:
                if not isinstance(scheduler_state, Mapping):
                    raise ValueError("Checkpoint 'scheduler_state_dict' must be a mapping.")
                if "optimizer" in scheduler_state:
                    raise ValueError("Checkpoint 'scheduler_state_dict' must not contain 'optimizer'.")

        validate_optimizer_state_envelope(self._optimizer, optimizer_state)
        saved_groups = optimizer_state["param_groups"]
        validated_builtin = None
        if isinstance(self._optimizer, HybridMuon):
            if "optimizer_param_group_names_hash" not in checkpoint:
                raise ValueError("HybridMuon checkpoint is missing required 'optimizer_param_group_names_hash'.")
            validated_builtin = validate_hybrid_checkpoint_state(
                self._optimizer,
                optimizer_state,
                fresh_expected=(saved_step == 0),
                require_uniform_lr=False,
            )
        elif isinstance(self._optimizer, ScheduleFreeAdamW):
            if scheduler_state is not None:
                raise ValueError("ScheduleFreeAdamW checkpoint requires scheduler_state_dict=None.")
            if "optimizer_param_group_names_hash" not in checkpoint:
                raise ValueError("ScheduleFreeAdamW checkpoint is missing required 'optimizer_param_group_names_hash'.")
            validated_builtin = validate_schedule_free_checkpoint_state(
                self._optimizer,
                optimizer_state,
                require_eval_mode=True,
                expected_step=saved_step,
                check_options_match=True,
                check_lr_match=True,
                require_uniform_lr=False,
            )
        elif any(isinstance(g, Mapping) and "qqtools_kind" in g for g in saved_groups):
            raise ValueError(
                "Cannot restore a built-in optimizer checkpoint (with 'qqtools_kind') "
                "into an incompatible native optimizer."
            )

        if "optimizer_param_group_names_hash" in checkpoint:
            saved_hash = checkpoint["optimizer_param_group_names_hash"]
            if not isinstance(saved_hash, str) or not saved_hash:
                raise ValueError("Checkpoint 'optimizer_param_group_names_hash' must be a non-empty string.")
            current_hash = compute_optimizer_param_group_names_hash(model, self._optimizer)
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

        return validated_builtin

    def apply_restored_state(
        self,
        checkpoint: Mapping[str, Any],
        *,
        device: torch.device,
        resume_mode: Literal["resume", "fork"],
        validated_hybrid: Any = None,
    ) -> None:
        optimizer_state = checkpoint["optimizer_state_dict"]
        if validated_hybrid is not None and isinstance(self._optimizer, HybridMuon):
            self._optimizer._apply_validated_state_dict(optimizer_state, validated_hybrid)
        elif validated_hybrid is not None and isinstance(self._optimizer, ScheduleFreeAdamW):
            self._optimizer._apply_validated_state_dict(validated_hybrid)
        else:
            self._optimizer.load_state_dict(optimizer_state)

        scheduler_state = checkpoint.get("scheduler_state_dict")
        if self._scheduler is not None and scheduler_state is not None:
            if isinstance(self._scheduler, PlateauPolicy):
                if self._pending_plateau_spec is not None and self._scheduler._spec is None:
                    self._scheduler.bind(spec=self._pending_plateau_spec, write_lr=False)
                self._pending_plateau_spec = None
                self._scheduler.load_state_dict(scheduler_state, require_spec_match=(resume_mode == "resume"))
            else:
                self._scheduler.load_state_dict(_move_to_device(scheduler_state, device))

    def agreement_descriptor(self, model: nn.Module) -> tuple[Any, ...]:
        sched = self._scheduler
        if isinstance(sched, PlateauPolicy):
            active_spec = self._pending_plateau_spec if self._pending_plateau_spec is not None else sched.spec
            effective_lr = (
                active_spec.base_lr * active_spec.warmup_factor
                if (sched._spec is None and active_spec.warmup_steps > 0)
                else (active_spec.base_lr if sched._spec is None else sched._lr)
            )
            sched_desc: Any = (
                "PlateauPolicy",
                active_spec.spec_digest,
                normalize_comparable(effective_lr),
                normalize_comparable(sched._best),
                sched._bad_epochs,
                sched._cooldown_counter,
            )
        else:
            sched_desc = None if sched is None else type(sched).__name__
        names_hash = compute_optimizer_param_group_names_hash(model, self._optimizer)
        if isinstance(self._optimizer, ScheduleFreeAdamW) and names_hash is None:
            raise ValueError("ScheduleFreeAdamW optimizer contains parameters not belonging to model.")
        return (
            "bound",
            type(self._optimizer).__name__,
            names_hash,
            _normalize_param_groups_for_agreement(self._optimizer),
            sched_desc,
            self.scheduler_step_on,
            self.scheduler_target,
            self.recipe_digest,
        )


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


def validate_restore_cursor(
    checkpoint: Mapping[str, Any],
    *,
    total_batches: int,
    accum_grad: int,
    require_accum_boundary: bool = True,
    max_epochs: int | None = None,
    max_steps: int | None = None,
    plan_budget: int | None = None,
) -> int:
    """Validate checkpoint progress cursor and optional remaining-budget projection (single clock in ``state``)."""
    saved_state = checkpoint.get("state")
    if not isinstance(saved_state, Mapping):
        raise ValueError("Checkpoint 'state' must be a mapping.")
    step = saved_state.get("global_step")
    epoch = saved_state.get("epoch")
    cursor = saved_state.get("batch_idx_in_epoch")
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint state.global_step must be a non-negative integer.")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Checkpoint state.epoch must be a non-negative integer.")
    if type(cursor) is not int or not 0 <= cursor <= total_batches:
        raise ValueError(
            f"Invalid checkpoint batch cursor: batch_idx_in_epoch={cursor!r}, len(train_loader)={total_batches}."
        )
    if require_accum_boundary and cursor != total_batches and cursor % accum_grad:
        raise ValueError(f"Checkpoint batch_idx_in_epoch={cursor!r} is not on an accumulation boundary")
    if max_epochs is not None and plan_budget is not None:
        norm_epoch, norm_cursor = (epoch + 1, 0) if cursor == total_batches else (epoch, cursor)
        if norm_epoch < max_epochs:
            steps_per_epoch = compute_steps_per_epoch(total_batches, accum_grad)
            remaining = (
                math.ceil((total_batches - norm_cursor) / accum_grad) + (max_epochs - norm_epoch - 1) * steps_per_epoch
            )
            projected = step + remaining
            if max_steps is not None:
                projected = min(projected, max_steps)
            if projected > plan_budget:
                raise ValueError("Restored epoch progress requires more updates than optim plan budget")
    return step


@dataclass
class OptimSession:
    """Front-loaded optimization resolver and single dispatch seam for ``train_runner``."""

    args: Any
    optimizer: torch.optim.Optimizer | None = None
    scheduler: Any = None
    scheduler_step_on: str | None = None
    scheduler_target: str | None = None

    runtime_kind: RuntimeKind = "plan"
    plan: OptimPlan | None = None
    groups: ParamGroupLayout | None = None
    plateau_spec: PlateauSpec | None = None
    recipe_digest: str | None = None
    warmup_reset_step: int | None = None
    restore_requested: bool = False
    compile_warnings: tuple[str, ...] = ()
    _uses_phase_epoch_suffix: bool = False
    _resolved_scheduler: Any = None
    _resolved_budget: int | None = None
    _resolved_steps_per_epoch: int | None = None
    _resolved_plateau_spec: PlateauSpec | None = None
    _bound_hybrid_partition: HybridPartition | None = None

    def _classify(self) -> RuntimeKind:
        if self.optimizer is None and self.scheduler is not None:
            raise ValueError("Cannot inject a custom scheduler without also injecting optimizer.")

        raw_optim = _field(self.args, "optim")
        validate_schedule_free_optim_config(raw_optim, optimizer=self.optimizer)
        if isinstance(self.scheduler, PlanScheduler):
            validate_schedule_free_optim_config(self.scheduler.optim_config, optimizer=self.optimizer)
        raw_sched = _field(raw_optim, "scheduler")
        raw_phases = _field(raw_optim, "phases")

        if self.optimizer is not None:
            sched = self.scheduler
            if sched is not None and hasattr(sched, "optimizer") and getattr(sched, "optimizer") is not self.optimizer:
                raise ValueError("Injected scheduler must be bound to the provided optimizer.")
            if sched is None and _yaml_declares_schedule(raw_optim):
                if isinstance(raw_sched, str) and raw_sched.lower() == "plateau":
                    yaml_target = _field(_field(raw_optim, "scheduler_params"), "target") or "val_metric"
                    if self.scheduler_target is not None and self.scheduler_target != yaml_target:
                        raise ValueError(
                            f"Conflicting scheduler_target={self.scheduler_target!r} for plateau config with "
                            f"target={yaml_target!r}; configure target in optim.scheduler_params.target."
                        )
                sched = prepare_scheduler(self.args, self.optimizer)
            self._resolved_scheduler = sched
            if isinstance(sched, PlanScheduler):
                if self.scheduler_step_on not in (None, SCHEDULER_STEP_ON_OPTIMIZER_STEP):
                    raise ValueError(
                        f"PlanScheduler steps strictly on {SCHEDULER_STEP_ON_OPTIMIZER_STEP!r}, "
                        f"got scheduler_step_on={self.scheduler_step_on!r}."
                    )
                return "plan"
            # Validate bound step_on and target upfront via BoundRuntime rules.
            probe = BoundRuntime(
                self.optimizer,
                sched,
                step_on=self.scheduler_step_on,
                target=self.scheduler_target,
                _allow_unbound=True,
            )
            self.scheduler_step_on = probe.scheduler_step_on
            self.scheduler_target = probe.scheduler_target
            return "bound"

        if raw_phases is not None and isinstance(raw_sched, str) and "->" in raw_sched:
            raise ValueError("Combining optim.scheduler with -> and optim.phases is unsupported")
        if isinstance(raw_sched, str) and raw_sched.lower() == "plateau":
            if raw_phases is not None:
                raise ValueError("optim.phases cannot be combined with optim.scheduler='plateau'")
            self.scheduler_step_on = SCHEDULER_STEP_ON_VALID_END
            raw_sched_params = _field(raw_optim, "scheduler_params")
            yaml_target = _field(raw_sched_params, "target") or "val_metric"
            if self.scheduler_target is not None and self.scheduler_target != yaml_target:
                raise ValueError(
                    f"Conflicting scheduler_target={self.scheduler_target!r} for plateau config with "
                    f"target={yaml_target!r}; configure target in optim.scheduler_params.target."
                )
            self.scheduler_target = yaml_target
            return "bound"
        if raw_phases is None and not is_disabled_scheduler_name(raw_sched) and not isinstance(raw_sched, str):
            raise ValueError(f"Unsupported scheduler: {raw_sched!r}.")
        self.scheduler_step_on = SCHEDULER_STEP_ON_OPTIMIZER_STEP
        return "plan"

    def resolve_intervals(
        self,
        task: qTaskBase,
        run_mode: RunMode | str,
        eval_interval: int | str | None,
        save_interval: int | str | None,
        accum_grad: int | None,
    ) -> tuple[int | None, int | None, list[str]]:
        self.runtime_kind = self._classify()
        return standardize_epoch_suffixes(
            args=None,
            task=task,
            run_mode=run_mode,
            eval_interval=eval_interval,
            save_interval=save_interval,
            accum_grad=accum_grad,
            distributed=False,
        )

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
        ema_model: qEMA | None = None,
        auto_offload: bool = False,
    ) -> tuple[Any, ...]:
        self.restore_requested = restore_path is not None
        raw_optim = _field(self.args, "optim")
        raw_ema_params = _field(raw_optim, "ema_params") if raw_optim is not None else None
        resolved_ema = resolve_ema_params(raw_ema_params, default_auto_offload=False)
        effective_accum_dtype = None if ema_model is None else getattr(ema_model, "accum_dtype", None)
        effective_accum_dtype_name = accum_dtype_to_name(effective_accum_dtype)
        if (
            ema_model is not None
            and resolved_ema.accum_dtype is not None
            and resolved_ema.accum_dtype != effective_accum_dtype
        ):
            raise ValueError(
                f"Configured optim.ema_params.accum_dtype={accum_dtype_to_name(resolved_ema.accum_dtype)!r} "
                f"does not match injected ema_model.accum_dtype={effective_accum_dtype_name!r}."
            )
        effective_ema_placement = validate_and_classify_ema_placement(
            ema_model,
            train_device=config.device,
            resolved_device=resolved_ema.device,
            auto_offload=auto_offload,
            distributed=config.distributed,
        )

        is_plan = self.runtime_kind == "plan"
        self._uses_phase_epoch_suffix = False
        self.plan = None
        self.groups = None
        self.plateau_spec = None
        self._resolved_plateau_spec = None
        self.recipe_digest = None
        self.warmup_reset_step = None
        self.compile_warnings = ()
        self._bound_hybrid_partition = None

        try:
            length = len(task.train_loader)
        except (AttributeError, TypeError):
            length = None
        accumulation = config.accum_grad or 1
        steps_per_epoch = compute_steps_per_epoch(length, accumulation) if length is not None and length > 0 else None
        budget = resolve_effective_budget(
            config.run_mode.value,
            max_steps=config.max_steps,
            max_epochs=config.max_epochs,
            steps_per_epoch=steps_per_epoch,
        )
        self._resolved_budget = budget
        self._resolved_steps_per_epoch = steps_per_epoch

        kind_descriptor: tuple[Any, ...]
        if is_plan:
            if length is None or length <= 0:
                raise ValueError("Declarative optimization plan requires a non-empty train_loader")
            if budget is None:
                raise ValueError("Declarative optimization plan requires a finite step budget")
            source_optim = (
                self._resolved_scheduler.optim_config
                if isinstance(self._resolved_scheduler, PlanScheduler)
                else _to_optim_mapping(raw_optim)
            )
            raw_ema_for_plan = (
                source_optim.get("ema_params") if source_optim.get("ema_params") is not None else raw_ema_params
            )
            if raw_ema_for_plan is not None and callable(getattr(raw_ema_for_plan, "to_dict", None)):
                raw_ema_for_plan = raw_ema_for_plan.to_dict()
            compilation = _compile_optim_plan(
                source_optim,
                total_steps=budget,
                steps_per_epoch=steps_per_epoch,
                ema_config=raw_ema_for_plan,
            )
            self.plan = compilation.plan
            self._uses_phase_epoch_suffix = compilation.uses_phase_epoch_suffix
            self.warmup_reset_step = compilation.warmup_reset_step
            self.compile_warnings = compilation.warnings
            uses_epoch_suffix = uses_epoch_suffix or self._uses_phase_epoch_suffix
            if config.use_ema != (self.plan.phases[0].ema_decay is not None):
                raise ValueError("EMA model presence must match optim.ema_params.ema")
            if self.plan.has_schedule_free and ema_model is not None:
                raise ValueError("ScheduleFreeAdamW does not support EMA; disable ema_model.")
            if self.optimizer is not None:
                self.groups = _resolve_layout_for_optimizer(model, self.optimizer, self.plan)
            else:
                self.groups = ParamGroupLayout.from_model(
                    unwrap_logical_model(model),
                    optim_model=model,
                    include_hybrid=self.plan.has_hybrid_muon,
                )
            hybrid_part: tuple[Any, ...] | None = None
            if self.plan.has_hybrid_muon and self.groups.hybrid is not None:
                resolved_ns_policies = tuple(
                    (
                        idx,
                        phase.optimizer_params["ns_dtype"],
                        _resolve_ns_dtypes_for_partition(self.groups.hybrid, phase.optimizer_params["ns_dtype"]),
                    )
                    for idx, phase in enumerate(self.plan.phases)
                    if phase.optimizer == HYBRID_MUON_KIND
                )
                hybrid_part = (
                    self.groups.hybrid_layout_hash,
                    self.groups.hybrid.group_names,
                    self.groups.hybrid.group_use_muon,
                    self.groups.hybrid.group_decay_exempt,
                    resolved_ns_policies,
                )
            kind_descriptor = (
                "plan",
                self.plan.plan_digest,
                self.groups.param_group_names_hash,
                self._uses_phase_epoch_suffix,
                self.warmup_reset_step,
                hybrid_part,
            )
        elif self.optimizer is None:
            # YAML-constructed bound run (plateau).
            mapping = _to_optim_mapping(raw_optim)
            self.plateau_spec = PlateauSpec.from_optim_config(
                mapping,
                steps_per_epoch=steps_per_epoch,
                default_target=self.scheduler_target or "val_metric",
                total_steps=budget,
            )
            uses_epoch_suffix = uses_epoch_suffix or _warmup_uses_epoch_units(mapping.get("warmup_params"))
            self.recipe_digest = _compute_optim_recipe_digest(mapping, self.plateau_spec.base_lr)
            self.warmup_reset_step = self.plateau_spec.warmup_steps if self.plateau_spec.warmup_steps > 0 else None
            opt_name = _field(raw_optim, "optimizer")
            hybrid_part = None
            if isinstance(opt_name, str) and opt_name.lower() == HYBRID_MUON_KIND:
                opt_map = _to_optim_mapping(_field(raw_optim, "optimizer_params"))
                normalized = normalize_hybrid_muon_params(
                    opt_map, path="optim.optimizer_params", require_min_root_lr=True
                )
                layout = ParamGroupLayout.from_model(
                    unwrap_logical_model(model), optim_model=model, include_hybrid=True
                )
                assert layout.hybrid is not None
                self._bound_hybrid_partition = layout.hybrid
                hybrid_part = (
                    HYBRID_MUON_KIND,
                    layout.hybrid.hybrid_layout_hash,
                    layout.hybrid.group_names,
                    layout.hybrid.group_use_muon,
                    layout.hybrid.group_decay_exempt,
                    normalize_comparable(normalized),
                    _resolve_ns_dtypes_for_partition(layout.hybrid, normalized["ns_dtype"]),
                )
            kind_descriptor = (
                "bound",
                "yaml_plateau",
                self.plateau_spec.spec_digest,
                self.recipe_digest,
                self.warmup_reset_step,
                hybrid_part,
            )
        else:
            # Caller-injected bound run.
            if isinstance(self.optimizer, ScheduleFreeAdamW) and ema_model is not None:
                raise ValueError("ScheduleFreeAdamW does not support EMA; disable ema_model.")
            if isinstance(self._resolved_scheduler, PlateauPolicy):
                self._resolved_plateau_spec = self._resolved_scheduler.resolve_spec(
                    steps_per_epoch=steps_per_epoch,
                    total_steps=budget,
                )
                uses_epoch_suffix = uses_epoch_suffix or self._resolved_scheduler._used_epoch_warmup
            probe = BoundRuntime(
                self.optimizer,
                self._resolved_scheduler,
                step_on=self.scheduler_step_on,
                target=self.scheduler_target,
                _pending_plateau_spec=self._resolved_plateau_spec,
            )
            self.warmup_reset_step = probe.warmup_reset_step
            kind_descriptor = probe.agreement_descriptor(model)

        effective_ema_decay = None
        if ema_model is not None and not is_plan:
            raw_decay = getattr(ema_model, "decay", None)
            if raw_decay is None and resolved_ema.ema:
                raw_decay = resolved_ema.ema_decay
            if raw_decay is not None:
                effective_ema_decay = normalize_comparable(float(raw_decay))

        return (
            kind_descriptor,
            self.restore_requested,
            resume_mode,
            config.run_mode.value,
            config.max_steps,
            config.max_epochs,
            accumulation,
            uses_epoch_suffix,
            length if (config.distributed or is_plan or uses_epoch_suffix or inferred_steps) else None,
            config.eval_interval,
            save_interval,
            config.completion_eval,
            completion_save,
            (
                config.use_ema,
                effective_accum_dtype_name,
                config.use_ema and auto_offload,
                effective_ema_decay,
                effective_ema_placement,
            ),
            early_stop_enabled,
        )

    @property
    def uses_schedule_free(self) -> bool:
        return bool(
            (self.plan is not None and self.plan.has_schedule_free) or isinstance(self.optimizer, ScheduleFreeAdamW)
        )

    def build_runtime(
        self,
        *,
        model: nn.Module,
        logger: qLogger,
        config: RunConfig,
        ema_model: qEMA | None,
        checkpoint: Mapping[str, Any] | None = None,
        saved_step: int = 0,
        resume_mode: Literal["resume", "fork"] = "resume",
    ) -> tuple[OptimRuntime, str | None]:
        """Materialize the live ``PlanRuntime`` or ``BoundRuntime`` (fresh, resume, or fork)."""
        set_ema_decay = None if ema_model is None else ema_model.set_decay
        if self.runtime_kind == "plan":
            assert self.plan is not None and self.groups is not None
            saved_digest: str | None = None
            if checkpoint is None:
                if isinstance(self._resolved_scheduler, PlanScheduler):
                    assert self._resolved_budget is not None
                    controller = self._resolved_scheduler.bind(
                        model=model,
                        total_steps=self._resolved_budget,
                        steps_per_epoch=self._resolved_steps_per_epoch,
                        set_ema_decay=set_ema_decay,
                        groups=self.groups,
                        plan=self.plan,
                    )
                else:
                    controller = OptimController.from_fresh(self.plan, self.groups, set_ema_decay=set_ema_decay)
            else:
                if isinstance(self._resolved_scheduler, PlanScheduler):
                    assert self._resolved_budget is not None
                    self._resolved_scheduler.validate_runner_binding(
                        total_steps=self._resolved_budget,
                        steps_per_epoch=self._resolved_steps_per_epoch,
                        plan=self.plan,
                        model=model,
                        groups=self.groups,
                    )
                plan_state = checkpoint["optim_plan_state"]
                restore_groups = self.groups
                saved_plan_preview = (
                    OptimPlan.from_dict(plan_state["plan"])
                    if isinstance(plan_state, Mapping) and "plan" in plan_state
                    else None
                )
                if (
                    saved_plan_preview is not None
                    and saved_plan_preview.has_hybrid_muon
                    and restore_groups.hybrid is None
                ):
                    restore_groups = restore_groups.with_hybrid(unwrap_logical_model(model), optim_model=model)
                validated_saved_plan = validate_plan_checkpoint_state(
                    requested_plan=self.plan,
                    param_group_names_hash=restore_groups.param_group_names_hash,
                    plan_state=plan_state,
                    global_step=saved_step,
                    allow_future_edit=(resume_mode == "fork"),
                    hybrid_layout_hash=restore_groups.hybrid_layout_hash,
                    _saved_plan=saved_plan_preview,
                )
                if config.distributed:
                    saved_digest = validated_saved_plan.plan_digest
                controller = OptimController.from_checkpoint(
                    self.plan,
                    restore_groups,
                    optimizer_state=checkpoint["optimizer_state_dict"],
                    plan_state=plan_state,
                    global_step=saved_step,
                    allow_future_edit=(resume_mode == "fork"),
                    set_ema_decay=set_ema_decay,
                    _validated_saved_plan=validated_saved_plan,
                )
            if self.plan.has_hybrid_muon and self.groups.hybrid is not None and self.optimizer is None:
                first_hybrid_phase = next(p for p in self.plan.phases if p.optimizer == HYBRID_MUON_KIND)
                log_hybrid_partition_summary(self.groups.hybrid, first_hybrid_phase.optimizer_params, logger=logger)
            return (
                PlanRuntime(
                    controller,
                    warmup_reset_step=self.warmup_reset_step,
                    distributed=config.distributed,
                ),
                saved_digest,
            )

        if self.optimizer is None:
            assert self.plateau_spec is not None
            optimizer = prepare_optimizer(self.args, model, logger=logger, _partition=self._bound_hybrid_partition)
            self._bound_hybrid_partition = None
            policy = PlateauPolicy(optimizer, self.plateau_spec)
            runtime = BoundRuntime(
                optimizer,
                policy,
                step_on=SCHEDULER_STEP_ON_VALID_END,
                target=self.plateau_spec.target,
                distributed=config.distributed,
                recipe_digest=self.recipe_digest,
                logger=logger,
            )
            return runtime, None

        pending_plateau_spec: PlateauSpec | None = None
        if isinstance(self._resolved_scheduler, PlateauPolicy):
            if checkpoint is None:
                self._resolved_scheduler.bind(
                    steps_per_epoch=self._resolved_steps_per_epoch,
                    total_steps=self._resolved_budget,
                    spec=self._resolved_plateau_spec,
                    write_lr=True,
                )
            else:
                pending_plateau_spec = self._resolved_plateau_spec
        runtime = BoundRuntime(
            self.optimizer,
            self._resolved_scheduler,
            step_on=self.scheduler_step_on,
            target=self.scheduler_target,
            distributed=config.distributed,
            logger=logger,
            _pending_plateau_spec=pending_plateau_spec,
        )
        return runtime, None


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
    descriptor: tuple[Any, ...],
    distributed: bool,
    *,
    fork_parent_path=None,
    use_profiler=False,
    batch_ctx_agreement: tuple[tuple[bool, bool], tuple[str, ...]] | None = None,
) -> None:
    if fork_parent_path is not None or use_profiler or batch_ctx_agreement is not None:
        parts: list[Any] = [descriptor, fork_parent_path, use_profiler]
        if batch_ctx_agreement is not None:
            parts.append(batch_ctx_agreement)
        descriptor = tuple(parts)
    _verify_agreement("startup_descriptor", descriptor, distributed)


def verify_ddp_restore_agreement(
    runtime: OptimRuntime,
    state: RunningState,
    model: nn.Module,
    *,
    resume_mode: str,
    best_model_state: Mapping[str, Any] | None,
    distributed: bool,
    saved_plan_digest: str | None = None,
) -> None:
    """Single polymorphic DDP post-restore agreement check for both ``plan`` and ``bound``."""
    descriptor = (
        resume_mode,
        saved_plan_digest,
        state.epoch,
        state.global_step,
        state.batch_idx_in_epoch,
        runtime.agreement_descriptor(model),
        normalize_comparable(best_model_state),
    )
    _verify_agreement("restore_descriptor", descriptor, distributed)
