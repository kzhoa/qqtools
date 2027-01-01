"""Metric-driven plateau policy and declarative plan scheduler facade."""

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Optional, Self

from torch import nn
from torch.optim import Optimizer

from qqtools.torch.optim import ScheduleFreeAdamW

from .no_decay import unwrap_logical_model
from .optim_plan import (
    _DEFAULTS,
    _OPTIMIZERS,
    OptimController,
    OptimPlan,
    ParamGroupLayout,
    _compile_optim_plan,
    _resolve_warmup_params,
    is_declarative_scheduler_config,
    resolve_effective_budget,
    resolve_initial_optimizer_spec,
)
from .optimizer import _to_plain_mapping, validate_schedule_free_optim_config

SCHEDULER_STEP_ON_OPTIMIZER_STEP = "optimizer_step"
SCHEDULER_STEP_ON_VALID_END = "valid_end"
_VALID_STEP_ON = (SCHEDULER_STEP_ON_OPTIMIZER_STEP, SCHEDULER_STEP_ON_VALID_END)

_PLATEAU_PARAM_KEYS = frozenset(
    {"target", "mode", "factor", "patience", "threshold", "threshold_mode", "cooldown", "min_lr", "eps", "step_on"}
)
_PLATEAU_STATE_KEYS = frozenset({"spec", "lr", "best", "bad_epochs", "cooldown_counter"})
_PLAN_SCHEDULER_STATE_KEYS = frozenset({"completed_steps", "plan"})
_OPTIMIZER_CLASS_NAMES = {cls: name for name, cls in _OPTIMIZERS.items()}

__all__ = [
    "PlanScheduler",
    "PlateauPolicy",
    "PlateauSpec",
    "SCHEDULER_STEP_ON_OPTIMIZER_STEP",
    "SCHEDULER_STEP_ON_VALID_END",
    "is_disabled_scheduler_name",
    "prepare_scheduler",
    "resolve_scheduler_step_on",
]


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _to_mapping(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    normalized = _to_plain_mapping(value)
    if normalized is not None:
        return normalized
    raise ValueError(f"{path} must be a mapping, got {type(value).__name__}.")


def _require_non_negative_int(value: Any, path: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{path} must be a non-negative integer, got {value!r}.")
    return value


def _require_finite_float(value: Any, path: str, *, minimum: float = 0.0, strict_min: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or (out <= minimum if strict_min else out < minimum):
        op = ">" if strict_min else ">="
        raise ValueError(f"{path} must be finite and {op} {minimum}, got {value!r}.")
    return out


def is_disabled_scheduler_name(scheduler_name: object) -> bool:
    """Return True when a scheduler config explicitly disables LR scheduling."""
    return scheduler_name is None or scheduler_name == ""


def _warmup_uses_epoch_units(raw_warmup: Any) -> bool:
    """Return True when warmup_params relies on epoch-based duration (warmup_epochs or epoch-suffixed warmup_steps)."""
    if raw_warmup is None:
        return False
    wp = _to_mapping(raw_warmup, "optim.warmup_params")
    raw_steps = wp.get("warmup_steps")
    if raw_steps is not None and not (type(raw_steps) is int and raw_steps == 0):
        return isinstance(raw_steps, str) and "epoch" in raw_steps.lower()
    raw_epochs = wp.get("warmup_epochs")
    return raw_epochs is not None and raw_epochs != 0 and raw_epochs != 0.0


def resolve_scheduler_step_on(scheduler_name: str, step_on: Optional[str]) -> str:
    """Resolve and validate ``step_on`` for a scheduler name."""
    normalized = scheduler_name.strip().lower() if isinstance(scheduler_name, str) else ""
    if normalized == "plateau":
        if step_on is None or step_on == SCHEDULER_STEP_ON_VALID_END:
            return SCHEDULER_STEP_ON_VALID_END
        raise ValueError(
            f"scheduler='plateau' requires step_on={SCHEDULER_STEP_ON_VALID_END!r} (or omitted), got {step_on!r}."
        )
    if step_on is None or step_on == SCHEDULER_STEP_ON_OPTIMIZER_STEP:
        return SCHEDULER_STEP_ON_OPTIMIZER_STEP
    if step_on == SCHEDULER_STEP_ON_VALID_END:
        raise ValueError(
            f"Declarative scheduler {scheduler_name!r} steps strictly on {SCHEDULER_STEP_ON_OPTIMIZER_STEP!r}; "
            "step_on='valid_end' is only supported for 'plateau' (use epoch suffixes like '10epoch' for epoch units)."
        )
    raise ValueError(f"Invalid step_on={step_on!r}. Expected one of {_VALID_STEP_ON}.")


@dataclass(frozen=True, slots=True)
class PlateauSpec:
    """Immutable specification for a metric-driven plateau LR policy."""

    target: str = "val_metric"
    mode: Literal["min", "max"] = "min"
    factor: float = 0.1
    patience: int = 10
    threshold: float = 1e-4
    threshold_mode: Literal["rel", "abs"] = "rel"
    cooldown: int = 0
    min_lr: float = 0.0
    eps: float = 1e-8
    base_lr: float = 1e-3
    warmup_steps: int = 0
    warmup_factor: float = 0.1

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError(f"PlateauSpec.target must be a non-empty string, got {self.target!r}.")
        if self.mode not in ("min", "max"):
            raise ValueError(f"PlateauSpec.mode must be 'min' or 'max', got {self.mode!r}.")
        factor = _require_finite_float(self.factor, "PlateauSpec.factor", minimum=0.0, strict_min=True)
        if factor >= 1.0:
            raise ValueError(f"PlateauSpec.factor must be in (0, 1), got {factor!r}.")
        object.__setattr__(self, "factor", factor)
        _require_non_negative_int(self.patience, "PlateauSpec.patience")
        object.__setattr__(self, "threshold", _require_finite_float(self.threshold, "PlateauSpec.threshold"))
        if self.threshold_mode not in ("rel", "abs"):
            raise ValueError(f"PlateauSpec.threshold_mode must be 'rel' or 'abs', got {self.threshold_mode!r}.")
        _require_non_negative_int(self.cooldown, "PlateauSpec.cooldown")
        object.__setattr__(self, "min_lr", _require_finite_float(self.min_lr, "PlateauSpec.min_lr"))
        object.__setattr__(self, "eps", _require_finite_float(self.eps, "PlateauSpec.eps"))
        object.__setattr__(
            self, "base_lr", _require_finite_float(self.base_lr, "PlateauSpec.base_lr", minimum=0.0, strict_min=True)
        )
        _require_non_negative_int(self.warmup_steps, "PlateauSpec.warmup_steps")
        wf = _require_finite_float(
            self.warmup_factor, "PlateauSpec.warmup_factor", minimum=0.0, strict_min=self.warmup_steps > 0
        )
        if wf > 1.0:
            raise ValueError(f"PlateauSpec.warmup_factor must be <= 1.0, got {wf!r}.")
        object.__setattr__(self, "warmup_factor", wf)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "mode": self.mode,
            "factor": self.factor,
            "patience": self.patience,
            "threshold": self.threshold,
            "threshold_mode": self.threshold_mode,
            "cooldown": self.cooldown,
            "min_lr": self.min_lr,
            "eps": self.eps,
            "base_lr": self.base_lr,
            "warmup_steps": self.warmup_steps,
            "warmup_factor": self.warmup_factor,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        if not isinstance(data, Mapping):
            raise ValueError("PlateauSpec payload must be a mapping.")
        expected = frozenset(cls.__dataclass_fields__)
        if set(data) != expected:
            missing = sorted(expected - set(data))
            extra = sorted(set(data) - expected)
            raise ValueError(f"Invalid PlateauSpec keys: missing={missing}, extra={extra}.")
        return cls(**dict(data))

    @property
    def spec_digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def from_optim_config(
        cls,
        optim_config: Any,
        *,
        steps_per_epoch: int | None = None,
        default_target: str = "val_metric",
        fallback_base_lr: float | None = None,
        total_steps: int | None = None,
    ) -> Self:
        cfg = _to_mapping(optim_config, "optim")
        raw_params = _to_mapping(cfg.get("scheduler_params"), "optim.scheduler_params")
        unsupported = sorted(set(raw_params) - _PLATEAU_PARAM_KEYS)
        if unsupported:
            raise ValueError(f"Unsupported optim.scheduler_params key(s) for plateau: {unsupported}.")
        resolve_scheduler_step_on("plateau", raw_params.get("step_on"))

        opt_params = _to_mapping(cfg.get("optimizer_params"), "optim.optimizer_params")
        raw_lr = opt_params.get("lr") if opt_params.get("lr") is not None else fallback_base_lr
        if raw_lr is None:
            raise ValueError("optim.optimizer_params.lr is required for plateau scheduler.")
        base_lr = _require_finite_float(raw_lr, "optim.optimizer_params.lr", minimum=0.0, strict_min=True)
        warmup_steps, warmup_factor, _ = _resolve_warmup_params(
            cfg.get("warmup_params"),
            budget=total_steps,
            steps_per_epoch=steps_per_epoch,
        )
        target = raw_params.get("target")
        return cls(
            target=default_target if target is None else target,
            mode=raw_params.get("mode", "min"),
            factor=raw_params.get("factor", 0.1),
            patience=raw_params.get("patience", 10),
            threshold=raw_params.get("threshold", 1e-4),
            threshold_mode=raw_params.get("threshold_mode", "rel"),
            cooldown=raw_params.get("cooldown", 0),
            min_lr=raw_params.get("min_lr", 0.0),
            eps=raw_params.get("eps", 1e-8),
            base_lr=base_lr,
            warmup_steps=warmup_steps,
            warmup_factor=warmup_factor,
        )


class PlateauPolicy:
    """Metric-driven learning rate policy matching ReduceLROnPlateau semantics."""

    step_on = SCHEDULER_STEP_ON_VALID_END
    is_plateau = True

    def __init__(
        self,
        optimizer: Optimizer,
        spec: PlateauSpec | None = None,
        *,
        _pending_config: Mapping[str, Any] | None = None,
        _fallback_base_lr: float | None = None,
        _explicit_steps_per_epoch: int | None = None,
        _explicit_total_steps: int | None = None,
        _used_epoch_warmup: bool = False,
    ) -> None:
        if isinstance(optimizer, ScheduleFreeAdamW):
            raise ValueError("ScheduleFreeAdamW does not support PlateauPolicy.")
        if not optimizer.param_groups:
            raise ValueError("PlateauPolicy requires an optimizer with at least one param_group.")
        initial_lrs = [
            _require_finite_float(g.get("lr"), f"optimizer.param_groups[{i}].lr")
            for i, g in enumerate(optimizer.param_groups)
        ]
        if any(not math.isclose(lr, initial_lrs[0], rel_tol=1e-12, abs_tol=1e-15) for lr in initial_lrs[1:]):
            raise ValueError("PlateauPolicy requires uniform initial lr across optimizer.param_groups.")
        if spec is None and _pending_config is None:
            raise ValueError("PlateauPolicy requires a PlateauSpec.")
        self.optimizer = optimizer
        self._explicit_steps_per_epoch = _explicit_steps_per_epoch
        self._explicit_total_steps = _explicit_total_steps
        self._used_epoch_warmup = bool(_used_epoch_warmup)
        self._best: float | None = None
        self._bad_epochs: int = 0
        self._cooldown_counter: int = 0
        if spec is not None:
            self._spec: PlateauSpec | None = spec
            self._pending_config: dict[str, Any] | None = None
            self._fallback_base_lr: float | None = None
            self._eager_target: str = spec.target
            self._lr: float = spec.base_lr * spec.warmup_factor if spec.warmup_steps > 0 else spec.base_lr
            self._write_lr(self._lr)
        else:
            assert _pending_config is not None
            preview = PlateauSpec.from_optim_config(
                _pending_config,
                steps_per_epoch=1,
                fallback_base_lr=_fallback_base_lr,
                total_steps=None,
            )
            self._spec = None
            self._pending_config = dict(_pending_config)
            self._fallback_base_lr = _fallback_base_lr
            self._eager_target = preview.target
            self._lr = initial_lrs[0]

    @property
    def spec(self) -> PlateauSpec:
        if self._spec is None:
            raise ValueError(
                "PlateauPolicy with epoch-based warmup requires steps_per_epoch; "
                "pass batches_per_epoch to prepare_scheduler() or pass PlateauPolicy to train_runner()."
            )
        return self._spec

    @property
    def target(self) -> str:
        return self._spec.target if self._spec is not None else self._eager_target

    def resolve_spec(
        self,
        *,
        steps_per_epoch: int | None,
        total_steps: int | None,
    ) -> PlateauSpec:
        """Pure non-mutating resolution and runner budget validation for deferred or eager PlateauPolicy."""
        if (
            self._explicit_steps_per_epoch is not None
            and steps_per_epoch is not None
            and self._explicit_steps_per_epoch != steps_per_epoch
        ):
            raise ValueError(
                f"PlateauPolicy explicit batches_per_epoch ({self._explicit_steps_per_epoch}) does not match "
                f"runner steps_per_epoch ({steps_per_epoch})."
            )
        if (
            self._explicit_total_steps is not None
            and total_steps is not None
            and self._explicit_total_steps != total_steps
        ):
            raise ValueError(
                f"PlateauPolicy explicit total_steps ({self._explicit_total_steps}) does not match "
                f"runner budget ({total_steps})."
            )
        if self._spec is None:
            assert self._pending_config is not None
            return PlateauSpec.from_optim_config(
                self._pending_config,
                steps_per_epoch=steps_per_epoch,
                fallback_base_lr=self._fallback_base_lr,
                total_steps=total_steps,
            )
        if total_steps is not None and self._spec.warmup_steps > 0 and self._spec.warmup_steps >= total_steps:
            raise ValueError(
                f"optim.warmup_params resolved warmup_steps ({self._spec.warmup_steps}) "
                f"must be < total_steps ({total_steps})"
            )
        return self._spec

    def bind(
        self,
        *,
        steps_per_epoch: int | None = None,
        total_steps: int | None = None,
        spec: PlateauSpec | None = None,
        write_lr: bool = True,
    ) -> PlateauSpec:
        """Commit resolved PlateauSpec and initial warmup LR for an active run."""
        resolved = (
            spec if spec is not None else self.resolve_spec(steps_per_epoch=steps_per_epoch, total_steps=total_steps)
        )
        if self._spec is None:
            self._spec = resolved
            self._eager_target = resolved.target
            self._pending_config = None
            self._lr = resolved.base_lr * resolved.warmup_factor if resolved.warmup_steps > 0 else resolved.base_lr
            if write_lr:
                self._write_lr(self._lr)
            return resolved
        if resolved.spec_digest != self._spec.spec_digest:
            raise ValueError("PlateauPolicy is already bound to a different PlateauSpec.")
        return self._spec

    def _write_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def warmup_lr_at(self, completed_steps: int, *, _spec: PlateauSpec | None = None) -> float:
        spec = _spec if _spec is not None else self.spec
        if spec.warmup_steps <= 0 or completed_steps >= spec.warmup_steps:
            return spec.base_lr
        ratio = completed_steps / spec.warmup_steps
        return spec.base_lr * (spec.warmup_factor + (1.0 - spec.warmup_factor) * ratio)

    def apply_warmup_step(self, completed_steps: int) -> None:
        spec = self.spec
        if spec.warmup_steps > 0 and completed_steps <= spec.warmup_steps:
            self._lr = self.warmup_lr_at(completed_steps, _spec=spec)
            self._write_lr(self._lr)

    def _is_better(self, current: float, best: float) -> bool:
        spec = self.spec
        if spec.mode == "min" and spec.threshold_mode == "rel":
            return current < best * (1.0 - spec.threshold)
        if spec.mode == "min":
            return current < best - spec.threshold
        if spec.threshold_mode == "rel":
            return current > best * (1.0 + spec.threshold)
        return current > best + spec.threshold

    def step(self, metric: float | None = None, *, completed_steps: int | None = None) -> bool:
        spec = self.spec
        if (completed_steps is not None and completed_steps < spec.warmup_steps) or metric is None:
            return False
        current = float(metric)
        if math.isfinite(current) and (self._best is None or self._is_better(current, self._best)):
            self._best = current
            self._bad_epochs = 0
        else:
            self._bad_epochs += 1

        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1
            self._bad_epochs = 0

        if self._bad_epochs > spec.patience:
            new_lr = max(self._lr * spec.factor, spec.min_lr)
            if self._lr - new_lr > spec.eps:
                self._lr = new_lr
                self._write_lr(self._lr)
            self._cooldown_counter = spec.cooldown
            self._bad_epochs = 0
        return True

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "lr": self._lr,
            "best": self._best,
            "bad_epochs": self._bad_epochs,
            "cooldown_counter": self._cooldown_counter,
        }

    def validate_state_dict(
        self,
        state: Any,
        *,
        require_spec_match: bool = True,
        completed_steps: int | None = None,
        _spec_override: PlateauSpec | None = None,
    ) -> None:
        spec = _spec_override if _spec_override is not None else self.spec
        if state is None or not isinstance(state, Mapping):
            raise ValueError("PlateauPolicy state_dict must be a non-None mapping.")
        if set(state) != _PLATEAU_STATE_KEYS:
            missing = sorted(_PLATEAU_STATE_KEYS - set(state))
            extra = sorted(set(state) - _PLATEAU_STATE_KEYS)
            raise ValueError(f"Invalid PlateauPolicy state_dict keys: missing={missing}, extra={extra}.")
        saved_spec = PlateauSpec.from_dict(state["spec"])
        if require_spec_match and saved_spec.spec_digest != spec.spec_digest:
            raise ValueError("Resume requires a matching PlateauSpec.")
        saved_lr = _require_finite_float(state["lr"], "PlateauPolicy.state_dict.lr")
        best = state["best"]
        if best is not None and (
            isinstance(best, bool) or not isinstance(best, (int, float)) or not math.isfinite(float(best))
        ):
            raise ValueError(f"PlateauPolicy.state_dict.best must be None or a finite number, got {best!r}.")
        _require_non_negative_int(state["bad_epochs"], "PlateauPolicy.state_dict.bad_epochs")
        cooldown = _require_non_negative_int(state["cooldown_counter"], "PlateauPolicy.state_dict.cooldown_counter")
        if cooldown > saved_spec.cooldown:
            raise ValueError(
                f"PlateauPolicy.state_dict.cooldown_counter ({cooldown}) exceeds spec.cooldown ({saved_spec.cooldown})."
            )
        if completed_steps is not None and spec.warmup_steps > 0:
            if completed_steps < spec.warmup_steps:
                expected_lr = self.warmup_lr_at(completed_steps, _spec=spec)
                if not math.isclose(saved_lr, expected_lr, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(
                        f"Plateau warmup LR mismatch at step {completed_steps}: got {saved_lr!r}, expected {expected_lr!r}."
                    )
            elif completed_steps == spec.warmup_steps and saved_lr > spec.base_lr + 1e-12:
                raise ValueError(
                    f"Plateau handoff LR at step {completed_steps} exceeds base_lr: "
                    f"got {saved_lr!r}, base_lr={spec.base_lr!r}."
                )

    def load_state_dict(self, state: Mapping[str, Any], *, require_spec_match: bool = True) -> None:
        spec = self.spec
        self.validate_state_dict(state, require_spec_match=require_spec_match, _spec_override=spec)
        saved_spec = PlateauSpec.from_dict(state["spec"])
        self._lr = float(state["lr"])
        if not require_spec_match and saved_spec.spec_digest != spec.spec_digest:
            self._best = None
            self._bad_epochs = 0
            self._cooldown_counter = 0
        else:
            self._best = None if state["best"] is None else float(state["best"])
            self._bad_epochs = int(state["bad_epochs"])
            self._cooldown_counter = int(state["cooldown_counter"])
        self._write_lr(self._lr)


class PlanScheduler:
    """Declarative schedule facade adopted by ``train_runner`` into ``OptimController`` or stepped standalone."""

    step_on = SCHEDULER_STEP_ON_OPTIMIZER_STEP
    is_plateau = False

    def __init__(
        self,
        optim_config: Mapping[str, Any],
        optimizer: Optimizer,
        *,
        explicit_total_steps: int | None = None,
        explicit_steps_per_epoch: int | None = None,
        fallback_runner_budget: int | None = None,
    ) -> None:
        if not optimizer.param_groups:
            raise ValueError("PlanScheduler requires an optimizer with at least one param_group.")
        self.optim_config: dict[str, Any] = _to_mapping(optim_config, "optim")
        validate_schedule_free_optim_config(self.optim_config, optimizer=optimizer)
        declared_opt, _ = resolve_initial_optimizer_spec(self.optim_config)
        actual_opt = _OPTIMIZER_CLASS_NAMES.get(type(optimizer))
        if (
            isinstance(declared_opt, str)
            and declared_opt.lower() in _OPTIMIZERS
            and (isinstance(optimizer, ScheduleFreeAdamW) or declared_opt.lower() == "schedule_free_adamw")
            and declared_opt.lower() != actual_opt
        ):
            raise ValueError(
                f"Cannot adopt {type(optimizer).__name__} into PlanScheduler: config declares "
                f"{declared_opt.lower()!r}, which is incompatible with {type(optimizer).__name__}."
            )
        raw_sched = self.optim_config.get("scheduler")
        if self.optim_config.get("phases") is not None and isinstance(raw_sched, str) and "->" in raw_sched:
            raise ValueError("Combining optim.scheduler with -> and optim.phases is unsupported")
        if not is_declarative_scheduler_config(self.optim_config):
            raise ValueError(f"Unsupported declarative scheduler: {raw_sched!r}.")
        if self.optim_config.get("phases") is None and not (isinstance(raw_sched, str) and "->" in raw_sched):
            raw_sp = _to_mapping(self.optim_config.get("scheduler_params"), "optim.scheduler_params")
            resolve_scheduler_step_on(
                "constant" if is_disabled_scheduler_name(raw_sched) else str(raw_sched), raw_sp.get("step_on")
            )
        self.optimizer = optimizer
        self._explicit_total_steps = explicit_total_steps
        self._explicit_steps_per_epoch = explicit_steps_per_epoch
        self._fallback_runner_budget = fallback_runner_budget
        self._plan: OptimPlan | None = None
        self._completed_steps = 0
        self._phase_index = 0
        self._bound_controller: OptimController | None = None

        if explicit_total_steps is not None or (
            explicit_steps_per_epoch is not None and fallback_runner_budget is not None
        ):
            target_budget = explicit_total_steps if explicit_total_steps is not None else fallback_runner_budget
            assert target_budget is not None
            self._compile_standalone(total_steps=target_budget, steps_per_epoch=explicit_steps_per_epoch)

    def _compile_standalone(self, *, total_steps: int, steps_per_epoch: int | None) -> OptimPlan:
        plan = _compile_optim_plan(
            self.optim_config,
            total_steps=total_steps,
            steps_per_epoch=steps_per_epoch,
        ).plan
        self._plan = plan
        self._completed_steps = 0
        self._phase_index = 0
        self._write_lr(plan.lr_at(0))
        return plan

    def _ensure_standalone_plan(self) -> OptimPlan:
        if self._plan is not None:
            return self._plan
        if self._fallback_runner_budget is not None:
            return self._compile_standalone(
                total_steps=self._fallback_runner_budget,
                steps_per_epoch=self._explicit_steps_per_epoch,
            )
        raise ValueError(
            "PlanScheduler requires total_steps or batches_per_epoch (with runner budget) for standalone stepping; "
            "pass it to train_runner() or supply total_steps/batches_per_epoch."
        )

    @property
    def plan(self) -> OptimPlan:
        if self._bound_controller is not None:
            return self._bound_controller._plan
        return self._ensure_standalone_plan()

    @property
    def completed_steps(self) -> int:
        if self._bound_controller is not None:
            return self._bound_controller.completed_steps
        return self._completed_steps

    def _write_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def validate_runner_binding(
        self,
        *,
        total_steps: int,
        steps_per_epoch: int | None,
        plan: OptimPlan | None = None,
        model: nn.Module | None = None,
        groups: ParamGroupLayout | None = None,
    ) -> None:
        """Validate runner binding constraints on both fresh adoption and checkpoint recovery."""
        if self.completed_steps > 0:
            raise ValueError("Cannot pass an already-stepped PlanScheduler into train_runner().")
        if self._explicit_total_steps is not None and self._explicit_total_steps != total_steps:
            raise ValueError(
                f"PlanScheduler explicit total_steps ({self._explicit_total_steps}) does not match "
                f"runner budget ({total_steps})."
            )
        if (
            self._explicit_steps_per_epoch is not None
            and steps_per_epoch is not None
            and self._explicit_steps_per_epoch != steps_per_epoch
        ):
            raise ValueError(
                f"PlanScheduler explicit batches_per_epoch ({self._explicit_steps_per_epoch}) does not match "
                f"runner steps_per_epoch ({steps_per_epoch})."
            )
        if self._bound_controller is not None:
            if self._bound_controller._plan.budget != total_steps:
                raise ValueError(
                    f"PlanScheduler already bound to budget {self._bound_controller._plan.budget}, got {total_steps}."
                )
            if plan is not None and self._bound_controller._plan.plan_digest != plan.plan_digest:
                raise ValueError("PlanScheduler is already bound to a different OptimPlan.")
            if model is not None:
                try:
                    self._bound_controller.validate_model_binding(model)
                except RuntimeError as exc:
                    raise ValueError(f"PlanScheduler is already bound to a different model: {exc}") from exc
        target_plan = plan if plan is not None else (self._bound_controller._plan if self._bound_controller else None)
        target_groups = (
            groups if groups is not None else (self._bound_controller._groups if self._bound_controller else None)
        )
        if target_plan is not None:
            if target_plan.budget != total_steps:
                raise ValueError(
                    f"Supplied OptimPlan budget ({target_plan.budget}) does not match runner budget ({total_steps})."
                )
            if target_groups is not None:
                OptimController._validate_adoptable_optimizer(target_plan, target_groups, self.optimizer)
            else:
                expected_cls = _OPTIMIZERS[target_plan.phases[0].optimizer]
                if type(self.optimizer) is not expected_cls:
                    raise ValueError(
                        f"Cannot adopt {type(self.optimizer).__name__} into declarative OptimPlan expecting "
                        f"{expected_cls.__name__}; use prepare_optimizer() or pass an explicit PyTorch scheduler."
                    )

    def bind(
        self,
        *,
        model: nn.Module,
        total_steps: int,
        steps_per_epoch: int | None,
        ema_config: Mapping[str, Any] | None = None,
        set_ema_decay: Callable[[float], None] | None = None,
        groups: ParamGroupLayout | None = None,
        plan: OptimPlan | None = None,
    ) -> OptimController:
        """Bind this scheduler to concrete runner budget and adopt its optimizer into an ``OptimController``."""
        self.validate_runner_binding(
            total_steps=total_steps,
            steps_per_epoch=steps_per_epoch,
            plan=plan,
            model=model,
            groups=groups,
        )
        if self._bound_controller is not None:
            return self._bound_controller
        resolved_plan = (
            plan
            if plan is not None
            else _compile_optim_plan(
                self.optim_config,
                total_steps=total_steps,
                steps_per_epoch=steps_per_epoch,
                ema_config=ema_config,
            ).plan
        )
        layout = groups if groups is not None else _resolve_layout_for_optimizer(model, self.optimizer, resolved_plan)
        controller = OptimController.adopt(resolved_plan, layout, self.optimizer, set_ema_decay=set_ema_decay)
        self._plan = resolved_plan
        self._bound_controller = controller
        return controller

    def step(self, metric: Any = None) -> None:
        del metric
        if self._bound_controller is not None:
            self._bound_controller.step_once()
            return
        plan = self._ensure_standalone_plan()
        if self._completed_steps >= plan.budget:
            raise RuntimeError("Optimization budget exhausted")
        next_step = self._completed_steps + 1
        if plan.action_at(next_step) != "keep":
            raise RuntimeError(
                f"PlanScheduler encountered an optimizer rebuild/switch boundary at step {next_step}; "
                "use train_runner() or OptimController directly for multi-optimizer or reset_optimizer plans."
            )
        next_phase_idx = plan.phase_index_at(next_step)
        if next_phase_idx != self._phase_index:
            prev_phase = plan.phases[self._phase_index]
            next_phase = plan.phases[next_phase_idx]
            prev_non_lr = {k: v for k, v in prev_phase.optimizer_params.items() if k != "lr"}
            next_non_lr = {k: v for k, v in next_phase.optimizer_params.items() if k != "lr"}
            if prev_non_lr != next_non_lr or prev_phase.ema_decay != next_phase.ema_decay:
                raise RuntimeError(
                    f"PlanScheduler encountered a phase transition at step {next_step} modifying optimizer "
                    "hyperparameters or EMA decay; use train_runner() or OptimController directly."
                )
        self._completed_steps = next_step
        self._phase_index = next_phase_idx
        self._write_lr(plan.lr_at(next_step))

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        plan = self.plan
        return {"completed_steps": self.completed_steps, "plan": plan.to_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if self._bound_controller is not None:
            raise RuntimeError("Bound PlanScheduler state is managed by OptimController / train_runner().")
        plan = self._ensure_standalone_plan()
        if not isinstance(state, Mapping) or set(state) != _PLAN_SCHEDULER_STATE_KEYS:
            raise ValueError(f"Invalid PlanScheduler state_dict; expected keys {sorted(_PLAN_SCHEDULER_STATE_KEYS)}.")
        if OptimPlan.from_dict(state["plan"]).plan_digest != plan.plan_digest:
            raise ValueError("PlanScheduler checkpoint plan digest mismatch.")
        step = state["completed_steps"]
        if type(step) is not int or not 0 <= step <= plan.budget:
            raise ValueError(f"completed_steps must be an int in [0, {plan.budget}], got {step!r}.")
        self._completed_steps = step
        self._phase_index = plan.phase_index_at(step)
        self._write_lr(plan.lr_at(step))


def _resolve_layout_for_optimizer(model: nn.Module, optimizer: Optimizer, plan: OptimPlan) -> ParamGroupLayout:
    """Reuse pre-built prepare_optimizer layout if intact, avoiding double invocation of one-shot hooks."""
    logical_model = unwrap_logical_model(model)
    cached = getattr(optimizer, "_qqtools_param_group_layout", None)
    if isinstance(cached, ParamGroupLayout):
        expected_ids = [id(p) for _, p in logical_model.named_parameters() if p.requires_grad]
        cached_ids = [id(p) for g in cached.groups for p in g]
        if set(cached_ids) == set(expected_ids) and len(cached_ids) == len(expected_ids):
            if plan.has_hybrid_muon and cached.hybrid is None:
                return cached.with_hybrid(logical_model, optim_model=model)
            return cached
    return ParamGroupLayout.from_model(logical_model, optim_model=model, include_hybrid=plan.has_hybrid_muon)


def prepare_scheduler(
    args: Any,
    optimizer: Optimizer,
    batches_per_epoch: int = 0,
    *,
    total_steps: int | None = None,
) -> PlateauPolicy | PlanScheduler:
    """Build a first-party scheduler (``PlateauPolicy`` or ``PlanScheduler``) from ``args.optim`` and ``optimizer``."""
    optim_cfg = _to_mapping(_get_field(args, "optim"), "optim")
    validate_schedule_free_optim_config(optim_cfg, optimizer=optimizer)
    steps_per_epoch = batches_per_epoch if batches_per_epoch and batches_per_epoch > 0 else None
    fallback_lr = (
        next(
            (float(g["lr"]) for g in optimizer.param_groups if float(g["lr"]) > 0.0),
            float(optimizer.param_groups[0]["lr"]),
        )
        if optimizer.param_groups
        else None
    )
    scheduler = optim_cfg.get("scheduler")
    is_plateau = isinstance(scheduler, str) and scheduler.lower() == "plateau"
    if is_plateau and optim_cfg.get("phases") is not None:
        raise ValueError("optim.phases cannot be combined with optim.scheduler='plateau'")

    runner_cfg = _get_field(args, "runner")
    raw_run_mode = _get_field(runner_cfg, "run_mode")
    run_mode = getattr(raw_run_mode, "value", raw_run_mode)
    runner_budget = resolve_effective_budget(
        run_mode,
        max_steps=_get_field(runner_cfg, "max_steps"),
        max_epochs=_get_field(runner_cfg, "max_epochs"),
        steps_per_epoch=steps_per_epoch,
    )

    if is_plateau:
        uses_epoch_warmup = _warmup_uses_epoch_units(optim_cfg.get("warmup_params"))
        if steps_per_epoch is None and total_steps is None and uses_epoch_warmup:
            return PlateauPolicy(
                optimizer,
                _pending_config=optim_cfg,
                _fallback_base_lr=fallback_lr,
                _used_epoch_warmup=True,
            )
        budget = total_steps if total_steps is not None else runner_budget
        spec = PlateauSpec.from_optim_config(
            optim_cfg,
            steps_per_epoch=steps_per_epoch,
            fallback_base_lr=fallback_lr,
            total_steps=budget,
        )
        return PlateauPolicy(
            optimizer,
            spec,
            _explicit_steps_per_epoch=steps_per_epoch,
            _explicit_total_steps=total_steps,
            _used_epoch_warmup=uses_epoch_warmup,
        )

    if optim_cfg.get("optimizer") is None:
        inferred_name = _OPTIMIZER_CLASS_NAMES.get(type(optimizer))
        if inferred_name is not None:
            optim_cfg["optimizer"] = inferred_name
            ref = optimizer.param_groups[0] if optimizer.param_groups else {}
            inferred_params = {
                key: (
                    next(
                        (
                            float(g["weight_decay"])
                            for g in optimizer.param_groups
                            if float(g.get("weight_decay", 0.0)) > 0.0
                        ),
                        0.0,
                    )
                    if key == "weight_decay"
                    else ref.get(key, default)
                )
                for key, default in _DEFAULTS[inferred_name].items()
            }
            user_params = _to_mapping(optim_cfg.get("optimizer_params"), "optim.optimizer_params")
            optim_cfg["optimizer_params"] = {**inferred_params, **user_params}
    opt_params = _to_mapping(optim_cfg.get("optimizer_params"), "optim.optimizer_params")
    if opt_params.get("lr") is None and fallback_lr is not None:
        opt_params["lr"] = fallback_lr
    optim_cfg["optimizer_params"] = opt_params

    return PlanScheduler(
        optim_cfg,
        optimizer,
        explicit_total_steps=total_steps,
        explicit_steps_per_epoch=steps_per_epoch,
        fallback_runner_budget=runner_budget,
    )
