import math
import warnings
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LinearLR, LRScheduler, ReduceLROnPlateau

import qqtools as qt
from qqtools.torch.nn import DoNothing

from ._curve_expr import (
    EXPR_CANONICAL_MAX,
    check_non_negative_finite,
    compile_cached_expr,
    eval_expr_factor,
    parse_and_canonicalize_expr,
)

__all__ = [
    "prepare_scheduler",
    "WarmupConfig",
    "SchedulerConfig",
    "resolve_scheduler_step_on",
    "is_disabled_scheduler_name",
]


def is_disabled_scheduler_name(scheduler_name: object) -> bool:
    """Return True only for the specified disabled scheduler values (None or '')."""
    return scheduler_name is None or scheduler_name == ""


def _normalize_warmup_count(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError(f"{name} must be an integer, got {value!r}")


def _validate_nested_scheduler_state(state: object, path: str, scheduler: object = None) -> None:
    if isinstance(scheduler, qSafeExprLR):
        scheduler._validate_state_dict(state)
        return
    if not isinstance(state, dict):
        raise ValueError(f"{path} must be a dict")
    if "optimizer" in state:
        raise ValueError(f"{path} must not contain 'optimizer'")
    if isinstance(scheduler, LambdaLR):
        lr_lambdas = state.get("lr_lambdas")
        if not isinstance(lr_lambdas, list) or len(lr_lambdas) != len(scheduler.optimizer.param_groups):
            raise ValueError(f"{path}.lr_lambdas must be a list of length {len(scheduler.optimizer.param_groups)}")
        for idx, item in enumerate(lr_lambdas):
            if item is None:
                continue
            if not isinstance(item, dict):
                raise ValueError(f"{path}.lr_lambdas[{idx}] must be None or a dict, got {type(item).__name__}")
            if not hasattr(scheduler.lr_lambdas[idx], "__dict__"):
                raise ValueError(f"{path}.lr_lambdas[{idx}] cannot update callable without __dict__")
    live_children = getattr(scheduler, "_schedulers", None) if scheduler is not None else None
    if isinstance(live_children, (list, tuple)):
        if "_schedulers" not in state:
            raise ValueError(f"{path} is missing required '_schedulers' key")
        children = state["_schedulers"]
        if not isinstance(children, (list, tuple)) or len(children) != len(live_children):
            raise ValueError(
                f"{path}._schedulers must be a list of length {len(live_children)}, "
                f"got {type(children).__name__ if not isinstance(children, (list, tuple)) else len(children)}"
            )
        for idx, (child_state, live_child) in enumerate(zip(children, live_children)):
            _validate_nested_scheduler_state(child_state, f"{path}._schedulers[{idx}]", live_child)
        return
    children = state.get("_schedulers")
    if children is not None:
        if not isinstance(children, (list, tuple)):
            raise ValueError(f"{path}._schedulers must be a list")
        for idx, child in enumerate(children):
            _validate_nested_scheduler_state(child, f"{path}._schedulers[{idx}]")


SCHEDULER_STEP_ON_OPTIMIZER_STEP = "optimizer_step"
SCHEDULER_STEP_ON_VALID_END = "valid_end"

_LINEAR_LR_STATE_KEYS = frozenset(
    {
        "start_factor",
        "end_factor",
        "total_iters",
        "base_lrs",
        "last_epoch",
        "_step_count",
        "_is_initial",
        "_last_lr",
        "_get_lr_called_within_step",
        "verbose",
    }
)


def _validate_warmup_factor(factor: float, *, active: bool, name: str = "warmup_factor") -> float:
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor):
        bound = "(0, 1]" if active else "[0, 1]"
        raise ValueError(f"{name} must be a finite number in {bound}, got {factor!r}")
    factor_f = float(factor)
    if active:
        if not (0.0 < factor_f <= 1.0):
            raise ValueError(f"{name} must be in (0, 1] when warmup is active, got {factor}")
    elif not (0.0 <= factor_f <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {factor}")
    return factor_f


# ============================================================================
# Configuration Classes
# ============================================================================


@dataclass
class WarmupConfig:
    """Configuration for linear warmup phase.

    Attributes:
        steps: Absolute number of warmup steps. If > 0, this overrides epochs-based calculation.
               If <= 0, warmup_epochs will be used instead (if set).
        epochs: Number of warmup epochs. Only used when steps <= 0.
        initial_factor: Starting learning rate factor in [0, 1].
                       Typically 0.1 means start from 0.1x of base lr.
    """

    steps: int = 0
    epochs: int = 0
    initial_factor: float = 0.1

    def __post_init__(self) -> None:
        """Validate configuration."""
        self.steps = _normalize_warmup_count(self.steps, "warmup_steps")
        self.epochs = _normalize_warmup_count(self.epochs, "warmup_epochs")
        active = (self.steps > 0) or (self.epochs > 0)
        _validate_warmup_factor(self.initial_factor, active=active, name="initial_factor")

    @classmethod
    def from_dict(cls, config_dict: Optional[Dict]) -> "WarmupConfig":
        """Create WarmupConfig from dictionary.

        Args:
            config_dict: Dictionary with 'steps', 'epochs', and 'initial_factor' keys.
                        If None, returns a default config with warmup disabled.

        Returns:
            WarmupConfig instance.
        """
        if config_dict is None:
            return cls(steps=0, epochs=0)
        return cls(**config_dict)


@dataclass
class SchedulerConfig:
    """Configuration for scheduler with optional warmup.

    Attributes:
        name: Scheduler name. Supported values: 'cosine', 'step', 'multi_step', 'plateau', 'lambda', 'expr'.

        params: Dictionary of scheduler-specific parameters. Structure depends on the scheduler:
            - 'cosine' (CosineAnnealingLR):
                T_max: Period of learning rate annealing.
                eta_min: Minimum learning rate.

            - 'step' (StepLR):
                step_size: Period of learning rate decay.
                gamma: Multiplicative factor of learning rate decay (default: 0.1).

            - 'multi_step' (MultiStepLR):
                milestones: List of epoch indices where learning rate will decrease.
                gamma: Multiplicative factor of learning rate decay (default: 0.1).

            - 'plateau' (ReduceLROnPlateau):
                factor: Factor by which learning rate will be reduced (default: 0.1).
                patience: Number of checks with no improvement after which lr will be reduced.
                mode: One of {'min', 'max'}. Default: 'min'.
                min_lr: A threshold value for learning rate (default: 0).

            - 'lambda' (LambdaLR):
                lr_lambda: Function or list of functions computing multiplicative factor given epoch.

            - 'expr' (qSafeExprLR):
                expr: Safe normalized curve expression in u in [0, 1].
                T_max: Positive integer number of steps mapping u from 0 to 1.

        warmup: Optional WarmupConfig. If None, no warmup is applied.
        step_on: Scheduler stepping trigger. `None` means resolve by scheduler type.
    """

    name: str
    params: Optional[Dict] = None
    warmup: Optional[WarmupConfig] = None
    step_on: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate configuration."""
        if not isinstance(self.name, str) or self.name.lower() not in SCHEDULER_GETTERS:
            raise ValueError(f"Unsupported scheduler: {self.name!r}. Supported: {list(SCHEDULER_GETTERS.keys())}")
        if self.params is None:
            self.params = {}
        if self.warmup is None:
            self.warmup = WarmupConfig(steps=0)
        elif isinstance(self.warmup, dict):
            self.warmup = WarmupConfig.from_dict(self.warmup)

    @classmethod
    def from_dict(cls, config_dict: Dict) -> "SchedulerConfig":
        """Create SchedulerConfig from dictionary.

        Args:
            config_dict: Dictionary with 'name', 'params', and optional 'warmup' keys.

        Returns:
            SchedulerConfig instance.

        Raises:
            ValueError: If scheduler name is invalid.
        """
        config_dict = config_dict.copy()
        warmup_data = config_dict.pop("warmup", None)
        warmup = WarmupConfig.from_dict(warmup_data) if warmup_data else WarmupConfig(steps=0)

        name = config_dict.pop("name")
        params = config_dict.pop("params", {})

        step_on = config_dict.pop("step_on", None)

        return cls(name=name, params=params, warmup=warmup, step_on=step_on)


def resolve_scheduler_step_on(scheduler_name: str, step_on: Optional[str]) -> str:
    if not isinstance(scheduler_name, str):
        raise ValueError(f"Unsupported scheduler: {scheduler_name!r}. Supported: {list(SCHEDULER_GETTERS.keys())}")
    scheduler_name_lower = scheduler_name.lower()
    if scheduler_name_lower == "plateau":
        resolved_step_on = SCHEDULER_STEP_ON_VALID_END if step_on is None else step_on
        if resolved_step_on != SCHEDULER_STEP_ON_VALID_END:
            raise ValueError(
                f"scheduler_params.step_on must be 'valid_end' for plateau scheduler, got {resolved_step_on!r}"
            )
        return resolved_step_on

    resolved_step_on = SCHEDULER_STEP_ON_OPTIMIZER_STEP if step_on is None else step_on
    if resolved_step_on not in (SCHEDULER_STEP_ON_OPTIMIZER_STEP, SCHEDULER_STEP_ON_VALID_END):
        raise ValueError(
            "scheduler_params.step_on must be one of "
            f"{SCHEDULER_STEP_ON_OPTIMIZER_STEP!r}, {SCHEDULER_STEP_ON_VALID_END!r} "
            f"for scheduler {scheduler_name!r}, got {resolved_step_on!r}"
        )
    return resolved_step_on


CANONICAL_SCHEDULER_NAMES: Dict[str, str] = {
    "cosine": "CosineAnnealingLR",
    "step": "StepLR",
    "plateau": "ReduceLROnPlateau",
    "lambda": "LambdaLR",
    "multi_step": "MultiStepLR",
    "expr": "qSafeExprLR",
}


class qSafeExprLR(LRScheduler):
    """Learning rate scheduler driven by a safe normalized curve expression (u in [0, 1])."""

    _ALLOWED_STATE_KEYS = frozenset(
        {
            "curve_expr",
            "T_max",
            "base_lrs",
            "last_epoch",
            "_step_count",
            "_is_initial",
            "_last_lr",
            "_get_lr_called_within_step",
            "verbose",
        }
    )

    def _validate_base_lrs(self, base_lrs, f_max: float, path: str) -> List[float]:
        if not isinstance(base_lrs, (list, tuple)) or len(base_lrs) != len(self.optimizer.param_groups):
            raise ValueError(f"{path} length must match optimizer param_groups")
        validated: List[float] = []
        for lr in base_lrs:
            base_lr = check_non_negative_finite(lr, path)
            check_non_negative_finite(base_lr * f_max, path)
            validated.append(base_lr)
        return validated

    def __init__(self, optimizer: Optimizer, expr: str, T_max: int, last_epoch: int = -1) -> None:
        if type(T_max) is not int or T_max <= 0:
            raise ValueError("optim.scheduler_params.T_max must be a positive integer")
        canonical, _ = parse_and_canonicalize_expr(expr, "optim.scheduler_params.expr")
        _, _, _, f_max = compile_cached_expr(canonical)
        self.optimizer = optimizer
        self._validate_base_lrs(
            [group.get("initial_lr", group["lr"]) for group in optimizer.param_groups],
            f_max,
            "optim.scheduler_params.expr",
        )
        self.curve_expr = canonical
        self.T_max = T_max
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        step = max(self.last_epoch, 0)
        u = 1.0 if step >= self.T_max else step / self.T_max
        tree, _, _, _ = compile_cached_expr(self.curve_expr)
        context = f"optim.scheduler expr={self.curve_expr!r} step={step} T_max={self.T_max} u={u!r}"
        factor = eval_expr_factor(tree, u, context)
        return [check_non_negative_finite(base_lr * factor, context) for base_lr in self.base_lrs]

    def _validate_state_dict(self, state_dict: Dict) -> None:
        if not isinstance(state_dict, dict):
            raise ValueError("qSafeExprLR state_dict must be a dict")
        unexpected = sorted(set(state_dict) - self._ALLOWED_STATE_KEYS)
        if unexpected:
            raise ValueError(f"qSafeExprLR state_dict contains unexpected keys: {unexpected}")
        curve_expr = state_dict.get("curve_expr")
        if not isinstance(curve_expr, str):
            raise ValueError("scheduler_state.curve_expr must be a string")
        if len(curve_expr) > EXPR_CANONICAL_MAX:
            raise ValueError(f"scheduler_state.curve_expr exceeds maximum length of {EXPR_CANONICAL_MAX} characters")
        tree, _, _, f_max = compile_cached_expr(curve_expr)
        T_max = state_dict.get("T_max")
        if type(T_max) is not int or T_max <= 0:
            raise ValueError("scheduler_state.T_max must be a positive integer")
        last_epoch = state_dict.get("last_epoch")
        if type(last_epoch) is not int or last_epoch < -1:
            raise ValueError("scheduler_state.last_epoch must be an integer >= -1")
        validated_base_lrs = self._validate_base_lrs(state_dict.get("base_lrs"), f_max, "scheduler_state.base_lrs")
        step = max(last_epoch, 0)
        u = 1.0 if step >= T_max else step / T_max
        context = f"scheduler_state expr={curve_expr!r} step={step} T_max={T_max} u={u!r}"
        factor = eval_expr_factor(tree, u, context)
        expected_lrs = [check_non_negative_finite(base_lr * factor, context) for base_lr in validated_base_lrs]
        if "_step_count" in state_dict:
            step_count = state_dict["_step_count"]
            if type(step_count) is not int or step_count < 0:
                raise ValueError("scheduler_state._step_count must be a non-negative integer")
        if "_last_lr" not in state_dict:
            raise ValueError("scheduler_state._last_lr is required")
        last_lr = state_dict["_last_lr"]
        if not isinstance(last_lr, list) or len(last_lr) != len(self.optimizer.param_groups):
            raise ValueError("scheduler_state._last_lr must be a list matching optimizer param_groups")
        checked_last_lr = [check_non_negative_finite(lr, "scheduler_state._last_lr") for lr in last_lr]
        if not all(
            math.isclose(lr, exp, rel_tol=1e-12, abs_tol=1e-15) for lr, exp in zip(checked_last_lr, expected_lrs)
        ):
            raise ValueError(f"scheduler_state._last_lr {checked_last_lr} does not match expected LRs {expected_lrs}")
        if "_is_initial" in state_dict:
            if not isinstance(state_dict["_is_initial"], bool):
                raise ValueError("scheduler_state._is_initial must be a bool")
        if "_get_lr_called_within_step" in state_dict:
            if not isinstance(state_dict["_get_lr_called_within_step"], bool):
                raise ValueError("scheduler_state._get_lr_called_within_step must be a bool")
        if "verbose" in state_dict:
            if not isinstance(state_dict["verbose"], (bool, str)):
                raise ValueError("scheduler_state.verbose must be a bool or str")

    def _apply_validated_state_dict(self, state_dict: Dict) -> None:
        super().load_state_dict(state_dict)

    def load_state_dict(self, state_dict: Dict) -> None:
        self._validate_state_dict(state_dict)
        self._apply_validated_state_dict(state_dict)


# ============================================================================
# Scheduler Getter Functions
# ============================================================================


def get_cosine_annealing_lr(scheduler_params: dict, optimizer: Optimizer) -> LRScheduler:
    """
    Create a CosineAnnealingLR scheduler with specified parameters.

    Args:
        scheduler_params: Configuration dict containing 'T_max' and optional 'eta_min' (default: 0.0).
        optimizer: The optimizer instance to be scheduled.

    Returns:
        A configured CosineAnnealingLR scheduler instance.
    """
    T_max = scheduler_params["T_max"]
    eta_min = scheduler_params.get("eta_min", 0.0)

    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)


def get_step_lr(scheduler_params: dict, optimizer: Optimizer) -> LRScheduler:
    """
    Create a StepLR scheduler with specified parameters.

    Args:
        scheduler_params: Configuration dict with keys:
            - step_size: Period of learning rate decay.
            - gamma: Multiplicative factor of learning rate decay (default: 0.1).
        optimizer: The optimizer instance to be scheduled.

    Returns:
        A configured StepLR scheduler instance.
    """
    step_size = scheduler_params["step_size"]
    gamma = scheduler_params.get("gamma", 0.1)

    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)


def get_multi_step_lr(scheduler_params: dict, optimizer: Optimizer) -> LRScheduler:
    """
    Create a MultiStepLR scheduler with specified parameters.

    Args:
        scheduler_params: Configuration dict with keys:
            - milestones: List of epoch indices where learning rate will decrease.
            - gamma: Multiplicative factor of learning rate decay (default: 0.1).
        optimizer: The optimizer instance to be scheduled.

    Returns:
        A configured MultiStepLR scheduler instance.
    """
    milestones = scheduler_params["milestones"]
    gamma = scheduler_params.get("gamma", 0.1)

    return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)


def get_reduce_lr_on_plateau(scheduler_params: dict, optimizer: Optimizer) -> ReduceLROnPlateau:
    """
    Create a ReduceLROnPlateau scheduler with specified parameters.

    Args:
        scheduler_params: Configuration dict with common keys:
            - factor: Factor by which learning rate will be reduced (default: 0.1).
            - patience: Number of checks with no improvement after which lr will be reduced (default: 10).
            - mode: One of {'min', 'max'}. Default: 'min'.
            - threshold: Threshold for measuring the new optimum (default: 1e-4).
            - min_lr: A lower bound on the learning rate (default: 0).
        optimizer: The optimizer instance to be scheduled.

    Returns:
        A configured ReduceLROnPlateau scheduler instance.
    """
    factor = scheduler_params.get("factor", 0.1)
    patience = scheduler_params.get("patience", 10)
    mode = scheduler_params.get("mode", "min")
    threshold = scheduler_params.get("threshold", 1e-4)
    min_lr = scheduler_params.get("min_lr", 0)

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=factor, patience=patience, mode=mode, threshold=threshold, min_lr=min_lr
    )


_LAMBDA_LR_EXPRS: weakref.WeakKeyDictionary[LambdaLR, str] = weakref.WeakKeyDictionary()


def get_lambda_lr_expr(scheduler: object) -> str | None:
    """Return the live string expression attached to a ``get_lambda_lr()`` scheduler."""
    try:
        return _LAMBDA_LR_EXPRS.get(scheduler)  # type: ignore[arg-type]
    except TypeError:
        return None


def get_lambda_lr(scheduler_params: dict, optimizer: Optimizer) -> LambdaLR:
    """
    Create a LambdaLR scheduler with specified parameters.

    Deprecated: scheduled for removal in 1.6.0. Use ``optim.phases`` with
    ``scheduler: 'expr'`` for fixed-budget curves, or pass a pre-built PyTorch
    ``LambdaLR`` via ``qWarmupScheduler`` to ``train_runner()``.

    Args:
        scheduler_params: Configuration dict with required keys:
            - lr_lambda: Function or list of functions which computes a multiplicative factor
              given an integer parameter epoch.
        optimizer: The optimizer instance to be scheduled.

    Returns:
        A configured LambdaLR scheduler instance.
    """
    missing = object()
    lr_lambda = scheduler_params.get("lr_lambda", missing)
    is_str = isinstance(lr_lambda, str)
    message = (
        "scheduler: 'lambda' (get_lambda_lr) is deprecated and will be removed in 1.6.0; "
        "use standard-mode scheduler 'expr' (with T_max), optim.phases scheduler 'expr' "
        "for fixed-budget curves, or pass a pre-built PyTorch LambdaLR via qWarmupScheduler to train_runner()."
    )
    if is_str:
        message += " String lr_lambda executes arbitrary Python via eval() and must only be used with trusted inputs."
    warnings.warn(message, FutureWarning, stacklevel=2)  # QQTOOLS-COMPAT-0043
    if lr_lambda is missing:
        raise KeyError("lr_lambda")
    raw_expr: str | None = None
    if is_str:
        raw_expr = lr_lambda
        try:
            lr_lambda = eval(lr_lambda)
        except Exception as e:
            raise ValueError(f"Failed to evaluate lr_lambda string '{lr_lambda}': {e}")

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    if raw_expr is not None:
        _LAMBDA_LR_EXPRS[scheduler] = raw_expr
    return scheduler


def get_expr_lr(scheduler_params: dict, optimizer: Optimizer) -> qSafeExprLR:
    """Create a qSafeExprLR scheduler for normalized curve expressions."""
    allowed = {"expr", "T_max"}
    for key in scheduler_params:
        if key not in allowed:
            raise ValueError(f"optim.scheduler_params.{key} is unsupported")
    for key in allowed:
        if key not in scheduler_params:
            raise ValueError(f"optim.scheduler_params.{key} is required")
    return qSafeExprLR(optimizer, expr=scheduler_params["expr"], T_max=scheduler_params["T_max"])


# Scheduler getter registry mapping scheduler names to their corresponding get functions
SCHEDULER_GETTERS: Dict[str, callable] = {
    "cosine": get_cosine_annealing_lr,
    "step": get_step_lr,
    "multi_step": get_multi_step_lr,
    "plateau": get_reduce_lr_on_plateau,
    "lambda": get_lambda_lr,
    "expr": get_expr_lr,
}


def prepare_scheduler(args: qt.qDict, optimizer: Optimizer, batches_per_epoch: int = 0) -> LRScheduler:
    """
    Prepare a learning rate scheduler with optional warmup support.

    This is the main entry point for scheduler creation. It supports:
    - CosineAnnealingLR (special handling)
    - All PyTorch built-in schedulers (StepLR, MultiStepLR, etc.)
    - Linear warmup phase with both absolute steps and epoch-based configuration
    - Null scheduler (no scheduling) if not configured

    Warmup logic:
        - If warmup_steps > 0: Use it directly (ignores warmup_epochs)
        - If warmup_steps <= 0 and warmup_epochs > 0: Convert warmup_epochs to steps
          (requires batches_per_epoch parameter)
        - If both warmup_steps and warmup_epochs <= 0: Warmup is disabled

    Configuration structure:
        args.optim.scheduler: Scheduler name (e.g., 'cosine', 'step')
        args.optim.scheduler_params: Parameters for the scheduler
        args.optim.warmup_params: Optional warmup configuration
            - warmup_steps: Absolute number of warmup steps (overrides warmup_epochs)
            - warmup_epochs: Number of warmup epochs (used if warmup_steps <= 0)
            - warmup_factor: Starting learning rate factor (0.0-1.0)

    Args:
        args: Configuration dict (qt.qDict) containing optimizer and scheduler settings.
        optimizer: The optimizer instance to be scheduled.
        batches_per_epoch: Number of batches per epoch. Required if using warmup_epochs.
                          Default: 0 (disabled epoch-based warmup).

    Returns:
        A qWarmupScheduler instance wrapping the main scheduler.

    Raises:
        ValueError: If scheduler configuration or parameters are invalid, or if
                   warmup_epochs is set but batches_per_epoch is 0.

    Example:
        Configuration via YAML:
        optim:
          scheduler: cosine
          scheduler_params:
            T_max: 100
            eta_min: 0.0
          warmup_params:
            warmup_steps: 1000
            warmup_factor: 0.1

        or using epochs:
        optim:
          scheduler: cosine
          scheduler_params:
            T_max: 100
            eta_min: 0.0
          warmup_params:
            warmup_epochs: 5
            warmup_factor: 0.1
    """
    optim_args = args.optim.copy()
    scheduler_name = optim_args.scheduler
    scheduler_params: qt.qDict = optim_args.scheduler_params
    warmup_params: qt.qDict = optim_args.warmup_params

    # Handle disabled scheduler
    if is_disabled_scheduler_name(scheduler_name):
        return qWarmupScheduler(optimizer, warmup_steps=0, warmup_factor=1.0, main_scheduler=None)
    if not isinstance(scheduler_name, str):
        raise ValueError(f"Unsupported scheduler: {scheduler_name!r}. Supported: {list(SCHEDULER_GETTERS.keys())}")

    # Build warmup config from yaml parameters
    if warmup_params is not None:
        warmup_params = warmup_params.to_dict()
        raw_warmup_steps = warmup_params.get("warmup_steps", 0)
        raw_warmup_epochs = warmup_params.get("warmup_epochs", 0)
        raw_warmup_factor = warmup_params.get("warmup_factor", 0.1)
        warmup_steps = _normalize_warmup_count(0 if raw_warmup_steps is None else raw_warmup_steps, "warmup_steps")
        warmup_epochs = _normalize_warmup_count(0 if raw_warmup_epochs is None else raw_warmup_epochs, "warmup_epochs")
        warmup_factor = 0.1 if raw_warmup_factor is None else raw_warmup_factor

        # Convert warmup_epochs to steps if warmup_steps is not set
        if warmup_steps <= 0 and warmup_epochs > 0:
            if batches_per_epoch <= 0:
                raise ValueError(
                    f"warmup_epochs is set to {warmup_epochs} but batches_per_epoch is {batches_per_epoch}. "
                    f"batches_per_epoch must be > 0 when using warmup_epochs."
                )
            warmup_steps = warmup_epochs * batches_per_epoch

        warmup_config = WarmupConfig(
            steps=warmup_steps,
            epochs=warmup_epochs,
            initial_factor=warmup_factor,
        )
    else:
        warmup_config = WarmupConfig(steps=0, epochs=0)

    # Build and validate scheduler config before mutating optimizer
    resolved_scheduler_params = dict(scheduler_params) if scheduler_params else {}
    step_on = resolved_scheduler_params.pop("step_on", None)
    scheduler_config = SchedulerConfig(
        name=scheduler_name,
        params=resolved_scheduler_params,
        warmup=warmup_config,
        step_on=step_on,
    )

    scheduler_name_lower = scheduler_name.lower()
    resolved_step_on = resolve_scheduler_step_on(scheduler_name_lower, scheduler_config.step_on)

    getter = SCHEDULER_GETTERS[scheduler_name_lower]
    main_scheduler = getter(scheduler_config.params, optimizer)

    # Wrap with warmup scheduler
    return qWarmupScheduler(
        optimizer,
        scheduler_config.warmup.steps,
        scheduler_config.warmup.initial_factor,
        main_scheduler,
        step_on=resolved_step_on,
    )


def build_null_scheduler() -> LRScheduler:
    """
    Create a null scheduler (no learning rate adjustment).

    Deprecated: scheduled for removal in 1.6.0. Bind ``qWarmupScheduler`` to the
    real optimizer with ``main_scheduler=None`` or leave ``optim.scheduler`` unset.

    Returns:
        A qWarmupScheduler instance that performs no scheduling operations.
    """
    warnings.warn(
        "build_null_scheduler() is deprecated and will be removed in 1.6.0; "
        "use qWarmupScheduler(optimizer, warmup_steps=0, warmup_factor=1.0, main_scheduler=None) "
        "or leave optim.scheduler unset.",
        FutureWarning,
        stacklevel=2,
    )  # QQTOOLS-COMPAT-0045
    optimizer = NullOptimizer(_emit_warning=False)
    return qWarmupScheduler(optimizer, warmup_steps=-1, warmup_factor=0.0, main_scheduler=None)


class NullOptimizer(Optimizer, DoNothing):
    """
    A no-op optimizer for null scheduler scenarios.

    Deprecated: scheduled for removal in 1.6.0. Bind ``qWarmupScheduler`` to the
    real optimizer with ``main_scheduler=None`` instead.
    """

    def __init__(self, *args, _emit_warning: bool = True, **kwargs) -> None:
        """Initialize NullOptimizer with empty parameter groups."""
        if _emit_warning:
            warnings.warn(
                "NullOptimizer is deprecated and will be removed in 1.6.0; "
                "bind qWarmupScheduler to the real optimizer with main_scheduler=None instead.",
                FutureWarning,
                stacklevel=2,
            )  # QQTOOLS-COMPAT-0045
        self.param_groups: List[Dict] = []
        self.defaults: Dict = {}

    def step(self, closure=None) -> None:
        """
        Perform a no-op optimization step.

        Args:
            closure: Optional closure (ignored).
        """
        pass


def _check_finite_non_negative_lrs(
    values: Any,
    *,
    num_groups: int,
    label: str,
    require_equal_to: Sequence[float] | None = None,
    require_uniform: bool = False,
) -> list[float]:
    if not isinstance(values, list) or len(values) != num_groups:
        raise ValueError(f"Checkpoint {label} must be a list of length {num_groups}.")
    parsed: list[float] = []
    for idx, val in enumerate(values):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
            or float(val) < 0
        ):
            raise ValueError(f"Checkpoint {label}[{idx}] must be a finite non-negative number, got {val!r}.")
        parsed.append(float(val))
    if require_equal_to is not None:
        for idx, (saved, expected) in enumerate(zip(parsed, require_equal_to, strict=True)):
            if not math.isclose(saved, expected, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"Checkpoint {label}[{idx}] mismatch: saved={saved!r}, expected={expected!r}.")
    if require_uniform and parsed:
        first = parsed[0]
        for idx, val in enumerate(parsed[1:], start=1):
            if not math.isclose(val, first, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"Checkpoint {label}[{idx}] ({val!r}) disagrees with master lr ({first!r}).")
    return parsed


def _validate_strict_scheduler_children(
    sched: Any,
    state: Mapping[str, Any],
    *,
    num_groups: int,
    expected_initial_lrs: Sequence[float],
    path: str,
) -> None:
    """Validate base_lrs and integer step metadata across composite or leaf scheduler states."""
    children = getattr(sched, "_schedulers", None)
    if isinstance(children, (list, tuple)):
        if hasattr(sched, "_milestones") and state.get("_milestones") != list(sched._milestones):
            raise ValueError(f"{path}._milestones mismatch.")
        child_states = state.get("_schedulers")
        if not isinstance(child_states, (list, tuple)) or len(child_states) != len(children):
            raise ValueError(f"{path}._schedulers length mismatch.")
        for idx, (child_sched, child_state) in enumerate(zip(children, child_states, strict=True)):
            if not isinstance(child_state, Mapping):
                raise ValueError(f"{path}._schedulers[{idx}] must be a mapping.")
            _validate_strict_scheduler_children(
                child_sched,
                child_state,
                num_groups=num_groups,
                expected_initial_lrs=expected_initial_lrs,
                path=f"{path}._schedulers[{idx}]",
            )
        return

    if isinstance(sched, ReduceLROnPlateau):
        return

    if "last_epoch" in state:
        last_epoch = state["last_epoch"]
        if type(last_epoch) is not int or last_epoch < -1:
            raise ValueError(f"{path}.last_epoch must be an integer >= -1, got {last_epoch!r}.")
    if "_step_count" in state:
        step_count = state["_step_count"]
        if type(step_count) is not int or step_count < 1:
            raise ValueError(f"{path}._step_count must be a positive integer, got {step_count!r}.")
    _check_finite_non_negative_lrs(
        state.get("base_lrs"),
        num_groups=num_groups,
        label=f"{path}.base_lrs",
        require_equal_to=expected_initial_lrs,
    )
    if isinstance(sched, qSafeExprLR):
        if state.get("curve_expr") != sched.curve_expr or state.get("T_max") != sched.T_max:
            raise ValueError(f"{path} qSafeExprLR defining parameters mismatch.")


class qWarmupScheduler(LRScheduler):
    """
    A learning rate scheduler combining linear warmup and main scheduler phases.

    This scheduler manages two phases:
    1. Warmup phase: Linear increase from warmup_factor to 1.0 over warmup_steps
    2. Main phase: Delegate to the main scheduler after warmup finishes

    Typical usage:
        - Warmup steps are driven by completed optimizer updates during training
        - Main scheduler steps are taken either on optimizer updates or validation end,
          depending on the resolved `step_on` policy
        - Warmup usually finishes within the first epoch
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        warmup_factor: float,
        main_scheduler: Optional[Union[LRScheduler, ReduceLROnPlateau, DoNothing]],
        step_on: Optional[str] = None,
        last_epoch: int = -1,
    ) -> None:
        """
        Initialize qWarmupScheduler.

        Args:
            optimizer: The optimizer to schedule.
            warmup_steps: Number of warmup steps (<= 0 to disable warmup).
            warmup_factor: Starting learning rate factor in (0, 1] when active, [0, 1] when inactive.
            main_scheduler: The main scheduler to use after warmup phase (or None / DoNothing).
            step_on: Scheduler trigger policy for the main phase.
            last_epoch: The index of last epoch (default: -1).

        Raises:
            TypeError: If main_scheduler is not a valid scheduler type.
            ValueError: If warmup_factor or step_on is invalid.
        """
        if main_scheduler is not None and not isinstance(main_scheduler, (LRScheduler, ReduceLROnPlateau, DoNothing)):
            raise TypeError(
                f"main_scheduler must be an instance of LRScheduler, ReduceLROnPlateau, "
                f"DoNothing, or None, got {type(main_scheduler).__name__}"
            )

        normalized_main: Optional[Union[LRScheduler, ReduceLROnPlateau]] = (
            None if isinstance(main_scheduler, DoNothing) else main_scheduler
        )
        warmup_steps = _normalize_warmup_count(warmup_steps, "warmup_steps")
        _validate_warmup_factor(warmup_factor, active=(warmup_steps > 0), name="warmup_factor")

        is_plateau = isinstance(normalized_main, ReduceLROnPlateau)
        scheduler_name = (
            "plateau" if is_plateau else (type(normalized_main).__name__ if normalized_main is not None else "None")
        )
        resolved_step_on = resolve_scheduler_step_on(scheduler_name, step_on)

        self.warmup_factor = warmup_factor
        self.main_scheduler: Optional[Union[LRScheduler, ReduceLROnPlateau]] = normalized_main
        self.current_step = 0
        self.warmup_steps = warmup_steps
        self.step_on = resolved_step_on

        # Initialize warmup scheduler after all validation succeeds
        if warmup_steps > 0:
            if isinstance(normalized_main, qSafeExprLR):
                for group, base_lr in zip(optimizer.param_groups, normalized_main.base_lrs):
                    group["lr"] = base_lr
            self.warmup_scheduler: Optional[LinearLR] = LinearLR(
                optimizer,
                start_factor=warmup_factor,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
        else:
            self.warmup_scheduler = None

        # Call parent class initializer after all instance variables are set
        super().__init__(optimizer, last_epoch)

    @property
    def is_plateau(self) -> bool:
        return isinstance(self.main_scheduler, ReduceLROnPlateau)

    @property
    def _is_plateau(self) -> bool:
        return self.is_plateau

    @property
    def warming_up(self) -> bool:
        return self.warmup_scheduler is not None and self.current_step < self.warmup_steps

    def _initial_step(self) -> None:
        """
        Override to prevent automatic stepping during initialization.

        The parent LRScheduler._initial_step() would call self.step(), but our scheduler
        uses step_warmup() and step_main() instead of step(). Therefore we override it
        as a no-op. This is safe because:
        - base_lrs is already initialized by parent.__init__()
        - warmup steps are explicitly called during training loops
        - main scheduler steps are explicitly called after evaluation
        """
        pass

    def step_warmup(self) -> None:
        """
        Perform a warmup step (typically called at batch end).

        Increments the internal step counter and applies the warmup scheduler if within
        the warmup phase (current_step < warmup_steps). Once the warmup phase completes,
        subsequent calls to step_warmup() become no-ops to prevent unintended state changes.
        At that point, step_main() should be called instead.

        Note: current_step and warmup_scheduler.last_epoch are kept in sync:
        - LinearLR is initialized with _initial_step() automatically called, setting last_epoch=0
        - current_step also starts at 0, and increments in sync: 0, 1, 2, ..., warmup_steps
        - warmup_scheduler.last_epoch increments the same way: 0, 1, 2, ..., warmup_steps
        - The relationship is: current_step == warmup_scheduler.last_epoch
        """
        # Warmup phase already completed; this becomes a no-op
        if self.current_step >= self.warmup_steps:
            return

        if self.warmup_scheduler is not None:
            self.warmup_scheduler.step()

        self.current_step += 1

    def step_main(self, metrics: Optional[float] = None) -> None:
        """
        Perform a main scheduler step.

        After the warmup phase completes, this delegates to the main scheduler.
        For ReduceLROnPlateau, pass the validation metric; for other schedulers,
        metrics is ignored.

        Args:
            metrics: Optional metric value (required for ReduceLROnPlateau schedulers).
        """
        if self.current_step < self.warmup_steps:
            return

        if self.main_scheduler is None:
            return

        if self.is_plateau:
            self.main_scheduler.step(metrics)
        else:
            self.main_scheduler.step()

    def step_after_optimizer_update(self) -> None:
        """Drive scheduler state after a real optimizer update."""
        if self.current_step < self.warmup_steps:
            self.step_warmup()
            return

        if self.is_plateau:
            return

        if self.step_on == SCHEDULER_STEP_ON_OPTIMIZER_STEP:
            self.step_main()

    def get_lr(self) -> List[float]:
        """
        Get the current learning rates from the bound optimizer.

        Note:
            Effective LR continuity across checkpoint restore requires restoring
            both optimizer and scheduler state dicts.

        Returns:
            List of learning rates for each parameter group.
        """
        if self.optimizer.param_groups:
            return [group["lr"] for group in self.optimizer.param_groups]
        return list(self.base_lrs)

    def get_last_lr(self) -> List[float]:
        """Get the current learning rates."""
        return self.get_lr()

    def get_current_lr(self) -> List[float]:
        """Get the current learning rates (alias for get_last_lr)."""
        return self.get_last_lr()

    def state_dict(self) -> Dict:
        """
        Get the scheduler state as a dictionary for checkpointing.

        Returns:
            Dictionary containing warmup state, main scheduler state, current step,
            plateau flag, and step_on policy.
        """
        return {
            "warmup": self.warmup_scheduler.state_dict() if self.warmup_scheduler is not None else None,
            "main": self.main_scheduler.state_dict() if self.main_scheduler is not None else None,
            "current_step": self.current_step,
            "_is_plateau": self.is_plateau,
            "step_on": self.step_on,
        }

    def _validate_state_dict(self, state_dict: Dict) -> tuple[int, str]:
        if not isinstance(state_dict, dict):
            raise ValueError("qWarmupScheduler state_dict must be a dict")

        if isinstance(self.main_scheduler, qSafeExprLR):
            expected_keys = {"warmup", "main", "current_step", "_is_plateau", "step_on"}
            if set(state_dict) != expected_keys:
                raise ValueError(f"qSafeExprLR checkpoint state must have exact keys {sorted(expected_keys)}")
            if state_dict["main"] is None:
                raise ValueError("qSafeExprLR checkpoint state requires non-null 'main' scheduler state")
            self.main_scheduler._validate_state_dict(state_dict["main"])
            current_step = state_dict["current_step"]
            if type(current_step) is not int or current_step < 0:
                raise ValueError("qSafeExprLR checkpoint state 'current_step' must be a non-negative integer")
            is_plateau = state_dict["_is_plateau"]
            if type(is_plateau) is not bool or is_plateau:
                raise ValueError("qSafeExprLR checkpoint state '_is_plateau' must be False")
            raw_step_on = state_dict["step_on"]
            if not isinstance(raw_step_on, str):
                raise ValueError("qSafeExprLR checkpoint state 'step_on' must be a string")
            resolved_step_on = resolve_scheduler_step_on("expr", raw_step_on)
            warmup_state = state_dict["warmup"]
            if self.warmup_scheduler is None:
                if warmup_state is not None or current_step != 0:
                    raise ValueError(
                        "qSafeExprLR checkpoint state requires warmup=None and current_step=0 when warmup is disabled"
                    )
            else:
                if not isinstance(warmup_state, dict):
                    raise ValueError("qSafeExprLR checkpoint state 'warmup' must be a dict when warmup is active")
                unexpected_warmup = sorted(set(warmup_state) - _LINEAR_LR_STATE_KEYS)
                if unexpected_warmup:
                    raise ValueError(f"qSafeExprLR warmup state_dict contains unexpected keys: {unexpected_warmup}")
                total_iters = warmup_state.get("total_iters")
                if type(total_iters) is not int or total_iters != self.warmup_steps:
                    raise ValueError("qSafeExprLR warmup state 'total_iters' must match warmup_steps")
                warmup_last_epoch = warmup_state.get("last_epoch")
                if type(warmup_last_epoch) is not int or not (0 <= warmup_last_epoch <= self.warmup_steps):
                    raise ValueError("qSafeExprLR warmup state 'last_epoch' must be an int in [0, warmup_steps]")
                if current_step != warmup_last_epoch:
                    raise ValueError("qSafeExprLR checkpoint state 'current_step' must match warmup 'last_epoch'")
                start_factor = check_non_negative_finite(
                    warmup_state.get("start_factor"), "scheduler_state.warmup.start_factor"
                )
                if not (0.0 < start_factor <= 1.0):
                    raise ValueError("scheduler_state.warmup.start_factor must be in (0, 1]")
                end_factor = check_non_negative_finite(
                    warmup_state.get("end_factor"), "scheduler_state.warmup.end_factor"
                )
                if end_factor != 1.0:
                    raise ValueError("scheduler_state.warmup.end_factor must be 1.0")
                if current_step < self.warmup_steps and state_dict["main"]["last_epoch"] != 0:
                    raise ValueError("qSafeExprLR checkpoint 'main.last_epoch' must be 0 while warmup is incomplete")
                warmup_base_lrs = warmup_state.get("base_lrs")
                if not isinstance(warmup_base_lrs, list) or len(warmup_base_lrs) != len(self.optimizer.param_groups):
                    raise ValueError("scheduler_state.warmup.base_lrs must be a list matching optimizer param_groups")
                for lr in warmup_base_lrs:
                    check_non_negative_finite(lr, "scheduler_state.warmup.base_lrs")
                if "_step_count" in warmup_state:
                    warmup_step_count = warmup_state["_step_count"]
                    if type(warmup_step_count) is not int or warmup_step_count < 0:
                        raise ValueError("scheduler_state.warmup._step_count must be a non-negative integer")
                if "_last_lr" in warmup_state:
                    warmup_last_lr = warmup_state["_last_lr"]
                    if not isinstance(warmup_last_lr, list) or len(warmup_last_lr) != len(self.optimizer.param_groups):
                        raise ValueError(
                            "scheduler_state.warmup._last_lr must be a list matching optimizer param_groups"
                        )
                    for lr in warmup_last_lr:
                        check_non_negative_finite(lr, "scheduler_state.warmup._last_lr")
            return current_step, resolved_step_on

        required_native_keys = {"warmup", "main", "current_step", "_is_plateau"}
        missing_keys = sorted(required_native_keys - set(state_dict))
        if missing_keys:
            raise ValueError(f"qWarmupScheduler state_dict is missing required keys: {missing_keys}")
        unexpected_keys = sorted(set(state_dict) - (required_native_keys | {"step_on"}))
        if unexpected_keys:
            raise ValueError(f"qWarmupScheduler state_dict contains unexpected keys: {unexpected_keys}")

        current_step = state_dict["current_step"]
        if type(current_step) is not int or current_step < 0:
            raise ValueError("scheduler_state.current_step must be a non-negative integer")

        saved_is_plateau = state_dict["_is_plateau"]
        if type(saved_is_plateau) is not bool or saved_is_plateau != self.is_plateau:
            raise ValueError(
                f"scheduler_state._is_plateau ({saved_is_plateau!r}) does not match scheduler ({self.is_plateau!r})"
            )

        scheduler_name = (
            "plateau"
            if self.is_plateau
            else (type(self.main_scheduler).__name__ if self.main_scheduler is not None else "None")
        )
        if "step_on" in state_dict:
            raw_step_on = state_dict["step_on"]
            if not isinstance(raw_step_on, str):
                raise ValueError(f"scheduler_state.step_on must be a string, got {raw_step_on!r}")
            resolved_step_on = resolve_scheduler_step_on(scheduler_name, raw_step_on)
        else:
            resolved_step_on = resolve_scheduler_step_on(scheduler_name, None)

        warmup_state = state_dict["warmup"]
        if warmup_state is not None:
            _validate_nested_scheduler_state(warmup_state, "scheduler_state.warmup", self.warmup_scheduler)
            if "last_epoch" in warmup_state:
                warmup_last_epoch = warmup_state["last_epoch"]
                if type(warmup_last_epoch) is not int or warmup_last_epoch < -1:
                    raise ValueError("scheduler_state.warmup.last_epoch must be an integer >= -1")

        main_state = state_dict["main"]
        if main_state is None:
            if self.main_scheduler is not None:
                raise ValueError("scheduler_state.main cannot be None when main_scheduler is configured")
        else:
            _validate_nested_scheduler_state(main_state, "scheduler_state.main", self.main_scheduler)

        return current_step, resolved_step_on

    def validate_strict_state_dict(
        self,
        state_dict: Any,
        *,
        num_groups: int,
        expected_initial_lrs: Sequence[float],
        saved_master_lr: float,
        global_step: int | None = None,
    ) -> None:
        """Validate scheduler clock, single-master-LR, and structural recovery invariants for built-in optimizers."""
        self._validate_state_dict(state_dict)
        if not isinstance(state_dict, Mapping):
            raise ValueError("Checkpoint 'scheduler_state_dict' must be a mapping.")
        expected_keys = {"warmup", "main", "current_step", "_is_plateau", "step_on"}
        if set(state_dict) != expected_keys:
            raise ValueError(
                f"Checkpoint 'scheduler_state_dict' keys mismatch: expected {sorted(expected_keys)}, "
                f"got {sorted(state_dict)}."
            )
        current_step = state_dict["current_step"]
        if state_dict["step_on"] != self.step_on:
            raise ValueError(
                f"Checkpoint scheduler step_on mismatch: saved={state_dict['step_on']!r}, configured={self.step_on!r}."
            )

        warmup_state = state_dict["warmup"]
        main_state = state_dict["main"]
        main_sched = self.main_scheduler
        is_composite_main = isinstance(getattr(main_sched, "_schedulers", None), (list, tuple))
        warmup_incomplete = False
        warmup_last_lr: float | None = None

        if self.warmup_scheduler is None:
            if warmup_state is not None or current_step != 0:
                raise ValueError("Checkpoint warmup state/current_step must be disabled when warmup is inactive.")
        else:
            if not isinstance(warmup_state, Mapping):
                raise ValueError("Checkpoint is missing warmup scheduler state.")
            if warmup_state.get("total_iters") != self.warmup_steps:
                raise ValueError("Checkpoint warmup_steps mismatch.")
            warmup_last_epoch = warmup_state.get("last_epoch")
            if type(warmup_last_epoch) is not int or not (0 <= warmup_last_epoch <= self.warmup_steps):
                raise ValueError(f"Checkpoint warmup last_epoch out of range: {warmup_last_epoch!r}.")
            if current_step != warmup_last_epoch:
                raise ValueError(
                    f"Checkpoint scheduler current_step ({current_step}) != warmup last_epoch ({warmup_last_epoch})."
                )
            if global_step is not None and current_step != min(global_step, self.warmup_steps):
                raise ValueError(
                    f"Checkpoint scheduler current_step ({current_step}) disagrees with "
                    f"completed global_step ({global_step}) and warmup_steps ({self.warmup_steps})."
                )
            if "_step_count" in warmup_state:
                w_step_count = warmup_state["_step_count"]
                if type(w_step_count) is not int or w_step_count < 1:
                    raise ValueError(f"Checkpoint warmup._step_count must be a positive integer, got {w_step_count!r}.")
            start_factor = warmup_state.get("start_factor")
            if (
                isinstance(start_factor, bool)
                or not isinstance(start_factor, (int, float))
                or not math.isfinite(float(start_factor))
                or not math.isclose(float(start_factor), float(self.warmup_factor), rel_tol=1e-12, abs_tol=1e-15)
            ):
                raise ValueError("Checkpoint warmup start_factor mismatch.")
            end_factor = warmup_state.get("end_factor")
            if (
                isinstance(end_factor, bool)
                or not isinstance(end_factor, (int, float))
                or not math.isclose(float(end_factor), 1.0, rel_tol=1e-12, abs_tol=1e-15)
            ):
                raise ValueError("Checkpoint warmup end_factor must be 1.0.")
            _check_finite_non_negative_lrs(
                warmup_state.get("base_lrs"),
                num_groups=num_groups,
                label="warmup.base_lrs",
                require_equal_to=expected_initial_lrs,
            )
            if "_last_lr" not in warmup_state:
                raise ValueError("Checkpoint warmup state is missing '_last_lr'.")
            warmup_last_lrs = _check_finite_non_negative_lrs(
                warmup_state["_last_lr"],
                num_groups=num_groups,
                label="warmup._last_lr",
                require_uniform=True,
            )
            warmup_last_lr = warmup_last_lrs[0]
            warmup_incomplete = current_step < self.warmup_steps
            if warmup_incomplete and not math.isclose(warmup_last_lr, saved_master_lr, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError("Checkpoint warmup._last_lr disagrees with saved master lr.")

        if main_sched is None:
            if main_state is not None:
                raise ValueError("Checkpoint contains main scheduler state, but main scheduler is disabled.")
            if not warmup_incomplete and not math.isclose(
                saved_master_lr, expected_initial_lrs[0], rel_tol=1e-12, abs_tol=1e-15
            ):
                raise ValueError(
                    f"Checkpoint saved master lr ({saved_master_lr!r}) disagrees with initial lr "
                    f"({expected_initial_lrs[0]!r}) while main scheduler is disabled."
                )
            return
        if not isinstance(main_state, Mapping):
            raise ValueError("Checkpoint is missing main scheduler state.")

        if isinstance(main_sched, ReduceLROnPlateau):
            for attr in ("mode", "factor", "patience", "threshold", "threshold_mode", "cooldown", "eps"):
                if attr not in main_state or main_state[attr] != getattr(main_sched, attr):
                    raise ValueError(f"Checkpoint ReduceLROnPlateau.{attr} mismatch.")
            if main_state["threshold_mode"] not in ("rel", "abs"):
                raise ValueError(
                    f"Checkpoint ReduceLROnPlateau.threshold_mode is invalid: {main_state['threshold_mode']!r}."
                )
            cooldown = main_state["cooldown"]
            if type(cooldown) is not int or cooldown < 0:
                raise ValueError("Checkpoint ReduceLROnPlateau.cooldown must be a non-negative integer.")
            for int_attr in ("last_epoch", "num_bad_epochs", "cooldown_counter"):
                val = main_state.get(int_attr)
                if type(val) is not int or val < 0:
                    raise ValueError(f"Checkpoint ReduceLROnPlateau.{int_attr} must be a non-negative integer.")
            if main_state["cooldown_counter"] > cooldown:
                raise ValueError(
                    f"Checkpoint ReduceLROnPlateau.cooldown_counter ({main_state['cooldown_counter']}) "
                    f"exceeds cooldown ({cooldown})."
                )
            best = main_state.get("best")
            if isinstance(best, bool) or not isinstance(best, (int, float)) or math.isnan(float(best)):
                raise ValueError("Checkpoint ReduceLROnPlateau.best must be numeric and non-NaN.")
            min_lrs = main_state.get("min_lrs")
            if not isinstance(min_lrs, list) or len(min_lrs) != num_groups or min_lrs != list(main_sched.min_lrs):
                raise ValueError("Checkpoint ReduceLROnPlateau.min_lrs mismatch.")
            main_last_epoch = main_state["last_epoch"]
            if warmup_incomplete:
                if main_last_epoch != 0:
                    raise ValueError("Checkpoint ReduceLROnPlateau.last_epoch must be 0 while warmup is incomplete.")
                if "_last_lr" in main_state:
                    _check_finite_non_negative_lrs(
                        main_state["_last_lr"], num_groups=num_groups, label="main._last_lr", require_uniform=True
                    )
                return
            if main_last_epoch == 0:
                if not math.isclose(saved_master_lr, expected_initial_lrs[0], rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(
                        "Checkpoint saved master lr disagrees with initial lr before first ReduceLROnPlateau step."
                    )
                if "_last_lr" in main_state:
                    main_last_lrs = _check_finite_non_negative_lrs(
                        main_state["_last_lr"], num_groups=num_groups, label="main._last_lr", require_uniform=True
                    )
                    if not math.isclose(main_last_lrs[0], saved_master_lr, rel_tol=1e-12, abs_tol=1e-15):
                        raise ValueError("Checkpoint ReduceLROnPlateau._last_lr disagrees with saved master lr.")
            else:
                if "_last_lr" not in main_state:
                    raise ValueError("Checkpoint ReduceLROnPlateau state is missing '_last_lr'.")
                main_last_lrs = _check_finite_non_negative_lrs(
                    main_state["_last_lr"], num_groups=num_groups, label="main._last_lr", require_uniform=True
                )
                if not math.isclose(main_last_lrs[0], saved_master_lr, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError("Checkpoint ReduceLROnPlateau._last_lr disagrees with saved master lr.")
            return

        _validate_strict_scheduler_children(
            main_sched,
            main_state,
            num_groups=num_groups,
            expected_initial_lrs=expected_initial_lrs,
            path="Checkpoint main",
        )
        if "_last_lr" not in main_state:
            raise ValueError("Checkpoint main scheduler state is missing '_last_lr'.")
        main_last_lrs = _check_finite_non_negative_lrs(
            main_state["_last_lr"],
            num_groups=num_groups,
            label="main._last_lr",
            require_uniform=True,
        )

        # ChainedScheduler stores last_epoch on its child schedulers rather than at top level.
        main_last_epoch: int | None = None
        if "last_epoch" in main_state:
            main_last_epoch = main_state["last_epoch"]
            if type(main_last_epoch) is not int or main_last_epoch < 0:
                raise ValueError(
                    f"Checkpoint main scheduler last_epoch must be a non-negative integer, got {main_last_epoch!r}."
                )
        elif is_composite_main:
            first_child = main_state["_schedulers"][0] if main_state["_schedulers"] else {}
            if isinstance(first_child, Mapping) and type(first_child.get("last_epoch")) is int:
                main_last_epoch = first_child["last_epoch"]
        else:
            raise ValueError("Checkpoint main scheduler state is missing 'last_epoch'.")

        if main_last_epoch is not None:
            if warmup_incomplete and main_last_epoch != 0:
                raise ValueError("Checkpoint main scheduler last_epoch must be 0 while warmup is incomplete.")
            if global_step is not None and self.step_on == SCHEDULER_STEP_ON_OPTIMIZER_STEP:
                expected_main_epoch = max(0, global_step - max(0, self.warmup_steps))
                if main_last_epoch != expected_main_epoch:
                    raise ValueError(
                        f"Checkpoint main scheduler last_epoch ({main_last_epoch}) disagrees with "
                        f"completed global_step ({global_step}) and warmup_steps ({self.warmup_steps})."
                    )

        if self.warmup_scheduler is None:
            if not math.isclose(main_last_lrs[0], saved_master_lr, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError("Checkpoint main._last_lr disagrees with saved master lr.")
        elif not warmup_incomplete:
            if main_last_epoch == 0:
                assert warmup_last_lr is not None
                if not math.isclose(saved_master_lr, warmup_last_lr, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError("Checkpoint saved master lr disagrees with completed warmup lr.")
            elif not math.isclose(main_last_lrs[0], saved_master_lr, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError("Checkpoint main._last_lr disagrees with saved master lr.")

    def load_state_dict(self, state_dict: Dict) -> None:
        """
        Load scheduler state from a checkpoint dictionary.

        Args:
            state_dict: Dictionary containing saved scheduler states (from state_dict()).
        """
        current_step, resolved_step_on = self._validate_state_dict(state_dict)

        if "warmup" in state_dict and state_dict["warmup"] is not None:
            if self.warmup_scheduler is not None:
                self.warmup_scheduler.load_state_dict(state_dict["warmup"])

        if "main" in state_dict and state_dict["main"] is not None:
            if isinstance(self.main_scheduler, qSafeExprLR):
                self.main_scheduler._apply_validated_state_dict(state_dict["main"])
            elif self.main_scheduler is not None:
                self.main_scheduler.load_state_dict(state_dict["main"])

        self.current_step = current_step
        self.step_on = resolved_step_on

    def re_init(self, lr: float) -> None:
        """
        Reinitialize the main scheduler with a new base learning rate.

        Deprecated: scheduled for removal in 1.6.0. Use ``optim.phases`` for
        multi-phase learning rate schedules or rebuild the scheduler explicitly.

        Args:
            lr: The new base learning rate.
        """
        warnings.warn(
            "qWarmupScheduler.re_init() is deprecated and will be removed in 1.6.0; "
            "use optim.phases for multi-phase learning rate schedules or rebuild the scheduler explicitly.",
            FutureWarning,
            stacklevel=2,
        )  # QQTOOLS-COMPAT-0044
        base_lrs: List[float] = self.main_scheduler.base_lrs
        new_base_lrs = [lr] * len(base_lrs)
        if isinstance(self.main_scheduler, qSafeExprLR):
            _, _, _, f_max = compile_cached_expr(self.main_scheduler.curve_expr)
            new_base_lrs = self.main_scheduler._validate_base_lrs(new_base_lrs, f_max, "optim.scheduler_params.expr")
        self.main_scheduler.base_lrs = new_base_lrs
        self.main_scheduler.last_epoch = -1
        self.main_scheduler._initial_step()
