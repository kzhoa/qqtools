"""Unified declarative optimization plan compiler and runtime controller."""

import copy
import hashlib
import json
import math
import re
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal, Self

from torch import nn, optim

from qqtools.torch.optim import HybridMuon, ScheduleFreeAdamW
from qqtools.torch.optim.hybrid_muon import HYBRID_MUON_KIND, _resolve_ns_dtype, validate_hybrid_checkpoint_state
from qqtools.torch.optim.schedule_free_adamw import SCHEDULE_FREE_ADAMW_KIND, validate_schedule_free_checkpoint_state

from ._curve_expr import EXPR_CANONICAL_MAX, compile_cached_expr, parse_and_canonicalize_expr
from ._curve_expr import check_non_negative_finite as _float
from ._lr_curves import (
    DISCRETE_CURVES,
    FORWARD_ONLY_CURVES,
    CurveName,
    compute_discrete_end_lr,
    eval_curve_lr,
    require_positive_gamma,
)
from ._lr_curves import normalize_milestones as _normalize_milestones
from .no_decay import (
    HybridPartition,
    build_hybrid_param_groups,
    build_param_groups,
    collect_no_decay_params,
    compute_optimizer_param_group_names_hash,
    hash_param_group_names,
    partition_hybrid_params,
    unwrap_logical_model,
)
from .optimizer import (
    HYBRID_MUON_DEFAULTS,
    SCHEDULE_FREE_ADAMW_DEFAULTS,
    normalize_hybrid_muon_params,
    normalize_schedule_free_adamw_params,
    validate_schedule_free_optim_config,
)
from .qema import resolve_ema_params

OptimizerName = Literal["adamw", "adam", "sgd", "rmsprop", "hybrid_muon", "schedule_free_adamw"]

_ADAM = {"weight_decay": 0.0, "betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False}
_SGD = {"weight_decay": 0.0, "momentum": 0.0, "dampening": 0.0, "nesterov": False}
_RMSPROP = {"weight_decay": 0.0, "alpha": 0.99, "eps": 1e-8, "momentum": 0.0, "centered": False}
_DEFAULTS: dict[str, dict[str, Any]] = {
    "adamw": _ADAM,
    "adam": _ADAM,
    "sgd": _SGD,
    "rmsprop": _RMSPROP,
    "hybrid_muon": dict(HYBRID_MUON_DEFAULTS),
    "schedule_free_adamw": dict(SCHEDULE_FREE_ADAMW_DEFAULTS),
}
_CURVES: dict[str, set[str]] = {
    "constant": set(),
    "linear": {"start_factor", "end_factor", "eta_min"},
    "cosine": {"eta_min"},
    "one_minus_sqrt": {"eta_min"},
    "expr": {"expr"},
    "step": {"step_size", "gamma"},
    "multi_step": {"milestones", "gamma"},
}
_SHORTHAND_ALLOWED_EXTRA: dict[str, set[str]] = {
    "cosine": {"T_max"},
    "expr": {"T_max"},
}
_PHASE_KEYS = {
    "scheduler",
    "scheduler_params",
    "steps",
    "until",
    "optimizer",
    "optimizer_params",
    "reset_optimizer",
    "ema_decay",
}
_WARMUP_KEYS = {"warmup_steps", "warmup_epochs", "warmup_factor"}
_DSL_FUNCTIONS: dict[str, tuple[CurveName, str | None]] = {
    "warmup": ("linear", "start_factor"),
    "stable": ("constant", None),
    "linear": ("linear", "eta_min"),
    "cosine": ("cosine", "eta_min"),
    "one_minus_sqrt": ("one_minus_sqrt", "eta_min"),
}
_STAGE_ENTRY_KEYS = ("optimizer", "optimizer_params", "reset_optimizer", "ema_decay")
_OPTIONAL_PHASE_FIELDS = frozenset({"curve_expr", "step_size", "milestones", "gamma"})
_NUMBER = r"((?:[1-9][0-9]*(?:\.[0-9]+)?|0\.0*[1-9][0-9]*))"
_OPTIMIZERS: dict[str, type[optim.Optimizer]] = {
    "adamw": optim.AdamW,
    "adam": optim.Adam,
    "sgd": optim.SGD,
    "rmsprop": optim.RMSprop,
    "hybrid_muon": HybridMuon,
    "schedule_free_adamw": ScheduleFreeAdamW,
}
_FACTORY = object()

__all__ = [
    "CurveName",
    "OptimController",
    "OptimPhase",
    "OptimPlan",
    "OptimizerName",
    "ParamGroupLayout",
    "compile_optim_plan",
    "expected_plan_state_keys",
    "format_plan_summary",
    "is_declarative_scheduler_config",
    "parse_step_literal",
    "validate_live_optimizer_state",
    "validate_plan_checkpoint_state",
]


@dataclass(frozen=True, slots=True)
class _Fixed:
    duration: int


@dataclass(frozen=True, slots=True)
class _Until:
    end_step: int


@dataclass(frozen=True, slots=True)
class _Fill:
    pass


_Boundary = _Fixed | _Until | _Fill


@dataclass(frozen=True, slots=True)
class _SegmentSpec:
    verb: str
    curve: CurveName
    duration: int | None
    params: Mapping[str, Any]
    source_path: str


@dataclass(frozen=True, slots=True)
class _StageSpec:
    name: str
    boundary: _Boundary
    segments: tuple[_SegmentSpec, ...]
    entry_patch: Mapping[str, Any]
    kind: Literal["single", "stage_dsl", "root_dsl"]


@dataclass(frozen=True, slots=True)
class _LeafSpec:
    name: str
    end_step: int
    curve: CurveName
    schedule: Mapping[str, Any]
    entry_patch: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _Compilation:
    plan: "OptimPlan"
    uses_phase_epoch_suffix: bool
    warmup_reset_step: int | None
    warnings: tuple[str, ...] = ()


def _is_disabled_scheduler(name: object) -> bool:
    return name is None or name == ""


def is_declarative_scheduler_config(optim_config: Mapping[str, Any]) -> bool:
    """Return True if ``optim_config`` belongs to declarative OptimPlan lowering."""
    if not isinstance(optim_config, Mapping):
        return False
    if optim_config.get("phases") is not None:
        return True
    scheduler = optim_config.get("scheduler")
    if _is_disabled_scheduler(scheduler):
        return True
    if isinstance(scheduler, str):
        return "->" in scheduler or scheduler.lower() in _CURVES
    return False


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value


def _patch(config: Mapping[str, Any], key: str, path: str) -> Mapping[str, Any]:
    value = config.get(key)
    return {} if value is None else _mapping(value, f"{path}.{key}")


def _keys(data: Mapping[str, Any], allowed: set[str] | frozenset[str], path: str, *, exact: bool = False) -> None:
    for key in data:
        if key not in allowed:
            raise ValueError(f"{path}.{key} is unsupported")
    if exact:
        for key in allowed - data.keys():
            raise ValueError(f"{path}.{key} is required")


def _positive(value: Any, path: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path} must be a positive integer")
    return value


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be boolean")
    return value


def _decay(value: Any, path: str) -> float:
    decay = _float(value, path)
    if not 0.0 < decay < 1.0:
        raise ValueError(f"{path} must be in (0, 1)")
    return decay


def _optimizer(value: Any, path: str) -> OptimizerName:
    if not isinstance(value, str) or value.lower() not in _DEFAULTS:
        raise ValueError(f"{path} must be adamw, adam, sgd, rmsprop, hybrid_muon or schedule_free_adamw")
    return value.lower()  # type: ignore[return-value]


def _params(optimizer: OptimizerName, data: Mapping[str, Any], path: str) -> dict[str, Any]:
    _keys(data, set(_DEFAULTS[optimizer]) | {"lr"}, path, exact=True)
    if optimizer == "hybrid_muon":
        return normalize_hybrid_muon_params(data, path=path, require_min_root_lr=False)
    if optimizer == "schedule_free_adamw":
        return normalize_schedule_free_adamw_params(data, path=path, require_min_root_lr=False)
    params: dict[str, Any] = {}
    for key, value in data.items():
        field = f"{path}.{key}"
        if key in ("amsgrad", "nesterov", "centered"):
            params[key] = _bool(value, field)
        elif key == "betas":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"{field} requires two coefficients")
            betas = tuple(_float(b, field) for b in value)
            if max(betas) >= 1.0:
                raise ValueError(f"{field} must be in [0, 1)")
            params[key] = betas
        else:
            params[key] = _float(value, field)
    if optimizer == "sgd" and params.get("nesterov") and (params["momentum"] <= 0.0 or params["dampening"] != 0.0):
        raise ValueError(f"{path}.nesterov requires positive momentum and zero dampening")
    if optimizer == "rmsprop":
        if params["alpha"] >= 1.0:
            raise ValueError(f"{path}.alpha must be in [0, 1)")
        if params["eps"] <= 0.0:
            raise ValueError(f"{path}.eps must be > 0")
    return params


def _phase_path(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid phase name at optim.phases.{name}")
    return f"optim.phases.{name}"


def _curve(value: Any, path: str) -> CurveName:
    if not isinstance(value, str) or value not in _CURVES:
        raise ValueError(f"{path} must be constant, linear, cosine, one_minus_sqrt, expr, step or multi_step")
    return value  # type: ignore[return-value]


def _extra_keys_for_curve(curve: str) -> frozenset[str]:
    if curve == "expr":
        return frozenset({"curve_expr"})
    if curve == "step":
        return frozenset({"step_size", "gamma"})
    if curve == "multi_step":
        return frozenset({"milestones", "gamma"})
    return frozenset()


@dataclass(frozen=True, slots=True)
class OptimPhase:
    """One immutable interval inside a compiled :class:`OptimPlan`."""

    name: str
    end_step: int
    optimizer: OptimizerName
    optimizer_params: Mapping[str, Any]
    reset_optimizer: bool
    ema_decay: float | None
    curve: CurveName
    start_lr: float
    end_lr: float
    curve_expr: str | None = None
    step_size: int | None = None
    milestones: tuple[int, ...] | None = None
    gamma: float | None = None

    def __post_init__(self) -> None:
        path = _phase_path(self.name)
        _positive(self.end_step, f"{path}.end_step")
        if _optimizer(self.optimizer, f"{path}.optimizer") != self.optimizer:
            raise ValueError(f"{path}.optimizer must be lowercase")
        param_path = f"{path}.optimizer_params"
        params = _params(self.optimizer, _mapping(self.optimizer_params, param_path), param_path)
        object.__setattr__(self, "optimizer_params", MappingProxyType(params))
        _bool(self.reset_optimizer, f"{path}.reset_optimizer")
        if self.ema_decay is not None:
            object.__setattr__(self, "ema_decay", _decay(self.ema_decay, f"{path}.ema_decay"))
        _curve(self.curve, f"{path}.curve")
        object.__setattr__(self, "start_lr", _float(self.start_lr, f"{path}.start_lr"))
        object.__setattr__(self, "end_lr", _float(self.end_lr, f"{path}.end_lr"))
        self._validate_curve_fields(path, params)

    def _validate_curve_fields(self, path: str, params: Mapping[str, Any]) -> None:
        if self.curve == "expr":
            if self.step_size is not None or self.milestones is not None or self.gamma is not None:
                raise ValueError(f"{path} step_size, milestones and gamma are forbidden when curve is expr")
            if not isinstance(self.curve_expr, str):
                raise ValueError(f"{path}.curve_expr must be a string")
            if len(self.curve_expr) > EXPR_CANONICAL_MAX:
                raise ValueError(f"{path}.curve_expr exceeds maximum length of {EXPR_CANONICAL_MAX} characters")
            _, f0, f1, f_max = compile_cached_expr(self.curve_expr)
            _float(params["lr"] * f_max, f"{path}.curve_expr")
            if self.start_lr != _float(params["lr"] * f0, f"{path}.start_lr"):
                raise ValueError(f"{path}.start_lr does not match curve_expr at u=0")
            if self.end_lr != _float(params["lr"] * f1, f"{path}.end_lr"):
                raise ValueError(f"{path}.end_lr does not match curve_expr at u=1")
            return
        if self.curve_expr is not None:
            raise ValueError(f"{path}.curve_expr is only allowed when curve is expr")
        if self.curve == "step":
            if self.milestones is not None:
                raise ValueError(f"{path}.milestones is only allowed when curve is multi_step")
            _positive(self.step_size, f"{path}.step_size")
            object.__setattr__(self, "gamma", require_positive_gamma(self.gamma, f"{path}.gamma"))
            if self.start_lr != params["lr"]:
                raise ValueError(f"{path}.start_lr must match optimizer_params.lr")
            return
        if self.curve == "multi_step":
            if self.step_size is not None:
                raise ValueError(f"{path}.step_size is only allowed when curve is step")
            object.__setattr__(self, "milestones", _normalize_milestones(self.milestones, f"{path}.milestones"))
            object.__setattr__(self, "gamma", require_positive_gamma(self.gamma, f"{path}.gamma"))
            if self.start_lr != params["lr"]:
                raise ValueError(f"{path}.start_lr must match optimizer_params.lr")
            return
        if self.step_size is not None or self.milestones is not None or self.gamma is not None:
            raise ValueError(f"{path} step_size, milestones and gamma are only allowed for discrete curves")
        if self.curve != "linear" and self.start_lr != params["lr"]:
            raise ValueError(f"{path}.start_lr must match optimizer_params.lr")
        if self.curve == "linear" and self.start_lr != 0.0:
            if params["lr"] == 0.0 or not 0.0 < self.start_lr / params["lr"] < math.inf:
                raise ValueError(f"{path}.start_lr requires a finite start_factor")
        if self.curve == "constant" and self.start_lr != self.end_lr:
            raise ValueError(f"{path}.end_lr must equal start_lr")
        if self.curve in ("cosine", "one_minus_sqrt") and self.end_lr > self.start_lr:
            raise ValueError(f"{path}.scheduler_params.eta_min exceeds start_lr")


_BASE_PHASE_FIELD_NAMES = tuple(f.name for f in fields(OptimPhase) if f.name not in _OPTIONAL_PHASE_FIELDS)
_BASE_PHASE_FIELDS = frozenset(_BASE_PHASE_FIELD_NAMES)


def _validate_in_place(previous: OptimPhase, phase: OptimPhase) -> None:
    path = _phase_path(phase.name)
    if previous.optimizer != phase.optimizer:
        raise ValueError(f"{path} cannot reuse state across optimizer types")
    before, after = previous.optimizer_params, phase.optimizer_params
    for key in ("betas", "amsgrad"):
        if before.get(key) != after.get(key):
            raise ValueError(f"{path}.optimizer_params.{key} change requires reset_optimizer: true")
    if previous.optimizer == "hybrid_muon":
        if before["momentum"] != after["momentum"]:
            raise ValueError(f"{path}.optimizer_params.momentum change requires reset_optimizer: true")
    elif previous.optimizer == "sgd" and before.get("momentum", 0.0) > 0.0 and after["momentum"] == 0.0:
        raise ValueError(f"{path}.optimizer_params.momentum removal requires reset_optimizer: true")
    elif previous.optimizer == "rmsprop":
        if (before["momentum"] == 0.0) != (after["momentum"] == 0.0):
            raise ValueError(f"{path}.optimizer_params.momentum zero/positive toggle requires reset_optimizer: true")
        if before["centered"] != after["centered"]:
            raise ValueError(f"{path}.optimizer_params.centered change requires reset_optimizer: true")


def _transition(previous: OptimPhase | None, phase: OptimPhase) -> None:
    switched = previous is not None and phase.optimizer != previous.optimizer
    path = _phase_path(phase.name)
    if phase.reset_optimizer and (previous is None or switched):
        raise ValueError(f"{path}.reset_optimizer requires a preceding phase of the same optimizer type")
    if previous and not switched and not phase.reset_optimizer:
        _validate_in_place(previous, phase)


@dataclass(frozen=True, slots=True)
class OptimPlan:
    """Immutable compiled sequence of :class:`OptimPhase` intervals."""

    phases: tuple[OptimPhase, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.phases, tuple) or not self.phases:
            raise ValueError("Expected a non-empty tuple of phases")
        previous: OptimPhase | None = None
        names: set[str] = set()
        for phase in self.phases:
            if not isinstance(phase, OptimPhase) or phase.name in names:
                raise ValueError("Expected uniquely named phases")
            names.add(phase.name)
            start = 0 if previous is None else previous.end_step
            if previous is not None:
                if phase.end_step <= previous.end_step:
                    raise ValueError(f"optim.phases.{phase.name}.end_step must increase")
                if (phase.ema_decay is None) != (previous.ema_decay is None):
                    raise ValueError(f"optim.phases.{phase.name}.ema_decay cannot toggle EMA")
            if phase.curve in DISCRETE_CURVES:
                expected_end = compute_discrete_end_lr(
                    phase.curve,
                    phase.start_lr,
                    phase.end_step - start,
                    step_size=phase.step_size,
                    milestones=phase.milestones,
                    gamma=phase.gamma,
                )
                if not math.isclose(phase.end_lr, expected_end, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(
                        f"optim.phases.{phase.name}.end_lr ({phase.end_lr!r}) does not match "
                        f"discrete curve endpoint ({expected_end!r})"
                    )
            _transition(previous, phase)
            previous = phase
        if any(phase.optimizer == SCHEDULE_FREE_ADAMW_KIND for phase in self.phases):
            if len(self.phases) != 1:
                raise ValueError("ScheduleFreeAdamW is only supported in a single-phase constant OptimPlan")
            only_phase = self.phases[0]
            if only_phase.curve != "constant":
                raise ValueError(f"ScheduleFreeAdamW requires curve='constant' in OptimPlan, got {only_phase.curve!r}")
            if only_phase.ema_decay is not None:
                raise ValueError("ScheduleFreeAdamW does not support EMA in OptimPlan")

    @property
    def budget(self) -> int:
        return self.phases[-1].end_step

    @property
    def has_hybrid_muon(self) -> bool:
        return any(phase.optimizer == "hybrid_muon" for phase in self.phases)

    @property
    def has_schedule_free(self) -> bool:
        return any(phase.optimizer == SCHEDULE_FREE_ADAMW_KIND for phase in self.phases)

    @property
    def plan_digest(self) -> str:
        """SHA-256 digest of the canonical plan payload with phase names stripped."""
        data = self.to_dict()
        for phase in data["phases"]:
            del phase["name"]
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def phase_index_at(self, completed_steps: int) -> int:
        if type(completed_steps) is not int or not 0 <= completed_steps <= self.budget:
            raise ValueError(f"completed_steps must be an integer in [0, {self.budget}]")
        for i, phase in enumerate(self.phases):
            if completed_steps < phase.end_step:
                return i
        return len(self.phases) - 1

    def action_at(self, completed_steps: int) -> str:
        """Return the optimizer action committed at this completed-update boundary."""
        i = self.phase_index_at(completed_steps)
        if not i or completed_steps != self.phases[i - 1].end_step:
            return "keep"
        previous, phase = self.phases[i - 1], self.phases[i]
        if previous.optimizer != phase.optimizer:
            return f"switch:{previous.optimizer}->{phase.optimizer}"
        return f"reset:{phase.optimizer}" if phase.reset_optimizer else "keep"

    def _lr_at_index(self, index: int, completed_steps: int) -> float:
        phase = self.phases[index]
        if completed_steps == self.budget:
            return phase.end_lr
        start = self.phases[index - 1].end_step if index else 0
        t, duration = completed_steps - start, phase.end_step - start
        context = f"optim.phases.{phase.name} completed_steps={completed_steps} duration={duration}"
        if phase.curve == "expr":
            context = f"{context} u={t / duration!r}"
        return eval_curve_lr(
            phase.curve,
            t=t,
            duration=duration,
            start_lr=phase.start_lr,
            end_lr=phase.end_lr,
            anchor_lr=phase.optimizer_params["lr"],
            curve_expr=phase.curve_expr,
            step_size=phase.step_size,
            milestones=phase.milestones,
            gamma=phase.gamma,
            context=context,
        )

    def lr_at(self, completed_steps: int) -> float:
        return self._lr_at_index(self.phase_index_at(completed_steps), completed_steps)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the plan using curve-discriminated optional fields."""
        phases: list[dict[str, Any]] = []
        for phase in self.phases:
            item: dict[str, Any] = {}
            for field_name in _BASE_PHASE_FIELD_NAMES:
                value = getattr(phase, field_name)
                if field_name == "optimizer_params":
                    params = dict(value)
                    if "betas" in params:
                        params["betas"] = list(params["betas"])
                    value = params
                item[field_name] = value
            if phase.curve == "expr":
                item["curve_expr"] = phase.curve_expr
            elif phase.curve == "step":
                item["step_size"] = phase.step_size
                item["gamma"] = phase.gamma
            elif phase.curve == "multi_step":
                assert phase.milestones is not None
                item["milestones"] = list(phase.milestones)
                item["gamma"] = phase.gamma
            phases.append(item)
        return {"phases": phases}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Deserialize and strictly validate a curve-discriminated plan dictionary."""
        _keys(_mapping(data, "plan"), {"phases"}, "plan", exact=True)
        if not isinstance(data["phases"], list):
            raise ValueError("plan.phases must be a list")
        phases: list[OptimPhase] = []
        for i, item in enumerate(data["phases"]):
            path = f"plan.phases[{i}]"
            mapping = _mapping(item, path)
            curve = mapping.get("curve")
            required = _BASE_PHASE_FIELDS | _extra_keys_for_curve(curve if isinstance(curve, str) else "")
            _keys(mapping, required, path, exact=True)
            phases.append(OptimPhase(**mapping))
        return cls(tuple(phases))


@dataclass(frozen=True, slots=True)
class ParamGroupLayout:
    """Frozen logical-to-optimizer parameter-group binding and layout hashes."""

    groups: tuple[tuple[nn.Parameter, ...], ...]
    group_names: tuple[tuple[str, ...], ...]
    decay_group_indices: tuple[int, ...]
    no_decay_group_indices: tuple[int, ...]
    param_group_names_hash: str
    hybrid: HybridPartition | None = None

    @property
    def hybrid_layout_hash(self) -> str | None:
        return None if self.hybrid is None else self.hybrid.hybrid_layout_hash

    @classmethod
    def from_model(
        cls,
        logical_model: nn.Module,
        *,
        optim_model: nn.Module | None = None,
        include_hybrid: bool = False,
    ) -> Self:
        """Bind logical names to the exact ordered parameters used for optimization."""
        optim_model = logical_model if optim_model is None else optim_model
        names = {id(p): name for name, p in logical_model.named_parameters() if p.requires_grad}
        if not names:
            raise ValueError("Expected at least one trainable parameter")
        if list(names) != [id(p) for p in optim_model.parameters() if p.requires_grad]:
            raise ValueError("optim_model trainable parameter identity or order mismatch")
        no_decay_names = collect_no_decay_params(logical_model)
        raw = build_param_groups(
            logical_model, {"weight_decay": 0.0}, no_decay_names=no_decay_names, force_split_no_decay=True
        )
        groups = tuple(tuple(group["params"]) for group in raw)
        group_names = tuple(tuple(names[id(p)] for p in group) for group in groups)
        digest = hash_param_group_names(group_names)
        resolved_no_decay = group_names[1] if len(group_names) == 2 else ()
        hybrid = (
            partition_hybrid_params(logical_model, optim_model=optim_model, no_decay_names=resolved_no_decay)
            if include_hybrid
            else None
        )
        return cls(groups, group_names, (0,), (1,) if len(groups) == 2 else (), digest, hybrid=hybrid)

    def with_hybrid(self, logical_model: nn.Module, *, optim_model: nn.Module | None = None) -> Self:
        """Return a layout carrying the frozen hybrid partition over the same model."""
        if self.hybrid is not None:
            return self
        resolved_no_decay = self.group_names[1] if len(self.group_names) == 2 else ()
        hybrid = partition_hybrid_params(logical_model, optim_model=optim_model, no_decay_names=resolved_no_decay)
        return replace(self, hybrid=hybrid)


def parse_step_literal(value: int | str) -> int:
    """Parse a positive update count without rounding fractional updates."""
    if isinstance(value, str) and (match := re.fullmatch(_NUMBER + "([kKmM])", value)):
        numerator, denominator = Decimal(match[1]).as_integer_ratio()
        scale = 1000 if match[2].lower() == "k" else 1_000_000
        steps, remainder = divmod(numerator * scale, denominator)
        if not remainder:
            return _positive(steps, "steps")
    return _positive(value, "steps")


def _duration(value: Any, epoch: int | None, path: str) -> tuple[int, bool]:
    if isinstance(value, str) and (match := re.fullmatch(_NUMBER + "epoch", value)):
        coeff = float(match[1])
        if not math.isfinite(coeff) or coeff <= 0.0 or epoch is None:
            raise ValueError(f"{path} requires a positive epoch coefficient and steps_per_epoch")
        try:
            return max(1, int(coeff * epoch)), True
        except OverflowError as exc:
            raise ValueError(f"{path} epoch duration overflow") from exc
    try:
        return parse_step_literal(value), False
    except ValueError as exc:
        raise ValueError(f"{path} must be a positive whole step count") from exc


def _resolve_curve(
    curve: CurveName,
    anchor: float,
    params: Mapping[str, Any],
    duration: int,
    steps_per_epoch: int | None,
    path: str,
) -> tuple[float, float, dict[str, Any], bool]:
    _keys(params, _CURVES[curve], path, exact=curve == "expr")
    if curve == "expr":
        expr_path = f"{path}.expr"
        curve_expr, _ = parse_and_canonicalize_expr(params["expr"], expr_path)
        _, f0, f1, _ = compile_cached_expr(curve_expr)
        return _float(anchor * f0, expr_path), _float(anchor * f1, expr_path), {"curve_expr": curve_expr}, False
    if curve == "step":
        raw_step = params.get("step_size", 30)
        step_size, used_epoch = _duration(raw_step, steps_per_epoch, f"{path}.step_size")
        gamma = require_positive_gamma(params.get("gamma", 0.1), f"{path}.gamma")
        end_lr = compute_discrete_end_lr("step", anchor, duration, step_size=step_size, gamma=gamma)
        return anchor, end_lr, {"step_size": step_size, "gamma": gamma}, used_epoch
    if curve == "multi_step":
        if "milestones" not in params:
            raise ValueError(f"{path}.milestones is required")
        raw_ms = params["milestones"]
        if not isinstance(raw_ms, (list, tuple)) or not raw_ms:
            raise ValueError(f"{path}.milestones must be a non-empty list or tuple")
        resolved_ms: list[int] = []
        used_epoch = False
        for i, item in enumerate(raw_ms):
            val, item_epoch = _duration(item, steps_per_epoch, f"{path}.milestones[{i}]")
            resolved_ms.append(val)
            used_epoch = used_epoch or item_epoch
        milestones = tuple(sorted(resolved_ms))
        gamma = require_positive_gamma(params.get("gamma", 0.1), f"{path}.gamma")
        end_lr = compute_discrete_end_lr("multi_step", anchor, duration, milestones=milestones, gamma=gamma)
        return anchor, end_lr, {"milestones": milestones, "gamma": gamma}, used_epoch
    if "eta_min" in params and "end_factor" in params:
        raise ValueError(f"{path}.eta_min and end_factor are mutually exclusive")

    def scaled(key: str) -> float:
        field = f"{path}.{key}"
        return _float(anchor * _float(params.get(key, 1), field), field)

    start = scaled("start_factor")
    if "eta_min" in params or curve in ("cosine", "one_minus_sqrt"):
        return start, _float(params.get("eta_min", 0), f"{path}.eta_min"), {}, False
    return start, scaled("end_factor"), {}, False


def _parse_arrow_dsl(
    scheduler: str, *, base_path: str, steps_per_epoch: int | None
) -> tuple[tuple[_SegmentSpec, ...], bool]:
    """Parse an arrow-separated WSD pipeline into immutable segment specs."""
    raw_calls = scheduler.split("->")
    if len(raw_calls) < 2:
        raise ValueError(f"{base_path} requires at least two calls separated by ->")
    segments: list[_SegmentSpec] = []
    has_wildcard = False
    has_epoch = False
    for i, raw_call in enumerate(raw_calls):
        call_path = f"{base_path} call {i + 1}"
        match = re.fullmatch(r"([a-zA-Z_][a-zA-Z_0-9]*)\(([^()]*)\)", raw_call.strip())
        if not match:
            raise ValueError(f"{call_path} expected a function call, got {raw_call!r}")
        name, args = match.groups()
        if name not in _DSL_FUNCTIONS:
            raise ValueError(f"{call_path} unknown function {name!r}")
        source_path = f"{call_path} ({name})"
        curve, keyword = _DSL_FUNCTIONS[name]
        raw_duration, *options = (arg.strip() for arg in args.split(","))
        if "=" in raw_duration:
            raise ValueError(f"{source_path} expected a positional duration, got {raw_duration!r}")
        if raw_duration:
            literal: int | str = int(raw_duration) if re.fullmatch(r"[1-9][0-9]*", raw_duration) else raw_duration
            duration: int | None
            duration, used_epoch = _duration(literal, steps_per_epoch, source_path)
            has_epoch = has_epoch or used_epoch
        elif keyword or options:
            raise ValueError(f"{source_path} requires a duration")
        else:
            if has_wildcard:
                raise ValueError(f"{base_path} allows at most one stable() wildcard per stage")
            has_wildcard = True
            duration = None
        if keyword is None:
            if options:
                raise ValueError(f"{source_path} accepts only an optional duration")
            schedule: dict[str, Any] = {}
        else:
            value = 0.0
            if options:
                key, sep, raw = options[0].partition("=")
                if len(options) != 1 or not sep or key.strip() != keyword:
                    raise ValueError(f"{source_path} accepts only {keyword}=number after duration")
                raw = raw.strip()
                if not re.fullmatch(r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", raw):
                    raise ValueError(f"{source_path} {keyword} must be a number")
                value = float(raw)
            schedule = {keyword: value}
        segments.append(
            _SegmentSpec(
                verb=name,
                curve=curve,
                duration=duration,
                params=MappingProxyType(schedule),
                source_path=source_path,
            )
        )
    return tuple(segments), has_epoch


def _infer_implicit_boundary(segments: tuple[_SegmentSpec, ...]) -> _Fixed | _Fill:
    if all(seg.duration is not None for seg in segments):
        return _Fixed(sum(seg.duration for seg in segments if seg.duration is not None))
    return _Fill()


def _resolve_warmup_params(
    raw_warmup: Any, *, budget: int | None, steps_per_epoch: int | None
) -> tuple[int, float, bool]:
    if raw_warmup is None:
        return 0, 0.1, False
    wp = _mapping(raw_warmup, "optim.warmup_params")
    _keys(wp, _WARMUP_KEYS, "optim.warmup_params")
    raw_steps = wp.get("warmup_steps")
    raw_epochs = wp.get("warmup_epochs")
    raw_factor = wp.get("warmup_factor")

    warmup_steps = 0
    used_epoch = False
    if raw_steps is not None and not (type(raw_steps) is int and raw_steps == 0):
        warmup_steps, used_epoch = _duration(raw_steps, steps_per_epoch, "optim.warmup_params.warmup_steps")

    has_positive_epochs = False
    if raw_epochs is not None and not (type(raw_epochs) is int and raw_epochs == 0):
        if type(raw_epochs) not in (int, float) or not math.isfinite(raw_epochs) or raw_epochs <= 0:
            raise ValueError("optim.warmup_params.warmup_epochs must be 0 or a positive finite number")
        has_positive_epochs = True

    if warmup_steps == 0 and has_positive_epochs:
        if steps_per_epoch is None:
            raise ValueError("optim.warmup_params.warmup_epochs requires steps_per_epoch")
        if type(raw_epochs) is int:
            warmup_steps = raw_epochs * steps_per_epoch
        else:
            try:
                warmup_steps = max(1, int(raw_epochs * steps_per_epoch))
            except OverflowError as exc:
                raise ValueError("optim.warmup_params.warmup_epochs overflow") from exc
        used_epoch = True

    factor = 0.1 if raw_factor is None else raw_factor
    if type(factor) not in (int, float) or not math.isfinite(factor):
        bound = "(0, 1]" if warmup_steps > 0 else "[0, 1]"
        raise ValueError(f"optim.warmup_params.warmup_factor must be a finite number in {bound}")
    factor_f = float(factor)
    if warmup_steps > 0:
        if not 0.0 < factor_f <= 1.0:
            raise ValueError("optim.warmup_params.warmup_factor must be in (0, 1] when warmup is active")
    elif not 0.0 <= factor_f <= 1.0:
        raise ValueError("optim.warmup_params.warmup_factor must be in [0, 1]")

    if budget is not None and warmup_steps >= budget:
        raise ValueError(f"optim.warmup_params resolved warmup_steps ({warmup_steps}) must be < total_steps ({budget})")
    return warmup_steps, factor_f, used_epoch


def _lower_shorthand(
    optim_config: Mapping[str, Any], *, budget: int, steps_per_epoch: int | None
) -> tuple[list[_LeafSpec], bool, int | None, bool]:
    raw_scheduler = optim_config.get("scheduler")
    if isinstance(raw_scheduler, str) and raw_scheduler.lower() == "plateau":
        raise ValueError("optim.scheduler='plateau' is a metric-driven policy; use PlateauPolicy instead")

    raw_params = _patch(optim_config, "scheduler_params", "optim")
    params = dict(raw_params)
    step_on = params.pop("step_on", None)
    if step_on not in (None, "optimizer_step"):
        raise ValueError(
            f"optim.scheduler_params.step_on must be 'optimizer_step' for declarative plans, got {step_on!r}"
        )

    if _is_disabled_scheduler(raw_scheduler):
        curve: CurveName = "constant"
    elif isinstance(raw_scheduler, str) and raw_scheduler.lower() in _CURVES:
        curve = raw_scheduler.lower()  # type: ignore[assignment]
    else:
        raise ValueError(
            f"optim.scheduler must be constant, linear, cosine, one_minus_sqrt, expr, step, multi_step "
            f"or null/empty, got {raw_scheduler!r}"
        )

    warmup_steps, warmup_factor, warmup_used_epoch = _resolve_warmup_params(
        optim_config.get("warmup_params"), budget=budget, steps_per_epoch=steps_per_epoch
    )
    used_epoch = warmup_used_epoch
    remaining = budget - warmup_steps

    allowed = _CURVES[curve] | _SHORTHAND_ALLOWED_EXTRA.get(curve, set())
    _keys(params, allowed, "optim.scheduler_params")

    leaves: list[_LeafSpec] = []
    if warmup_steps > 0:
        leaves.append(
            _LeafSpec(
                name="warmup",
                end_step=warmup_steps,
                curve="linear",
                schedule=MappingProxyType({"start_factor": warmup_factor, "end_factor": 1.0}),
                entry_patch={},
            )
        )

    if curve in ("cosine", "expr"):
        raw_t_max = params.pop("T_max", None)
        if raw_t_max is None:
            t_max = remaining
        else:
            t_max, t_epoch = _duration(raw_t_max, steps_per_epoch, "optim.scheduler_params.T_max")
            used_epoch = used_epoch or t_epoch
            if t_max > remaining:
                raise ValueError(f"optim.scheduler_params.T_max ({t_max}) exceeds post-warmup budget ({remaining})")
        if t_max < remaining and curve == "cosine":
            eta_min = _float(params.get("eta_min", 0.0), "optim.scheduler_params.eta_min")
            if eta_min == 0.0:
                warnings.warn(
                    f"optim.scheduler_params.T_max ({t_max}) is shorter than post-warmup budget ({remaining}) "
                    "with eta_min=0.0; the trailing hold phase will keep lr=0.0.",
                    UserWarning,
                    stacklevel=3,
                )
        leaves.append(
            _LeafSpec(
                name="main",
                end_step=warmup_steps + t_max,
                curve=curve,
                schedule=MappingProxyType(params),
                entry_patch={},
            )
        )
        if t_max < remaining:
            leaves.append(
                _LeafSpec(
                    name="hold",
                    end_step=budget,
                    curve="constant",
                    schedule=MappingProxyType({}),
                    entry_patch={},
                )
            )
    else:
        leaves.append(
            _LeafSpec(
                name="main",
                end_step=budget,
                curve=curve,
                schedule=MappingProxyType(params),
                entry_patch={},
            )
        )
    warmup_reset_step = warmup_steps if warmup_steps > 0 else None
    return leaves, used_epoch, warmup_reset_step, warmup_used_epoch


def _parse_stages(
    optim_config: Mapping[str, Any], *, steps_per_epoch: int | None
) -> tuple[tuple[_StageSpec, ...], bool]:
    configs = optim_config.get("phases")
    scheduler = optim_config.get("scheduler")
    if configs is None:
        if isinstance(scheduler, str) and "->" in scheduler:
            segments, has_epoch = _parse_arrow_dsl(
                scheduler, base_path="optim.scheduler", steps_per_epoch=steps_per_epoch
            )
            stage = _StageSpec(
                name="phase",
                boundary=_infer_implicit_boundary(segments),
                segments=segments,
                entry_patch={},
                kind="root_dsl",
            )
            return (stage,), has_epoch
        raise ValueError("Expected optim.phases or at least two optim.scheduler stages separated by ->")

    if isinstance(scheduler, str) and "->" in scheduler:
        raise ValueError("optim.scheduler with -> cannot be combined with optim.phases")
    if not _is_disabled_scheduler(scheduler) and (not isinstance(scheduler, str) or scheduler.lower() not in _CURVES):
        raise ValueError(
            f"optim.scheduler must be a supported declarative curve or empty/null when optim.phases is set, "
            f"got {scheduler!r}"
        )
    configs = _mapping(configs, "optim.phases")
    if not configs:
        raise ValueError("optim.phases must be non-empty")

    stages: list[_StageSpec] = []
    has_epoch = False
    for name, raw_config in configs.items():
        path = _phase_path(name)
        config = _mapping(raw_config, path)
        _keys(config, _PHASE_KEYS, path)
        outer_bound: _Boundary | None = None
        if "until" in config:
            if "steps" in config:
                raise ValueError(f"{path}.until cannot accompany steps")
            until_step, used_epoch = _duration(config["until"], steps_per_epoch, f"{path}.until")
            has_epoch = has_epoch or used_epoch
            outer_bound = _Until(until_step)
        elif "steps" in config:
            steps_val, used_epoch = _duration(config["steps"], steps_per_epoch, f"{path}.steps")
            has_epoch = has_epoch or used_epoch
            outer_bound = _Fixed(steps_val)

        stage_scheduler = config.get("scheduler")
        if isinstance(stage_scheduler, str) and "->" in stage_scheduler:
            if "scheduler_params" in config:
                raise ValueError(f"{path}.scheduler_params cannot be set when {path}.scheduler uses -> arrow DSL")
            segments, used_epoch = _parse_arrow_dsl(
                stage_scheduler, base_path=f"{path}.scheduler", steps_per_epoch=steps_per_epoch
            )
            has_epoch = has_epoch or used_epoch
            kind: Literal["single", "stage_dsl"] = "stage_dsl"
        else:
            curve = _curve(stage_scheduler, f"{path}.scheduler")
            schedule = dict(_patch(config, "scheduler_params", path))
            segments = (
                _SegmentSpec(
                    verb=curve,
                    curve=curve,
                    duration=None,
                    params=MappingProxyType(schedule),
                    source_path=f"{path}.scheduler",
                ),
            )
            kind = "single"

        boundary = outer_bound if outer_bound is not None else _infer_implicit_boundary(segments)
        entry_patch = {key: config[key] for key in _STAGE_ENTRY_KEYS if key in config}
        stages.append(
            _StageSpec(
                name=name,
                boundary=boundary,
                segments=segments,
                entry_patch=entry_patch,
                kind=kind,
            )
        )
    return tuple(stages), has_epoch


def _solve_outer_timeline(stages: tuple[_StageSpec, ...], budget: int) -> list[tuple[int, int]]:
    durations: list[int] = []
    fill_index: int | None = None
    end = 0
    for i, stage in enumerate(stages):
        path = "optim.scheduler" if stage.kind == "root_dsl" else _phase_path(stage.name)
        if isinstance(stage.boundary, _Until):
            if fill_index is not None:
                raise ValueError(f"{path}.until cannot follow a wildcard")
            if stage.boundary.end_step <= end:
                raise ValueError(f"{path}.until must exceed {end}")
            durations.append(stage.boundary.end_step - end)
            end = stage.boundary.end_step
        elif isinstance(stage.boundary, _Fixed):
            durations.append(stage.boundary.duration)
            end += stage.boundary.duration
        elif fill_index is None:
            fill_index = i
            durations.append(0)
        else:
            raise ValueError(f"{path} is a second wildcard")
    if fill_index is not None:
        if end >= budget:
            raise ValueError("optim.phases wildcard requires at least one update")
        durations[fill_index] = budget - end
    elif end != budget:
        raise ValueError(f"optim.phases covers {end} steps, expected {budget}")

    ranges: list[tuple[int, int]] = []
    cursor = 0
    for duration in durations:
        ranges.append((cursor, cursor + duration))
        cursor += duration
    return ranges


def _solve_inner_timeline(stage: _StageSpec, stage_start: int, stage_end: int) -> list[int]:
    if stage.kind == "single":
        return [stage_end]
    stage_duration = stage_end - stage_start
    explicit_sum = sum(seg.duration for seg in stage.segments if seg.duration is not None)
    wildcard = next((seg for seg in stage.segments if seg.duration is None), None)
    if wildcard is None:
        if explicit_sum != stage_duration:
            path = "optim.scheduler" if stage.kind == "root_dsl" else f"{_phase_path(stage.name)}.scheduler"
            raise ValueError(f"{path} covers {explicit_sum} steps, expected {stage_duration}")
        wildcard_duration = 0
    else:
        wildcard_duration = stage_duration - explicit_sum
        if wildcard_duration < 1:
            raise ValueError(
                f"{wildcard.source_path} wildcard requires at least one update "
                f"(stage budget {stage_duration}, explicit segments {explicit_sum})"
            )

    ends: list[int] = []
    cursor = stage_start
    for seg in stage.segments:
        cursor += wildcard_duration if seg.duration is None else seg.duration
        ends.append(cursor)
    return ends


def _lower_to_leaves(stages: tuple[_StageSpec, ...], inner_ends: list[list[int]]) -> list[_LeafSpec]:
    declared_stage_names = {stage.name for stage in stages if stage.kind != "root_dsl"}
    seen_leaves: dict[str, str] = {}
    leaves: list[_LeafSpec] = []
    for stage, seg_ends in zip(stages, inner_ends, strict=True):
        for j, (seg, seg_end) in enumerate(zip(stage.segments, seg_ends, strict=True)):
            if stage.kind == "root_dsl":
                leaf_name = f"phase_{j}_{seg.verb}"
            elif stage.kind == "stage_dsl":
                leaf_name = f"{stage.name}_{j}_{seg.verb}"
            else:
                leaf_name = stage.name
            if stage.kind != "single" and leaf_name in declared_stage_names:
                raise ValueError(
                    f"Generated phase name {leaf_name!r} from {seg.source_path} "
                    f"collides with declared stage optim.phases.{leaf_name}"
                )
            if leaf_name in seen_leaves:
                raise ValueError(
                    f"Generated phase name {leaf_name!r} from {seg.source_path} collides with {seen_leaves[leaf_name]}"
                )
            seen_leaves[leaf_name] = seg.source_path
            leaves.append(
                _LeafSpec(
                    name=leaf_name,
                    end_step=seg_end,
                    curve=seg.curve,
                    schedule=seg.params,
                    entry_patch=stage.entry_patch if j == 0 else {},
                )
            )
    return leaves


def resolve_initial_optimizer_spec(optim_config: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Resolve the phase-0 optimizer name and merged optimizer_params from an optim mapping."""
    optimizer_name = optim_config.get("optimizer")
    raw_root_params = optim_config.get("optimizer_params")
    optimizer_params = dict(raw_root_params) if isinstance(raw_root_params, Mapping) else {}
    phases = optim_config.get("phases")
    if isinstance(phases, Mapping) and phases:
        first_phase = next(iter(phases.values()))
        if isinstance(first_phase, Mapping):
            phase_opt = first_phase.get("optimizer")
            phase_params = first_phase.get("optimizer_params")
            phase_params_map = dict(phase_params) if isinstance(phase_params, Mapping) else {}
            if (
                phase_opt is not None
                and isinstance(phase_opt, str)
                and (not isinstance(optimizer_name, str) or phase_opt.lower() != optimizer_name.lower())
            ):
                optimizer_name = phase_opt
                optimizer_params = phase_params_map
            else:
                optimizer_params.update(phase_params_map)
    return optimizer_name, optimizer_params


def _collect_compile_warnings(
    optim_config: Mapping[str, Any], *, is_shorthand: bool, warmup_used_epoch: bool
) -> tuple[str, ...]:
    messages: list[str] = []
    if not is_shorthand:
        warmup = optim_config.get("warmup_params")
        has_warmup = isinstance(warmup, Mapping) and bool(warmup.get("warmup_steps") or warmup.get("warmup_epochs"))
        if optim_config.get("scheduler_params") or has_warmup:
            messages.append("Phased optimization ignores root optim.scheduler_params and optim.warmup_params.")
    elif warmup_used_epoch:
        sched_params = optim_config.get("scheduler_params")
        if isinstance(sched_params, Mapping):
            has_epoch_sched = any(
                isinstance(sched_params.get(key), str) and sched_params[key].endswith("epoch")
                for key in ("T_max", "step_size")
            )
            milestones = sched_params.get("milestones")
            if not has_epoch_sched and isinstance(milestones, (list, tuple)):
                has_epoch_sched = any(isinstance(m, str) and m.endswith("epoch") for m in milestones)
            if has_epoch_sched:
                messages.append(
                    "Both warmup and scheduler parameters use epoch suffixes; "
                    "scheduler counting begins after warmup completes."
                )
    return tuple(messages)


def _compile_optim_plan(
    optim_config: Mapping[str, Any],
    *,
    total_steps: int | None = None,
    steps_per_epoch: int | None = None,
    ema_config: Mapping[str, Any] | None = None,
) -> _Compilation:
    """Compile any declarative config into an immutable :class:`OptimPlan`."""
    _mapping(optim_config, "optim")
    validate_schedule_free_optim_config(optim_config)
    if steps_per_epoch is not None:
        _positive(steps_per_epoch, "steps_per_epoch")

    scheduler = optim_config.get("scheduler")
    is_shorthand = optim_config.get("phases") is None and not (isinstance(scheduler, str) and "->" in scheduler)

    warmup_used_epoch = False
    if is_shorthand:
        budget = _positive(total_steps, "total_steps")
        leaves, uses_epoch_suffix, warmup_reset_step, warmup_used_epoch = _lower_shorthand(
            optim_config, budget=budget, steps_per_epoch=steps_per_epoch
        )
    else:
        if total_steps is None:
            raise ValueError("total_steps is required to compile optim.phases or arrow DSL")
        budget = _positive(total_steps, "total_steps")
        stages, uses_epoch_suffix = _parse_stages(optim_config, steps_per_epoch=steps_per_epoch)
        stage_ranges = _solve_outer_timeline(stages, budget)
        inner_ends = [
            _solve_inner_timeline(stage, stage_start, stage_end)
            for stage, (stage_start, stage_end) in zip(stages, stage_ranges, strict=True)
        ]
        leaves = _lower_to_leaves(stages, inner_ends)
        warmup_reset_step = None

    compile_warnings = _collect_compile_warnings(
        optim_config, is_shorthand=is_shorthand, warmup_used_epoch=warmup_used_epoch
    )

    optimizer = _optimizer(optim_config.get("optimizer"), "optim.optimizer")
    root = _mapping(optim_config.get("optimizer_params"), "optim.optimizer_params")
    if optimizer == "hybrid_muon":
        params = normalize_hybrid_muon_params(root, path="optim.optimizer_params", require_min_root_lr=True)
    elif optimizer == SCHEDULE_FREE_ADAMW_KIND:
        params = normalize_schedule_free_adamw_params(root, path="optim.optimizer_params", require_min_root_lr=True)
    else:
        params = _params(optimizer, {**_DEFAULTS[optimizer], **root}, "optim.optimizer_params")
        if optimizer == "rmsprop" and params["lr"] <= 0.0:
            raise ValueError("optim.optimizer_params.lr must be > 0")

    raw_ema = ema_config if ema_config is not None else optim_config.get("ema_params")
    resolved_ema = resolve_ema_params(raw_ema)
    decay = resolved_ema.ema_decay if resolved_ema.ema else None
    if optimizer == SCHEDULE_FREE_ADAMW_KIND and decay is not None:
        raise ValueError("ScheduleFreeAdamW does not support EMA; set optim.ema_params.ema=false.")

    phases: list[OptimPhase] = []
    prev_end = 0
    for leaf in leaves:
        path = _phase_path(leaf.name)
        config = leaf.entry_patch
        current = _optimizer(config.get("optimizer", optimizer), f"{path}.optimizer")
        switched = current != optimizer
        patch = _patch(config, "optimizer_params", path)
        if switched:
            params = dict(_DEFAULTS[current])
        elif phases:
            params = dict(phases[-1].optimizer_params, lr=phases[-1].end_lr)
        params.update(patch)
        if "lr" not in params:
            raise ValueError(f"{path}.optimizer_params.lr is required on an optimizer switch")
        anchor = _float(params["lr"], f"{path}.optimizer_params.lr")
        duration = leaf.end_step - prev_end
        start_lr, end_lr, extra, leaf_epoch = _resolve_curve(
            leaf.curve, anchor, leaf.schedule, duration, steps_per_epoch, f"{path}.scheduler_params"
        )
        uses_epoch_suffix = uses_epoch_suffix or leaf_epoch
        if "ema_decay" in config:
            if decay is not None:
                decay = _decay(config["ema_decay"], f"{path}.ema_decay")
            elif config["ema_decay"] is not None:
                raise ValueError(f"{path}.ema_decay requires optim.ema_params.ema")
        phases.append(
            OptimPhase(
                name=leaf.name,
                end_step=leaf.end_step,
                optimizer=current,
                optimizer_params=params,
                reset_optimizer=config.get("reset_optimizer", False),
                ema_decay=decay,
                curve=leaf.curve,
                start_lr=start_lr,
                end_lr=end_lr,
                **extra,
            )
        )
        optimizer = current
        prev_end = leaf.end_step

    return _Compilation(
        plan=OptimPlan(tuple(phases)),
        uses_phase_epoch_suffix=uses_epoch_suffix,
        warmup_reset_step=warmup_reset_step,
        warnings=compile_warnings,
    )


def compile_optim_plan(
    optim_config: Mapping[str, Any],
    *,
    total_steps: int | None = None,
    steps_per_epoch: int | None = None,
    ema_config: Mapping[str, Any] | None = None,
) -> OptimPlan:
    """Compile any declarative ``optim`` config into an immutable :class:`OptimPlan`."""
    return _compile_optim_plan(
        optim_config,
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
        ema_config=ema_config,
    ).plan


def _format_entry(prev_end: float | None, curr_start: float) -> str:
    if prev_end is None or prev_end == curr_start:
        return "—"
    if prev_end > 0.0:
        pct = (curr_start - prev_end) / prev_end * 100.0
        if math.isfinite(pct):
            if abs(pct) < 0.01:
                return "≠ (<0.01%)"
            return f"{'↑' if pct > 0 else '↓'} {abs(pct):.2f}%"
    delta = curr_start - prev_end
    return f"{'↑' if delta > 0 else '↓'} {delta:+g}"


def format_plan_summary(plan: OptimPlan) -> str:
    """Render a compact tabular summary of every phase in ``plan``."""
    lines = ["phase | steps | optimizer | curve | start LR | end LR | entry | EMA"]
    start = 0
    prev_end: float | None = None
    for phase in plan.phases:
        if phase.curve == "expr":
            curve_label = f"expr({phase.curve_expr})"
        elif phase.curve == "step":
            curve_label = f"step(step_size={phase.step_size}, gamma={phase.gamma:g})"
        elif phase.curve == "multi_step":
            curve_label = f"multi_step(milestones={list(phase.milestones or ())}, gamma={phase.gamma:g})"
        else:
            curve_label = phase.curve
        entry = _format_entry(prev_end, phase.start_lr)
        lines.append(
            f"{phase.name} | [{start}, {phase.end_step}) | {phase.optimizer} | {curve_label} | "
            f"{phase.start_lr:g} | {phase.end_lr:g} | {entry} | {phase.ema_decay if phase.ema_decay is not None else '-'}"
        )
        start = phase.end_step
        prev_end = phase.end_lr
    return "\n".join(lines)


def expected_plan_state_keys(plan: OptimPlan) -> set[str]:
    """Return the exact key set required in ``optim_plan_state`` (no version or clock keys)."""
    keys = {"param_group_names_hash", "plan"}
    if plan.has_hybrid_muon:
        keys.add("hybrid_layout_hash")
    return keys


def validate_plan_checkpoint_state(
    *,
    requested_plan: OptimPlan,
    param_group_names_hash: str,
    plan_state: Mapping[str, Any],
    global_step: int,
    allow_future_edit: bool = False,
    hybrid_layout_hash: str | None = None,
    _saved_plan: OptimPlan | None = None,
) -> OptimPlan:
    """Validate the saved plan and executed history before applying any checkpoint state."""
    _bool(allow_future_edit, "allow_future_edit")
    state_map = _mapping(plan_state, "plan_state")
    if "plan" not in state_map:
        raise ValueError("plan_state.plan is required")
    saved = _saved_plan if _saved_plan is not None else OptimPlan.from_dict(state_map["plan"])
    _keys(state_map, expected_plan_state_keys(saved), "plan_state", exact=True)
    if type(global_step) is not int or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    if not isinstance(param_group_names_hash, str) or not param_group_names_hash:
        raise ValueError("Expected a non-empty param_group_names_hash")
    if state_map["param_group_names_hash"] != param_group_names_hash:
        raise ValueError("plan_state.param_group_names_hash mismatch")
    if saved.has_hybrid_muon:
        saved_hybrid_hash = state_map["hybrid_layout_hash"]
        if not isinstance(saved_hybrid_hash, str) or not saved_hybrid_hash:
            raise ValueError("Expected a non-empty plan_state.hybrid_layout_hash")
        if not isinstance(hybrid_layout_hash, str) or not hybrid_layout_hash:
            raise ValueError("Expected a non-empty live hybrid_layout_hash for a saved HybridMuon plan")
        if saved_hybrid_hash != hybrid_layout_hash:
            raise ValueError("plan_state.hybrid_layout_hash mismatch")
    if global_step > min(saved.budget, requested_plan.budget):
        raise ValueError("global_step exceeds plan budget")
    if not allow_future_edit:
        if saved.plan_digest != requested_plan.plan_digest:
            raise ValueError("Resume requires a matching optimization plan")
        return saved

    for i, phase in enumerate(saved.phases):
        if global_step == 0 or (i and saved.phases[i - 1].end_step >= global_step):
            break
        if i >= len(requested_plan.phases):
            raise ValueError(f"Fork drops executed phase {i}")
        child = requested_plan.phases[i]
        end = phase.end_step
        expected_end_lr = phase.end_lr
        can_adjust_end = (
            phase.curve in FORWARD_ONLY_CURVES
            and child.end_step >= global_step
            and (
                phase.end_step > global_step
                or (phase.end_step == global_step and saved.action_at(global_step) == "keep")
            )
        )
        if can_adjust_end:
            end = child.end_step
            if phase.curve in DISCRETE_CURVES:
                expected_end_lr = child.end_lr
        if replace(phase, name=child.name, end_step=end, end_lr=expected_end_lr) != child:
            raise ValueError(f"Fork changes executed history in phase {i}")
    return saved


def _active_param_groups(phase: OptimPhase, groups: ParamGroupLayout) -> tuple[tuple[nn.Parameter, ...], ...]:
    if phase.optimizer == "hybrid_muon":
        if groups.hybrid is None:
            raise ValueError("HybridMuon phase requires a hybrid parameter layout")
        return groups.hybrid.groups
    return groups.groups


def _weight_decay(phase: OptimPhase, groups: ParamGroupLayout, index: int) -> float:
    if phase.optimizer == "hybrid_muon":
        if groups.hybrid is None:
            raise ValueError("HybridMuon phase requires a hybrid parameter layout")
        return 0.0 if groups.hybrid.group_decay_exempt[index] else phase.optimizer_params["weight_decay"]
    return phase.optimizer_params["weight_decay"] if index in groups.decay_group_indices else 0.0


def resolve_effective_budget(
    run_mode: str | None,
    *,
    max_steps: int | None,
    max_epochs: int | None,
    steps_per_epoch: int | None,
) -> int | None:
    """Resolve effective optimizer-step budget matching runner stopping policy."""
    if run_mode == "epoch":
        return int(max_epochs) * steps_per_epoch if max_epochs is not None and steps_per_epoch is not None else None
    limits = [int(max_steps)] if max_steps is not None else []
    if max_epochs is not None and steps_per_epoch is not None:
        limits.append(int(max_epochs) * steps_per_epoch)
    return min(limits) if limits else None


def validate_live_optimizer_state(
    optimizer: optim.Optimizer,
    *,
    fresh_expected: bool = False,
    require_eval_mode: bool = False,
    expected_step: int | None = None,
) -> None:
    """Validate lean live optimizer boundary integrity without mirroring PyTorch internals."""
    if isinstance(optimizer, HybridMuon):
        optimizer.validate_live_integrity(fresh_expected=fresh_expected)
        return
    if isinstance(optimizer, ScheduleFreeAdamW):
        optimizer.validate_live_integrity(
            fresh_expected=fresh_expected,
            require_eval_mode=require_eval_mode,
            expected_step=expected_step,
            require_uniform_lr=True,
        )
        return
    live_params = {p for group in optimizer.param_groups for p in group["params"]}
    for param, entry in optimizer.state.items():
        if param not in live_params:
            raise ValueError("Optimizer live state contains orphan parameter key")
        _mapping(entry, "optimizer_state.state entry")
        if fresh_expected and entry:
            raise ValueError("Expected empty optimizer state at initialization or rebuild")


def _validate_groups(
    param_groups: Any,
    groups: ParamGroupLayout,
    phase: OptimPhase,
    lr: float | tuple[float, ...],
) -> None:
    active = _active_param_groups(phase, groups)
    if not isinstance(param_groups, list) or len(param_groups) != len(active):
        raise ValueError("Optimizer param_groups count mismatch")
    allowed_lrs = (lr,) if isinstance(lr, (int, float)) else lr
    for i, group in enumerate(param_groups):
        path = f"param_groups[{i}]"
        params = _mapping(group, path).get("params")
        if not isinstance(params, list) or len(params) != len(active[i]):
            raise ValueError(f"{path} parameter count mismatch")
        if phase.optimizer == "hybrid_muon":
            assert groups.hybrid is not None
            if group.get("qqtools_kind") != HYBRID_MUON_KIND:
                raise ValueError(f"{path}.qqtools_kind mismatch")
            if group.get("use_muon") is not groups.hybrid.group_use_muon[i]:
                raise ValueError(f"{path}.use_muon mismatch")
            if group.get("decay_exempt") is not groups.hybrid.group_decay_exempt[i]:
                raise ValueError(f"{path}.decay_exempt mismatch")
        elif phase.optimizer == SCHEDULE_FREE_ADAMW_KIND:
            if group.get("qqtools_kind") != SCHEDULE_FREE_ADAMW_KIND:
                raise ValueError(f"{path}.qqtools_kind mismatch")
        elif "qqtools_kind" in group:
            raise ValueError(f"{path} unexpected qqtools_kind tag for native optimizer {phase.optimizer}")
        actual = _params(phase.optimizer, {k: group.get(k) for k in phase.optimizer_params}, path)
        for key, expected in phase.optimizer_params.items():
            if key == "weight_decay":
                expected = _weight_decay(phase, groups, i)
            if key != "lr" and actual[key] != expected:
                raise ValueError(f"{path}.{key} mismatch")
        if phase.optimizer == SCHEDULE_FREE_ADAMW_KIND:
            if not any(float(actual["lr"]) == float(target_lr) for target_lr in allowed_lrs):
                raise ValueError(f"{path}.lr mismatch")
        elif not any(math.isclose(actual["lr"], target_lr, rel_tol=1e-12, abs_tol=1e-15) for target_lr in allowed_lrs):
            raise ValueError(f"{path}.lr mismatch")


def _validate_optimizer_state(
    payload: Any,
    groups: ParamGroupLayout,
    phase: OptimPhase,
    lr: float,
    *,
    fresh_expected: bool = False,
) -> None:
    _mapping(payload, "optimizer_state")
    state = _mapping(payload.get("state"), "optimizer_state.state")
    _validate_groups(payload.get("param_groups"), groups, phase, lr)
    ids = [pid for group in payload["param_groups"] for pid in group["params"]]
    if any(type(pid) is not int or pid != i for i, pid in enumerate(ids)):
        raise ValueError("Expected sequential integer parameter IDs starting at zero")
    if phase.optimizer in ("hybrid_muon", SCHEDULE_FREE_ADAMW_KIND):
        # Full built-in optimizer state tensor validation runs once against the live optimizer
        # via validate_hybrid_checkpoint_state / validate_schedule_free_checkpoint_state.
        for pid in state:
            if type(pid) is not int or not 0 <= pid < len(ids):
                raise ValueError("Unknown optimizer state parameter ID")
        return

    for pid, entry in state.items():
        if type(pid) is not int or not 0 <= pid < len(ids):
            raise ValueError("Unknown optimizer state parameter ID")
        _mapping(entry, f"optimizer_state.state[{pid}]")
        if fresh_expected and entry:
            raise ValueError("Expected empty optimizer state at initialization or rebuild")


class OptimController:
    """Execute an immutable :class:`OptimPlan` on a single authoritative ``completed_steps`` clock."""

    def __init__(
        self,
        token=None,
        *,
        plan=None,
        groups=None,
        step=0,
        set_ema_decay=None,
        state=None,
        fresh_state_expected: bool = False,
        adopted_optimizer: optim.Optimizer | None = None,
    ):
        if token is not _FACTORY:
            raise TypeError("Use from_fresh(), adopt(), or from_checkpoint()")
        self._plan: OptimPlan = plan
        self._groups: ParamGroupLayout = groups
        self._completed_steps: int = step
        self._phase_index: int = plan.phase_index_at(step)
        self._set_ema_decay = set_ema_decay
        phase = plan.phases[self._phase_index]
        lr = plan._lr_at_index(self._phase_index, step)
        if adopted_optimizer is not None:
            self._optimizer: optim.Optimizer | None = adopted_optimizer
            for group in self._optimizer.param_groups:
                group["lr"] = lr
                group["initial_lr"] = lr
        else:
            self._optimizer = self._build_optimizer(phase, lr)
        if state is not None:
            if isinstance(self.optimizer, HybridMuon):
                validated = validate_hybrid_checkpoint_state(
                    self.optimizer,
                    state,
                    fresh_expected=fresh_state_expected,
                    check_live_roles=True,
                    require_uniform_lr=True,
                )
                self.optimizer._apply_validated_state_dict(state, validated)
            elif isinstance(self.optimizer, ScheduleFreeAdamW):
                validated_sf = validate_schedule_free_checkpoint_state(
                    self.optimizer,
                    state,
                    require_eval_mode=True,
                    expected_step=step,
                    check_options_match=True,
                    check_lr_match=True,
                    require_uniform_lr=True,
                )
                self.optimizer._apply_validated_state_dict(validated_sf)
            else:
                self.optimizer.load_state_dict(copy.deepcopy(dict(state)))
            self._apply_phase(phase, lr)
        if set_ema_decay is not None:
            set_ema_decay(phase.ema_decay)

    @staticmethod
    def _validate_inputs(plan: Any, groups: Any, set_ema_decay: Any) -> None:
        if not isinstance(plan, OptimPlan) or not isinstance(groups, ParamGroupLayout) or not any(groups.groups):
            raise ValueError("Expected an OptimPlan and non-empty ParamGroupLayout")
        if plan.has_hybrid_muon and groups.hybrid is None:
            raise ValueError("HybridMuon plan requires ParamGroupLayout built with include_hybrid=True")
        if plan.phases[0].ema_decay is None:
            if set_ema_decay is not None:
                raise ValueError("set_ema_decay requires EMA")
        elif not callable(set_ema_decay):
            raise ValueError("EMA requires a callable set_ema_decay")

    @classmethod
    def from_fresh(
        cls,
        plan: OptimPlan,
        groups: ParamGroupLayout,
        *,
        set_ema_decay: Callable[[float], None] | None = None,
    ) -> Self:
        cls._validate_inputs(plan, groups, set_ema_decay)
        return cls(_FACTORY, plan=plan, groups=groups, set_ema_decay=set_ema_decay)

    @classmethod
    def _validate_adoptable_optimizer(
        cls,
        plan: OptimPlan,
        groups: ParamGroupLayout,
        optimizer: optim.Optimizer,
    ) -> None:
        """Non-mutating check that a pre-built optimizer matches phase-0 layout, recipe, and fresh state."""
        phase = plan.phases[0]
        expected_cls = _OPTIMIZERS[phase.optimizer]
        if type(optimizer) is not expected_cls:
            raise ValueError(
                f"Cannot adopt {type(optimizer).__name__} into declarative OptimPlan expecting "
                f"{expected_cls.__name__}; use prepare_optimizer() or pass an explicit PyTorch scheduler."
            )
        active = _active_param_groups(phase, groups)
        _validate_groups(
            optimizer.param_groups,
            groups,
            phase,
            (phase.start_lr, float(phase.optimizer_params["lr"])),
        )
        for idx, (group, expected_params) in enumerate(zip(optimizer.param_groups, active, strict=True)):
            if any(a is not b for a, b in zip(group["params"], expected_params, strict=True)):
                raise ValueError(
                    f"Cannot adopt optimizer: param_groups[{idx}] parameters do not match model layout; "
                    "use prepare_optimizer() or pass an explicit PyTorch scheduler."
                )
        validate_live_optimizer_state(
            optimizer,
            fresh_expected=True,
            require_eval_mode=isinstance(optimizer, ScheduleFreeAdamW),
            expected_step=0 if isinstance(optimizer, ScheduleFreeAdamW) else None,
        )

    @classmethod
    def adopt(
        cls,
        plan: OptimPlan,
        groups: ParamGroupLayout,
        optimizer: optim.Optimizer,
        *,
        set_ema_decay: Callable[[float], None] | None = None,
    ) -> Self:
        """Adopt a fresh pre-built optimizer matching phase 0 into an :class:`OptimController`."""
        cls._validate_inputs(plan, groups, set_ema_decay)
        cls._validate_adoptable_optimizer(plan, groups, optimizer)
        return cls(
            _FACTORY,
            plan=plan,
            groups=groups,
            set_ema_decay=set_ema_decay,
            adopted_optimizer=optimizer,
        )

    @classmethod
    def from_checkpoint(
        cls,
        plan: OptimPlan,
        groups: ParamGroupLayout,
        *,
        optimizer_state: Mapping[str, Any],
        plan_state: Mapping[str, Any],
        global_step: int,
        allow_future_edit: bool = False,
        set_ema_decay: Callable[[float], None] | None = None,
        _validated_saved_plan: OptimPlan | None = None,
    ) -> Self:
        _bool(allow_future_edit, "allow_future_edit")
        cls._validate_inputs(plan, groups, set_ema_decay)
        saved = (
            _validated_saved_plan
            if _validated_saved_plan is not None
            else validate_plan_checkpoint_state(
                requested_plan=plan,
                param_group_names_hash=groups.param_group_names_hash,
                plan_state=plan_state,
                global_step=global_step,
                allow_future_edit=allow_future_edit,
                hybrid_layout_hash=groups.hybrid_layout_hash,
            )
        )
        parent = saved.phases[saved.phase_index_at(global_step)]
        parent_action = saved.action_at(global_step)
        fresh = global_step == 0 or parent_action != "keep"
        _validate_optimizer_state(
            optimizer_state,
            groups,
            parent,
            saved.lr_at(global_step),
            fresh_expected=fresh,
        )
        child = plan.phases[plan.phase_index_at(global_step)]
        if allow_future_edit and global_step == 0:
            if parent.optimizer == SCHEDULE_FREE_ADAMW_KIND or child.optimizer == SCHEDULE_FREE_ADAMW_KIND:
                if parent.optimizer == SCHEDULE_FREE_ADAMW_KIND:
                    temp_opt = cls(_FACTORY, plan=saved, groups=groups, step=0).optimizer
                    assert isinstance(temp_opt, ScheduleFreeAdamW)
                    validate_schedule_free_checkpoint_state(
                        temp_opt,
                        optimizer_state,
                        require_eval_mode=True,
                        expected_step=0,
                        check_options_match=True,
                        check_lr_match=True,
                        require_uniform_lr=True,
                    )
                if parent.optimizer != child.optimizer or parent.optimizer_params != child.optimizer_params:
                    if parent.optimizer == "hybrid_muon":
                        temp_opt = cls(_FACTORY, plan=saved, groups=groups, step=0).optimizer
                        validate_hybrid_checkpoint_state(
                            temp_opt,
                            optimizer_state,
                            fresh_expected=True,
                            check_live_roles=True,
                            require_uniform_lr=True,
                        )
                    return cls.from_fresh(plan, groups, set_ema_decay=set_ema_decay)
            keys = _DEFAULTS[parent.optimizer].keys() - {"weight_decay"}
            if parent.optimizer != child.optimizer or any(
                parent.optimizer_params[k] != child.optimizer_params[k] for k in keys
            ):
                if parent.optimizer == "hybrid_muon":
                    # Still validate HybridMuon checkpoint tensors against a fresh parent-type check before discarding.
                    temp_opt = cls(_FACTORY, plan=saved, groups=groups, step=0).optimizer
                    validate_hybrid_checkpoint_state(
                        temp_opt,
                        optimizer_state,
                        fresh_expected=True,
                        check_live_roles=True,
                        require_uniform_lr=True,
                    )
                return cls.from_fresh(plan, groups, set_ema_decay=set_ema_decay)
        state: Mapping[str, Any] | None = optimizer_state
        if allow_future_edit and global_step > 0:
            child_action = plan.action_at(global_step)
            if parent_action != "keep" and child_action != parent_action:
                raise ValueError(f"Fork cannot change committed optimizer action {parent_action}")
            if parent_action == "keep" and child_action != "keep":
                if parent.optimizer == "hybrid_muon":
                    temp_opt = cls(_FACTORY, plan=saved, groups=groups, step=global_step).optimizer
                    validate_hybrid_checkpoint_state(
                        temp_opt,
                        optimizer_state,
                        fresh_expected=fresh,
                        check_live_roles=True,
                        require_uniform_lr=True,
                    )
                state = None
            else:
                _validate_in_place(parent, child)
        return cls(
            _FACTORY,
            plan=plan,
            groups=groups,
            step=global_step,
            set_ema_decay=set_ema_decay,
            state=state,
            fresh_state_expected=fresh,
        )

    def _drop_optimizer(self, *, primary_error: BaseException | None = None) -> None:
        old = self._optimizer
        if old is None:
            return
        self._optimizer = None
        cleanup_errors: list[BaseException] = []
        for step_name, action in (
            ("zero_grad", lambda: old.zero_grad(set_to_none=True)),
            ("state.clear", old.state.clear),
        ):
            try:
                action()
            except Exception as exc:
                cleanup_errors.append(exc)
                if primary_error is not None:
                    primary_error.add_note(f"Optimizer cleanup {step_name} failed: {exc!r}")
        if primary_error is None and cleanup_errors:
            err = cleanup_errors[0]
            for extra in cleanup_errors[1:]:
                err.add_note(f"Additional optimizer cleanup failure: {extra!r}")
            raise err

    def _rebuild_optimizer(self, phase: OptimPhase) -> None:
        self._drop_optimizer()
        self._optimizer = self._build_optimizer(phase)

    def _build_optimizer(self, phase: OptimPhase, lr: float | None = None) -> optim.Optimizer:
        lr = phase.start_lr if lr is None else lr
        if phase.optimizer == "hybrid_muon":
            if self._groups.hybrid is None:
                raise ValueError("HybridMuon phase requires a hybrid parameter layout")
            groups = build_hybrid_param_groups(
                self._groups.hybrid,
                phase.optimizer_params,
                lr=lr,
                initial_lr=lr,
            )
            return HybridMuon(groups, **dict(phase.optimizer_params, lr=lr))
        groups = [
            {
                "params": list(params),
                "lr": lr,
                "initial_lr": lr,
                "weight_decay": _weight_decay(phase, self._groups, i),
            }
            for i, params in enumerate(self._groups.groups)
        ]
        return _OPTIMIZERS[phase.optimizer](groups, **dict(phase.optimizer_params, lr=lr))

    def _apply_phase(self, phase: OptimPhase, lr: float) -> None:
        if phase.optimizer == "hybrid_muon":
            keys = ("nesterov", "ns_steps", "ns_dtype", "eps", "adamw_lr_scale")
            options = {key: phase.optimizer_params[key] for key in keys}
            for i, group in enumerate(self.optimizer.param_groups):
                if group.get("use_muon") or options["ns_dtype"] == "bfloat16":
                    for param in group["params"]:
                        _resolve_ns_dtype(param, options["ns_dtype"])
                group.update(options)
                group.update(lr=lr, initial_lr=lr, weight_decay=_weight_decay(phase, self._groups, i))
            return
        if phase.optimizer == "sgd":
            keys: tuple[str, ...] = ("momentum", "dampening", "nesterov")
        elif phase.optimizer == "rmsprop":
            keys = ("alpha", "eps", "momentum")
        elif phase.optimizer == SCHEDULE_FREE_ADAMW_KIND:
            keys = ()
        else:
            keys = ("eps",)
        options = {key: phase.optimizer_params[key] for key in keys}
        for i, group in enumerate(self.optimizer.param_groups):
            group.update(options)
            group.update(lr=lr, initial_lr=lr, weight_decay=_weight_decay(phase, self._groups, i))

    @property
    def optimizer(self) -> optim.Optimizer:
        if self._optimizer is None:
            raise RuntimeError("Optimizer is unavailable after a failed rebuild")
        return self._optimizer

    @property
    def completed_steps(self) -> int:
        return self._completed_steps

    @property
    def phase_index(self) -> int:
        return self._phase_index

    @property
    def phase_name(self) -> str:
        return self._plan.phases[self._phase_index].name

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def step(self) -> Any:
        return self.optimizer.step()

    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def step_once(self) -> None:
        """Advance the controller by one update for standalone callers without a runner."""
        self.after_update(self._completed_steps + 1)

    def after_update(self, completed_steps: int) -> None:
        """Advance plan state to the explicitly supplied consecutive ``completed_steps``."""
        self.optimizer
        if type(completed_steps) is not int or completed_steps != self._completed_steps + 1:
            raise ValueError(f"completed_steps must equal {self._completed_steps + 1}, got {completed_steps!r}")
        if self._completed_steps >= self._plan.budget:
            raise RuntimeError("Optimization budget exhausted")
        self._completed_steps = completed_steps
        try:
            if isinstance(self.optimizer, ScheduleFreeAdamW):
                self.optimizer._require_valid()
                if self.optimizer.step_count != completed_steps:
                    raise RuntimeError(
                        f"ScheduleFreeAdamW step counter k={self.optimizer.step_count} does not match "
                        f"completed_steps={completed_steps}."
                    )
            index = self._plan.phase_index_at(completed_steps)
            lr = self._plan._lr_at_index(index, completed_steps)
            if index == self._phase_index:
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                return
            previous = self._plan.phases[self._phase_index]
            phase = self._plan.phases[index]
            self._phase_index = index
            if phase.optimizer != previous.optimizer or phase.reset_optimizer:
                self._rebuild_optimizer(phase)
            else:
                self._apply_phase(phase, lr)
            if self._set_ema_decay is not None and phase.ema_decay != previous.ema_decay:
                self._set_ema_decay(phase.ema_decay)
        except Exception as exc:
            self._drop_optimizer(primary_error=exc)
            raise

    def validate_model_binding(self, model: nn.Module) -> None:
        """Verify active optimizer parameters still match the current model identity and order."""
        logical_model = unwrap_logical_model(model)
        logical_param_names = {id(p): name for name, p in logical_model.named_parameters()}
        optim_param_ids = {id(p) for p in model.parameters()}
        phase = self._plan.phases[self._phase_index]
        active_groups = _active_param_groups(phase, self._groups)
        active_names = (
            self._groups.hybrid.group_names
            if phase.optimizer == "hybrid_muon" and self._groups.hybrid is not None
            else self._groups.group_names
        )
        for group_params, group_names in zip(active_groups, active_names, strict=True):
            for param, expected_name in zip(group_params, group_names, strict=True):
                pid = id(param)
                if pid not in optim_param_ids or logical_param_names.get(pid) != expected_name:
                    raise RuntimeError(
                        f"OptimController parameter {expected_name!r} no longer matches current model parameter."
                    )

    def plan_state_dict(self, *, require_eval_mode: bool = True) -> dict[str, Any]:
        """Serialize ``optim_plan_state`` (no internal version or duplicate clock fields)."""
        phase = self._plan.phases[self._phase_index]
        if type(self.optimizer) is not _OPTIMIZERS[phase.optimizer]:
            raise RuntimeError("Optimizer class mismatch")
        live = self.optimizer.param_groups
        fresh_expected = self._completed_steps == 0 or self._plan.action_at(self._completed_steps) != "keep"
        active = _active_param_groups(phase, self._groups)
        try:
            _validate_groups(live, self._groups, phase, self._plan.lr_at(self._completed_steps))
            validate_live_optimizer_state(
                self.optimizer,
                fresh_expected=fresh_expected,
                require_eval_mode=require_eval_mode,
                expected_step=self._completed_steps if isinstance(self.optimizer, ScheduleFreeAdamW) else None,
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        for group, expected in zip(live, active, strict=True):
            if any(a is not b for a, b in zip(group["params"], expected, strict=True)):
                raise RuntimeError("Optimizer parameter identity or order mismatch")
        result: dict[str, Any] = {
            "param_group_names_hash": self._groups.param_group_names_hash,
            "plan": self._plan.to_dict(),
        }
        if self._plan.has_hybrid_muon:
            assert self._groups.hybrid is not None
            result["hybrid_layout_hash"] = self._groups.hybrid.hybrid_layout_hash
        return result
