"""Compile ordered optimization patches into immutable completed-update intervals."""

import copy
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal, Self

from torch import Tensor, nn, optim

from ._curve_expr import EXPR_CANONICAL_MAX, compile_cached_expr, eval_expr_factor, parse_and_canonicalize_expr
from ._curve_expr import check_non_negative_finite as _float
from .no_decay import build_param_groups, hash_param_group_names
from .qema import resolve_ema_params
from .scheduler import SCHEDULER_GETTERS, is_disabled_scheduler_name

OptimizerName = Literal["adamw", "adam", "sgd"]
CurveName = Literal["constant", "linear", "cosine", "one_minus_sqrt", "expr"]

_ADAM = {"weight_decay": 0.0, "betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False}
_SGD = {"weight_decay": 0.0, "momentum": 0.0, "dampening": 0.0, "nesterov": False}
_DEFAULTS = {"adamw": _ADAM, "adam": _ADAM, "sgd": _SGD}
_CURVES = {
    "constant": set(),
    "linear": {"start_factor", "end_factor", "eta_min"},
    "cosine": {"eta_min"},
    "one_minus_sqrt": {"eta_min"},
    "expr": {"expr"},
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
_DSL_FUNCTIONS: dict[str, tuple[CurveName, str | None]] = {
    "warmup": ("linear", "start_factor"),
    "stable": ("constant", None),
    "linear": ("linear", "eta_min"),
    "cosine": ("cosine", "eta_min"),
    "one_minus_sqrt": ("one_minus_sqrt", "eta_min"),
}
_STAGE_ENTRY_KEYS = ("optimizer", "optimizer_params", "reset_optimizer", "ema_decay")
_NUMBER = r"((?:[1-9][0-9]*(?:\.[0-9]+)?|0\.0*[1-9][0-9]*))"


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
    plan: "OptimPhasePlan"
    uses_phase_epoch_suffix: bool


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    return value


def _patch(config: Mapping, key: str, path: str) -> Mapping:
    value = config.get(key)
    return {} if value is None else _mapping(value, f"{path}.{key}")


def _keys(data: Mapping, allowed: set[str], path: str, *, exact: bool = False) -> None:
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
    if not 0 < decay < 1:
        raise ValueError(f"{path} must be in (0, 1)")
    return decay


def _optimizer(value: Any, path: str) -> OptimizerName:
    if not isinstance(value, str) or value.lower() not in _DEFAULTS:
        raise ValueError(f"{path} must be adamw, adam or sgd")
    return value.lower()


def _params(optimizer: OptimizerName, data: Mapping, path: str) -> dict[str, Any]:
    _keys(data, set(_DEFAULTS[optimizer]) | {"lr"}, path, exact=True)
    params = {}
    for key, value in data.items():
        field = f"{path}.{key}"
        if key in ("amsgrad", "nesterov"):
            params[key] = _bool(value, field)
        elif key == "betas":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"{field} requires two coefficients")
            betas = tuple(_float(b, field) for b in value)
            if max(betas) >= 1:
                raise ValueError(f"{field} must be in [0, 1)")
            params[key] = betas
        else:
            params[key] = _float(value, field)
    if params.get("nesterov") and (params["momentum"] <= 0 or params["dampening"] != 0):
        raise ValueError(f"{path}.nesterov requires positive momentum and zero dampening")
    return params


def _phase_path(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid phase name at optim.phases.{name}")
    return f"optim.phases.{name}"


def _curve(value: Any, path: str) -> CurveName:
    if not isinstance(value, str) or value not in _CURVES:
        raise ValueError(f"{path} must be constant, linear, cosine, one_minus_sqrt or expr")
    return value


@dataclass(frozen=True, slots=True)
class OptimPhase:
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
        if self.curve == "expr":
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
        if self.curve != "linear" and self.start_lr != params["lr"]:
            raise ValueError(f"{path}.start_lr must match optimizer_params.lr")
        if self.curve == "linear" and self.start_lr != 0.0:
            if params["lr"] == 0.0 or not 0 < self.start_lr / params["lr"] < math.inf:
                raise ValueError(f"{path}.start_lr requires a finite start_factor")
        if self.curve == "constant" and self.start_lr != self.end_lr:
            raise ValueError(f"{path}.end_lr must equal start_lr")
        if self.curve in ("cosine", "one_minus_sqrt") and self.end_lr > self.start_lr:
            raise ValueError(f"{path}.scheduler_params.eta_min exceeds start_lr")


def _validate_in_place(previous: OptimPhase, phase: OptimPhase) -> None:
    path = _phase_path(phase.name)
    if previous.optimizer != phase.optimizer:
        raise ValueError(f"{path} cannot reuse state across optimizer types")
    before, after = previous.optimizer_params, phase.optimizer_params
    # PyTorch 2.8 retains bias correction history, AMSGrad maxima and dormant momentum buffers.
    for key in ("betas", "amsgrad"):
        if before.get(key) != after.get(key):
            raise ValueError(f"{path}.optimizer_params.{key} change requires reset_optimizer: true")
    if before.get("momentum", 0) > 0 and after["momentum"] == 0:
        raise ValueError(f"{path}.optimizer_params.momentum removal requires reset_optimizer: true")


def _transition(previous: OptimPhase | None, phase: OptimPhase) -> None:
    switched = previous is not None and phase.optimizer != previous.optimizer
    path = _phase_path(phase.name)
    if phase.reset_optimizer and (previous is None or switched):
        raise ValueError(f"{path}.reset_optimizer requires a preceding phase of the same optimizer type")
    if previous and not switched and not phase.reset_optimizer:
        _validate_in_place(previous, phase)


@dataclass(frozen=True, slots=True)
class OptimPhasePlan:
    phases: tuple[OptimPhase, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.phases, tuple) or not self.phases:
            raise ValueError("Expected a non-empty tuple of phases")
        previous = None
        names = set()
        for phase in self.phases:
            if not isinstance(phase, OptimPhase) or phase.name in names:
                raise ValueError("Expected uniquely named phases")
            names.add(phase.name)
            if previous:
                if phase.end_step <= previous.end_step:
                    raise ValueError(f"optim.phases.{phase.name}.end_step must increase")
                if (phase.ema_decay is None) != (previous.ema_decay is None):
                    raise ValueError(f"optim.phases.{phase.name}.ema_decay cannot toggle EMA")
            _transition(previous, phase)
            previous = phase

    @property
    def budget(self) -> int:
        return self.phases[-1].end_step

    @property
    def plan_digest(self) -> str:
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
        if not t or phase.curve == "constant":
            return phase.start_lr
        if phase.curve == "linear":
            return phase.start_lr + (phase.end_lr - phase.start_lr) * (t / duration)
        if phase.curve == "one_minus_sqrt":
            return phase.end_lr + (phase.start_lr - phase.end_lr) * (1.0 - math.sqrt(t / duration))
        if phase.curve == "expr":
            u = t / duration
            tree, _, _, _ = compile_cached_expr(phase.curve_expr)
            context = f"optim.phases.{phase.name} completed_steps={completed_steps} duration={duration} u={u!r}"
            factor = eval_expr_factor(tree, u, context)
            return _float(phase.optimizer_params["lr"] * factor, context)
        return phase.end_lr + 0.5 * (phase.start_lr - phase.end_lr) * (1 + math.cos(math.pi * t / duration))

    def lr_at(self, completed_steps: int) -> float:
        return self._lr_at_index(self.phase_index_at(completed_steps), completed_steps)

    def to_dict(self) -> dict[str, Any]:
        phases = []
        for phase in self.phases:
            item = {
                field.name: getattr(phase, field.name)
                for field in fields(phase)
                if field.name != "curve_expr" or phase.curve_expr is not None
            }
            params = dict(phase.optimizer_params)
            if "betas" in params:
                params["betas"] = list(params["betas"])
            item["optimizer_params"] = params
            phases.append(item)
        return {"phases": phases}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        _keys(_mapping(data, "plan"), {"phases"}, "plan", exact=True)
        if not isinstance(data["phases"], list):
            raise ValueError("plan.phases must be a list")
        phases = []
        base = {field.name for field in fields(OptimPhase) if field.name != "curve_expr"}
        for i, item in enumerate(data["phases"]):
            path = f"plan.phases[{i}]"
            mapping = _mapping(item, path)
            required = base | {"curve_expr"} if mapping.get("curve") == "expr" else base
            _keys(mapping, required, path, exact=True)
            phases.append(OptimPhase(**item))
        return cls(tuple(phases))


@dataclass(frozen=True, slots=True)
class ParamGroupLayout:
    groups: tuple[tuple[nn.Parameter, ...], ...]
    group_names: tuple[tuple[str, ...], ...]
    decay_group_indices: tuple[int, ...]
    no_decay_group_indices: tuple[int, ...]
    param_group_names_hash: str

    @classmethod
    def from_model(cls, logical_model: nn.Module, *, optim_model: nn.Module | None = None) -> Self:
        """Bind logical names to the exact ordered parameters used for optimization."""
        optim_model = logical_model if optim_model is None else optim_model
        names = {id(p): name for name, p in logical_model.named_parameters() if p.requires_grad}
        if not names:
            raise ValueError("Expected at least one trainable parameter")
        if list(names) != [id(p) for p in optim_model.parameters() if p.requires_grad]:
            raise ValueError("optim_model trainable parameter identity or order mismatch")
        raw = build_param_groups(logical_model, {"weight_decay": 0.0}, force_split_no_decay=True)
        groups = tuple(tuple(group["params"]) for group in raw)
        group_names = tuple(tuple(names[id(p)] for p in group) for group in groups)
        digest = hash_param_group_names(group_names)
        return cls(groups, group_names, (0,), (1,) if len(groups) == 2 else (), digest)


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
    if isinstance(value, str) and (match := re.fullmatch(_NUMBER + "epoch", value, re.I)):
        coeff = float(match[1])
        if not math.isfinite(coeff) or coeff <= 0 or epoch is None:
            raise ValueError(f"{path} requires a positive epoch coefficient and steps_per_epoch")
        try:
            return max(1, int(coeff * epoch)), True
        except OverflowError as exc:
            raise ValueError(f"{path} epoch duration overflow") from exc
    try:
        return parse_step_literal(value), False
    except ValueError as exc:
        raise ValueError(f"{path} must be a positive whole step count") from exc


def _resolve_curve(curve: CurveName, anchor: float, params: Mapping, path: str) -> tuple[float, float, str | None]:
    _keys(params, _CURVES[curve], path, exact=curve == "expr")
    if curve == "expr":
        expr_path = f"{path}.expr"
        curve_expr, _ = parse_and_canonicalize_expr(params["expr"], expr_path)
        _, f0, f1, _ = compile_cached_expr(curve_expr)
        return _float(anchor * f0, expr_path), _float(anchor * f1, expr_path), curve_expr
    if "eta_min" in params and "end_factor" in params:
        raise ValueError(f"{path}.eta_min and end_factor are mutually exclusive")

    def scaled(key: str) -> float:
        field = f"{path}.{key}"
        return _float(anchor * _float(params.get(key, 1), field), field)

    start = scaled("start_factor")
    if "eta_min" in params or curve in ("cosine", "one_minus_sqrt"):
        return start, _float(params.get("eta_min", 0), f"{path}.eta_min"), None
    return start, scaled("end_factor"), None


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


def _parse_stages(optim: Mapping[str, Any], *, steps_per_epoch: int | None) -> tuple[tuple[_StageSpec, ...], bool]:
    """Pass 1: validate input surface and record immutable stage/segment specs."""
    configs = optim.get("phases")
    scheduler = optim.get("scheduler")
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
        if isinstance(scheduler, str):
            raise ValueError("Expected optim.phases or at least two optim.scheduler stages separated by ->")
        _mapping(configs, "optim.phases")

    if isinstance(scheduler, str) and "->" in scheduler:
        raise ValueError("optim.scheduler with -> cannot be combined with optim.phases")
    if not is_disabled_scheduler_name(scheduler) and (
        not isinstance(scheduler, str) or scheduler.lower() not in SCHEDULER_GETTERS
    ):
        raise ValueError(
            f"optim.scheduler must be a supported scheduler name or empty/null when optim.phases is set, "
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
    """Pass 2: solve outer stage boundaries to exact [start, end) ranges."""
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
    """Pass 3: solve segment durations inside one resolved stage [start, end)."""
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
    """Pass 4: lower resolved stages into uniquely named flat leaves."""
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


def _compile_optim_phases(
    optim: Mapping[str, Any], *, effective_budget: int, steps_per_epoch: int | None = None
) -> _Compilation:
    """Run the 5-pass ordered compilation pipeline and report epoch-suffix usage."""
    _positive(effective_budget, "effective_budget")
    if steps_per_epoch is not None:
        _positive(steps_per_epoch, "steps_per_epoch")
    _mapping(optim, "optim")

    stages, uses_phase_epoch_suffix = _parse_stages(optim, steps_per_epoch=steps_per_epoch)
    stage_ranges = _solve_outer_timeline(stages, effective_budget)
    inner_ends = [
        _solve_inner_timeline(stage, stage_start, stage_end)
        for stage, (stage_start, stage_end) in zip(stages, stage_ranges, strict=True)
    ]
    leaves = _lower_to_leaves(stages, inner_ends)

    optimizer = _optimizer(optim.get("optimizer"), "optim.optimizer")
    root = _mapping(optim.get("optimizer_params"), "optim.optimizer_params")
    params = _params(optimizer, {**_DEFAULTS[optimizer], **root}, "optim.optimizer_params")
    resolved_ema = resolve_ema_params(optim.get("ema_params"))
    decay = resolved_ema.ema_decay if resolved_ema.ema else None

    phases: list[OptimPhase] = []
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
        start_lr, end_lr, curve_expr = _resolve_curve(leaf.curve, anchor, leaf.schedule, f"{path}.scheduler_params")
        if "ema_decay" in config:
            if decay is not None:
                decay = _decay(config["ema_decay"], f"{path}.ema_decay")
            elif config["ema_decay"] is not None:
                raise ValueError(f"{path}.ema_decay requires optim.ema_params.ema")
        phase = OptimPhase(
            leaf.name,
            leaf.end_step,
            current,
            params,
            config.get("reset_optimizer", False),
            decay,
            leaf.curve,
            start_lr,
            end_lr,
            curve_expr=curve_expr,
        )
        phases.append(phase)
        optimizer = current
    return _Compilation(plan=OptimPhasePlan(tuple(phases)), uses_phase_epoch_suffix=uses_phase_epoch_suffix)


def compile_optim_phase_plan(
    optim: Mapping[str, Any], *, effective_budget: int, steps_per_epoch: int | None = None
) -> OptimPhasePlan:
    """Resolve ordered phase patches against a caller-supplied optimizer update budget.

    Both top-level ``optim.scheduler`` (mutually exclusive with ``optim.phases``)
    and individual ``optim.phases.<stage>.scheduler`` entries accept an
    arrow-separated pipeline combining ``warmup(duration, start_factor=0.0)``,
    ``stable(duration)``, ``linear(duration, eta_min=0.0)``,
    ``cosine(duration, eta_min=0.0)`` and ``one_minus_sqrt(duration, eta_min=0.0)``.
    Only ``stable()`` can fill the remaining stage or global budget. Warmup ramps
    to the anchor learning rate.
    """
    return _compile_optim_phases(optim, effective_budget=effective_budget, steps_per_epoch=steps_per_epoch).plan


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


def format_plan_summary(plan: OptimPhasePlan) -> str:
    lines = ["phase | steps | optimizer | curve | start LR | end LR | entry | EMA"]
    start = 0
    prev_end: float | None = None
    for phase in plan.phases:
        curve_label = f"expr({phase.curve_expr})" if phase.curve == "expr" else phase.curve
        entry = _format_entry(prev_end, phase.start_lr)
        lines.append(
            f"{phase.name} | [{start}, {phase.end_step}) | {phase.optimizer} | {curve_label} | "
            f"{phase.start_lr:g} | {phase.end_lr:g} | {entry} | {phase.ema_decay if phase.ema_decay is not None else '-'}"
        )
        start = phase.end_step
        prev_end = phase.end_lr
    return "\n".join(lines)


def validate_phase_checkpoint_state(
    *,
    requested_plan: OptimPhasePlan,
    param_group_names_hash: str,
    phase_state: Mapping[str, Any],
    global_step: int,
    allow_future_edit: bool = False,
) -> OptimPhasePlan:
    """Validate the saved plan and executed history before applying any checkpoint state."""
    _bool(allow_future_edit, "allow_future_edit")
    required = {"version", "completed_steps", "param_group_names_hash", "plan"}
    _keys(_mapping(phase_state, "phase_state"), required, "phase_state", exact=True)
    if type(phase_state["version"]) is not int or phase_state["version"] != 1:
        raise ValueError("Unsupported phase_state.version")
    if type(global_step) is not int or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    if type(phase_state["completed_steps"]) is not int or phase_state["completed_steps"] != global_step:
        raise ValueError("phase_state.completed_steps must equal global_step")
    if not isinstance(param_group_names_hash, str) or not param_group_names_hash:
        raise ValueError("Expected a non-empty param_group_names_hash")
    if phase_state["param_group_names_hash"] != param_group_names_hash:
        raise ValueError("phase_state.param_group_names_hash mismatch")
    saved = OptimPhasePlan.from_dict(phase_state["plan"])
    if global_step > min(saved.budget, requested_plan.budget):
        raise ValueError("global_step exceeds plan budget")
    if not allow_future_edit:
        if saved.plan_digest != requested_plan.plan_digest:
            raise ValueError("Resume requires a matching optimization plan")
        return saved

    # Matching every consumed end also fixes the start of the next phase.
    for i, phase in enumerate(saved.phases):
        if global_step == 0 or (i and saved.phases[i - 1].end_step >= global_step):
            break
        child = requested_plan.phases[i]
        end = phase.end_step
        if phase.curve == "constant" and end > global_step and child.end_step >= global_step:
            end = child.end_step
        if replace(phase, name=child.name, end_step=end) != child:
            raise ValueError(f"Fork changes executed history in phase {i}")
    return saved


_OPTIMIZERS = {"adamw": optim.AdamW, "adam": optim.Adam, "sgd": optim.SGD}
_FACTORY = object()


def _weight_decay(phase: OptimPhase, groups: ParamGroupLayout, index: int) -> float:
    return phase.optimizer_params["weight_decay"] if index in groups.decay_group_indices else 0.0


def _validate_groups(
    param_groups, groups: ParamGroupLayout, phase: OptimPhase, lr: float, *, require_decoupled_key: bool = False
) -> None:
    if not isinstance(param_groups, list) or len(param_groups) != len(groups.groups):
        raise ValueError("Optimizer param_groups count mismatch")
    for i, group in enumerate(param_groups):
        path = f"param_groups[{i}]"
        params = _mapping(group, path).get("params")
        if not isinstance(params, list) or len(params) != len(groups.groups[i]):
            raise ValueError(f"{path} parameter count mismatch")
        actual = _params(phase.optimizer, {k: group.get(k) for k in phase.optimizer_params}, path)
        for key, expected in phase.optimizer_params.items():
            if key == "weight_decay":
                expected = _weight_decay(phase, groups, i)
            if key != "lr" and actual[key] != expected:
                raise ValueError(f"{path}.{key} mismatch")
        if not math.isclose(actual["lr"], lr, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"{path}.lr mismatch")
        if (
            (
                (require_decoupled_key or "decoupled_weight_decay" in group)
                and group.get("decoupled_weight_decay") is not (phase.optimizer == "adamw")
            )
            or any(group.get(key, False) is not False for key in ("maximize", "capturable", "differentiable"))
            or group.get("foreach") is not None
            or (group.get("fused") is not None and group["fused"] is not False)
        ):
            raise ValueError(f"{path} optimizer mode mismatch")


def _validate_optimizer_state(payload, groups, phase, lr, *, fresh_expected=False) -> None:
    _mapping(payload, "optimizer_state")
    state = _mapping(payload.get("state"), "optimizer_state.state")
    _validate_groups(payload.get("param_groups"), groups, phase, lr)
    ids = [pid for group in payload["param_groups"] for pid in group["params"]]
    if any(type(pid) is not int or pid != i for i, pid in enumerate(ids)):
        raise ValueError("Expected sequential integer parameter IDs starting at zero")
    flat_params = [p for group in groups.groups for p in group]
    for pid, entry in state.items():
        if type(pid) is not int or not 0 <= pid < len(ids):
            raise ValueError("Unknown optimizer state parameter ID")
        _mapping(entry, "optimizer_state.state entry")
        if phase.optimizer_params.get("momentum") == 0 and entry.get("momentum_buffer") is not None:
            raise ValueError("Unexpected momentum_buffer for SGD without momentum")
        if not entry:
            continue
        if fresh_expected:
            raise ValueError("Expected empty optimizer state at initialization or rebuild")
        if phase.optimizer == "sgd":
            keys = ("momentum_buffer",) if phase.optimizer_params["momentum"] > 0 else ()
        else:
            step = entry.get("step")
            if isinstance(step, Tensor) and step.ndim == 0:
                step = step.item()
            if isinstance(step, bool) or not isinstance(step, (int, float)) or step < 0:
                raise ValueError("Invalid Adam optimizer step")
            if isinstance(step, float) and (not math.isfinite(step) or step != int(step)):
                raise ValueError("Invalid Adam optimizer step")
            keys = ("exp_avg", "exp_avg_sq")
            if phase.optimizer_params["amsgrad"]:
                keys += ("max_exp_avg_sq",)
        for key in keys:
            tensor = entry.get(key)
            if not isinstance(tensor, Tensor) or tensor.shape != flat_params[pid].shape:
                raise ValueError(f"Invalid optimizer state tensor {key} for parameter {pid}")


class OptimPhaseController:
    """Run optimizer updates and advance the plan after each completed update (including EMA)."""

    def __init__(self, token=None, *, plan=None, groups=None, step=0, set_ema_decay=None, state=None):
        if token is not _FACTORY:
            raise TypeError("Use from_fresh() or from_checkpoint()")
        self._plan = plan
        self._groups = groups
        self._completed_steps = step
        self._phase_index = plan.phase_index_at(step)
        self._set_ema_decay = set_ema_decay
        phase = plan.phases[self._phase_index]
        lr = plan._lr_at_index(self._phase_index, step)
        self._optimizer = self._build_optimizer(phase, lr)
        if state is not None:
            self.optimizer.load_state_dict(copy.deepcopy(dict(state)))
            self._apply_phase(phase, lr)
        if set_ema_decay is not None:
            set_ema_decay(phase.ema_decay)

    @staticmethod
    def _validate_inputs(plan, groups, set_ema_decay) -> None:
        if not isinstance(plan, OptimPhasePlan) or not isinstance(groups, ParamGroupLayout) or not any(groups.groups):
            raise ValueError("Expected an OptimPhasePlan and non-empty ParamGroupLayout")
        if plan.phases[0].ema_decay is None:
            if set_ema_decay is not None:
                raise ValueError("set_ema_decay requires EMA")
        elif not callable(set_ema_decay):
            raise ValueError("EMA requires a callable set_ema_decay")

    @classmethod
    def from_fresh(
        cls, plan: OptimPhasePlan, groups: ParamGroupLayout, *, set_ema_decay: Callable[[float], None] | None = None
    ) -> Self:
        cls._validate_inputs(plan, groups, set_ema_decay)
        return cls(_FACTORY, plan=plan, groups=groups, set_ema_decay=set_ema_decay)

    @classmethod
    def from_checkpoint(
        cls,
        plan: OptimPhasePlan,
        groups: ParamGroupLayout,
        *,
        optimizer_state: Mapping[str, Any],
        phase_state: Mapping[str, Any],
        global_step: int,
        allow_future_edit: bool = False,
        set_ema_decay: Callable[[float], None] | None = None,
    ) -> Self:
        _bool(allow_future_edit, "allow_future_edit")
        cls._validate_inputs(plan, groups, set_ema_decay)
        saved = validate_phase_checkpoint_state(
            requested_plan=plan,
            param_group_names_hash=groups.param_group_names_hash,
            phase_state=phase_state,
            global_step=global_step,
            allow_future_edit=allow_future_edit,
        )
        parent = saved.phases[saved.phase_index_at(global_step)]
        parent_action = saved.action_at(global_step)
        fresh = global_step == 0 or parent_action != "keep"
        _validate_optimizer_state(optimizer_state, groups, parent, saved.lr_at(global_step), fresh_expected=fresh)
        # At zero steps a fork has no optimizer history to carry across structural edits.
        child = plan.phases[plan.phase_index_at(global_step)]
        if allow_future_edit and global_step == 0:
            keys = _DEFAULTS[parent.optimizer].keys() - {"weight_decay"}
            if parent.optimizer != child.optimizer or any(
                parent.optimizer_params[k] != child.optimizer_params[k] for k in keys
            ):
                return cls.from_fresh(plan, groups, set_ema_decay=set_ema_decay)
        state = optimizer_state
        if allow_future_edit and global_step > 0:
            child_action = plan.action_at(global_step)
            if parent_action != "keep" and child_action != parent_action:
                raise ValueError(f"Fork cannot change committed optimizer action {parent_action}")
            if parent_action == "keep" and child_action != "keep":
                # Discard validated CPU state before it can be copied to the training device.
                state = None
            else:
                _validate_in_place(parent, child)
        return cls(_FACTORY, plan=plan, groups=groups, step=global_step, set_ema_decay=set_ema_decay, state=state)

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
        groups = [
            dict(
                params=list(params),
                lr=lr,
                initial_lr=lr,
                weight_decay=_weight_decay(phase, self._groups, i),
            )
            for i, params in enumerate(self._groups.groups)
        ]
        return _OPTIMIZERS[phase.optimizer](groups, **dict(phase.optimizer_params, lr=lr))

    def _apply_phase(self, phase: OptimPhase, lr: float) -> None:
        keys = ("momentum", "dampening", "nesterov") if phase.optimizer == "sgd" else ("eps",)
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

    def after_update(self) -> None:
        self.optimizer  # Check availability before advancing, without retaining the old optimizer.
        if self._completed_steps >= self._plan.budget:
            raise RuntimeError("Optimization budget exhausted")
        self._completed_steps += 1
        try:
            index = self._plan.phase_index_at(self._completed_steps)
            lr = self._plan._lr_at_index(index, self._completed_steps)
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

    def phase_state_dict(self) -> dict[str, Any]:
        phase = self._plan.phases[self._phase_index]
        if type(self.optimizer) is not _OPTIMIZERS[phase.optimizer]:
            raise RuntimeError("Optimizer class mismatch")
        live = self.optimizer.param_groups
        try:
            _validate_groups(
                live,
                self._groups,
                phase,
                self._plan.lr_at(self._completed_steps),
                require_decoupled_key=(
                    phase.optimizer == "adamw" and "decoupled_weight_decay" in self.optimizer.defaults
                ),
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        for group, expected in zip(live, self._groups.groups, strict=True):
            if any(a is not b for a, b in zip(group["params"], expected, strict=True)):
                raise RuntimeError("Optimizer parameter identity or order mismatch")
        return {
            "version": 1,
            "completed_steps": self._completed_steps,
            "param_group_names_hash": self._groups.param_group_names_hash,
            "plan": self._plan.to_dict(),
        }
