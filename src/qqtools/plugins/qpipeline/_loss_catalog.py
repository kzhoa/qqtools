"""Torch-free catalog of built-in qpipeline losses and hyperparameter constraints."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

ParamDomain = Literal["positive", "nonnegative", "unit_interval"]

DOMAIN_HINTS: dict[ParamDomain, str] = {
    "positive": "> 0",
    "nonnegative": ">= 0",
    "unit_interval": "in [0, 1]",
}

RESERVED_LOSS_PARAM_KEYS: frozenset[str] = frozenset({"reduction", "size_average", "reduce"})

COMPOSITE_ALIASES: tuple[str, ...] = ("comboloss", "combo_loss", "composite", "combination")


@dataclass(frozen=True, slots=True)
class LossParamSpec:
    name: str
    default: float
    domain: ParamDomain

    @property
    def range_hint(self) -> str:
        return DOMAIN_HINTS[self.domain]


CANONICAL_LOSS_PARAMS: dict[str, tuple[LossParamSpec, ...]] = {
    "mse": (),
    "rmse": (),
    "l1": (),
    "l2mae": (),
    "huber": (LossParamSpec("delta", 1.0, "positive"),),
    "smooth_l1": (LossParamSpec("beta", 1.0, "nonnegative"),),
    "bce": (),
    "ce": (LossParamSpec("label_smoothing", 0.0, "unit_interval"),),
    "focal": (
        LossParamSpec("alpha", 1.0, "positive"),
        LossParamSpec("gamma", 2.0, "nonnegative"),
    ),
}

LEAF_LOSS_ALIASES: dict[str, tuple[str, ...]] = {
    "mse": ("mse",),
    "rmse": ("rmse",),
    "l1": ("mae", "l1"),
    "l2mae": ("l2mae",),
    "huber": ("huber",),
    "smooth_l1": ("smooth_l1",),
    "bce": ("bce",),
    "ce": ("ce", "cross_entropy"),
    "focal": ("focal", "focal_loss"),
}

LEAF_LOSS_NAMES: tuple[str, ...] = tuple(alias for aliases in LEAF_LOSS_ALIASES.values() for alias in aliases)

ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical for canonical, aliases in LEAF_LOSS_ALIASES.items() for alias in aliases
}


def is_composite_loss_name(loss_name: object) -> bool:
    return isinstance(loss_name, str) and loss_name.lower() in COMPOSITE_ALIASES


def resolve_leaf_loss_name(loss_name: object, *, path: str = "optim.loss") -> str:
    if not isinstance(loss_name, str):
        raise TypeError(f"{path} must be a string loss name, got {type(loss_name).__name__}")
    normalized = loss_name.lower()
    if normalized in COMPOSITE_ALIASES:
        raise ValueError(f"{path} cannot nest composite loss {loss_name!r}; use an atomic built-in loss name.")
    canonical = ALIAS_TO_CANONICAL.get(normalized)
    if canonical is None:
        raise NotImplementedError(f"Unknown loss function name: {loss_name}")
    return canonical


def get_loss_param_specs(loss_name: str) -> tuple[LossParamSpec, ...]:
    canonical = resolve_leaf_loss_name(loss_name)
    return CANONICAL_LOSS_PARAMS[canonical]


def validate_finite_number(value: object, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number, got {value!r}")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{path} overflows float range: {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{path} must be a finite number, got {value!r}")
    return numeric


def validate_loss_param_value(spec: LossParamSpec, value: object, *, path: str) -> float:
    numeric = validate_finite_number(value, path=path)
    if spec.domain == "positive" and not (numeric > 0.0):
        raise ValueError(f"{path} must be {spec.range_hint}, got {value!r}")
    if spec.domain == "nonnegative" and not (numeric >= 0.0):
        raise ValueError(f"{path} must be {spec.range_hint}, got {value!r}")
    if spec.domain == "unit_interval" and not (0.0 <= numeric <= 1.0):
        raise ValueError(f"{path} must be {spec.range_hint}, got {value!r}")
    return numeric


def validate_loss_params(
    canonical_name: str,
    params: object,
    *,
    path: str = "optim.loss_params",
) -> dict[str, float]:
    specs = CANONICAL_LOSS_PARAMS[canonical_name]
    resolved = {spec.name: spec.default for spec in specs}
    if params is None:
        return resolved
    if not isinstance(params, Mapping):
        raise TypeError(f"{path} must be a mapping or None, got {type(params).__name__}")

    spec_by_name = {spec.name: spec for spec in specs}
    for key, raw_value in params.items():
        if not isinstance(key, str):
            raise ValueError(f"{path} keys must be strings, got {key!r}")
        if key in RESERVED_LOSS_PARAM_KEYS:
            raise ValueError(
                f"{path}.{key} is framework-managed (local mean vs DDP/runner normalization) "
                "and cannot be configured in loss_params."
            )
        spec = spec_by_name.get(key)
        if spec is None:
            allowed = ", ".join(spec_by_name) if spec_by_name else "(none)"
            raise ValueError(
                f"Unsupported parameter {path}.{key} for loss {canonical_name!r}; allowed parameters: {allowed}."
            )
        resolved[key] = validate_loss_param_value(spec, raw_value, path=f"{path}.{key}")
    return resolved
