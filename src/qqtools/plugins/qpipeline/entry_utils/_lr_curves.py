"""Pure learning-rate curve evaluation shared by OptimPlan and standalone schedulers."""

import math
from bisect import bisect_right
from collections.abc import Sequence
from typing import Literal

from ._curve_expr import check_non_negative_finite, compile_cached_expr, eval_expr_factor

CurveName = Literal["constant", "linear", "cosine", "one_minus_sqrt", "expr", "step", "multi_step"]

DISCRETE_CURVES: frozenset[str] = frozenset({"step", "multi_step"})
FORWARD_ONLY_CURVES: frozenset[str] = frozenset({"constant", "step", "multi_step"})

__all__ = [
    "CurveName",
    "DISCRETE_CURVES",
    "FORWARD_ONLY_CURVES",
    "compute_discrete_end_lr",
    "eval_curve_lr",
    "normalize_milestones",
    "require_positive_gamma",
]


def _require_positive_int(value: int | None, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def require_positive_gamma(gamma: float | None, path: str = "gamma") -> float:
    """Validate that ``gamma`` is a finite number strictly greater than zero."""
    if type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"{path} must be a finite number > 0, got {gamma!r}")
    return float(gamma)


def normalize_milestones(milestones: Sequence[int] | None, path: str = "milestones") -> tuple[int, ...]:
    """Validate and sort milestone step counts once at compilation or deserialization."""
    if not isinstance(milestones, (list, tuple)) or not milestones:
        raise ValueError(f"{path} must be a non-empty sequence of integers >= 1")
    for m in milestones:
        if type(m) is not int or m < 1:
            raise ValueError(f"{path} entries must be integers >= 1, got {m!r}")
    return tuple(sorted(milestones))


def compute_discrete_end_lr(
    curve: CurveName,
    start_lr: float,
    duration: int,
    *,
    step_size: int | None = None,
    milestones: tuple[int, ...] | None = None,
    gamma: float | None = None,
) -> float:
    """Compute the closed-form endpoint LR for a discrete curve leaf over ``duration`` updates."""
    if type(duration) is not int or duration < 0:
        raise ValueError(f"duration must be a non-negative integer, got {duration!r}")
    base = check_non_negative_finite(start_lr, "start_lr")
    g = require_positive_gamma(gamma)
    if curve == "step":
        size = _require_positive_int(step_size, "step_size")
        return check_non_negative_finite(base * (g ** (duration // size)), "step")
    if curve == "multi_step":
        if not milestones:
            raise ValueError("milestones must be a non-empty pre-validated tuple of positive integers")
        return check_non_negative_finite(base * (g ** bisect_right(milestones, duration)), "multi_step")
    raise ValueError(f"Expected discrete curve ('step' or 'multi_step'), got {curve!r}")


def eval_curve_lr(
    curve: CurveName,
    *,
    t: int,
    duration: int | None,
    start_lr: float,
    end_lr: float,
    anchor_lr: float,
    curve_expr: str | None = None,
    step_size: int | None = None,
    milestones: tuple[int, ...] | None = None,
    gamma: float | None = None,
    context: str = "",
) -> float:
    """Evaluate a declarative LR curve at local completed-update offset ``t`` (or open-ended when ``duration=None``)."""
    if duration is not None and t == duration:
        return end_lr
    if curve == "step":
        size = _require_positive_int(step_size, "step_size")
        g = require_positive_gamma(gamma)
        return check_non_negative_finite(start_lr * (g ** (t // size)), context or "step")
    if curve == "multi_step":
        if not milestones:
            raise ValueError("milestones must be a non-empty pre-validated tuple of positive integers")
        g = require_positive_gamma(gamma)
        return check_non_negative_finite(start_lr * (g ** bisect_right(milestones, t)), context or "multi_step")
    if t == 0 or curve == "constant":
        return start_lr
    if duration is None:
        raise ValueError(f"Curve {curve!r} requires a finite duration")
    if curve == "linear":
        return start_lr + (end_lr - start_lr) * (t / duration)
    if curve == "cosine":
        return end_lr + 0.5 * (start_lr - end_lr) * (1.0 + math.cos(math.pi * t / duration))
    if curve == "one_minus_sqrt":
        return end_lr + (start_lr - end_lr) * (1.0 - math.sqrt(t / duration))
    if curve == "expr":
        if not isinstance(curve_expr, str):
            raise ValueError("curve_expr must be a string when curve is 'expr'")
        u = t / duration
        tree, _, _, _ = compile_cached_expr(curve_expr)
        label = context or f"expr {curve_expr!r} t={t} duration={duration} u={u!r}"
        factor = eval_expr_factor(tree, u, label)
        return check_non_negative_finite(anchor_lr * factor, label)
    raise ValueError(f"Unsupported curve: {curve!r}")
