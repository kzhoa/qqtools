"""Shared torch-free input validators for qConfigGen interactive prompts."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

SEED_MAX = 4294967295

SCORE_TARGET_CHOICES: tuple[str, ...] = (
    "train_metric",
    "val_metric",
    "test_metric",
    "ema_val_metric",
    "ema_test_metric",
)

STANDARD_EPOCH_SUFFIX_RE = re.compile(r"^(?:[1-9][0-9]*(?:\.[0-9]+)?|0\.0*[1-9][0-9]*)epoch$")

_TRUE_LITERALS = frozenset({"y", "yes", "true"})
_FALSE_LITERALS = frozenset({"n", "no", "false"})


def parse_int(raw: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    """Parse an integer string with optional inclusive bounds."""
    text = raw.strip()
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError("Must be an integer.") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"Must be >= {min_value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"Must be <= {max_value}.")
    return value


def parse_finite_float(
    raw: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    exclusive_min: float | None = None,
    exclusive_max: float | None = None,
) -> float:
    """Parse a finite floating-point string with optional inclusive/exclusive bounds."""
    text = raw.strip()
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError("Must be a finite float.") from exc
    if not math.isfinite(value):
        raise ValueError("Must be a finite float (nan/inf are not allowed).")
    if min_value is not None and value < min_value:
        raise ValueError(f"Must be >= {min_value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"Must be <= {max_value}.")
    if exclusive_min is not None and value <= exclusive_min:
        raise ValueError(f"Must be > {exclusive_min}.")
    if exclusive_max is not None and value >= exclusive_max:
        raise ValueError(f"Must be < {exclusive_max}.")
    return value


def parse_bool(raw: str) -> bool:
    """Parse an explicit boolean literal (y/yes/true or n/no/false)."""
    normalized = raw.strip().lower()
    if normalized in _TRUE_LITERALS:
        return True
    if normalized in _FALSE_LITERALS:
        return False
    raise ValueError("Must be 'yes'/'no' or 'true'/'false'.")


def parse_enum(raw: str, choices: Sequence[str], *, is_case_insensitive: bool = True) -> str:
    """Validate input against an allowed sequence of string choices."""
    text = raw.strip()
    if is_case_insensitive:
        lowered = text.lower()
        for choice in choices:
            if choice.lower() == lowered:
                return choice
    elif text in choices:
        return text
    raise ValueError(f"Choose from: {', '.join(choices)}.")


def parse_step_value(
    raw: str,
    *,
    can_be_zero: bool = False,
    can_use_epoch_suffix: bool = False,
) -> int | str:
    """Parse a step-count integer or positive lowercase epoch-suffix string."""
    text = raw.strip()
    if not text:
        raise ValueError("Value cannot be empty.")

    if "epoch" in text.lower():
        if not STANDARD_EPOCH_SUFFIX_RE.fullmatch(raw):
            raise ValueError(
                "Invalid epoch-suffix syntax. Use a positive lowercase string such as '0.5epoch' or '2epoch'."
            )
        if not can_use_epoch_suffix:
            raise ValueError("Epoch-suffix syntax is not allowed in this mode; provide an integer.")
        return text

    min_value = 0 if can_be_zero else 1
    return parse_int(text, min_value=min_value)


def parse_betas(raw: str) -> list[float]:
    """Parse a two-element comma-separated Adam/AdamW betas list with values in [0, 1)."""
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2 or any(not part for part in parts):
        raise ValueError("betas must contain exactly two comma-separated numbers (e.g. 0.9, 0.999).")
    return [parse_finite_float(part, min_value=0.0, exclusive_max=1.0) for part in parts]


def parse_schedule_free_betas(raw: str) -> list[float]:
    """Parse ScheduleFreeAdamW betas with 0 < beta1 < 1 (finite reciprocal) and 0 <= beta2 < 1."""
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2 or any(not part for part in parts):
        raise ValueError("betas must contain exactly two comma-separated numbers (e.g. 0.9, 0.999).")
    b1 = parse_finite_float(parts[0], exclusive_min=0.0, exclusive_max=1.0)
    try:
        inv_b1 = 1.0 / b1
    except OverflowError as exc:
        raise ValueError("betas[0] reciprocal must be finite.") from exc
    if not (math.isfinite(inv_b1) and math.isfinite(1.0 - inv_b1)):
        raise ValueError("betas[0] reciprocal must be finite.")
    b2 = parse_finite_float(parts[1], min_value=0.0, exclusive_max=1.0)
    return [b1, b2]


def parse_safe_yaml_str(raw: str, *, should_reject_bare_number: bool = False) -> str:
    """Validate a non-empty string that survives qt.load_yaml() without type coercion."""
    text = raw.strip()
    if not text:
        raise ValueError("Value cannot be empty.")
    if text in ("none", "None"):
        raise ValueError("'none'/'None' is converted to null by load_yaml(); choose a different string.")
    if should_reject_bare_number:
        try:
            float(text)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Bare numeric value {text!r} is auto-cast to float by load_yaml(); "
                f"parenthesize constants such as '({text})'."
            )
    elif "e" in text:
        try:
            float(text)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Scientific-notation string {text!r} is auto-cast to float by load_yaml(); "
                "choose a value that is not a bare scientific number."
            )
    return text
