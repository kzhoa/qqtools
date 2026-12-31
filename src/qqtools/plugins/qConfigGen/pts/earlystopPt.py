"""Early stopping configuration interactive module."""

from __future__ import annotations

from prompt_toolkit import print_formatted_text, prompt
from prompt_toolkit.completion import WordCompleter

from ._validators import SCORE_TARGET_CHOICES, parse_bool, parse_enum, parse_finite_float, parse_int

EARLY_STOP_DEFAULTS = {
    "target": "val_metric",
    "patience": 15,
    "mode": "min",
    "min_delta": 1.0e-6,
}


def prompt_early_stop() -> dict:
    """Interactive prompt for early stopping parameters.

    Returns:
        Early stopping config dict. Returns ``{"enabled": False}`` when disabled
        so runtime disables early stopping instead of falling back to enabled=True.
    """
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("[ Early Stopping Configuration ]")
    print_formatted_text("=" * 60)

    while True:
        raw = prompt("Do you want Early Stopping? (yes/no, default: yes): ").strip()
        if not raw:
            should_use_early_stop = True
            break
        try:
            should_use_early_stop = parse_bool(raw)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ {exc}")

    if not should_use_early_stop:
        print_formatted_text("⏭️  Early stopping disabled (emitting enabled: false).")
        return {"enabled": False}

    params: dict = {"enabled": True}

    # Monitor metric (must be a valid framework ScoreTarget)
    target_completer = WordCompleter(SCORE_TARGET_CHOICES)
    while True:
        default_val = EARLY_STOP_DEFAULTS["target"]
        value = prompt(
            f"  Monitor Metric [{'/'.join(SCORE_TARGET_CHOICES)}] (default: {default_val}): ",
            completer=target_completer,
        ).strip()
        if not value:
            params["target"] = default_val
            break
        try:
            params["target"] = parse_enum(value, SCORE_TARGET_CHOICES)
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid ScoreTarget. {exc}")

    # Optimization direction
    mode_completer = WordCompleter(["min", "max"])
    while True:
        default_val = EARLY_STOP_DEFAULTS["mode"]
        value = prompt(
            f"  Optimization Direction [min/max] (default: {default_val}): ",
            completer=mode_completer,
        ).strip()
        if not value:
            params["mode"] = default_val
            break
        try:
            params["mode"] = parse_enum(value, ("min", "max"))
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid mode. {exc}")

    # Patience
    while True:
        default_val = EARLY_STOP_DEFAULTS["patience"]
        value = prompt(f"  Patience (>= 1, default: {default_val}): ").strip()
        if not value:
            params["patience"] = default_val
            break
        try:
            params["patience"] = parse_int(value, min_value=1)
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid patience: {exc}")

    # Min delta
    while True:
        default_val = EARLY_STOP_DEFAULTS["min_delta"]
        value = prompt(f"  Min Delta (>= 0, default: {default_val}): ").strip()
        if not value:
            params["min_delta"] = default_val
            break
        try:
            params["min_delta"] = parse_finite_float(value, min_value=0.0)
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid min_delta: {exc}")

    # Lower bound (optional)
    while True:
        value = prompt("  Lower Bound (stop if metric < this, optional, press Enter to skip): ").strip()
        if not value or value.lower() == "none":
            break
        try:
            params["lower_bound"] = parse_finite_float(value)
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid lower_bound: {exc}")

    # Upper bound (optional)
    while True:
        value = prompt("  Upper Bound (stop if metric > this, optional, press Enter to skip): ").strip()
        if not value or value.lower() == "none":
            break
        try:
            upper_bound = parse_finite_float(value)
            if "lower_bound" in params and upper_bound <= params["lower_bound"]:
                print_formatted_text(f"  ❌ upper_bound must be > lower_bound ({params['lower_bound']}).")
                continue
            params["upper_bound"] = upper_bound
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid upper_bound: {exc}")

    return params
