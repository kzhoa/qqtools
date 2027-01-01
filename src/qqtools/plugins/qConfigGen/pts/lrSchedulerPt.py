"""Learning rate scheduler and warmup configuration interactive module."""

from __future__ import annotations

from prompt_toolkit import print_formatted_text, prompt
from prompt_toolkit.completion import WordCompleter

import qqtools as qt

from ..templates import TEMPLATE_OPTIM_PHASES
from ._validators import (
    SCORE_TARGET_CHOICES,
    parse_bool,
    parse_enum,
    parse_finite_float,
    parse_int,
    parse_safe_yaml_str,
    parse_step_value,
)

# Supported standard schedulers in qConfig specification
LR_SCHEDULER_PARAMS = {
    "constant": [],
    "linear": ["start_factor", "end_factor", "eta_min"],
    "cosine": ["T_max", "eta_min"],
    "one_minus_sqrt": ["eta_min"],
    "step": ["step_size", "gamma"],
    "plateau": ["mode", "factor", "patience", "threshold", "threshold_mode", "cooldown", "min_lr", "eps", "target"],
    "multi_step": ["milestones", "gamma"],
    "expr": ["expr", "T_max"],
}

# Interactive presets (note: omitted runtime plateau.min_lr defaults to 0)
LR_SCHEDULER_DEFAULTS = {
    "global": {
        "gamma": 0.1,
        "eta_min": 0.0,
        "min_lr": 1.0e-6,
        "factor": 0.8,
        "patience": 10,
        "threshold": 1.0e-4,
    },
    "constant": {},
    "linear": {
        "start_factor": 1.0,
        "end_factor": None,
        "eta_min": None,
    },
    "cosine": {},
    "one_minus_sqrt": {},
    "step": {
        "step_size": 30,
    },
    "plateau": {
        "mode": "min",
        "threshold_mode": "rel",
        "cooldown": 0,
        "eps": 1.0e-8,
        "target": "val_metric",
    },
    "multi_step": {
        "milestones": [30, 60, 90],
    },
    "expr": {
        "expr": "1 / sqrt(1 + 9 * u)",
    },
}

SCHEDULER_DESCRIPTIONS = {
    "constant": "Constant LR: keeps learning rate constant across the training budget",
    "linear": "Linear schedule: interpolates from start_factor * lr to end_factor * lr or eta_min",
    "cosine": "Cosine annealing: lr decays to eta_min over optional T_max (defaults to remaining budget)",
    "one_minus_sqrt": "One-minus-sqrt decay: lr decays by 1 - sqrt(t / T) down to eta_min",
    "step": "Step decay: lr multiplies by gamma every step_size steps",
    "plateau": "Reduce LR on plateau: lr multiplies by factor when metric plateaus for patience checks",
    "multi_step": "Multi-step decay: adjust lr at specified milestone steps",
    "expr": "Safe AST expression decay: lr multiplies by f(u) over u in [0, 1] (T_max defaults to remaining budget)",
}

WARMUP_DEFAULTS = {
    "warmup_steps": 0,
    "warmup_factor": 0.01,
}

PHASED_SUPPORTED_OPTIMIZERS = frozenset({"adamw", "adam", "sgd", "rmsprop", "hybrid_muon"})


def parse_scheduler_input(
    value: str,
    default_value,
    *,
    param_name: str | None = None,
    can_use_epoch_suffix: bool = False,
):
    """Parse and validate scheduler parameter input."""
    if param_name in ("T_max", "step_size"):
        return parse_step_value(value, can_be_zero=False, can_use_epoch_suffix=can_use_epoch_suffix)
    if param_name == "milestones":
        items = [item.strip() for item in value.split(",")]
        if not items or any(not item for item in items):
            raise ValueError("milestones must be a non-empty comma-separated list.")
        return [parse_step_value(item, can_be_zero=False, can_use_epoch_suffix=can_use_epoch_suffix) for item in items]
    if param_name == "gamma":
        return parse_finite_float(value, exclusive_min=0.0)
    if param_name == "factor":
        return parse_finite_float(value, exclusive_min=0.0, exclusive_max=1.0)
    if param_name in ("eta_min", "threshold", "min_lr", "eps", "start_factor", "end_factor"):
        return parse_finite_float(value, min_value=0.0)
    if param_name in ("patience", "cooldown"):
        return parse_int(value, min_value=0)
    if param_name == "mode":
        return parse_enum(value, ("min", "max"))
    if param_name == "threshold_mode":
        return parse_enum(value, ("rel", "abs"))
    if param_name == "target":
        return parse_enum(value, SCORE_TARGET_CHOICES)
    if param_name == "expr":
        text = parse_safe_yaml_str(value, should_reject_bare_number=True)
        if len(text) > 128:
            raise ValueError("expr must be <= 128 characters.")
        return text

    if default_value is None:
        return value.strip()
    if isinstance(default_value, bool):
        return parse_bool(value)
    if isinstance(default_value, (tuple, list)):
        items = [item.strip() for item in value.split(",")]
        if not items or any(not item for item in items):
            raise ValueError("Value must be a non-empty comma-separated list.")
        return [parse_step_value(item, can_be_zero=False, can_use_epoch_suffix=can_use_epoch_suffix) for item in items]
    if isinstance(default_value, float):
        return parse_finite_float(value)
    if isinstance(default_value, int):
        return parse_int(value)
    return value.strip()


def _prompt_schedule_mode(*, optimizer: str | None, can_use_phased: bool) -> str:
    choices = ("standard", "phased", "none") if can_use_phased else ("standard", "none")
    choice_label = "/".join(choices)
    completer = WordCompleter(choices)
    while True:
        raw = prompt(
            f"LR Schedule Mode [{choice_label}] (default: standard): ",
            completer=completer,
        ).strip()
        lowered = raw.lower()
        if not lowered or lowered in ("y", "yes", "standard"):
            return "standard"
        if lowered in ("n", "no", "none"):
            return "none"
        if lowered == "phased" and can_use_phased:
            if optimizer is not None and optimizer.lower() not in PHASED_SUPPORTED_OPTIMIZERS:
                print_formatted_text(
                    f"❌ Phased optimization does not support optimizer {optimizer!r}. Choose 'standard' or 'none'."
                )
                continue
            return "phased"
        print_formatted_text(f"❌ Invalid input. Choose from: {', '.join(choices)}.")


def prompt_lr_scheduler_params(
    *,
    optimizer: str | None = None,
    templates_out: list[str] | None = None,
) -> dict:
    """Interactive prompt for learning rate scheduler and warmup parameters.

    Args:
        optimizer: Optional root optimizer name for phased optimization checks.
        templates_out: Optional list owned by ``main.py`` collecting symbolic
            template IDs to render as commented YAML blocks.

    Returns:
        Configuration dict with ``scheduler``, ``scheduler_params``, and optional
        ``warmup_params`` (or empty dict when disabled / phased template selected).
    """
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("[ Learning Rate Scheduler Configuration ]")
    print_formatted_text("=" * 60)

    if optimizer is not None and optimizer.lower() == "schedule_free_adamw":
        print_formatted_text(
            "⏭️  Skipping external scheduler and warmup configuration for schedule_free_adamw "
            "(emitting scheduler: null; use optimizer_params.warmup_steps for internal warmup)."
        )
        return {"scheduler": None}

    schedule_mode = _prompt_schedule_mode(optimizer=optimizer, can_use_phased=templates_out is not None)
    if schedule_mode == "none":
        print_formatted_text("⏭️  Skipping scheduler configuration.")
        return {}
    if schedule_mode == "phased" and templates_out is not None:
        templates_out.append(TEMPLATE_OPTIM_PHASES)
        print_formatted_text(
            "  ✓ Phased optimization template selected (commented WSD DSL + optim.phases will be written under optim:)."
        )
        return {}

    # Select standard scheduler type
    available_schedulers = list(LR_SCHEDULER_PARAMS.keys())
    print_formatted_text(f"\nAvailable schedulers: {', '.join(available_schedulers)}")

    scheduler_completer = WordCompleter(available_schedulers)
    while True:
        scheduler = prompt("Scheduler Name (default: 'cosine'): ", completer=scheduler_completer).strip().lower()
        scheduler = scheduler or "cosine"
        if scheduler in LR_SCHEDULER_PARAMS:
            break
        print_formatted_text(f"❌ Error: '{scheduler}' is not supported.")

    desc = SCHEDULER_DESCRIPTIONS.get(scheduler, "")
    if desc:
        print_formatted_text(f"\n📖 {desc}")

    params: dict = {}

    # Declarative schedulers always step on optimizer_step; plateau always steps on valid_end
    if scheduler == "plateau":
        params["step_on"] = "valid_end"
        print_formatted_text("  ✓ step_on is fixed to valid_end for plateau scheduler.")
    else:
        params["step_on"] = "optimizer_step"
        print_formatted_text("  ✓ step_on is fixed to optimizer_step for declarative schedulers.")

    can_use_epoch_suffix = params["step_on"] == "optimizer_step"

    default_values = qt.qDict(LR_SCHEDULER_DEFAULTS["global"]).recursive_update(
        LR_SCHEDULER_DEFAULTS.get(scheduler, {})
    )

    for param_name in LR_SCHEDULER_PARAMS[scheduler]:
        if scheduler == "linear" and param_name == "eta_min" and "end_factor" in params:
            continue
        completer = None
        if param_name == "mode":
            completer = WordCompleter(["min", "max"])
        elif param_name == "threshold_mode":
            completer = WordCompleter(["rel", "abs"])
        elif param_name == "target":
            completer = WordCompleter(SCORE_TARGET_CHOICES)

        while True:
            default_value = default_values.get(param_name)
            prompt_msg = f"  {param_name}"
            if param_name == "T_max":
                prompt_msg += " (steps, e.g. '10epoch', or blank for remaining budget)"
            elif param_name in ("step_size", "milestones") and can_use_epoch_suffix:
                prompt_msg += f" (steps or e.g. '2epoch', default: {default_value})"
            elif param_name == "min_lr" and scheduler == "plateau":
                prompt_msg += f" (preset: {default_value}; omitted runtime default is 0)"
            elif param_name == "target":
                prompt_msg += f" [{'/'.join(SCORE_TARGET_CHOICES)}] (default: {default_value})"
            elif default_value is not None:
                prompt_msg += f" (default: {default_value})"
            else:
                prompt_msg += " (optional, blank to omit)"
            prompt_msg += ": "

            value = prompt(prompt_msg, completer=completer).strip()
            if not value:
                if default_value is not None:
                    params[param_name] = list(default_value) if isinstance(default_value, list) else default_value
                break

            try:
                params[param_name] = parse_scheduler_input(
                    value,
                    default_value,
                    param_name=param_name,
                    can_use_epoch_suffix=can_use_epoch_suffix,
                )
                break
            except (ValueError, SyntaxError) as exc:
                print_formatted_text(f"  ❌ Invalid input for {param_name}: {exc}")

    result: dict = {"scheduler": scheduler, "scheduler_params": params}

    # Warmup configuration
    print_formatted_text("\n[ Learning Rate Warmup Configuration ]")
    while True:
        raw = prompt("Do you want LR Warmup? (yes/no, default: yes): ").strip()
        if not raw:
            should_use_warmup = True
            break
        try:
            should_use_warmup = parse_bool(raw)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ {exc}")

    if should_use_warmup:
        warmup_params: dict = {}

        while True:
            default_val = WARMUP_DEFAULTS["warmup_steps"]
            value = prompt(
                f"  warmup_steps (integer >= 0 or e.g. '0.1epoch', default: {default_val}, 0=disable): "
            ).strip()
            if not value:
                warmup_params["warmup_steps"] = default_val
                break
            try:
                warmup_params["warmup_steps"] = parse_step_value(
                    value,
                    can_be_zero=True,
                    can_use_epoch_suffix=True,
                )
                break
            except ValueError as exc:
                print_formatted_text(f"  ❌ Invalid warmup_steps: {exc}")

        is_step_warmup_active = isinstance(warmup_params["warmup_steps"], str) or warmup_params["warmup_steps"] > 0
        if not is_step_warmup_active:
            print_formatted_text("  💡 Tip: warmup_steps > 0 will ignore warmup_epochs. Now using warmup_epochs.")
            while True:
                value = prompt("  warmup_epochs (integer >= 0, default: 0, 0=disable): ").strip()
                if not value:
                    warmup_params["warmup_epochs"] = 0
                    break
                try:
                    warmup_params["warmup_epochs"] = parse_int(value, min_value=0)
                    break
                except ValueError as exc:
                    print_formatted_text(f"  ❌ Invalid warmup_epochs: {exc}")
        else:
            print_formatted_text(f"  ✓ warmup_steps={warmup_params['warmup_steps']}, warmup_epochs will be ignored.")

        is_warmup_active = is_step_warmup_active or warmup_params.get("warmup_epochs", 0) > 0
        while True:
            default_val = WARMUP_DEFAULTS["warmup_factor"]
            value = prompt(f"  warmup_factor (default: {default_val}): ").strip()
            if not value:
                factor = default_val
            else:
                try:
                    factor = parse_finite_float(
                        value,
                        min_value=None if is_warmup_active else 0.0,
                        exclusive_min=0.0 if is_warmup_active else None,
                        max_value=1.0,
                    )
                except ValueError:
                    bound = "(0, 1]" if is_warmup_active else "[0, 1]"
                    print_formatted_text(f"  ❌ warmup_factor must be a finite number in {bound}.")
                    continue
            warmup_params["warmup_factor"] = factor
            break

        result["warmup_params"] = warmup_params

    return result
