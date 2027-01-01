"""Optimizer, loss function, and EMA configuration interactive module."""

from __future__ import annotations

from prompt_toolkit import print_formatted_text, prompt
from prompt_toolkit.completion import WordCompleter

import qqtools as qt
from qqtools.plugins.qpipeline._loss_catalog import LEAF_LOSS_NAMES, get_loss_param_specs, validate_loss_param_value

from ..templates import TEMPLATE_OPTIM_MULTI_HEAD_LOSS
from ._validators import parse_betas, parse_bool, parse_enum, parse_finite_float, parse_int, parse_schedule_free_betas

# Supported built-in leaf losses (derived from shared torch-free catalog)
LOSS_FUNCTIONS = list(LEAF_LOSS_NAMES)
MULTI_HEAD_CHOICE = "multi_head"

# Supported optimizers and parameters
OPTIMIZER_PARAMS = {
    "adamw": ["lr", "weight_decay", "betas", "eps", "amsgrad"],
    "adam": ["lr", "weight_decay", "betas", "eps", "amsgrad"],
    "sgd": ["lr", "momentum", "dampening", "weight_decay", "nesterov"],
    "rmsprop": ["lr", "alpha", "eps", "weight_decay", "momentum", "centered"],
    "hybrid_muon": [
        "lr",
        "weight_decay",
        "momentum",
        "nesterov",
        "ns_steps",
        "ns_dtype",
        "betas",
        "eps",
        "amsgrad",
        "adamw_lr_scale",
    ],
    "schedule_free_adamw": [
        "lr",
        "weight_decay",
        "betas",
        "eps",
        "warmup_steps",
        "r",
        "weight_lr_power",
    ],
}

HYBRID_MUON_NS_DTYPE_CHOICES = ("auto", "bfloat16", "float32")

# Interactive presets (note: omitted runtime weight_decay defaults to 0.0 per ADR-QPIPELINE-0008)
OPTIMIZER_DEFAULTS = {
    "global": {
        "lr": 1.0e-3,
        "weight_decay": 1.0e-4,
        "eps": 1.0e-8,
    },
    "adamw": {
        "betas": [0.9, 0.999],
        "amsgrad": False,
    },
    "adam": {
        "betas": [0.9, 0.999],
        "amsgrad": False,
    },
    "sgd": {
        "momentum": 0.9,
        "dampening": 0.0,
        "nesterov": False,
    },
    "rmsprop": {
        "alpha": 0.99,
        "momentum": 0.0,
        "centered": False,
    },
    "hybrid_muon": {
        "weight_decay": 0.0,
        "momentum": 0.95,
        "nesterov": True,
        "ns_steps": 5,
        "ns_dtype": "auto",
        "betas": [0.9, 0.999],
        "eps": 1.0e-8,
        "amsgrad": False,
        "adamw_lr_scale": 1.0,
    },
    "schedule_free_adamw": {
        "lr": 0.0025,
        "weight_decay": 0.0,
        "betas": [0.9, 0.999],
        "eps": 1.0e-8,
        "warmup_steps": 0,
        "r": 0.0,
        "weight_lr_power": 2.0,
    },
}

EMA_DEFAULTS = {
    "ema": False,
    "ema_decay": 0.99,
    "device": "cpu",
    "accum_dtype": None,
    "auto_offload": False,
}

EMA_DEVICE_CHOICES = ("cpu", "model")
EMA_ACCUM_DTYPE_CHOICES = ("none", "float32", "float64")


def parse_optimizer_input(
    value: str,
    default_value,
    *,
    param_name: str | None = None,
    optimizer_name: str | None = None,
):
    """Parse and validate optimizer parameter input."""
    if param_name == "lr":
        return parse_finite_float(value, min_value=1.0e-8)
    if param_name == "eps":
        return parse_finite_float(value, min_value=1.0e-10)
    if param_name == "momentum" and optimizer_name == "hybrid_muon":
        return parse_finite_float(value, min_value=0.0, exclusive_max=1.0)
    if param_name in ("weight_decay", "momentum", "dampening", "alpha"):
        return parse_finite_float(value, min_value=0.0)
    if param_name == "ns_steps":
        return parse_int(value, min_value=1)
    if param_name == "ns_dtype":
        return parse_enum(value, HYBRID_MUON_NS_DTYPE_CHOICES)
    if param_name == "adamw_lr_scale":
        return parse_finite_float(value, exclusive_min=0.0)
    if param_name == "warmup_steps":
        return parse_int(value, min_value=0)
    if param_name in ("r", "weight_lr_power"):
        return parse_finite_float(value, min_value=0.0)
    if param_name == "betas":
        if optimizer_name == "schedule_free_adamw":
            return parse_schedule_free_betas(value)
        return parse_betas(value)
    if param_name in ("amsgrad", "nesterov", "centered"):
        return parse_bool(value)

    if default_value is None:
        return value.strip()
    if isinstance(default_value, bool):
        return parse_bool(value)
    if isinstance(default_value, (tuple, list)):
        return parse_betas(value)
    if isinstance(default_value, float):
        return parse_finite_float(value)
    if isinstance(default_value, int):
        return parse_int(value)
    return value.strip()


def _prompt_leaf_loss_hyperparams(loss_name: str, *, indent: str = "  ") -> dict[str, float]:
    """Prompt hyperparameters for a parameterized built-in loss, always returning explicit values."""
    specs = get_loss_param_specs(loss_name)
    if not specs:
        return {}

    params: dict[str, float] = {}
    for spec in specs:
        while True:
            raw = prompt(f"{indent}{spec.name} (default: {spec.default}, range: {spec.range_hint}): ").strip()
            if not raw:
                params[spec.name] = spec.default
                break
            try:
                parsed = parse_finite_float(raw)
                params[spec.name] = validate_loss_param_value(spec, parsed, path=spec.name)
                break
            except ValueError as exc:
                print_formatted_text(f"{indent}❌ Invalid input: {exc}. Try again.")
    return params


def prompt_loss_params(*, templates_out: list[str] | None = None) -> dict:
    """Interactive prompt for loss function configuration.

    Selects a built-in leaf loss (or wizard-only ``multi_head`` when
    ``templates_out`` is provided) and, for parameterized leaf losses, prompts
    for each hyperparameter with explicit defaults.

    Args:
        templates_out: Optional list owned by ``main.py`` collecting symbolic
            template IDs to render as inline YAML guidance comments.

    Returns:
        Loss configuration dict containing ``loss`` and optional ``loss_params``.
    """
    print_formatted_text("\n[ Loss Function Configuration ]")
    choices = list(LOSS_FUNCTIONS)
    if templates_out is not None:
        choices.append(MULTI_HEAD_CHOICE)
        print_formatted_text(
            f"Available losses: {', '.join(LOSS_FUNCTIONS)} (or '{MULTI_HEAD_CHOICE}' for a 2-head dict scaffold)"
        )
    else:
        print_formatted_text(f"Available losses: {', '.join(LOSS_FUNCTIONS)}")

    loss_completer = WordCompleter(choices)
    while True:
        loss = prompt("Loss Function (default: mse): ", completer=loss_completer).strip().lower()
        loss = loss or "mse"
        if loss in choices:
            break
        print_formatted_text(f"❌ Error: '{loss}' is not supported.")

    if loss == MULTI_HEAD_CHOICE and templates_out is not None:
        templates_out.append(TEMPLATE_OPTIM_MULTI_HEAD_LOSS)
        print_formatted_text(
            "  ✓ Using standard 2-head dict scaffold (loss1: mae, loss2: mse) with inline guidance comments."
        )
        return {"loss": {"loss1": "mae", "loss2": "mse"}}

    result: dict = {"loss": loss}
    single_params = _prompt_leaf_loss_hyperparams(loss, indent="  ")
    if single_params:
        result["loss_params"] = single_params

    return result


def prompt_optimizer_params() -> dict:
    """Interactive prompt for optimizer configuration.

    Returns:
        Optimizer configuration dict containing ``optimizer`` and ``optimizer_params``.
    """
    print_formatted_text("\n[ Optimizer Configuration ]")
    available_optimizers = list(OPTIMIZER_PARAMS.keys())
    print_formatted_text(f"Available optimizers: {', '.join(available_optimizers)}")

    optimizer_completer = WordCompleter(available_optimizers)
    while True:
        optimizer = prompt("Optimizer Name (default: adamw): ", completer=optimizer_completer).strip().lower()
        optimizer = optimizer or "adamw"
        if optimizer in OPTIMIZER_PARAMS:
            break
        print_formatted_text(f"❌ Error: '{optimizer}' is not supported.")

    default_values = qt.qDict(OPTIMIZER_DEFAULTS["global"]).recursive_update(OPTIMIZER_DEFAULTS.get(optimizer, {}))

    if optimizer == "hybrid_muon":
        print_formatted_text(
            "  📖 HybridMuon routes eligible 2D matrices (>= 8 on both axes, excluding Embedding/Norm/no_muon) "
            "to Muon and remaining parameters to AdamW."
        )
        print_formatted_text(
            "  📖 adamw_lr_scale = desired_aux_lr / master_lr (e.g., master lr 0.001 -> 0.005 with "
            "adamw_lr_scale=0.2 keeps auxiliary AdamW LR at 0.001; note this also scales auxiliary weight decay)."
        )
    elif optimizer == "schedule_free_adamw":
        print_formatted_text(
            "  📖 ScheduleFreeAdamW trains at y_t and evaluates/checkpoints at averaged weights x_t without an "
            "external LR scheduler, phases, or EMA; configure internal warmup via warmup_steps."
        )

    params: dict = {}
    for param_name in OPTIMIZER_PARAMS[optimizer]:
        completer = WordCompleter(HYBRID_MUON_NS_DTYPE_CHOICES) if param_name == "ns_dtype" else None
        while True:
            default_value = default_values.get(param_name)
            prompt_msg = f"  {param_name}"
            if param_name == "weight_decay":
                prompt_msg += f" (preset: {default_value}; omitted runtime default is 0.0)"
            elif param_name == "ns_dtype":
                prompt_msg += f" [{'/'.join(HYBRID_MUON_NS_DTYPE_CHOICES)}] (default: {default_value})"
            elif param_name == "adamw_lr_scale":
                prompt_msg += f" (desired_aux_lr / master_lr, default: {default_value})"
            elif default_value is not None:
                prompt_msg += f" (default: {default_value})"
            prompt_msg += ": "

            value = prompt(prompt_msg, completer=completer).strip()
            if not value and default_value is not None:
                parsed = list(default_value) if isinstance(default_value, (list, tuple)) else default_value
            else:
                try:
                    parsed = parse_optimizer_input(
                        value,
                        default_value,
                        param_name=param_name,
                        optimizer_name=optimizer,
                    )
                except (ValueError, SyntaxError) as exc:
                    print_formatted_text(f"  ❌ Invalid input for {param_name}: {exc}")
                    continue

            if (
                optimizer == "sgd"
                and param_name == "nesterov"
                and parsed is True
                and (params.get("momentum", 0.0) <= 0.0 or params.get("dampening", 0.0) != 0.0)
            ):
                print_formatted_text("  ❌ SGD nesterov=True requires momentum > 0 and dampening == 0.")
                continue
            if (
                optimizer == "hybrid_muon"
                and param_name == "nesterov"
                and parsed is True
                and params.get("momentum", 0.0) <= 0.0
            ):
                print_formatted_text("  ❌ HybridMuon nesterov=True requires momentum > 0.")
                continue

            params[param_name] = parsed
            break

    return {"optimizer": optimizer, "optimizer_params": params}


def prompt_ema_params() -> dict:
    """Interactive prompt for EMA configuration.

    Returns:
        EMA configuration dict when enabled, or empty dict when disabled.
    """
    print_formatted_text("\n[ EMA (Exponential Moving Average) Configuration ]")

    while True:
        raw = prompt("Do you want EMA? (yes/no, default: no): ").strip()
        if not raw:
            should_use_ema = False
            break
        try:
            should_use_ema = parse_bool(raw)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ {exc}")

    if not should_use_ema:
        print_formatted_text("⏭️  Skipping EMA configuration.")
        return {}

    print_formatted_text("  📖 EMA Decay: Coefficient for exponential moving average (higher = slower change)")

    while True:
        default_val = EMA_DEFAULTS["ema_decay"]
        value = prompt(f"  EMA Decay (default: {default_val}, range: (0, 1)): ").strip()
        if not value:
            ema_decay = default_val
            break
        try:
            ema_decay = parse_finite_float(value, exclusive_min=0.0, exclusive_max=1.0)
            break
        except ValueError:
            print_formatted_text("  ❌ EMA decay must be a finite number in (0, 1).")

    device_completer = WordCompleter(EMA_DEVICE_CHOICES)
    while True:
        default_val = EMA_DEFAULTS["device"]
        value = prompt(
            f"  EMA Device [cpu/model] (default: {default_val}): ",
            completer=device_completer,
        ).strip()
        if not value:
            device = default_val
            break
        try:
            device = parse_enum(value, EMA_DEVICE_CHOICES)
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid EMA device. {exc}")

    accum_completer = WordCompleter(EMA_ACCUM_DTYPE_CHOICES)
    while True:
        value = prompt(
            "  EMA Accumulator Dtype [none/float32/float64] (default: none): ",
            completer=accum_completer,
        ).strip()
        if not value:
            accum_dtype = None
            break
        try:
            selected = parse_enum(value, EMA_ACCUM_DTYPE_CHOICES)
            accum_dtype = None if selected == "none" else selected
            break
        except ValueError as exc:
            print_formatted_text(f"  ❌ Invalid accum_dtype. {exc}")

    if device == "model":
        auto_offload = False
        print_formatted_text("  ✓ auto_offload is fixed to false when device='model' (mutually exclusive).")
    else:
        while True:
            default_val = EMA_DEFAULTS["auto_offload"]
            default_text = "yes" if default_val else "no"
            value = prompt(
                f"  Back up weights to CPU and evaluate EMA in place? (yes/no, default: {default_text}): "
            ).strip()
            if not value:
                auto_offload = default_val
                break
            try:
                auto_offload = parse_bool(value)
                break
            except ValueError as exc:
                print_formatted_text(f"  ❌ {exc}")

    return {
        "ema": True,
        "ema_decay": ema_decay,
        "device": device,
        "accum_dtype": accum_dtype,
        "auto_offload": auto_offload,
    }
