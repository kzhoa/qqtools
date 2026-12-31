"""Training runner configuration interactive module."""

from __future__ import annotations

from pathlib import Path

from prompt_toolkit import print_formatted_text, prompt
from prompt_toolkit.completion import WordCompleter

from ._validators import SCORE_TARGET_CHOICES, parse_bool, parse_enum, parse_finite_float, parse_int, parse_step_value
from .earlystopPt import prompt_early_stop

RUN_MODE_DEFAULTS = {
    "epoch": {
        "run_mode": "epoch",
        "max_epochs": 1000,
        "eval_interval": 1,
        "clip_grad": None,
    },
    "step": {
        "run_mode": "step",
        "max_steps": 1000000,
        "eval_interval": 2000,
        "clip_grad": None,
    },
}


def _validate_fork_paths(ckp_file: str, log_dir: str | None) -> str | None:
    """Return an error message if fork prerequisites are violated, else None."""
    ckp_path = Path(ckp_file)
    if not ckp_path.is_file():
        return f"Fork requires ckp_file to be an existing regular file, got {ckp_file!r}."
    if log_dir:
        if ckp_path.resolve().parent == Path(log_dir).resolve():
            return "Fork requires log_dir to be a different directory from the parent checkpoint's directory."
    return None


def _prompt_checkpoint_section(early_stop_config: dict) -> dict | None:
    """Prompt checkpoint retention and optional custom best-checkpoint monitoring."""
    while True:
        raw = prompt("\nKeep only latest regular checkpoint (deletes old ones)? [y/n] (default: y): ").strip()
        if not raw:
            is_regular_latest_only = True
            break
        try:
            is_regular_latest_only = parse_bool(raw)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ {exc}")

    while True:
        raw = prompt("Customize best-checkpoint metric separately from early_stop? [y/n] (default: n): ").strip()
        if not raw:
            should_customize = False
            break
        try:
            should_customize = parse_bool(raw)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ {exc}")

    if should_customize:
        target_completer = WordCompleter(SCORE_TARGET_CHOICES)
        while True:
            raw = prompt(
                f"  Best Checkpoint Target [{'/'.join(SCORE_TARGET_CHOICES)}] (default: val_metric): ",
                completer=target_completer,
            ).strip()
            if not raw:
                target = "val_metric"
                break
            try:
                target = parse_enum(raw, SCORE_TARGET_CHOICES)
                break
            except ValueError as exc:
                print_formatted_text(f"  ❌ Invalid ScoreTarget. {exc}")

        mode_completer = WordCompleter(["min", "max"])
        while True:
            raw = prompt("  Best Checkpoint Mode [min/max] (default: min): ", completer=mode_completer).strip()
            if not raw:
                mode = "min"
                break
            try:
                mode = parse_enum(raw, ("min", "max"))
                break
            except ValueError as exc:
                print_formatted_text(f"  ❌ Invalid mode. {exc}")

        while True:
            raw = prompt("  Best Checkpoint Min Delta (>= 0, default: 0.0): ").strip()
            if not raw:
                min_delta = 0.0
                break
            try:
                min_delta = parse_finite_float(raw, min_value=0.0)
                break
            except ValueError as exc:
                print_formatted_text(f"  ❌ Invalid min_delta: {exc}")

        return {
            "target": target,
            "mode": mode,
            "min_delta": min_delta,
            "regular_latest_only": is_regular_latest_only,
        }

    # If default regular_latest_only=True and not customizing, omit `checkpoint` so runner.py inherits early_stop.
    if is_regular_latest_only:
        return None

    # When emitting checkpoint solely for regular_latest_only=False, populate inherited fields explicitly so
    # runner.py (which only inherits when checkpoint is empty/absent) stays aligned with early_stop.
    is_early_stop_enabled = bool(early_stop_config.get("enabled", True))
    if is_early_stop_enabled:
        inherited_target = early_stop_config.get("target", "val_metric")
        inherited_mode = early_stop_config.get("mode", "min")
        inherited_min_delta = early_stop_config.get("min_delta", 0.0)
    else:
        inherited_target = "val_metric"
        inherited_mode = "min"
        inherited_min_delta = 0.0

    return {
        "target": inherited_target,
        "mode": inherited_mode,
        "min_delta": inherited_min_delta,
        "regular_latest_only": False,
    }


def prompt_runner_params(*, ckp_file: str | None = None, log_dir: str | None = None) -> dict:
    """Interactive prompt for training runner parameters.

    Args:
        ckp_file: Optional checkpoint file path from global prompts; enables
            ``resume_mode`` selection when provided.
        log_dir: Optional log directory from global prompts used to validate
            ``resume_mode='fork'`` directory separation.

    Returns:
        Runner configuration dict.
    """
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("[ Training Runner Configuration ]")
    print_formatted_text("=" * 60)

    params: dict = {}
    params["ddp_eval_dedup"] = True

    # Optional resume_mode (only meaningful when ckp_file is set)
    if ckp_file:
        resume_completer = WordCompleter(["resume", "fork"])
        while True:
            raw = prompt(
                "Resume Mode [resume/fork] (default: resume): ",
                completer=resume_completer,
            ).strip()
            if not raw:
                resume_mode = "resume"
                break
            try:
                resume_mode = parse_enum(raw, ("resume", "fork"))
            except ValueError as exc:
                print_formatted_text(f"❌ Invalid resume_mode. {exc}")
                continue
            if resume_mode == "fork":
                error_msg = _validate_fork_paths(ckp_file, log_dir)
                if error_msg is not None:
                    print_formatted_text(f"❌ {error_msg} Choose 'resume' or fix paths in YAML.")
                    continue
                params["resume_mode"] = "fork"
            break

    # Step 1: Select run mode
    mode_completer = WordCompleter(["epoch", "step"])
    while True:
        raw = prompt("Run Mode [epoch/step] (default: epoch): ", completer=mode_completer).strip()
        if not raw:
            params["run_mode"] = "epoch"
            break
        try:
            params["run_mode"] = parse_enum(raw, ("epoch", "step"))
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid run_mode. {exc}")

    # Step 2: Training boundaries & eval_interval
    if params["run_mode"] == "epoch":
        print_formatted_text("\n📍 Epoch Mode: Training stops after max_epochs OR early stopping")
        print_formatted_text("  💡 max_steps is omitted here because epoch mode ignores it.")

        while True:
            default_val = RUN_MODE_DEFAULTS["epoch"]["max_epochs"]
            value = prompt(f"  Max Epochs (required, default: {default_val}): ").strip()
            if not value:
                params["max_epochs"] = default_val
                break
            try:
                params["max_epochs"] = parse_int(value, min_value=1)
                break
            except ValueError as exc:
                print_formatted_text(f"❌ Invalid max_epochs: {exc}")

        print_formatted_text("  💡 Tip: eval_interval will be counted in EPOCHS")
        while True:
            default_val = RUN_MODE_DEFAULTS["epoch"]["eval_interval"]
            value = prompt(f"  Eval Interval (epochs, default: {default_val}): ").strip()
            if not value:
                params["eval_interval"] = default_val
                break
            try:
                params["eval_interval"] = parse_step_value(value, can_be_zero=False, can_use_epoch_suffix=False)
                break
            except ValueError as exc:
                print_formatted_text(f"❌ Invalid eval_interval: {exc}")

    else:  # step mode
        print_formatted_text(
            "\n📍 Step Mode: Training requires at least one of max_steps or max_epochs, plus early stopping"
        )
        print_formatted_text(
            "  💡 Leave max_steps empty only if you provide max_epochs and want the runner to infer it."
        )

        while True:
            value = prompt("  Max Steps (optional, press Enter to infer from max_epochs if provided): ").strip()
            if not value:
                break
            try:
                params["max_steps"] = parse_int(value, min_value=1)
                break
            except ValueError as exc:
                print_formatted_text(f"❌ Invalid max_steps: {exc}")

        while True:
            value = prompt(
                "  Max Epochs (optional if max_steps is set; otherwise required for inference, press Enter to skip): "
            ).strip()
            if not value or value.lower() == "none":
                break
            try:
                params["max_epochs"] = parse_int(value, min_value=1)
                break
            except ValueError as exc:
                print_formatted_text(f"❌ Invalid max_epochs: {exc}")

        if "max_steps" not in params and "max_epochs" not in params:
            default_val = RUN_MODE_DEFAULTS["step"]["max_steps"]
            params["max_steps"] = default_val
            print_formatted_text(
                f"  💡 Neither max_steps nor max_epochs was provided; defaulting max_steps to {default_val}."
            )

        print_formatted_text("  💡 Tip: eval_interval counts optimizer STEPS (or epoch suffix, e.g. '0.5epoch')")
        while True:
            default_val = RUN_MODE_DEFAULTS["step"]["eval_interval"]
            value = prompt(f"  Eval Interval (steps or e.g. '0.5epoch', default: {default_val}): ").strip()
            if not value:
                params["eval_interval"] = default_val
                break
            try:
                params["eval_interval"] = parse_step_value(value, can_be_zero=False, can_use_epoch_suffix=True)
                break
            except ValueError as exc:
                print_formatted_text(f"❌ Invalid eval_interval: {exc}")

    # Step 3: clip_grad (optional, strictly >= 0.1)
    while True:
        value = prompt("\nClip Grad Norm (>= 0.1, optional, press Enter to skip): ").strip()
        if not value or value.lower() == "none":
            break
        try:
            params["clip_grad"] = parse_finite_float(value, min_value=0.1)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid clip_grad: {exc}")

    # Step 4: accum_grad (optional)
    print_formatted_text("  💡 Tip: accum_grad controls gradient accumulation in micro-batches.")
    print_formatted_text("     Leave empty or None to disable accumulation.")
    while True:
        value = prompt("Accumulated Micro-Batches (>= 1, optional, press Enter to skip): ").strip()
        if not value or value.lower() == "none":
            break
        try:
            params["accum_grad"] = parse_int(value, min_value=1)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid accum_grad: {exc}")

    # Step 5: save_interval (optional, run_mode-aware)
    can_use_interval_suffix = params["run_mode"] == "step"
    if can_use_interval_suffix:
        save_interval_prompt = (
            "Save Interval in Optimizer Steps or e.g. '1epoch' (optional, press Enter to follow eval_interval): "
        )
    else:
        save_interval_prompt = "Save Interval in Epochs (optional, press Enter to follow eval_interval): "
    while True:
        value = prompt(save_interval_prompt).strip()
        if not value or value.lower() == "none":
            break
        try:
            params["save_interval"] = parse_step_value(
                value,
                can_be_zero=False,
                can_use_epoch_suffix=can_use_interval_suffix,
            )
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid save_interval: {exc}")

    # Step 6: Completion actions
    params["completion"] = {"eval": False, "save": False}
    for action_name, action_key in (("evaluation", "eval"), ("regular checkpoint", "save")):
        while True:
            raw = prompt(f"Run {action_name} at successful training completion? [y/n] (default: n): ").strip()
            if not raw:
                break
            try:
                params["completion"][action_key] = parse_bool(raw)
                break
            except ValueError as exc:
                print_formatted_text(f"❌ {exc}")

    # Step 7: Early stopping configuration (always emitted so enabled: false is explicit)
    early_stop_config = prompt_early_stop()
    params["early_stop"] = early_stop_config

    # Step 8: Checkpoint retention & optional custom best-checkpoint monitoring
    checkpoint_config = _prompt_checkpoint_section(early_stop_config)
    if checkpoint_config is not None:
        params["checkpoint"] = checkpoint_config

    return params
