"""Task configuration interactive module: dataset, optional target, and dataloader settings."""

from __future__ import annotations

from prompt_toolkit import print_formatted_text, prompt

from ._validators import parse_bool, parse_int, parse_safe_yaml_str

DATALOADER_DEFAULTS = {
    "batch_size": 32,
    "eval_batch_size": None,
    "num_workers": 4,
    "pin_memory": True,
}

DEFAULT_DATASET_NAME = "custom"


def prompt_task_params() -> dict:
    """Interactive prompt for task parameters.

    Returns:
        Task config dict with required dataset, optional target, and dataloader parameters.
    """
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("[ Task Configuration ]")
    print_formatted_text("=" * 60)

    params: dict = {}

    # Dataset name (required non-empty string per TaskConfig & qconfig.md)
    while True:
        value = prompt(f"Dataset Name (required, default: {DEFAULT_DATASET_NAME}): ").strip()
        if not value:
            params["dataset"] = DEFAULT_DATASET_NAME
            break
        try:
            params["dataset"] = parse_safe_yaml_str(value)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid dataset: {exc}")

    # Optional dataset target label (free-form, independent of framework ScoreTarget)
    while True:
        target_val = prompt("Dataset Target Label (optional, press Enter to skip): ").strip()
        if not target_val or target_val.lower() == "none":
            break
        try:
            params["target"] = parse_safe_yaml_str(target_val)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid target: {exc}")

    # Data loading configuration
    print_formatted_text("\n[ DataLoader Configuration ]")
    dataloader: dict = {}

    # batch_size (required)
    while True:
        default_val = DATALOADER_DEFAULTS["batch_size"]
        value = prompt(f"  Batch Size (required, default: {default_val}): ").strip()
        if not value:
            dataloader["batch_size"] = default_val
            break
        try:
            dataloader["batch_size"] = parse_int(value, min_value=1)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid batch_size: {exc}")

    # eval_batch_size (optional)
    print_formatted_text(
        f"  💡 Tip: If not specified, eval_batch_size defaults to batch_size ({dataloader['batch_size']})"
    )
    while True:
        value = prompt("  Eval Batch Size (optional, press Enter to use batch_size): ").strip()
        if not value or value.lower() == "none":
            break
        try:
            dataloader["eval_batch_size"] = parse_int(value, min_value=1)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid eval_batch_size: {exc}")

    # num_workers
    while True:
        default_val = DATALOADER_DEFAULTS["num_workers"]
        value = prompt(f"  Num Workers (default: {default_val}): ").strip()
        if not value:
            dataloader["num_workers"] = default_val
            break
        try:
            dataloader["num_workers"] = parse_int(value, min_value=0)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid num_workers: {exc}")

    # pin_memory (boolean)
    while True:
        default_val = DATALOADER_DEFAULTS["pin_memory"]
        default_str = "yes" if default_val else "no"
        value = prompt(f"  Pin Memory (yes/no, default: {default_str}): ").strip()
        if not value:
            dataloader["pin_memory"] = default_val
            break
        try:
            dataloader["pin_memory"] = parse_bool(value)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ {exc}")

    params["dataloader"] = dataloader
    return params
