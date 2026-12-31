"""Global configuration interactive module: seed, log_dir, print_freq, ckp_file, init_file, render_type."""

from __future__ import annotations

import os

from prompt_toolkit import print_formatted_text, prompt
from prompt_toolkit.completion import WordCompleter

from ._validators import SEED_MAX, parse_bool, parse_enum, parse_int, parse_safe_yaml_str

GLOBAL_DEFAULTS = {
    "seed": 42,
    "log_dir": "./logs/experiment",
    "print_freq": 10,
    "ckp_file": None,
    "init_file": None,
    "render_type": "auto",
}

RENDER_TYPE_DESCRIPTIONS = {
    "auto": "Automatically choose based on environment (tqdm if available, otherwise plain text)",
    "plain": "Plain text output (no progress bar)",
    "tqdm": "Use tqdm library for progress bar display",
    "rich": "Use rich library for colored and styled output with progress bar (requires rich package)",
}


def prompt_global_params() -> dict:
    """Interactive prompt for global configuration parameters.

    Returns:
        Configuration dict containing seed, log_dir, print_freq, render_type,
        and optional ckp_file or init_file.
    """
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("[ Global Configuration ]")
    print_formatted_text("=" * 60)

    params: dict = {}

    # Seed (uint32 range required by NumPy/freeze_rand)
    while True:
        default_value = GLOBAL_DEFAULTS["seed"]
        value = prompt(f"Seed (0..{SEED_MAX}, default: {default_value}): ").strip()
        if not value:
            params["seed"] = default_value
            break
        try:
            params["seed"] = parse_int(value, min_value=0, max_value=SEED_MAX)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid seed: {exc}")

    # Log directory
    while True:
        default_value = GLOBAL_DEFAULTS["log_dir"]
        value = prompt(f"Log Directory (default: {default_value}): ").strip()
        if not value:
            params["log_dir"] = default_value
            break
        try:
            params["log_dir"] = parse_safe_yaml_str(value)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid log_dir: {exc}")

    # Print frequency
    while True:
        default_value = GLOBAL_DEFAULTS["print_freq"]
        value = prompt(f"Print Frequency (batches >= 1, default: {default_value}): ").strip()
        if not value:
            params["print_freq"] = default_value
            break
        try:
            params["print_freq"] = parse_int(value, min_value=1)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid print_freq: {exc}")

    # Checkpoint file (optional)
    while True:
        value = prompt("Checkpoint File (optional, press Enter to skip): ").strip()
        if not value or value.lower() == "none":
            break
        if os.path.isfile(value):
            params["ckp_file"] = value
            break
        print_formatted_text(f"⚠️  Warning: File '{value}' does not exist as a regular file. Continue anyway? (y/n)")
        try:
            if parse_bool(prompt("")):
                params["ckp_file"] = value
                break
        except ValueError:
            print_formatted_text("❌ Please enter 'y' or 'n'.")

    # Init file (optional; skipped when ckp_file is set because ckp_file takes priority)
    if "ckp_file" in params:
        print_formatted_text("⏭️  Skipping init_file because ckp_file takes precedence.")
    else:
        while True:
            value = prompt("Init File (optional, press Enter to skip): ").strip()
            if not value or value.lower() == "none":
                break
            if os.path.isfile(value):
                params["init_file"] = value
                break
            print_formatted_text(f"⚠️  Warning: File '{value}' does not exist as a regular file. Continue anyway? (y/n)")
            try:
                if parse_bool(prompt("")):
                    params["init_file"] = value
                    break
            except ValueError:
                print_formatted_text("❌ Please enter 'y' or 'n'.")

    # Render type
    print_formatted_text("\n📺 Render Type (controls log and progress bar display):")
    available_types = list(RENDER_TYPE_DESCRIPTIONS.keys())
    for rtype in available_types:
        print_formatted_text(f"  • {rtype}: {RENDER_TYPE_DESCRIPTIONS[rtype]}")

    render_completer = WordCompleter(available_types)
    while True:
        default_value = GLOBAL_DEFAULTS["render_type"]
        value = prompt(f"Render Type (default: {default_value}): ", completer=render_completer).strip()
        if not value:
            params["render_type"] = default_value
            break
        try:
            params["render_type"] = parse_enum(value, available_types)
            break
        except ValueError as exc:
            print_formatted_text(f"❌ Invalid render type. {exc}")

    return params


if __name__ == "__main__":
    import json

    config = prompt_global_params()
    print("\nFinal Configuration:")
    print(json.dumps(config, indent=2))
