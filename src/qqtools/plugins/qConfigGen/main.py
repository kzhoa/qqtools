"""
qConfigGen - Interactive qConfig configuration generation tool

Complete workflow:
1. Global configuration (seed, log_dir, print_freq, ckp_file, init_file, render_type)
2. Task configuration (dataset, optional target, data loading)
3. Optim configuration (loss, optimizer, scheduler/phased template, warmup, ema)
4. Model configuration (model parameters, completely free-form)
5. Runner configuration (resume_mode, run_mode, training boundary, early stopping, checkpoint)
6. Save as YAML file
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml
from prompt_toolkit import print_formatted_text, prompt
from rich import pretty

import qqtools as qt

from .pts import (
    prompt_ema_params,
    prompt_global_params,
    prompt_loss_params,
    prompt_lr_scheduler_params,
    prompt_model_params,
    prompt_optimizer_params,
    prompt_runner_params,
    prompt_task_params,
)
from .templates import HEADER_BASE_COMMENT, build_section_comments

RUNNER_CHECKPOINT_KEYS = {"regular_latest_only"}
_DEFAULT_SECTION_ORDER = ("task", "optim", "model", "runner")


def dump_yaml_with_gaps(
    config: dict,
    path: str,
    order: list[str] | None = None,
    gap_lines: int = 1,
    *,
    header_comment: str | None = None,
    section_comments: dict[str, str] | None = None,
) -> None:
    """Dump ``config`` to ``path``, inserting ``gap_lines`` blank lines between sections.

    Args:
        config: Configuration mapping to serialize.
        path: Output file path.
        order: Optional explicit key ordering. When ``None``, scalar top-level
            fields are grouped first followed by ``task``, ``optim``, ``model``,
            and ``runner``.
        gap_lines: Number of blank lines between top-level blocks (>= 0).
        header_comment: Optional comment block placed at the top of the file.
        section_comments: Optional mapping of top-level section key to an
            indented comment block appended inside that section.
    """
    if gap_lines < 0:
        raise ValueError(f"gap_lines must be >= 0, got {gap_lines}")

    comments = section_comments or {}
    special_set = set(_DEFAULT_SECTION_ORDER)

    if order is None:
        effective_order = [k for k in config if k not in special_set] + [
            k for k in _DEFAULT_SECTION_ORDER if k in config
        ]
    else:
        seen_keys: set[str] = set()
        effective_order = []
        for key in (*order, *config.keys()):
            if key in config and key not in seen_keys:
                seen_keys.add(key)
                effective_order.append(key)

    parts: list[str] = []
    pending_top: dict = {}

    def _flush_top() -> None:
        if pending_top:
            parts.append(yaml.safe_dump(pending_top, sort_keys=False, allow_unicode=True).rstrip())
            pending_top.clear()

    for key in effective_order:
        if key in special_set or key in comments:
            _flush_top()
            dumped = yaml.safe_dump({key: config[key]}, sort_keys=False, allow_unicode=True).rstrip()
            comment = comments.get(key)
            if comment:
                dumped = f"{dumped}\n{comment.rstrip()}"
            parts.append(dumped)
        else:
            pending_top[key] = config[key]
    _flush_top()

    joiner = "\n" * (gap_lines + 1)
    body = joiner.join(parts)
    if header_comment:
        header = header_comment.rstrip()
        body = f"{header}\n{body}" if body else header
    if body:
        body += "\n"

    with open(path, "w", encoding="utf-8") as f:
        f.write(body)


def prompt_save_location():
    """Prompt user for save location and filename."""
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("[ Save Configuration ]")
    print_formatted_text("=" * 60)

    cwd = os.path.abspath(os.getcwd())

    while True:
        save_dir = prompt(f"Save Directory (default: {cwd}): ").strip()
        if not save_dir:
            save_dir = cwd
        if os.path.isdir(save_dir):
            break
        print_formatted_text(f"❌ Directory does not exist: {save_dir}. Try again.")

    while True:
        file_name = prompt("File Name (default: config.yaml): ").strip()
        if not file_name:
            file_name = "config.yaml"
        if not file_name.endswith((".yaml", ".yml")):
            file_name += ".yaml"
        break

    return save_dir, file_name


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qcgen",
        description="Interactive wizard to generate a qConfig YAML configuration file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Destination YAML file path (skips the interactive save-location prompt).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Main interactive workflow."""
    args = _build_arg_parser().parse_args([] if argv is None else argv)
    pretty.install()

    try:
        return _run_interactive(output_path=args.output)
    except (KeyboardInterrupt, EOFError):
        print("\nAborted.", file=sys.stderr)
        return 130


def _run_interactive(*, output_path: str | None = None) -> int:
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("✨ Welcome to qConfigGen - qConfig Configuration Generator ✨")
    print_formatted_text("=" * 60)
    print_formatted_text("This tool will guide you through creating a complete YAML config file.\n")

    config: dict = {}
    requested_templates: list[str] = []

    # Step 1: Global configuration
    print_formatted_text("\n📌 Step 1/6: Global Configuration")
    global_params = prompt_global_params()
    config.update(global_params)

    # Step 2: Task configuration
    print_formatted_text("\n📌 Step 2/6: Task Configuration")
    task_config = prompt_task_params()
    config["task"] = task_config

    # Step 3: Optimizer configuration
    print_formatted_text("\n📌 Step 3/6: Optimizer Configuration")

    loss_config = prompt_loss_params(templates_out=requested_templates)
    optim_config = prompt_optimizer_params()
    selected_optimizer = optim_config.get("optimizer")
    scheduler_config = prompt_lr_scheduler_params(
        optimizer=selected_optimizer,
        templates_out=requested_templates,
    )
    if isinstance(selected_optimizer, str) and selected_optimizer.lower() == "schedule_free_adamw":
        print_formatted_text(
            "\n⏭️  Skipping EMA configuration for schedule_free_adamw (emitting ema_params: {ema: false})."
        )
        ema_config = {"ema": False}
    else:
        ema_config = prompt_ema_params()

    optim_dict = qt.qDict(loss_config).recursive_update(optim_config).recursive_update(scheduler_config)
    if ema_config:
        optim_dict = optim_dict.recursive_update({"ema_params": ema_config})

    config["optim"] = optim_dict.to_dict()

    # Step 4: Model configuration
    print_formatted_text("\n📌 Step 4/6: Model Configuration")
    model_config = prompt_model_params()
    if model_config:
        config["model"] = model_config

    # Step 5: Training runner configuration
    print_formatted_text("\n📌 Step 5/6: Training Runner Configuration")
    runner_config = prompt_runner_params(
        ckp_file=global_params.get("ckp_file"),
        log_dir=global_params.get("log_dir"),
    )
    runner_checkpoint_config = {
        key: runner_config.pop(key) for key in list(runner_config.keys()) if key in RUNNER_CHECKPOINT_KEYS
    }
    if runner_checkpoint_config:
        checkpoint_config = dict(runner_config.get("checkpoint") or {})
        checkpoint_config.update(runner_checkpoint_config)
        runner_config["checkpoint"] = checkpoint_config
    config["runner"] = runner_config

    # Step 6: Save configuration
    if output_path is not None:
        file_path = output_path
        parent_dir = os.path.dirname(file_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
    else:
        print_formatted_text("\n📌 Step 6/6: Save Configuration")
        save_dir, file_name = prompt_save_location()
        file_path = os.path.join(save_dir, file_name)

    section_comments = build_section_comments(requested_templates)
    dump_yaml_with_gaps(
        config,
        file_path,
        order=None,
        gap_lines=1,
        header_comment=HEADER_BASE_COMMENT,
        section_comments=section_comments,
    )

    # Display summary
    print_formatted_text("\n" + "=" * 60)
    print_formatted_text("✅ Configuration saved successfully!")
    print_formatted_text("=" * 60)
    print_formatted_text(f"\n📂 File: {file_path}")
    print_formatted_text("\n📋 Configuration Summary:")
    print_formatted_text(f"  - Seed: {config.get('seed', 'N/A')}")
    print_formatted_text(f"  - Log Dir: {config.get('log_dir', 'N/A')}")
    print_formatted_text(f"  - Render Type: {config.get('render_type', 'N/A')}")
    print_formatted_text(f"  - Loss: {config.get('optim', {}).get('loss', 'N/A')}")
    if config.get("optim", {}).get("loss_params"):
        print_formatted_text(f"  - Loss Params: {config['optim']['loss_params']}")
    print_formatted_text(f"  - Optimizer: {config.get('optim', {}).get('optimizer', 'N/A')}")
    print_formatted_text(f"  - Run Mode: {config.get('runner', {}).get('run_mode', 'N/A')}")
    print_formatted_text(f"  - Dataset: {config.get('task', {}).get('dataset', 'N/A')}")
    print_formatted_text(f"  - Batch Size: {config.get('task', {}).get('dataloader', {}).get('batch_size', 'N/A')}")
    if config.get("model"):
        print_formatted_text(f"  - Model Params: {list(config['model'].keys())}")
    print_formatted_text("\n" + "=" * 60 + "\n")
    return 0


if __name__ == "__main__":
    main()
