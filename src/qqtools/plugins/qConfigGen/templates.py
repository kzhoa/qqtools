"""Standardized YAML comment templates owned by qConfigGen."""

from __future__ import annotations

from collections.abc import Sequence

from qqtools.plugins.qpipeline._loss_catalog import CANONICAL_LOSS_PARAMS, LEAF_LOSS_ALIASES

TEMPLATE_OPTIM_PHASES = "optim_phases"
TEMPLATE_OPTIM_MULTI_HEAD_LOSS = "optim_multi_head_loss"

HEADER_BASE_COMMENT = (
    "# Optional config inheritance: uncomment and point to parent YAML(s); "
    "set a key to null to clear inherited mappings.\n"
    "# $BASE: ./base.yaml"
)

TASK_NODE_ALIGNED_COMMENT = '  # node_aligned_output_keys: ["force"]  # DDP graph eval/infer only'


def render_optim_phases_template() -> str:
    """Render standard commented DSL and complete WSD optim.phases templates."""
    lines = [
        "  # --- Phased Optimization Standard Examples (uncomment ONE of Option A, Option B, or Option C) ---",
        "  # Effective budget = min(max_steps, max_epochs * ceil(len(train_loader) / accum_grad)).",
        "  # Minimum completed optimizer updates: Options A & B >= 601 (100 + remainder + 500); Option C >= 151 (100 + remainder + 50).",
        "  # Phased mode supports root optimizer: adamw | adam | sgd | hybrid_muon (not rmsprop).",
        "  # Standard checkpoints cannot be resumed directly into phased mode; start fresh or fork a phased checkpoint.",
        "  #",
        "  # Option A - Compact WSD Arrow DSL (mutually exclusive with `phases`):",
        '  # scheduler: "warmup(100, start_factor=0.0) -> stable() -> cosine(500, eta_min=0.0)"',
        "  #",
        "  # Option B - Complete WSD `optim.phases` (mutually exclusive with arrow-DSL `scheduler`):",
        "  # phases:",
        "  #   warmup:",
        "  #     steps: 100                # positive int, k/m (e.g. 1.5k), or epoch suffix (e.g. 0.5epoch); mutually exclusive with `until`",
        "  #     scheduler: linear         # constant | linear | cosine | one_minus_sqrt | expr",
        "  #     scheduler_params:",
        "  #       start_factor: 0.0       # linear: start_factor, end_factor (or eta_min, mutually exclusive)",
        "  #       end_factor: 1.0",
        "  #   stable:",
        "  #     # Omit both `steps` and `until` on at most ONE phase to fill the positive remaining budget",
        "  #     scheduler: constant",
        "  #     ## ema_decay: 0.995       # uncomment only if optim.ema_params.ema is true; strictly in (0, 1)",
        "  #   cooldown:",
        "  #     steps: 500                # only `steps` may follow a wildcard phase (`until` is allowed before a wildcard)",
        "  #     ## optimizer: adamw       # optional optimizer switch (adamw | adam | sgd | hybrid_muon); requires explicit optimizer_params.lr",
        "  #     ## optimizer_params:      # optional overrides (e.g. lr, weight_decay, ns_dtype, adamw_lr_scale, momentum, ...)",
        "  #     ##   lr: 1.0e-4",
        "  #     ## reset_optimizer: false # true discards state; valid only after a same-type phase (forbidden on phase 1 or type switch)",
        "  #     scheduler: cosine         # cosine / one_minus_sqrt accept eta_min (default 0.0); expr requires scheduler_params.expr",
        "  #     scheduler_params:",
        "  #       eta_min: 0.0            # must be <= anchor LR (0.0 is safe for any root lr)",
        "  #     ## Safe AST expression curve alternative:",
        "  #     ## scheduler: expr",
        "  #     ## scheduler_params:",
        '  #     ##   expr: "1 / sqrt(1 + 9 * u)"',
        "  #",
        "  # Option C - Multi-Stage `optim.phases` with Stage-Local Arrow DSL (switches to sgd; hybrid_muon -> adamw follows the same pattern):",
        "  # phases:",
        "  #   stage1:",
        "  #     steps: 100",
        '  #     scheduler: "warmup(20, start_factor=0.0) -> stable() -> cosine(30, eta_min=0.0)"',
        "  #   stage2:",
        "  #     optimizer: sgd",
        "  #     optimizer_params:",
        "  #       lr: 1.0e-3",
        "  #       momentum: 0.9",
        '  #     scheduler: "stable() -> cosine(50, eta_min=0.0)"',
    ]
    return "\n".join(lines)


def render_multi_head_loss_template() -> str:
    """Render catalog-driven multi-head loss guidance comments."""
    leaf_entries = []
    param_entries = []
    for canonical, aliases in LEAF_LOSS_ALIASES.items():
        label = "/".join(aliases)
        if canonical == "rmse":
            label += " (non-DDP)"
        leaf_entries.append(label)
        specs = CANONICAL_LOSS_PARAMS[canonical]
        if specs:
            spec_str = ", ".join(f"{spec.name} ({spec.range_hint})" for spec in specs)
            param_entries.append(f"{canonical}: {spec_str}")

    lines = [
        "  # --- Multi-Head Loss Guidance ---",
        "  # Head weights (e.g. 0.5 * loss1 + 0.5 * loss2) belong in task.batch_loss, NOT in optim.loss.",
        "  # Keep top-level optim.loss_params omitted or null when optim.loss is a mapping.",
        "  # Parameterized head syntax (replace any head entry above):",
        "  #   loss2:",
        "  #     name: huber",
        "  #     params:",
        "  #       delta: 0.1",
        f"  # Parameterized built-ins: {'; '.join(param_entries)}.",
        f"  # Built-in leaf losses: {', '.join(leaf_entries)}.",
    ]
    return "\n".join(lines)


def build_section_comments(template_ids: Sequence[str] = ()) -> dict[str, str]:
    """Build per-section YAML comment blocks for dump_yaml_with_gaps()."""
    section_comments: dict[str, str] = {"task": TASK_NODE_ALIGNED_COMMENT}
    optim_blocks: list[str] = []

    requested = set(template_ids)
    if TEMPLATE_OPTIM_MULTI_HEAD_LOSS in requested:
        optim_blocks.append(render_multi_head_loss_template())
    if TEMPLATE_OPTIM_PHASES in requested:
        optim_blocks.append(render_optim_phases_template())

    if optim_blocks:
        section_comments["optim"] = "\n  #\n".join(optim_blocks)

    return section_comments
