"""Scheduler pipelines share compilation and checkpoint identity with named phases."""

import json
import re
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from qqtools.plugins.qpipeline.cmd_args import prepare_cmd_args
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController,
    ParamGroupLayout,
    compile_optim_phase_plan,
)

ROOT = {"optimizer": "adamw", "optimizer_params": {"lr": 0.1}}
PIPELINE = "warmup(10, start_factor=0.01) -> stable() -> cosine(5, eta_min=1e-6)"


def pipeline(scheduler, budget=20, **kwargs):
    return compile_optim_phase_plan(dict(ROOT, scheduler=scheduler, phases=None), effective_budget=budget, **kwargs)


def test_warmup_defaults_to_zero_and_stable_fills_budget():
    plan = pipeline("warmup(1k) -> stable() -> cosine(50k)", 200_000)
    assert [p.end_step for p in plan.phases] == [1000, 150_000, 200_000]
    assert [plan.lr_at(i) for i in (0, 500, 1000, 150_000, 200_000)] == [0, 0.05, 0.1, 0.1, 0]


def test_explicit_durations_and_options():
    plan = pipeline("warmup(1k, start_factor=0.01) -> stable(100k) -> cosine(50k, eta_min=1e-6)", 151_000)
    assert [p.end_step for p in plan.phases] == [1000, 101_000, 151_000]
    assert plan.lr_at(0) == 0.001
    assert plan.lr_at(plan.budget) == 1e-6


def test_duration_literals_and_whitespace():
    plan = pipeline("warmup(0.5epoch) -> stable() -> cosine(1epoch)", steps_per_epoch=10)
    assert [p.end_step for p in plan.phases] == [5, 10, 20]
    plan = pipeline(" stable( 1.5m )->cosine( 200k , eta_min = 1.5e-4 ) ", 1_700_000)
    assert plan.phases[0].end_step == 1_500_000
    assert plan.lr_at(plan.budget) == 1.5e-4


def test_repeated_functions_have_unique_names():
    plan = pipeline("warmup(5) -> stable(5) -> warmup(5, start_factor=0.5) -> cosine(5)")
    assert [p.name for p in plan.phases] == ["phase_0_warmup", "phase_1_stable", "phase_2_warmup", "phase_3_cosine"]
    assert plan.lr_at(10) == 0.05


@pytest.mark.parametrize("save_dsl", [True, False])
def test_resume_across_equivalent_forms(save_dsl):
    phases = {
        "rise": dict(scheduler="linear", steps=10, scheduler_params={"start_factor": 0.01}),
        "hold": dict(scheduler="constant", steps=5),
        "fall": dict(scheduler="cosine", steps=5, scheduler_params={"eta_min": 1e-6}),
    }
    named = compile_optim_phase_plan(dict(ROOT, phases=phases), effective_budget=20)
    dsl = pipeline(PIPELINE)
    assert named.plan_digest == dsl.plan_digest
    source, target = (dsl, named) if save_dsl else (named, dsl)
    model = nn.Linear(2, 1)
    groups = ParamGroupLayout.from_model(model)
    controller = OptimPhaseController.from_fresh(source, groups)
    model(torch.ones(2)).sum().backward()
    controller.step()
    controller.after_update()
    state = controller.optimizer.state_dict()
    assert state["state"]
    restored = OptimPhaseController.from_checkpoint(
        target, groups, optimizer_state=state, phase_state=controller.phase_state_dict(), global_step=1
    )
    assert restored.phase_state_dict()["plan"] == target.to_dict()
    assert restored.current_lr() == source.lr_at(1)
    torch.testing.assert_close(restored.optimizer.state_dict()["state"], state["state"], rtol=0, atol=0)


def test_cli_preserves_embedded_equals(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", f"--optim.scheduler={PIPELINE}"])
    with pytest.warns(UserWarning, match="config file will be ignored"):
        args = prepare_cmd_args()
    assert args.optim.scheduler == PIPELINE
    plan = compile_optim_phase_plan({**ROOT, **args.optim}, effective_budget=20)
    assert plan.lr_at(0) == 0.001 and plan.lr_at(20) == 1e-6


@pytest.mark.parametrize(
    "stage",
    [
        "step(10)",
        "plateau(10)",
        "expr(10)",
        "constant(10)",
        "cosin(10)",
        "warmup()",
        "cosine()",
        "warmup(10, 0.1)",
        "cosine(10, 1e-6)",
        "warmup(10, optimizer=sgd)",
        "stable(10, ema_decay=0.99)",
        "cosine(10, wd=1e-2)",
        "stable(until=100)",
        "stable(10, until=100)",
        "cosine(10, T_max=10)",
        "warmup(10, end_factor=0.5)",
        "warmup(10, reset_optimizer=True)",
        "stable(10, start_factor=0.1)",
        "warmup(10, start_factor=0.1, start_factor=0.2)",
        "cosine(10, eta_min=0, eta_min=0)",
        "warmup((10))",
        "warmup(10) garbage",
        "",
        "stable()",
        "warmup(0)",
        "stable(-1)",
        "cosine(1.5)",
        "warmup(0.0001k)",
        "cosine(1epoch)",
        "warmup(10,)",
        "warmup(, start_factor=0.1)",
    ],
)
def test_invalid_stage(stage):
    with pytest.raises(ValueError, match=r"optim\.(scheduler|phases)"):
        pipeline(f"{stage} -> stable()")


@pytest.mark.parametrize("raw", ["True", "false", "nan", "NaN", "Inf", "-inf", "1e999", "'0.1'", "1+2", "-0.1", ""])
def test_invalid_numbers(raw):
    with pytest.raises(ValueError, match="start_factor"):
        pipeline(f"warmup(10, start_factor={raw}) -> stable()")


@pytest.mark.parametrize(
    "scheduler", ["warmup(10) -> ", "-> stable()", "stable() -> -> cosine(5)", "warmup(20)", "stable() cosine(5)"]
)
def test_invalid_pipeline(scheduler):
    with pytest.raises(ValueError, match=r"optim\.scheduler"):
        pipeline(scheduler)


@pytest.mark.parametrize("phases", [{}, {"hold": {"scheduler": "constant"}}])
def test_mutually_exclusive_forms(phases):
    with pytest.raises(ValueError, match="cannot be combined"):
        compile_optim_phase_plan(dict(ROOT, phases=phases, scheduler=PIPELINE), effective_budget=20)


def test_scheduler_schema():
    path = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas/definitions/optim.json"
    schema = json.loads(path.read_text())
    assert schema["not"]["allOf"] == [
        {"required": ["phases"], "properties": {"phases": {"type": "object"}}},
        {"required": ["scheduler"], "properties": {"scheduler": {"type": "string", "pattern": "->"}}},
    ]
    scheduler = schema["properties"]["scheduler"]
    standard, pipeline_ref = scheduler["oneOf"]
    assert standard["enum"] == [None, "", "step", "cosine", "multi_step", "plateau", "expr", "lambda"]
    assert pipeline_ref == {"$ref": "#/definitions/arrow_scheduler"}
    phase_scheduler = schema["properties"]["phases"]["additionalProperties"]["properties"]["scheduler"]
    assert phase_scheduler["oneOf"] == [
        {"type": "string", "enum": ["constant", "linear", "cosine", "one_minus_sqrt", "expr"]},
        {"$ref": "#/definitions/arrow_scheduler"},
    ]
    pipeline_schema = schema["definitions"]["arrow_scheduler"]
    assert pipeline_schema["type"] == "string"
    pattern = pipeline_schema["pattern"]
    assert re.fullmatch(pattern, PIPELINE)
    assert re.fullmatch(pattern, " stable()->cosine(5) ")
    assert re.fullmatch(pattern, "warmup(0.5EPOCH) -> stable(1.5m) -> cosine(200k, eta_min = 1.5e-4)")
    assert re.fullmatch(pattern, "warmup(5) -> stable() -> linear(10)")
    assert re.fullmatch(pattern, "warmup(5) -> stable() -> linear(10, eta_min=1e-5)")
    assert re.fullmatch(pattern, "warmup(5) -> stable() -> one_minus_sqrt(10)")
    assert re.fullmatch(pattern, "warmup(5) -> stable() -> one_minus_sqrt(10, eta_min=1e-6)")
    for invalid in (
        "step",
        "warmup(10)",
        "cosin(5)->stable()",
        "expr(5)->stable()",
        "constant(5)->stable()",
        "stable()->",
        "stable()->cosine((5))",
        "warmup(2, optimizer=sgd)->stable()",
        "stable()->cosine()",
        "stable(1,)->cosine(2)",
        "cosine(2, start_factor=0.1)->stable()",
        "linear(2, start_factor=0.1)->stable()",
        "one_minus_sqrt(2, start_factor=0.1)->stable()",
        "stable() cosine(2)->stable()",
    ):
        assert not re.fullmatch(pattern, invalid)
    for verb_stage in (
        "stable(  )->",
        "linear(0.11k)->",
        "cosine(0.11k)->",
        "one_minus_sqrt(0.11k)->",
        "warmup(0.11k)->",
    ):
        assert not re.fullmatch(pattern, verb_stage * 25 + "bogus(1)")


@pytest.mark.parametrize(
    ("dsl_tail", "curve", "eta_min"),
    [
        ("linear(10)", "linear", 0.0),
        ("linear(10, eta_min=0.2)", "linear", 0.2),
        ("one_minus_sqrt(10)", "one_minus_sqrt", 0.0),
        ("one_minus_sqrt(10, eta_min=1e-6)", "one_minus_sqrt", 1e-6),
    ],
)
def test_linear_and_one_minus_sqrt_dsl_match_named_phases(dsl_tail, curve, eta_min):
    dsl = pipeline(f"warmup(5, start_factor=0.1) -> stable() -> {dsl_tail}", budget=20)
    named = compile_optim_phase_plan(
        dict(
            ROOT,
            phases={
                "rise": dict(scheduler="linear", steps=5, scheduler_params={"start_factor": 0.1}),
                "hold": dict(scheduler="constant", steps=5),
                "cool": dict(scheduler=curve, steps=10, scheduler_params={"eta_min": eta_min}),
            },
        ),
        effective_budget=20,
    )
    assert dsl.plan_digest == named.plan_digest
    assert dsl.to_dict()["phases"][-1]["curve"] == curve
    assert dsl.lr_at(20) == pytest.approx(eta_min)


def test_cli_expr_round_trip_and_bare_scientific_guard(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--optim.phases.rsqrt.steps=10",
            "--optim.phases.rsqrt.scheduler=expr",
            "--optim.phases.rsqrt.scheduler_params.expr=1 / sqrt(1 + 9 * u)",
            "--optim.phases.const_mult.steps=10",
            "--optim.phases.const_mult.scheduler=expr",
            "--optim.phases.const_mult.scheduler_params.expr=(1e-3)",
        ],
    )
    with pytest.warns(UserWarning, match="config file will be ignored"):
        args = prepare_cmd_args()
    plan = compile_optim_phase_plan({**ROOT, **args.optim}, effective_budget=20)
    assert plan.phases[0].curve_expr == "1.0 / sqrt(1.0 + 9.0 * u)"
    assert plan.phases[1].curve_expr == "0.001"
    assert plan.phases[1].start_lr == pytest.approx(0.1 / (10.0**0.5) * 1e-3)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--optim.phases.bad.steps=10",
            "--optim.phases.bad.scheduler=expr",
            "--optim.phases.bad.scheduler_params.expr=1e-3",
        ],
    )
    with pytest.warns(UserWarning, match="config file will be ignored"):
        bad_args = prepare_cmd_args()
    assert isinstance(bad_args.optim["phases"]["bad"]["scheduler_params"]["expr"], float)
    with pytest.raises(ValueError, match="must be a string"):
        compile_optim_phase_plan({**ROOT, **bad_args.optim}, effective_budget=10)


@pytest.mark.parametrize("save_compact", [True, False])
def test_stage_local_dsl_multistage_switch_and_flat_equivalence(save_compact):
    compact_optim = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 1e-2, "weight_decay": 1e-4},
        "phases": {
            "stage1": {
                "steps": 10,
                "scheduler": "warmup(3, start_factor=0.1) -> stable() -> cosine(4, eta_min=1e-4)",
            },
            "stage2": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.02, "momentum": 0.9},
                "scheduler": "stable() -> cosine(3, eta_min=1e-5)",
            },
        },
    }
    flat_optim = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 1e-2, "weight_decay": 1e-4},
        "phases": {
            "stage1_0_warmup": {"steps": 3, "scheduler": "linear", "scheduler_params": {"start_factor": 0.1}},
            "stage1_1_stable": {"steps": 3, "scheduler": "constant"},
            "stage1_2_cosine": {"steps": 4, "scheduler": "cosine", "scheduler_params": {"eta_min": 1e-4}},
            "stage2_0_stable": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.02, "momentum": 0.9},
                "scheduler": "constant",
            },
            "stage2_1_cosine": {"steps": 3, "scheduler": "cosine", "scheduler_params": {"eta_min": 1e-5}},
        },
    }
    compact_plan = compile_optim_phase_plan(compact_optim, effective_budget=18)
    flat_plan = compile_optim_phase_plan(flat_optim, effective_budget=18)
    assert compact_plan.plan_digest == flat_plan.plan_digest
    assert [p.name for p in compact_plan.phases] == [p.name for p in flat_plan.phases]
    assert [p.end_step for p in compact_plan.phases] == [3, 6, 10, 15, 18]
    assert compact_plan.action_at(10) == "switch:adamw->sgd"

    torch.manual_seed(0)
    m_compact, m_flat = nn.Linear(3, 1), nn.Linear(3, 1)
    m_flat.load_state_dict(m_compact.state_dict())
    g_compact = ParamGroupLayout.from_model(m_compact)
    g_flat = ParamGroupLayout.from_model(m_flat)
    c_compact = OptimPhaseController.from_fresh(compact_plan, g_compact)
    c_flat = OptimPhaseController.from_fresh(flat_plan, g_flat)
    x = torch.randn(4, 3)
    for step in range(18):
        for model, ctrl in ((m_compact, c_compact), (m_flat, c_flat)):
            ctrl.zero_grad()
            model(x).pow(2).mean().backward()
            ctrl.step()
            ctrl.after_update()
        assert c_compact.current_lr() == pytest.approx(c_flat.current_lr(), rel=0, abs=0)
        for p1, p2 in zip(m_compact.parameters(), m_flat.parameters(), strict=True):
            torch.testing.assert_close(p1, p2, rtol=0, atol=0)
        if step == 4:
            # Bidirectional resume across compact and flat equivalent plans with non-empty AdamW state
            src_ctrl, tgt_plan, tgt_groups = (
                (c_compact, flat_plan, g_compact) if save_compact else (c_flat, compact_plan, g_flat)
            )
            saved_state = src_ctrl.optimizer.state_dict()
            assert saved_state["state"]
            c_restored = OptimPhaseController.from_checkpoint(
                tgt_plan,
                tgt_groups,
                optimizer_state=saved_state,
                phase_state=src_ctrl.phase_state_dict(),
                global_step=step + 1,
            )
            assert c_restored.current_lr() == tgt_plan.lr_at(step + 1)
            torch.testing.assert_close(c_restored.optimizer.state_dict()["state"], saved_state["state"], rtol=0, atol=0)
        if step == 10:
            # Switch-boundary action_at(S) preserved across fork
            assert compact_plan.action_at(step) == flat_plan.action_at(step) == "switch:adamw->sgd"


def test_stage_local_dsl_mid_stable_fork_extend_and_truncate():
    base_cfg = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.1},
        "phases": {
            "s1": {
                "steps": 12,
                "scheduler": "warmup(2, start_factor=0.5) -> stable() -> cosine(2, eta_min=0.0)",
            },
            "s2": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.05, "momentum": 0.9},
                "scheduler": "stable() -> cosine(4, eta_min=0.0)",
            },
        },
    }
    parent_plan = compile_optim_phase_plan(base_cfg, effective_budget=20)
    # Parent s1: [0,2) warmup, [2,10) stable, [10,12) cosine; s2: [12,16) stable, [16,20) cosine
    model = nn.Linear(2, 1)
    groups = ParamGroupLayout.from_model(model)
    ctrl = OptimPhaseController.from_fresh(parent_plan, groups)
    for _ in range(5):
        ctrl.zero_grad()
        model(torch.ones(2)).sum().backward()
        ctrl.step()
        ctrl.after_update()

    # Extend s1 stable by changing s1 steps 12 -> 14 and budget 20 -> 22
    extended_cfg = {
        **base_cfg,
        "phases": {**base_cfg["phases"], "s1": {**base_cfg["phases"]["s1"], "steps": 14}},
    }
    extended_plan = compile_optim_phase_plan(extended_cfg, effective_budget=22)
    forked_ext = OptimPhaseController.from_checkpoint(
        extended_plan,
        groups,
        optimizer_state=ctrl.optimizer.state_dict(),
        phase_state=ctrl.phase_state_dict(),
        global_step=5,
        allow_future_edit=True,
    )
    assert forked_ext.current_lr() == 0.1

    # Truncate s1 stable so s1 ends at step 8 (still >= global_step=5)
    truncated_cfg = {
        **base_cfg,
        "phases": {**base_cfg["phases"], "s1": {**base_cfg["phases"]["s1"], "steps": 8}},
    }
    truncated_plan = compile_optim_phase_plan(truncated_cfg, effective_budget=16)
    forked_trunc = OptimPhaseController.from_checkpoint(
        truncated_plan,
        groups,
        optimizer_state=ctrl.optimizer.state_dict(),
        phase_state=ctrl.phase_state_dict(),
        global_step=5,
        allow_future_edit=True,
    )
    assert forked_trunc.current_lr() == 0.1


def test_stage_local_dsl_reset_optimizer_applies_only_to_segment_zero():
    cfg = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.1},
        "phases": {
            "first": {"steps": 3, "scheduler": "constant"},
            "second": {
                "steps": 6,
                "reset_optimizer": True,
                "scheduler": "warmup(2, start_factor=0.5) -> stable() -> cosine(2, eta_min=0.0)",
            },
        },
    }
    plan = compile_optim_phase_plan(cfg, effective_budget=9)
    assert [p.reset_optimizer for p in plan.phases] == [False, True, False, False]
    assert [plan.action_at(s) for s in (0, 3, 5, 7)] == ["keep", "reset:adamw", "keep", "keep"]

    model = nn.Linear(2, 1)
    groups = ParamGroupLayout.from_model(model)
    ctrl = OptimPhaseController.from_fresh(plan, groups)
    for _ in range(3):
        ctrl.zero_grad()
        model(torch.ones(2)).sum().backward()
        ctrl.step()
        ctrl.after_update()
    # After step 3, reset_optimizer rebuilt optimizer -> empty state
    assert ctrl.optimizer.state_dict()["state"] == {}
    # Take step 4 (inside segment 0), step 5 (boundary into segment 1), step 6 (inside segment 1)
    for _ in range(3):
        ctrl.zero_grad()
        model(torch.ones(2)).sum().backward()
        ctrl.step()
        ctrl.after_update()
    # State accumulated across segment 0 -> segment 1 without second reset
    first_param_state = next(iter(ctrl.optimizer.state_dict()["state"].values()))
    assert first_param_state["step"].item() == 3


def test_stage_local_dsl_budget_and_wildcard_truth_table():
    # Omitted outer boundary + all-explicit inner DSL derives Fixed(sum(inner))
    plan = compile_optim_phase_plan(
        {
            **ROOT,
            "phases": {
                "s1": {"scheduler": "warmup(2) -> cosine(3)"},
                "s2": {"scheduler": "stable() -> cosine(5)"},
            },
        },
        effective_budget=15,
    )
    assert [p.end_step for p in plan.phases] == [2, 5, 10, 15]

    # Two stages with stable(): stage 1 has explicit budget, stage 2 fills remainder
    plan = compile_optim_phase_plan(
        {
            **ROOT,
            "phases": {
                "s1": {"steps": 10, "scheduler": "warmup(2) -> stable() -> cosine(3)"},
                "s2": {"scheduler": "stable() -> cosine(4)"},
            },
        },
        effective_budget=20,
    )
    assert [p.end_step for p in plan.phases] == [2, 7, 10, 16, 20]

    # Mixing single-curve (expr) and arrow-DSL stages
    mixed = compile_optim_phase_plan(
        {
            **ROOT,
            "phases": {
                "s1": {"steps": 5, "scheduler": "expr", "scheduler_params": {"expr": "1 - 0.5 * u"}},
                "s2": {"scheduler": "warmup(2) -> stable() -> cosine(3)"},
            },
        },
        effective_budget=15,
    )
    assert [p.name for p in mixed.phases] == ["s1", "s2_0_warmup", "s2_1_stable", "s2_2_cosine"]
    assert [p.end_step for p in mixed.phases] == [5, 7, 12, 15]

    # Same-optimizer handoff: omitted lr, explicit lr, zero-anchor end_lr=0
    handoff = compile_optim_phase_plan(
        {
            **ROOT,
            "phases": {
                "s1": {"steps": 4, "scheduler": "warmup(2) -> cosine(2, eta_min=0.02)"},
                "s2": {"steps": 4, "scheduler": "stable() -> cosine(2, eta_min=0.0)"},
                "s3": {"steps": 2, "scheduler": "constant"},
            },
        },
        effective_budget=10,
    )
    assert handoff.phases[2].start_lr == pytest.approx(0.02)
    assert handoff.phases[3].end_lr == 0.0
    assert handoff.phases[4].start_lr == 0.0

    # Per-literal epoch rounding across outer + inner durations
    ep_plan = compile_optim_phase_plan(
        {
            **ROOT,
            "phases": {
                "s1": {"steps": "1epoch", "scheduler": "warmup(0.5epoch) -> stable()"},
                "s2": {"scheduler": "stable() -> cosine(0.5epoch)"},
            },
        },
        effective_budget=25,
        steps_per_epoch=10,
    )
    assert [p.end_step for p in ep_plan.phases] == [5, 10, 20, 25]

    # Zero-step remainder in local stable() rejected
    with pytest.raises(ValueError, match="wildcard requires at least one update"):
        compile_optim_phase_plan(
            {**ROOT, "phases": {"s1": {"steps": 5, "scheduler": "warmup(2) -> stable() -> cosine(3)"}}},
            effective_budget=5,
        )

    # Explicit outer steps mismatch with all-explicit inner DSL rejected
    with pytest.raises(ValueError, match="covers 5 steps, expected 6"):
        compile_optim_phase_plan(
            {**ROOT, "phases": {"s1": {"steps": 6, "scheduler": "warmup(2) -> cosine(3)"}}},
            effective_budget=6,
        )

    # Two Fill stages rejected
    with pytest.raises(ValueError, match="second wildcard"):
        compile_optim_phase_plan(
            {
                **ROOT,
                "phases": {
                    "s1": {"scheduler": "stable() -> cosine(2)"},
                    "s2": {"scheduler": "stable() -> cosine(2)"},
                },
            },
            effective_budget=10,
        )

    # Two stable() inside one stage rejected
    with pytest.raises(ValueError, match="at most one stable"):
        compile_optim_phase_plan(
            {**ROOT, "phases": {"s1": {"steps": 10, "scheduler": "stable() -> cosine(2) -> stable()"}}},
            effective_budget=10,
        )

    # until after Fill rejected
    with pytest.raises(ValueError, match="cannot follow a wildcard"):
        compile_optim_phase_plan(
            {
                **ROOT,
                "phases": {
                    "s1": {"scheduler": "stable() -> cosine(2)"},
                    "s2": {"until": 10, "scheduler": "constant"},
                },
            },
            effective_budget=10,
        )


@pytest.mark.parametrize("bad_params", [{}, None, {"eta_min": 0.0}])
def test_stage_local_dsl_rejects_scheduler_params_key_presence(bad_params):
    cfg = {
        **ROOT,
        "phases": {
            "s1": {
                "steps": 10,
                "scheduler": "warmup(3) -> cosine(7)",
                "scheduler_params": bad_params,
            }
        },
    }
    with pytest.raises(ValueError, match="scheduler_params"):
        compile_optim_phase_plan(cfg, effective_budget=10)


@pytest.mark.parametrize("order", ["dsl_first", "sibling_first"])
def test_stage_local_dsl_name_collision_rejected_both_orders(order):
    dsl_stage = ("a", {"steps": 6, "scheduler": "stable(3) -> cosine(3)"})
    sibling = ("a_0_stable", {"steps": 4, "scheduler": "constant"})
    items = [dsl_stage, sibling] if order == "dsl_first" else [sibling, dsl_stage]
    with pytest.raises(ValueError, match="collides"):
        compile_optim_phase_plan({**ROOT, "phases": dict(items)}, effective_budget=10)


@pytest.mark.parametrize(
    "valid_root", [None, "", "step", "cosine", "multi_step", "plateau", "expr", "lambda", "COSINE"]
)
def test_root_scheduler_allowed_with_phases(valid_root):
    cfg = {**ROOT, "scheduler": valid_root, "phases": {"main": {"scheduler": "constant"}}}
    plan = compile_optim_phase_plan(cfg, effective_budget=5)
    assert plan.budget == 5


@pytest.mark.parametrize("invalid_root", ["cosine(20k)", "null", "unknown_sched", 123, True, {}])
def test_root_scheduler_tightened_with_phases(invalid_root):
    cfg = {**ROOT, "scheduler": invalid_root, "phases": {"main": {"scheduler": "constant"}}}
    with pytest.raises(ValueError, match="optim.scheduler"):
        compile_optim_phase_plan(cfg, effective_budget=5)


def test_compile_does_not_mutate_input_config():
    import copy

    cfg = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 1e-3},
        "phases": {
            "s1": {"steps": 6, "scheduler": "warmup(2) -> stable() -> cosine(2)"},
            "s2": {
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.01, "momentum": 0.9},
                "scheduler": "stable() -> cosine(2)",
            },
        },
    }
    snapshot = copy.deepcopy(cfg)
    compile_optim_phase_plan(cfg, effective_budget=12)
    assert cfg == snapshot


@pytest.mark.parametrize("literal", ["1", "0.5k", "0.01epoch"])
def test_duration_lexical_parity_accepts_canonical_positive_literals(literal):
    path = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas/definitions/optim.json"
    pattern = json.loads(path.read_text())["definitions"]["arrow_scheduler"]["pattern"]
    dsl = f"warmup({literal}) -> stable()"
    assert re.fullmatch(pattern, dsl)
    # Top-level DSL
    root_plan = compile_optim_phase_plan(
        dict(ROOT, scheduler=dsl, phases=None), effective_budget=1000, steps_per_epoch=100
    )
    assert root_plan.budget == 1000
    # Stage-local DSL
    stage_plan = compile_optim_phase_plan(
        dict(ROOT, phases={"s1": {"scheduler": dsl}}), effective_budget=1000, steps_per_epoch=100
    )
    assert stage_plan.budget == 1000


@pytest.mark.parametrize("literal", ["01", "00", "00.001k", "01epoch"])
def test_duration_lexical_parity_rejects_leading_zeros(literal):
    path = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas/definitions/optim.json"
    pattern = json.loads(path.read_text())["definitions"]["arrow_scheduler"]["pattern"]
    dsl = f"warmup({literal}) -> stable()"
    assert not re.fullmatch(pattern, dsl)
    # Top-level DSL
    with pytest.raises(ValueError, match=r"optim\.scheduler"):
        compile_optim_phase_plan(dict(ROOT, scheduler=dsl, phases=None), effective_budget=100, steps_per_epoch=10)
    # Stage-local DSL
    with pytest.raises(ValueError, match=r"optim\.phases\.s1\.scheduler"):
        compile_optim_phase_plan(
            dict(ROOT, phases={"s1": {"scheduler": dsl}}), effective_budget=100, steps_per_epoch=10
        )


def test_stage_local_dsl_non_integral_paired_epoch_rounding():
    # At steps_per_epoch=3: int(0.5*3)=1, so warmup(0.5epoch)->cosine(0.5epoch) derives 1+1=2
    derived = compile_optim_phase_plan(
        dict(ROOT, phases={"s1": {"scheduler": "warmup(0.5epoch) -> cosine(0.5epoch)"}}),
        effective_budget=2,
        steps_per_epoch=3,
    )
    assert [p.end_step for p in derived.phases] == [1, 2]

    # Explicit steps: 1epoch (=3) alongside warmup(0.5epoch)->cosine(0.5epoch) (=2) fails fast
    with pytest.raises(ValueError, match="covers 2 steps, expected 3"):
        compile_optim_phase_plan(
            dict(ROOT, phases={"s1": {"steps": "1epoch", "scheduler": "warmup(0.5epoch) -> cosine(0.5epoch)"}}),
            effective_budget=3,
            steps_per_epoch=3,
        )


@pytest.mark.parametrize(
    "segment",
    [
        "warmup(5, start_factor=-0.0)",
        "warmup(5, start_factor=-0)",
        "warmup(5, start_factor=-1e-500)",
        "cosine(5, eta_min=-0.0)",
    ],
)
def test_signed_zero_and_negative_underflow_options_rejected_by_schema_and_compiler(segment):
    path = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas/definitions/optim.json"
    pattern = json.loads(path.read_text())["definitions"]["arrow_scheduler"]["pattern"]
    dsl = f"{segment} -> stable()"
    assert not re.fullmatch(pattern, dsl)
    with pytest.raises(ValueError, match="must be a number"):
        compile_optim_phase_plan(dict(ROOT, scheduler=dsl, phases=None), effective_budget=10)
    with pytest.raises(ValueError, match="must be a number"):
        compile_optim_phase_plan(dict(ROOT, phases={"s1": {"scheduler": dsl}}), effective_budget=10)


@pytest.mark.parametrize("segment", ["warmup(5, start_factor=+0.0)", "warmup(5, start_factor=0)"])
def test_non_negative_zero_options_accepted_by_schema_and_compiler(segment):
    path = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas/definitions/optim.json"
    pattern = json.loads(path.read_text())["definitions"]["arrow_scheduler"]["pattern"]
    dsl = f"{segment} -> stable()"
    assert re.fullmatch(pattern, dsl)
    root_plan = compile_optim_phase_plan(dict(ROOT, scheduler=dsl, phases=None), effective_budget=10)
    stage_plan = compile_optim_phase_plan(dict(ROOT, phases={"s1": {"scheduler": dsl}}), effective_budget=10)
    assert root_plan.lr_at(0) == 0.0
    assert stage_plan.lr_at(0) == 0.0


def test_pass3_inner_timeline_runs_globally_before_pass4_name_collision():
    cfg = {
        **ROOT,
        "phases": {
            "a": {"steps": 2, "scheduler": "warmup(1) -> stable(1)"},
            "a_0_warmup": {"steps": 2, "scheduler": "warmup(1) -> stable(2)"},
        },
    }
    with pytest.raises(ValueError, match="covers 3 steps, expected 2"):
        compile_optim_phase_plan(cfg, effective_budget=4)
