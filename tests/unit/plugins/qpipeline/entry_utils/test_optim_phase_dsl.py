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
    standard, pipeline_schema = scheduler["oneOf"]
    assert standard["enum"] == [None, "", "step", "cosine", "multi_step", "plateau", "expr", "lambda"]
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
