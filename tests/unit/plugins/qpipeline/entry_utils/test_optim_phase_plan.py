"""Boundary tests for ordered optimization phases and their serialized representation."""

import hashlib
import json
import math
import re
from collections import OrderedDict
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import pytest
import torch

from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhasePlan,
    compile_optim_phase_plan,
    format_plan_summary,
    parse_step_literal,
)
from qqtools.plugins.qpipeline.entry_utils.type_qconfig import OptimConfig, OptimizerParamsConfig, OptimPhaseConfig


def config(**overrides):
    return {
        "optimizer": "AdamW",
        "optimizer_params": {"lr": 1.0},
        "phases": {"main": {"scheduler": "constant"}},
        **overrides,
    }


def compile_phases(phases, budget=10, **root):
    return compile_optim_phase_plan(config(phases=phases, **root), effective_budget=budget)


def constant(**patch):
    return {"scheduler": "constant", **patch}


def test_ordered_partial_patches_and_handoff():
    phases = OrderedDict(
        z=constant(steps=1, optimizer_params={"weight_decay": 0.3}),
        _b2=constant(steps=1, optimizer_params=None),
        a=constant(steps=1, optimizer_params={"lr": 0, "weight_decay": 0.0}),
        last=constant(scheduler_params=None),
    )
    plan = compile_phases(phases)
    assert [p.name for p in plan.phases] == ["z", "_b2", "a", "last"]
    assert [p.optimizer_params["weight_decay"] for p in plan.phases] == [0.3, 0.3, 0, 0]
    assert [p.start_lr for p in plan.phases] == [1, 1, 0, 0]
    assert phases["a"]["optimizer_params"] == {"lr": 0, "weight_decay": 0.0}
    assert plan.phases[0].optimizer == "adamw"
    assert plan.phases[1].optimizer_params == {
        "lr": 1,
        "weight_decay": 0.3,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "amsgrad": False,
    }
    summary = format_plan_summary(plan).splitlines()
    assert len(summary) == 5
    assert "last | [3, 10) | adamw | constant | 0 | 0" in summary[-1]


@pytest.mark.parametrize(("budget", "stable"), [(150000, 99000), (300000, 249000)])
def test_middle_wildcard(budget, stable):
    plan = compile_phases(
        {
            "warmup": {"scheduler": "linear", "steps": "1k", "scheduler_params": {"start_factor": 0.01}},
            "stable": constant(),
            "cooldown": {"scheduler": "cosine", "steps": "50k"},
        },
        budget,
    )
    assert [p.end_step for p in plan.phases] == [1000, 1000 + stable, budget]


def test_edge_wildcards_and_dual_cap():
    cfg = config(phases={"a": constant(steps="0.29epoch"), "b": constant()})
    assert compile_optim_phase_plan(cfg, effective_budget=100, steps_per_epoch=100).phases[0].end_step == 28
    epoch = math.ceil(10001 / 4)
    budget = min(30000, epoch * 10)
    assert budget == 25010
    plan = compile_optim_phase_plan(
        config(phases={"a": constant(), "b": constant(steps="2epoch")}), effective_budget=budget, steps_per_epoch=epoch
    )
    assert [p.end_step for p in plan.phases] == [20008, 25010]
    phases = {
        "a": constant(steps="0.5epoch"),
        "b": constant(until="2EPOCH"),
        "c": constant(steps="0.01epoch"),
        "d": constant(),
    }
    plan = compile_optim_phase_plan(config(phases=phases), effective_budget=10, steps_per_epoch=3)
    assert [p.end_step for p in plan.phases] == [1, 6, 7, 10]


@pytest.mark.parametrize(
    "phases",
    [
        None,
        {},
        [],
        [constant()],
        {"": constant()},
        {"1abc": constant()},
        {"a-b": constant()},
        {"a\n": constant()},
        {1: constant()},
        {"a": None},
        {"a": []},
        {"a": {}},
        {"a": {"scheduler": "Linear"}},
        {"a": {"scheduler": []}},
        {"a": constant(), "b": constant()},
        {"a": constant(), "b": constant(until=10)},
        {"a": constant(steps=10, until=10)},
        {"a": constant(steps=3), "b": constant(until=3), "c": constant()},
        {"a": constant(steps=10), "b": constant()},
        {"a": constant(), "b": constant(steps=11)},
        {"a": constant(steps=9)},
        {"a": constant(until=11)},
        {"a": constant(steps=0)},
        {"a": constant(until=True)},
        {"a": constant(steps=None)},
        {"a": constant(steps="2epoch")},
        {"a": constant(until="0.5epoch")},
        {"a": constant(optimizer_params=[])},
        {"a": constant(scheduler_params=False)},
    ],
)
def test_invalid_phases(phases):
    with pytest.raises(ValueError, match=r"optim\.phases"):
        compile_phases(phases)


@pytest.mark.parametrize("key", ["steps", "until"])
def test_zero_epoch(key):
    with pytest.raises(ValueError, match=f"optim.phases.main.{key}"):
        compile_optim_phase_plan(
            config(phases={"main": constant(**{key: "0epoch"})}), effective_budget=1, steps_per_epoch=1
        )


@pytest.mark.parametrize(
    "root",
    [
        None,
        [],
        {},
        config(scheduler="stable()->cosine(2)"),
        config(optimizer="rmsprop"),
        config(optimizer=None),
        config(optimizer_params=None),
        config(optimizer_params={}),
        config(optimizer_params=[]),
        config(ema_params=[]),
        config(ema_params={"ema": 1}),
    ],
)
def test_invalid_root(root):
    with pytest.raises(ValueError, match="optim"):
        compile_optim_phase_plan(root, effective_budget=10)


@pytest.mark.parametrize("bad", [True, 0, -1, 1.0, "1k", math.inf, math.nan])
def test_strict_budget_and_epoch(bad):
    with pytest.raises(ValueError, match="effective_budget"):
        compile_optim_phase_plan(config(), effective_budget=bad)
    with pytest.raises(ValueError, match="steps_per_epoch"):
        compile_optim_phase_plan(config(), effective_budget=10, steps_per_epoch=bad)


@pytest.mark.parametrize(
    ("value", "steps"),
    [
        (1, 1),
        ("1k", 1000),
        ("200K", 200000),
        ("1.5m", 1500000),
        ("0.5k", 500),
        ("0.000001M", 1),
        ("12345678901234567890123456789.123k", 12345678901234567890123456789123),
    ],
)
def test_literals(value, steps):
    assert parse_step_literal(value) == steps


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        -1,
        0,
        1.0,
        None,
        "",
        "100",
        "1epoch",
        "-5k",
        "0k",
        "1.0001k",
        "0.0000001m",
        "1.00000000000000000000000000000001k",
        "NaNk",
        "InfM",
        "1e2k",
        " 1k",
        "1k\n",
        "1k?",
        "1_k",
    ],
)
def test_invalid_literals(value):
    with pytest.raises(ValueError):
        parse_step_literal(value)


def test_lr_curves_handoff_jump_and_final_endpoint():
    phases = {
        "one": {"scheduler": "linear", "steps": 1, "scheduler_params": {"start_factor": 0, "end_factor": 2}},
        "rise": {"scheduler": "linear", "steps": 4, "scheduler_params": {"start_factor": 0.5, "eta_min": 3}},
        "hold": constant(steps=2),
        "fall": {"scheduler": "cosine", "optimizer_params": {"lr": 2}, "scheduler_params": {"eta_min": 0.5}},
    }
    plan = compile_phases(phases, 11, scheduler="cosine", scheduler_params={"T_max": 100})
    assert plan.phases[0].end_lr == plan.phases[1].optimizer_params["lr"] == 2
    assert [plan.lr_at(s) for s in range(7)] == [0, 1, 1.5, 2, 2.5, 3, 3]
    assert plan.phases[2].end_lr == 3
    assert plan.lr_at(7) == 2
    assert plan.lr_at(8) == pytest.approx(0.5 + 0.75 * (1 + math.cos(math.pi / 4)))
    assert plan.lr_at(11) == 0.5
    assert [plan.phase_index_at(s) for s in (0, 1, 4, 5, 7, 11)] == [0, 1, 1, 2, 3, 3]


@pytest.mark.parametrize("bad", [-1, 11, True, False, 0.0, "0", None])
def test_invalid_completed_steps(bad):
    plan = compile_phases({"main": constant()})
    for lookup in (plan.lr_at, plan.phase_index_at, plan.action_at):
        with pytest.raises(ValueError):
            lookup(bad)


@pytest.mark.parametrize(
    ("scheduler", "params", "key"),
    [
        ("constant", {"start_factor": 0}, "start_factor"),
        ("cosine", {"T_max": 4}, "T_max"),
        ("linear", {"end_factor": 0, "eta_min": 0}, "eta_min"),
        ("cosine", {"eta_min": 1.1}, "eta_min"),
    ],
)
def test_invalid_schedule(scheduler, params, key):
    with pytest.raises(ValueError, match=re.escape(f"optim.phases.cool.scheduler_params.{key}")):
        compile_phases({"cool": {"scheduler": scheduler, "scheduler_params": params}})


@pytest.mark.parametrize("bad", [True, -1, math.inf, -math.inf, math.nan, "0", None])
@pytest.mark.parametrize(
    "key", ["lr", "weight_decay", "eps", "momentum", "dampening", "start_factor", "end_factor", "eta_min"]
)
def test_bad_numeric_patch(key, bad):
    scheduler = key in ("start_factor", "end_factor", "eta_min")
    field = "scheduler_params" if scheduler else "optimizer_params"
    optimizer = "sgd" if key in ("momentum", "dampening") else "adam"
    with pytest.raises(ValueError, match=re.escape(f"optim.phases.main.{field}.{key}")):
        compile_phases({"main": {"scheduler": "linear", field: {key: bad}}}, optimizer=optimizer)


@pytest.mark.parametrize(
    "key",
    [
        "foreach",
        "fused",
        "capturable",
        "differentiable",
        "maximize",
        "decoupled_weight_decay",
        "unknown",
        "momentum",
        "betas",
    ],
)
def test_unknown_keys_report_complete_path(key):
    optimizer = "sgd" if key == "betas" else "adam"
    with pytest.raises(ValueError, match=re.escape(f"optim.optimizer_params.{key}")):
        compile_phases({"a": constant()}, optimizer=optimizer, optimizer_params={"lr": 1, key: False})
    with pytest.raises(ValueError, match=re.escape(f"optim.phases.a.optimizer_params.{key}")):
        compile_phases({"a": constant(optimizer_params={key: False})}, optimizer=optimizer)
    with pytest.raises(ValueError, match=re.escape(f"optim.phases.a.{key}")):
        compile_phases({"a": constant(**{key: False})})


@pytest.mark.parametrize(
    "betas", [[0], [0, 0, 0], None, "ab", [True, 0.9], [0, math.inf], [math.nan, 0], [0, 1], [-1, 0]]
)
def test_invalid_betas(betas):
    with pytest.raises(ValueError, match="optim.optimizer_params.betas"):
        compile_phases({"main": constant()}, optimizer_params={"lr": 0, "betas": betas})


@pytest.mark.parametrize("bad", [0, 1, "false", None])
def test_strict_boolean_fields(bad):
    for optimizer, key in (("sgd", "nesterov"), ("adam", "amsgrad")):
        with pytest.raises(ValueError, match=key):
            compile_phases({"a": constant(optimizer_params={key: bad})}, optimizer=optimizer)
    with pytest.raises(ValueError, match="reset_optimizer"):
        compile_phases({"first": constant(steps=1), "a": constant(reset_optimizer=bad)})
    for key in ("ema", "auto_offload", "ema_decya"):
        with pytest.raises(ValueError, match=re.escape(f"optim.ema_params.{key}")):
            compile_phases({"a": constant()}, ema_params={key: bad})


def test_ema_carries_forward():
    phases = {"a": constant(steps=1), "b": constant(steps=1, ema_decay=0.75), "c": constant()}
    for root, initial in [({"ema": True}, 0.99), ({"ema": True, "ema_decay": 0.6}, 0.6)]:
        assert [p.ema_decay for p in compile_phases(phases, ema_params=root).phases] == [initial, 0.75, 0.75]
    with pytest.raises(ValueError, match="optim.phases.b.ema_decay"):
        compile_phases(phases)
    assert compile_phases({"a": constant(ema_decay=None)}).phases[0].ema_decay is None


@pytest.mark.parametrize("bad", [True, 0, 1, -1, 1.1, math.nan, math.inf, "0.9"])
def test_ema_range(bad):
    for enabled in (True, False):
        with pytest.raises(ValueError, match=r"optim\.ema_params\.ema_decay"):
            compile_phases({"a": constant()}, ema_params={"ema": enabled, "ema_decay": bad})
    with pytest.raises(ValueError, match="phases.a.ema_decay"):
        compile_phases({"a": constant(ema_decay=bad)}, ema_params={"ema": True})


@pytest.mark.parametrize(
    ("optimizer", "before", "after", "reason"),
    [
        ("adam", {}, {"betas": [0.8, 0.9]}, "reset_optimizer: true"),
        ("adamw", {}, {"amsgrad": True}, "reset_optimizer: true"),
        ("adam", {"amsgrad": True}, {"amsgrad": False}, "reset_optimizer: true"),
        ("sgd", {"momentum": 0.9}, {"momentum": 0}, "reset_optimizer: true"),
    ],
)
def test_transition_safety(optimizer, before, after, reason):
    phases = {"a": constant(steps=2, optimizer_params=before), "b": constant(optimizer_params=after)}
    with pytest.raises(ValueError, match=reason) as exc:
        compile_phases(phases, optimizer=optimizer)
    phases["b"]["reset_optimizer"] = True
    assert compile_phases(phases, optimizer=optimizer).action_at(2) == f"reset:{optimizer}"
    assert f"optim.phases.b.optimizer_params.{next(iter(after))}" in str(exc.value)


@pytest.mark.parametrize("first", [True, False])
def test_type_switch_requires_anchor_and_starts_from_defaults(first):
    phases = {} if first else {"a": constant(steps=1)}
    phases["b"] = constant(optimizer="SGD")
    with pytest.raises(ValueError, match="optim.phases.b.optimizer_params.lr"):
        compile_phases(phases)
    phases["b"]["optimizer_params"] = {"lr": 0}
    for reset in ({}, {"reset_optimizer": False}):
        phases["b"].update(reset)
        plan = compile_phases(phases, optimizer_params={"lr": 1, "weight_decay": 0.3})
        assert plan.phases[-1].optimizer_params == dict(lr=0, weight_decay=0, momentum=0, dampening=0, nesterov=False)
        assert plan.action_at(int(not first)) == ("keep" if first else "switch:adamw->sgd")
    phases["b"]["reset_optimizer"] = True
    with pytest.raises(ValueError, match="optim.phases.b.reset_optimizer"):
        compile_phases(phases)


def test_reset_and_nesterov_constraints():
    with pytest.raises(ValueError, match="optim.phases.a.reset_optimizer"):
        compile_phases({"a": constant(reset_optimizer=True)})
    for patch in ({"momentum": 0}, {"momentum": 0.8, "dampening": 0.2}):
        with pytest.raises(ValueError, match="nesterov"):
            compile_phases({"a": constant()}, optimizer="sgd", optimizer_params={"lr": 0, "nesterov": True, **patch})
    plan = compile_phases(
        {"a": constant(steps=1, optimizer_params={"momentum": 0.9, "nesterov": True}), "b": constant()}, optimizer="SGD"
    )
    assert plan.phases[1].optimizer_params == {
        "lr": 1,
        "weight_decay": 0,
        "momentum": 0.9,
        "nesterov": True,
        "dampening": 0,
    }


def test_zero_digest():
    def digest(zero):
        phase = {"scheduler": "cosine", "scheduler_params": {"eta_min": zero}}
        return compile_phases({"main": phase}, optimizer_params={"lr": 1, "weight_decay": zero}).plan_digest

    assert digest(0) == digest(0.0) == digest(-0.0)


def test_digest_round_trip_and_immutability():
    betas = [0.7, 0.8]
    a = constant(steps=5, optimizer_params={"lr": 0.1, "betas": betas})
    b = constant(steps=5, optimizer_params={"lr": 0.2, "betas": betas})
    plan = compile_phases({"a": a, "b": b})
    assert plan.plan_digest == compile_phases({"renamed": a, "other": b}).plan_digest
    assert plan.plan_digest != compile_phases({"b": b, "a": a}).plan_digest
    assert plan.plan_digest != compile_phases({"a": a, "b": a}).plan_digest
    data = plan.to_dict()
    restored = OptimPhasePlan.from_dict(json.loads(json.dumps(data)))
    assert restored == plan
    assert data["phases"][0]["optimizer_params"]["betas"] == betas
    for phase in data["phases"]:
        del phase["name"]
    assert (
        plan.plan_digest == hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    )
    betas[0] = 0
    data["phases"][0]["optimizer_params"]["betas"][0] = 0
    assert plan.phases[0].optimizer_params["betas"] == (0.7, 0.8)
    with pytest.raises(TypeError):
        restored.phases[0].optimizer_params["lr"] = 0
    with pytest.raises(TypeError):
        restored.phases[0].optimizer_params["betas"][0] = 0
    with pytest.raises(FrozenInstanceError):
        restored.phases[0].end_step = 2


@pytest.mark.parametrize(
    "patch",
    [
        {"extra": 1},
        {"end_step": True},
        {"end_step": 1},
        {"end_step": 0},
        {"end_step": 1.5},
        {"name": "bad-name"},
        {"name": "a"},
        {"optimizer": "sgd"},
        {"optimizer": "AdamW"},
        {"optimizer": "unknown"},
        {"curve": "bad"},
        {"start_lr": False},
        {"start_lr": -1},
        {"end_lr": math.nan},
        {"end_lr": math.inf},
        {"end_lr": 0},
        {"curve": "cosine", "end_lr": 2},
        {"start_lr": 0, "end_lr": 0},
        {"optimizer_params": {"lr": 1}},
        {"optimizer_params": []},
        {"reset_optimizer": 1},
        {"optimizer": "adam", "reset_optimizer": True},
        {"ema_decay": 0.8},
        {"ema_decay": 1},
    ],
)
def test_corrupt_serialized_phase(patch):
    data = compile_phases({"a": constant(steps=1), "b": constant()}).to_dict()
    data["phases"][1].update(patch)
    with pytest.raises(ValueError):
        OptimPhasePlan.from_dict(data)


@pytest.mark.parametrize(
    ("patch", "error"),
    [({"amsgrad": True}, "amsgrad change requires reset_optimizer: true"), ({"lr": 1e-320}, "start_lr")],
)
def test_serialized_transition_and_linear_anchor(patch, error):
    data = compile_phases({"a": constant(steps=1), "b": {"scheduler": "linear"}}).to_dict()
    data["phases"][1]["optimizer_params"].update(patch)
    with pytest.raises(ValueError, match=error):
        OptimPhasePlan.from_dict(data)


def test_corrupt_serialized_structure():
    data = compile_phases({"a": constant()}).to_dict()
    for bad in [None, {}, {"phases": []}, {"phases": {}}, {"phases": [None]}, dict(data, unknown=1)]:
        with pytest.raises(ValueError):
            OptimPhasePlan.from_dict(bad)
    del data["phases"][0]["ema_decay"]
    with pytest.raises(ValueError):
        OptimPhasePlan.from_dict(data)


@pytest.mark.parametrize("optimizer", ["adam", "adamw", "sgd"])
def test_normalized_options_accept_real_cpu_update(optimizer):
    phase = compile_phases({"a": constant()}, optimizer=optimizer).phases[0]
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    factory = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[phase.optimizer]
    instance = factory([parameter], **phase.optimizer_params)
    parameter.grad = torch.ones_like(parameter)
    instance.step()
    assert parameter.item() == pytest.approx(1.0)


def test_explicit_entry_fields():
    for phase in (constant(), constant(reset_optimizer=False)):
        assert compile_phases({"a": phase}).phases[0].reset_optimizer is False
    with pytest.raises(ValueError, match="optim.phases.a.ema_decay"):
        compile_phases({"a": constant(ema_decay=None)}, ema_params={"ema": True})
    with pytest.raises(ValueError, match="optim.phases.a.scheduler_params.end_factor"):
        compile_phases(
            {"a": {"scheduler": "linear", "scheduler_params": {"end_factor": 2}}}, optimizer_params={"lr": 1e308}
        )


def test_config_partial_patch():
    phase = OptimPhaseConfig(scheduler="constant", optimizer_params={"weight_decay": 0})
    root = OptimConfig("mse", "sgd", OptimizerParamsConfig(0.1), phases={"main": phase})
    assert root.phases["main"].optimizer_params == {"weight_decay": 0}
    assert asdict(root.optimizer_params) == {
        "lr": 0.1,
        "weight_decay": 0.0,
        "eps": 1e-8,
        "betas": [0.9, 0.999],
        "amsgrad": False,
        "momentum": 0.0,
    }
    assert OptimPhaseConfig("linear").optimizer_params is None


def test_real_config_schema():
    directory = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas"
    schema = json.loads((directory / "qConfigSchema.json").read_text())
    assert schema["properties"]["optim"]["$ref"] == "./definitions/optim.json"
    optim = json.loads((directory / "definitions/optim.json").read_text())
    phases = optim["properties"]["phases"]
    assert phases["type"] == ["object", "null"] and phases["minProperties"] == 1
    assert phases["propertyNames"] == {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"}
    phase = phases["additionalProperties"]
    assert phase["required"] == ["scheduler"]
    assert phase["not"] == {"required": ["steps", "until"]}
    assert phase["additionalProperties"] is False
    props = phase["properties"]
    assert set(props) == {
        "steps",
        "until",
        "scheduler",
        "optimizer",
        "reset_optimizer",
        "scheduler_params",
        "optimizer_params",
        "ema_decay",
    }
    assert props["scheduler"]["enum"] == ["constant", "linear", "cosine"]
    patch = props["optimizer_params"]
    assert "required" not in patch and patch["additionalProperties"] is False
    assert patch["properties"]["lr"]["minimum"] == 0
    root = optim["properties"]["optimizer_params"]
    assert root["required"] == ["lr"] and root["additionalProperties"] is False
    assert set(root["properties"]) == {"lr", "weight_decay", "eps", "betas", "amsgrad", "momentum"}
    assert root["properties"]["lr"]["minimum"] == 1e-8
    assert set(patch["properties"]) == set(root["properties"]) | {"dampening", "nesterov"}
    assert props["scheduler_params"]["additionalProperties"] is False
    assert set(props["scheduler_params"]["properties"]) == {"start_factor", "end_factor", "eta_min"}
    assert props["ema_decay"] == {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}
    assert props["reset_optimizer"] == {"type": "boolean"}
    assert props["until"] == {"$ref": "#/properties/phases/additionalProperties/properties/steps"}
    integer, literal = props["steps"]["oneOf"]
    assert integer == {"type": "integer", "minimum": 1} and literal["type"] == "string"
    assert all(re.fullmatch(literal["pattern"], v) for v in ("1k", "1.5M", "0.29epoch"))
    assert not any(re.fullmatch(literal["pattern"], v) for v in ("0k", "0epoch", "0.0k"))


def test_epoch_product_overflow_has_phase_path():
    with pytest.raises(ValueError, match=r"optim\.phases\.warm\.steps"):
        compile_optim_phase_plan(
            config(phases={"warm": constant(steps="10epoch")}), effective_budget=5, steps_per_epoch=10**308
        )


def test_from_dict_rejects_underflowed_linear_start_factor():
    data = compile_phases({"warm": {"scheduler": "linear"}}, optimizer_params={"lr": 1e308}).to_dict()
    data["phases"][0]["start_lr"] = 1e-300
    with pytest.raises(ValueError, match="start_lr"):
        OptimPhasePlan.from_dict(data)


def test_boundary_actions_and_in_place_patches():
    plan = compile_phases(
        {
            "start": constant(steps=2),
            "adjust": constant(steps=1, optimizer_params={"eps": 0}),
            "restart": constant(steps=1, reset_optimizer=True),
            "plain": constant(steps=1, optimizer="sgd", optimizer_params={"lr": 0.2}),
            "buffer": constant(steps=1, optimizer_params={"momentum": 0.8, "dampening": 0.2}),
            "accelerate": constant(steps=1, optimizer_params={"momentum": 0.9, "dampening": 0, "nesterov": True}),
            "finish": constant(optimizer="adam", optimizer_params={"lr": 0.01}),
        }
    )
    assert plan.phases[2].optimizer_params["eps"] == 0
    assert plan.phases[5].optimizer_params["nesterov"]
    assert plan.phases[-1].optimizer_params["eps"] == 1e-8
    actions = {3: "reset:adamw", 4: "switch:adamw->sgd", 7: "switch:sgd->adam"}
    restored = OptimPhasePlan.from_dict(plan.to_dict())
    for step in range(plan.budget + 1):
        assert plan.action_at(step) == restored.action_at(step) == actions.get(step, "keep")
