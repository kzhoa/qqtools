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

from qqtools.config.yaml.qyaml import load_yaml
from qqtools.plugins.qpipeline.entry_utils._curve_expr import (
    compile_cached_expr,
    eval_expr_factor,
    parse_and_canonicalize_expr,
)
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhase,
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


@pytest.mark.parametrize("key", ["steps", "until"])
@pytest.mark.parametrize("bad_literal", ["01", "00", "00.001k", "01epoch"])
def test_leading_zero_duration_literals_rejected(key, bad_literal):
    with pytest.raises(ValueError, match=f"optim.phases.main.{key}"):
        compile_optim_phase_plan(
            config(phases={"main": constant(**{key: bad_literal})}), effective_budget=10, steps_per_epoch=10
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
    assert props["scheduler"] == {
        "oneOf": [
            {"type": "string", "enum": ["constant", "linear", "cosine", "one_minus_sqrt", "expr"]},
            {"$ref": "#/definitions/arrow_scheduler"},
        ]
    }
    assert "arrow_scheduler" in optim["definitions"]
    patch = props["optimizer_params"]
    assert patch["type"] == ["object", "null"]
    assert "required" not in patch and patch["additionalProperties"] is False
    assert patch["properties"]["lr"]["minimum"] == 0
    root = optim["properties"]["optimizer_params"]
    assert root["required"] == ["lr"] and root["additionalProperties"] is False
    assert set(root["properties"]) == {
        "lr",
        "weight_decay",
        "eps",
        "betas",
        "amsgrad",
        "momentum",
        "dampening",
        "nesterov",
        "alpha",
        "ns_steps",
        "ns_dtype",
        "adamw_lr_scale",
    }
    assert root["properties"]["lr"]["minimum"] == 1e-8
    assert set(patch["properties"]) == set(root["properties"]) - {"alpha"}
    assert props["scheduler_params"] == {"type": ["object", "null"]}
    assert "allOf" in phase and len(phase["allOf"]) == 8
    assert props["ema_decay"] == {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}
    assert props["reset_optimizer"] == {"type": "boolean"}
    assert props["until"] == {"$ref": "#/properties/phases/additionalProperties/properties/steps"}
    integer, literal = props["steps"]["oneOf"]
    assert integer == {"type": "integer", "minimum": 1} and literal["type"] == "string"
    assert all(re.fullmatch(literal["pattern"], v) for v in ("1k", "1.5M", "0.29epoch"))
    assert not any(re.fullmatch(literal["pattern"], v) for v in ("0k", "0epoch", "0.0k"))


def _eval_draft07_phase_rule(rule: dict, instance: object, *, definitions: dict | None = None) -> bool:
    if "$ref" in rule:
        ref = rule["$ref"]
        assert definitions is not None and ref.startswith("#/definitions/"), f"unsupported $ref: {ref}"
        return _eval_draft07_phase_rule(
            definitions[ref.removeprefix("#/definitions/")], instance, definitions=definitions
        )
    if "required" in rule and any(k not in instance for k in rule["required"]):
        return False
    if "const" in rule and instance != rule["const"]:
        return False
    if "enum" in rule and instance not in rule["enum"]:
        return False
    if "type" in rule:
        expected = rule["type"]
        if expected == "object" and not isinstance(instance, dict):
            return False
        if expected == "string" and not isinstance(instance, str):
            return False
        if expected == "number" and (isinstance(instance, bool) or not isinstance(instance, (int, float))):
            return False
    if isinstance(instance, str):
        if "minLength" in rule and len(instance) < rule["minLength"]:
            return False
        if "maxLength" in rule and len(instance) > rule["maxLength"]:
            return False
        if "pattern" in rule and re.search(rule["pattern"], instance) is None:
            return False
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in rule and instance < rule["minimum"]:
            return False
    if isinstance(instance, dict):
        if "maxProperties" in rule and len(instance) > rule["maxProperties"]:
            return False
        props = rule.get("properties", {})
        if rule.get("additionalProperties") is False and any(k not in props for k in instance):
            return False
        for key, subrule in props.items():
            if key in instance and not _eval_draft07_phase_rule(subrule, instance[key], definitions=definitions):
                return False
    if "not" in rule and _eval_draft07_phase_rule(rule["not"], instance, definitions=definitions):
        return False
    if "if" in rule and _eval_draft07_phase_rule(rule["if"], instance, definitions=definitions):
        return _eval_draft07_phase_rule(rule["then"], instance, definitions=definitions)
    return True


def _validate_phase_schema_conditionals(optim_schema: dict, phase_obj: dict) -> bool:
    phase_schema = optim_schema["properties"]["phases"]["additionalProperties"]
    definitions = optim_schema.get("definitions", {})
    if not all(k in phase_obj for k in phase_schema["required"]):
        return False
    if (
        "scheduler_params" in phase_obj
        and phase_obj["scheduler_params"] is not None
        and not isinstance(phase_obj["scheduler_params"], dict)
    ):
        return False
    return all(_eval_draft07_phase_rule(branch, phase_obj, definitions=definitions) for branch in phase_schema["allOf"])


def test_optim_schema_per_curve_conditionals():
    directory = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas"
    optim_schema = json.loads((directory / "definitions/optim.json").read_text())

    valid = [
        {"scheduler": "constant"},
        {"scheduler": "constant", "scheduler_params": {}},
        {"scheduler": "linear", "scheduler_params": {"start_factor": 0.1, "end_factor": 0.5}},
        {"scheduler": "linear", "scheduler_params": {"start_factor": 0.1, "eta_min": 1e-4}},
        {"scheduler": "cosine", "scheduler_params": {"eta_min": 1e-6}},
        {"scheduler": "one_minus_sqrt", "scheduler_params": {"eta_min": 0.0}},
        {"scheduler": "one_minus_sqrt"},
        {"scheduler": "expr", "scheduler_params": {"expr": "1 / sqrt(1 + 9 * u)"}},
        {"scheduler": "expr", "scheduler_params": {"expr": "u" * 1 + " " + "1" * 126}},
        {"scheduler": "warmup(10, start_factor=0.1) -> stable() -> cosine(5, eta_min=1e-6)"},
        {"scheduler": "stable() -> cosine(5)"},
    ]
    invalid = [
        {"scheduler": "constant", "scheduler_params": {"eta_min": 0.0}},
        {"scheduler": "constant", "scheduler_params": {"expr": "1.0"}},
        {"scheduler": "linear", "scheduler_params": {"end_factor": 0.1, "eta_min": 0.0}},
        {"scheduler": "linear", "scheduler_params": {"expr": "1 - u"}},
        {"scheduler": "cosine", "scheduler_params": {"start_factor": 0.1}},
        {"scheduler": "cosine", "scheduler_params": {"expr": "1 - u"}},
        {"scheduler": "one_minus_sqrt", "scheduler_params": {"start_factor": 0.1}},
        {"scheduler": "one_minus_sqrt", "scheduler_params": {"expr": "1 - u"}},
        {"scheduler": "expr"},
        {"scheduler": "expr", "scheduler_params": {}},
        {"scheduler": "expr", "scheduler_params": {"expr": ""}},
        {"scheduler": "expr", "scheduler_params": {"expr": "   "}},
        {"scheduler": "expr", "scheduler_params": {"expr": "1" * 129}},
        {"scheduler": "expr", "scheduler_params": {"expr": "1 - u", "eta_min": 0.0}},
        {"scheduler": "warmup(10) -> cosine(5)", "scheduler_params": {}},
        {"scheduler": "warmup(10) -> cosine(5)", "scheduler_params": None},
        {"scheduler": "warmup(10) -> cosine(5)", "scheduler_params": {"eta_min": 0.0}},
    ]
    for obj in valid:
        assert _validate_phase_schema_conditionals(optim_schema, obj), f"expected valid: {obj}"
    for obj in invalid:
        assert not _validate_phase_schema_conditionals(optim_schema, obj), f"expected invalid: {obj}"

    try:
        import jsonschema  # type: ignore[import-not-found]
    except ImportError:
        return
    phase_schema = {
        "definitions": optim_schema["definitions"],
        **optim_schema["properties"]["phases"]["additionalProperties"],
    }
    validator = jsonschema.Draft7Validator(phase_schema)
    for obj in valid:
        assert validator.is_valid(obj), f"jsonschema rejected valid: {obj}"
    for obj in invalid:
        assert not validator.is_valid(obj), f"jsonschema accepted invalid: {obj}"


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


def test_one_minus_sqrt_curve_and_bounds():
    plan_default = compile_phases(
        {"cool": {"scheduler": "one_minus_sqrt", "steps": 4}}, budget=4, optimizer_params={"lr": 2.0}
    )
    assert [plan_default.lr_at(t) for t in range(5)] == pytest.approx(
        [2.0, 1.0, 2.0 * (1.0 - math.sqrt(0.5)), 2.0 * (1.0 - math.sqrt(0.75)), 0.0]
    )

    plan_floor = compile_phases(
        {"cool": {"scheduler": "one_minus_sqrt", "steps": 4, "scheduler_params": {"eta_min": 1e-6}}},
        budget=4,
        optimizer_params={"lr": 1.0},
    )
    assert plan_floor.lr_at(0) == 1.0
    assert plan_floor.lr_at(1) == pytest.approx(1e-6 + (1.0 - 1e-6) * 0.5)
    assert plan_floor.lr_at(2) == pytest.approx(1e-6 + (1.0 - 1e-6) * (1.0 - math.sqrt(0.5)))
    assert plan_floor.lr_at(4) == 1e-6

    with pytest.raises(ValueError, match="eta_min exceeds start_lr"):
        compile_phases({"cool": {"scheduler": "one_minus_sqrt", "scheduler_params": {"eta_min": 1.1}}})
    with pytest.raises(ValueError, match="eta_min"):
        compile_phases({"cool": {"scheduler": "one_minus_sqrt", "scheduler_params": {"eta_min": -0.1}}})
    with pytest.raises(ValueError, match="start_factor"):
        compile_phases({"cool": {"scheduler": "one_minus_sqrt", "scheduler_params": {"start_factor": 0.1}}})


@pytest.mark.parametrize(
    ("expr", "fn"),
    [
        ("1 - sqrt(u)", lambda u: 1.0 - math.sqrt(u)),
        ("1 / sqrt(1 + 9 * u)", lambda u: 1.0 / math.sqrt(1.0 + 9.0 * u)),
        ("exp(-5 * u)", lambda u: math.exp(-5.0 * u)),
        ("(1 - u) ** 2", lambda u: math.pow(1.0 - u, 2.0)),
        ("0.5 * (1 + cos(pi * u))", lambda u: 0.5 * (1.0 + math.cos(math.pi * u))),
        ("max(0.01, 1 - u)", lambda u: max(0.01, 1.0 - u)),
        ("min(1, 0.01 + 0.99 * u ** 2)", lambda u: min(1.0, 0.01 + 0.99 * math.pow(u, 2.0))),
    ],
)
def test_expr_curves_values_and_roundtrip(expr, fn):
    plan = compile_phases(
        {"cool": {"scheduler": "expr", "steps": 4, "scheduler_params": {"expr": expr}}},
        budget=4,
        optimizer_params={"lr": 2.0},
    )
    for t in range(5):
        assert plan.lr_at(t) == pytest.approx(2.0 * fn(t / 4.0))
    data = plan.to_dict()
    assert len(data["phases"][0]) == 10
    assert data["phases"][0]["curve_expr"] == plan.phases[0].curve_expr
    assert OptimPhasePlan.from_dict(data) == plan


def test_expr_non_unit_entry_zero_anchor_switch_and_one_step():
    plan = compile_phases(
        {
            "a": {"scheduler": "constant", "steps": 1},
            "b": {
                "scheduler": "expr",
                "steps": 1,
                "optimizer": "sgd",
                "optimizer_params": {"lr": 0.5},
                "scheduler_params": {"expr": "0.5 + 0.5 * u"},
            },
            "c": {
                "scheduler": "expr",
                "steps": 2,
                "optimizer_params": {"lr": 0.0},
                "scheduler_params": {"expr": "1 / sqrt(1 + 9 * u)"},
            },
        },
        budget=4,
        optimizer_params={"lr": 1.0},
    )
    assert plan.phases[1].start_lr == 0.25 and plan.phases[1].end_lr == 0.5
    assert plan.phases[2].start_lr == 0.0 and plan.phases[2].end_lr == 0.0
    assert plan.lr_at(1) == 0.25 and plan.lr_at(2) == 0.0 and plan.lr_at(4) == 0.0


def test_format_plan_summary_entry_column():
    plan = compile_phases(
        {
            "hold": constant(steps=2),
            "jump_expr": {"scheduler": "expr", "steps": 2, "scheduler_params": {"expr": "1 / sqrt(2 + 8 * u)"}},
            "tiny": {
                "scheduler": "constant",
                "steps": 2,
                "optimizer_params": {"lr": 0.001000001},
            },
            "zero": {"scheduler": "constant", "steps": 2, "optimizer_params": {"lr": 0.0}},
            "from_zero": {"scheduler": "constant", "steps": 2, "optimizer_params": {"lr": 0.001}},
        },
        budget=10,
        optimizer_params={"lr": 0.001},
    )
    lines = format_plan_summary(plan).splitlines()
    assert lines[0] == "phase | steps | optimizer | curve | start LR | end LR | entry | EMA"
    assert " | — | " in lines[1]
    assert "expr(1.0 / sqrt(2.0 + 8.0 * u))" in lines[2]
    assert " | ↓ 29.29% | " in lines[2]
    assert " | ↑ +0.001 | " in lines[5]

    tiny_plan = compile_phases(
        {
            "a": constant(steps=1, optimizer_params={"lr": 0.001}),
            "b": constant(steps=1, optimizer_params={"lr": 0.001000001}),
            "sub": constant(steps=1, optimizer_params={"lr": 1e-320}),
            "after_sub": constant(steps=1, optimizer_params={"lr": 0.001}),
        },
        budget=4,
    )
    tiny_lines = format_plan_summary(tiny_plan).splitlines()
    assert " | ≠ (<0.01%) | " in tiny_lines[2]
    assert " | ↑ +0.001 | " in tiny_lines[4]


@pytest.mark.parametrize("accum_dtype", [None, "float32", "float64"])
def test_ema_accum_dtype_accepted_without_affecting_plan_digest(accum_dtype):
    baseline = compile_phases({"a": constant()}, ema_params={"ema": True, "ema_decay": 0.9})
    with_accum = compile_phases(
        {"a": constant()}, ema_params={"ema": True, "ema_decay": 0.9, "accum_dtype": accum_dtype}
    )
    assert with_accum.plan_digest == baseline.plan_digest
    assert with_accum == baseline


@pytest.mark.parametrize("bad", ["fp64", "double", True, "float16", "bfloat16"])
def test_ema_accum_dtype_rejected_even_when_ema_disabled(bad):
    with pytest.raises(ValueError, match=r"optim\.ema_params\.accum_dtype"):
        compile_phases({"a": constant()}, ema_params={"ema": False, "accum_dtype": bad})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1+(1e16-1e16)", "1.0 + (1e+16 - 1e+16)"),
        ("1e308*(2/1e308)", "1e+308 * (2.0 / 1e+308)"),
        ("2*+(u+1)", "2.0 * (u + 1.0)"),
        ("-+u", "-u"),
        ("-0.0", "0.0"),
        ("-(0.0)", "0.0"),
        ("-2 ** 2", "-(2.0 ** 2.0)"),
        ("(-u) ** 2", "(-u) ** 2.0"),
        ("2 ** (-u)", "2.0 ** (-u)"),
        ("(u ** 2) ** 3", "(u ** 2.0) ** 3.0"),
        ("u ** 2 ** 3", "u ** 2.0 ** 3.0"),
        ("0x2 * u", "2.0 * u"),
        ("(1e-3)", "0.001"),
    ],
)
def test_expr_canonicalization_idempotence_and_semantics(raw, expected):
    canonical, tree = parse_and_canonicalize_expr(raw, "test.expr")
    assert canonical == expected
    recanonical, retree = parse_and_canonicalize_expr(canonical, "test.expr")
    assert recanonical == canonical
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
        try:
            a = eval_expr_factor(tree, u, "orig")
        except ValueError:
            with pytest.raises(ValueError):
                eval_expr_factor(retree, u, "canon")
        else:
            assert eval_expr_factor(retree, u, "canon") == a


def test_expr_whitespace_normalized_digest_and_raw_vs_canonical_cap():
    p1 = compile_phases({"a": {"scheduler": "expr", "scheduler_params": {"expr": "1/sqrt(1+9*u)"}}})
    p2 = compile_phases({"a": {"scheduler": "expr", "scheduler_params": {"expr": "  1 / sqrt( 1 + 9 * u )  "}}})
    assert p1.plan_digest == p2.plan_digest

    # 127 raw chars expanding to 189 canonical chars (<= 256) succeeds.
    long_valid = "+".join(["1234567"] * 16)
    assert len(long_valid) == 127
    canonical, _ = parse_and_canonicalize_expr(long_valid, "test.expr")
    assert 128 < len(canonical) <= 256
    assert (
        compile_phases({"a": {"scheduler": "expr", "scheduler_params": {"expr": long_valid}}}).phases[0].curve_expr
        == canonical
    )

    # 129 raw chars rejected at raw cap.
    with pytest.raises(ValueError, match="128"):
        compile_phases({"a": {"scheduler": "expr", "scheduler_params": {"expr": "1+" * 64 + "1"}}})

    # Compact scientific notation expanding past 256 canonical chars rejected.
    with pytest.raises(ValueError, match="256"):
        compile_phases({"a": {"scheduler": "expr", "scheduler_params": {"expr": "1e15+" * 12 + "1e15"}}})


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "   ",
        1e-3,
        None,
        True,
        "__import__('os')",
        "(lambda x: x)(u)",
        "u.__class__",
        "[u for u in [1]]",
        "sqrt(u=1)",
        "sqrt(*[1])",
        "10 ** 10 ** 10",
        "(-1) ** 0.5",
        "True + u",
        "log(0)",
        "sqrt(-u)",
        "min(1, 1e308 * 2)",
        "1 / (0.5 - u)",
        "1 - 2 * u",
        "x + 1",
        "e ** (-u)",
        "N * u",
        "min(1)",
        "sqrt(1, 2)",
        "+".join(["u"] * 30),
    ],
)
def test_expr_security_overflow_and_probe_rejection(bad_expr):
    with pytest.raises(ValueError):
        compile_phases({"cool": {"scheduler": "expr", "scheduler_params": {"expr": bad_expr}}})


def test_expr_scaled_overflow_caught_by_f_max_probe():
    with pytest.raises(ValueError, match="finite"):
        compile_phases(
            {"cool": {"scheduler": "expr", "scheduler_params": {"expr": "1e308 * u * (1 - u)"}}},
            optimizer_params={"lr": 10.0},
        )


def test_expr_missing_or_extra_scheduler_params():
    with pytest.raises(ValueError, match="expr"):
        compile_phases({"cool": {"scheduler": "expr"}})
    with pytest.raises(ValueError, match="eta_min"):
        compile_phases({"cool": {"scheduler": "expr", "scheduler_params": {"expr": "1 - u", "eta_min": 0.0}}})
    with pytest.raises(ValueError, match="start_factor"):
        compile_phases({"cool": {"scheduler": "expr", "scheduler_params": {"expr": "1 - u", "start_factor": 0.1}}})


def test_expr_from_dict_strict_validation_and_nine_key_v154_compat():
    # Golden v1.5.4 9-key plan must deserialize cleanly and serialize identically (omitting curve_expr).
    golden_v154 = {
        "phases": [
            {
                "name": "warm",
                "end_step": 2,
                "optimizer": "adamw",
                "optimizer_params": {
                    "lr": 0.1,
                    "weight_decay": 0.0,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "amsgrad": False,
                },
                "reset_optimizer": False,
                "ema_decay": None,
                "curve": "linear",
                "start_lr": 0.0,
                "end_lr": 0.1,
            },
            {
                "name": "hold",
                "end_step": 5,
                "optimizer": "adamw",
                "optimizer_params": {
                    "lr": 0.1,
                    "weight_decay": 0.0,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "amsgrad": False,
                },
                "reset_optimizer": False,
                "ema_decay": None,
                "curve": "constant",
                "start_lr": 0.1,
                "end_lr": 0.1,
            },
            {
                "name": "cool",
                "end_step": 10,
                "optimizer": "adamw",
                "optimizer_params": {
                    "lr": 0.1,
                    "weight_decay": 0.0,
                    "betas": [0.9, 0.999],
                    "eps": 1e-8,
                    "amsgrad": False,
                },
                "reset_optimizer": False,
                "ema_decay": None,
                "curve": "cosine",
                "start_lr": 0.1,
                "end_lr": 0.0,
            },
        ]
    }
    restored = OptimPhasePlan.from_dict(golden_v154)
    assert restored.to_dict() == golden_v154
    assert restored.plan_digest == "1076bf5f7e5325fa609b26afae509f1ac0b07f43565536bd07925602b35b9e76"
    for phase in restored.to_dict()["phases"]:
        assert len(phase) == 9 and "curve_expr" not in phase

    # Reject unexpected curve_expr on non-expr phase (even if None).
    bad_non_expr = json.loads(json.dumps(golden_v154))
    bad_non_expr["phases"][0]["curve_expr"] = None
    with pytest.raises(ValueError, match="curve_expr"):
        OptimPhasePlan.from_dict(bad_non_expr)

    # Reject missing, non-canonical, unsafe, or endpoint-mismatched curve_expr.
    expr_data = compile_phases({"cool": {"scheduler": "expr", "scheduler_params": {"expr": "1 - u"}}}).to_dict()
    for mutate in (
        lambda d: d["phases"][0].pop("curve_expr"),
        lambda d: d["phases"][0].update(curve_expr=None),
        lambda d: d["phases"][0].update(curve_expr="1-u"),
        lambda d: d["phases"][0].update(curve_expr="__import__('os')"),
        lambda d: d["phases"][0].update(start_lr=0.5),
        lambda d: d["phases"][0].update(end_lr=0.5),
    ):
        corrupted = json.loads(json.dumps(expr_data))
        mutate(corrupted)
        with pytest.raises(ValueError):
            OptimPhasePlan.from_dict(corrupted)

    # Direct OptimPhase construction also checks non-str curve_expr before cache lookup.
    with pytest.raises(ValueError, match="curve_expr"):
        OptimPhase(
            name="cool",
            end_step=10,
            optimizer="adamw",
            optimizer_params=expr_data["phases"][0]["optimizer_params"],
            reset_optimizer=False,
            ema_decay=None,
            curve="expr",
            start_lr=1.0,
            end_lr=0.0,
            curve_expr=123,  # type: ignore[arg-type]
        )
    assert compile_cached_expr.cache_info().maxsize == 64


def test_expr_yaml_round_trip_and_bare_scientific_guard(tmp_path):
    yaml_file = tmp_path / "expr_cfg.yaml"
    yaml_file.write_text(
        "\n".join(
            [
                "optim:",
                "  optimizer: adamw",
                "  optimizer_params:",
                "    lr: 1.0e-3",
                "  phases:",
                "    rsqrt:",
                "      steps: 10",
                "      scheduler: expr",
                "      scheduler_params:",
                '        expr: "1 / sqrt(1 + 9 * u)"',
                "    const_mult:",
                "      steps: 10",
                "      scheduler: expr",
                "      scheduler_params:",
                '        expr: "(1e-3)"',
            ]
        )
    )
    loaded = load_yaml(yaml_file)
    plan = compile_optim_phase_plan(loaded["optim"], effective_budget=20)
    assert plan.phases[0].curve_expr == "1.0 / sqrt(1.0 + 9.0 * u)"
    assert plan.phases[1].curve_expr == "0.001"
    assert plan.phases[1].start_lr == pytest.approx(1e-3 / math.sqrt(10.0) * 1e-3)

    bare_yaml = tmp_path / "bare_sci.yaml"
    bare_yaml.write_text(
        "\n".join(
            [
                "optim:",
                "  optimizer: adamw",
                "  optimizer_params:",
                "    lr: 1.0e-3",
                "  phases:",
                "    bad:",
                "      steps: 10",
                "      scheduler: expr",
                "      scheduler_params:",
                '        expr: "1e-3"',
            ]
        )
    )
    bare_loaded = load_yaml(bare_yaml)
    assert isinstance(bare_loaded["optim"]["phases"]["bad"]["scheduler_params"]["expr"], float)
    with pytest.raises(ValueError, match="must be a string"):
        compile_optim_phase_plan(bare_loaded["optim"], effective_budget=10)
