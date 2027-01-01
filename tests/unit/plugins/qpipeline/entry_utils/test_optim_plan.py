"""Unit tests for _lr_curves.py and optim_plan.py (unified declarative OptimPlan contract)."""

import math
import warnings

import pytest
import torch
from torch import nn

from qqtools.plugins.qpipeline.entry_utils._lr_curves import (
    DISCRETE_CURVES,
    FORWARD_ONLY_CURVES,
    compute_discrete_end_lr,
    eval_curve_lr,
)
from qqtools.plugins.qpipeline.entry_utils.optim_plan import (
    OptimController,
    OptimPhase,
    OptimPlan,
    ParamGroupLayout,
    _compile_optim_plan,
    compile_optim_plan,
    expected_plan_state_keys,
    format_plan_summary,
    is_declarative_scheduler_config,
    parse_step_literal,
    validate_live_optimizer_state,
    validate_plan_checkpoint_state,
)
from qqtools.torch.optim import HybridMuon


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=True)
        self.norm = nn.LayerNorm(4)
        self.head = nn.Linear(4, 2, bias=False)

    def get_no_decay_params(self) -> list[str]:
        return ["proj.bias", "norm.weight", "norm.bias"]


def _base_optim(**overrides) -> dict:
    cfg = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01},
        "scheduler": None,
        "scheduler_params": {},
        "warmup_params": None,
        "ema_params": None,
    }
    cfg.update(overrides)
    return cfg


def _step_model(ctrl: OptimController, model: nn.Module) -> None:
    ctrl.zero_grad()
    x = torch.randn(2, 4)
    loss = model(x).sum() if isinstance(model, nn.Sequential) else model.head(model.norm(model.proj(x))).sum()
    loss.backward()
    ctrl.step()
    ctrl.after_update(ctrl.completed_steps + 1)


# ---------------------------------------------------------------------------
# Pure curve evaluator (_lr_curves.py)
# ---------------------------------------------------------------------------


def test_lr_curves_closed_form_values():
    assert DISCRETE_CURVES == frozenset({"step", "multi_step"})
    assert FORWARD_ONLY_CURVES == frozenset({"constant", "step", "multi_step"})

    assert eval_curve_lr("constant", t=3, duration=10, start_lr=0.1, end_lr=0.1, anchor_lr=0.1) == 0.1
    assert math.isclose(
        eval_curve_lr("linear", t=5, duration=10, start_lr=0.0, end_lr=1.0, anchor_lr=1.0), 0.5, rel_tol=1e-12
    )
    assert math.isclose(
        eval_curve_lr("cosine", t=5, duration=10, start_lr=1.0, end_lr=0.0, anchor_lr=1.0), 0.5, rel_tol=1e-12
    )
    assert math.isclose(
        eval_curve_lr("one_minus_sqrt", t=4, duration=16, start_lr=1.0, end_lr=0.0, anchor_lr=1.0), 0.5, rel_tol=1e-12
    )
    assert math.isclose(
        eval_curve_lr("expr", t=5, duration=10, start_lr=1.0, end_lr=0.0, anchor_lr=1.0, curve_expr="1.0 - u"),
        0.5,
        rel_tol=1e-12,
    )


def test_discrete_curves_and_duplicate_milestones():
    assert math.isclose(compute_discrete_end_lr("step", 1.0, 10, step_size=3, gamma=0.5), 0.5**3, rel_tol=1e-12)
    assert (
        eval_curve_lr("step", t=0, duration=10, start_lr=1.0, end_lr=0.5**3, anchor_lr=1.0, step_size=3, gamma=0.5)
        == 1.0
    )
    assert math.isclose(
        eval_curve_lr("step", t=6, duration=10, start_lr=1.0, end_lr=0.5**3, anchor_lr=1.0, step_size=3, gamma=0.5),
        0.25,
        rel_tol=1e-12,
    )

    # Duplicate milestones must multiply gamma twice at step 4.
    ms = (2, 4, 4, 8)
    end_lr = compute_discrete_end_lr("multi_step", 1.0, 10, milestones=ms, gamma=0.5)
    assert math.isclose(end_lr, 0.5**4, rel_tol=1e-12)
    assert (
        eval_curve_lr(
            "multi_step", t=1, duration=10, start_lr=1.0, end_lr=end_lr, anchor_lr=1.0, milestones=ms, gamma=0.5
        )
        == 1.0
    )
    assert math.isclose(
        eval_curve_lr(
            "multi_step", t=3, duration=10, start_lr=1.0, end_lr=end_lr, anchor_lr=1.0, milestones=ms, gamma=0.5
        ),
        0.5,
        rel_tol=1e-12,
    )
    assert math.isclose(
        eval_curve_lr(
            "multi_step", t=4, duration=10, start_lr=1.0, end_lr=end_lr, anchor_lr=1.0, milestones=ms, gamma=0.5
        ),
        0.5**3,
        rel_tol=1e-12,
    )
    assert math.isclose(
        eval_curve_lr(
            "multi_step", t=8, duration=10, start_lr=1.0, end_lr=end_lr, anchor_lr=1.0, milestones=ms, gamma=0.5
        ),
        0.5**4,
        rel_tol=1e-12,
    )


def test_discrete_curve_validation_rejects_bad_inputs():
    from qqtools.plugins.qpipeline.entry_utils._lr_curves import normalize_milestones

    with pytest.raises(ValueError, match="step_size"):
        compute_discrete_end_lr("step", 1.0, 10, step_size=0, gamma=0.5)
    with pytest.raises(ValueError, match="gamma"):
        compute_discrete_end_lr("step", 1.0, 10, step_size=3, gamma=0.0)
    with pytest.raises(ValueError, match="milestones"):
        normalize_milestones((0, 2))
    assert normalize_milestones((5, 2)) == (2, 5)


# ---------------------------------------------------------------------------
# Classifier & literals
# ---------------------------------------------------------------------------


def test_is_declarative_scheduler_config_and_step_literal():
    assert is_declarative_scheduler_config({"scheduler": None}) is True
    assert is_declarative_scheduler_config({"scheduler": ""}) is True
    assert is_declarative_scheduler_config({"scheduler": "cosine"}) is True
    assert is_declarative_scheduler_config({"scheduler": "step"}) is True
    assert is_declarative_scheduler_config({"scheduler": "multi_step"}) is True
    assert is_declarative_scheduler_config({"scheduler": "linear"}) is True
    assert is_declarative_scheduler_config({"scheduler": "one_minus_sqrt"}) is True
    assert is_declarative_scheduler_config({"scheduler": "expr"}) is True
    assert is_declarative_scheduler_config({"scheduler": "warmup(10) -> cosine(90)"}) is True
    assert is_declarative_scheduler_config({"phases": {"p1": {"scheduler": "constant", "steps": 10}}}) is True
    assert is_declarative_scheduler_config({"scheduler": "plateau"}) is False
    assert is_declarative_scheduler_config({"scheduler": "custom_unknown"}) is False

    assert parse_step_literal(100) == 100
    assert parse_step_literal("10k") == 10_000
    assert parse_step_literal("1.5k") == 1500
    assert parse_step_literal("2M") == 2_000_000
    with pytest.raises(ValueError):
        parse_step_literal("1.2345k")


# ---------------------------------------------------------------------------
# Name-agnostic equivalence & shorthand lowering
# ---------------------------------------------------------------------------


def test_name_agnostic_equivalence_shorthand_dsl_and_phases():
    shorthand = compile_optim_plan(
        _base_optim(
            scheduler="cosine",
            scheduler_params={"eta_min": 0.0},
            warmup_params={"warmup_steps": 1000, "warmup_factor": 0.1},
        ),
        total_steps=10_000,
    )
    dsl = compile_optim_plan(
        _base_optim(scheduler="warmup(1000, start_factor=0.1) -> cosine(9000)"),
        total_steps=10_000,
    )
    phased = compile_optim_plan(
        _base_optim(
            phases={
                "w": {
                    "steps": 1000,
                    "scheduler": "linear",
                    "scheduler_params": {"start_factor": 0.1, "end_factor": 1.0},
                },
                "c": {
                    "steps": 9000,
                    "scheduler": "cosine",
                    "scheduler_params": {"eta_min": 0.0},
                },
            }
        ),
        total_steps=10_000,
    )

    assert [p.name for p in shorthand.phases] == ["warmup", "main"]
    assert shorthand.plan_digest == dsl.plan_digest == phased.plan_digest
    for step in (0, 1, 500, 1000, 2500, 5500, 9999, 10_000):
        assert math.isclose(shorthand.lr_at(step), dsl.lr_at(step), rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(shorthand.lr_at(step), phased.lr_at(step), rel_tol=1e-12, abs_tol=1e-15)


def test_shorthand_cosine_t_max_hold_and_warning():
    with pytest.warns(UserWarning, match="hold"):
        comp = _compile_optim_plan(
            _base_optim(
                scheduler="cosine",
                scheduler_params={"T_max": 60, "eta_min": 0.0},
                warmup_params={"warmup_steps": 10, "warmup_factor": 0.2},
            ),
            total_steps=100,
        )
    assert [p.name for p in comp.plan.phases] == ["warmup", "main", "hold"]
    assert comp.warmup_reset_step == 10
    assert comp.plan.lr_at(70) == 0.0
    assert comp.plan.lr_at(85) == 0.0
    assert comp.plan.lr_at(100) == 0.0

    # Non-zero eta_min should NOT emit the zero-hold warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan_nonzero = compile_optim_plan(
            _base_optim(scheduler="cosine", scheduler_params={"T_max": 60, "eta_min": 1e-5}),
            total_steps=100,
        )
    assert not caught
    assert [p.name for p in plan_nonzero.phases] == ["main", "hold"]
    assert plan_nonzero.lr_at(80) == 1e-5

    # T_max > R must fail fast.
    with pytest.raises(ValueError, match="exceeds post-warmup budget"):
        compile_optim_plan(
            _base_optim(scheduler="cosine", scheduler_params={"T_max": 91}, warmup_params={"warmup_steps": 10}),
            total_steps=100,
        )


def test_shorthand_rejections_and_epoch_suffix_resolution():
    # Reject plateau
    with pytest.raises(ValueError, match="PlateauPolicy"):
        compile_optim_plan(_base_optim(scheduler="plateau"), total_steps=100)
    # Reject valid_end step_on on declarative YAML
    with pytest.raises(ValueError, match="optimizer_step"):
        compile_optim_plan(
            _base_optim(scheduler="cosine", scheduler_params={"step_on": "valid_end"}),
            total_steps=100,
        )
    # Reject warmup >= total_steps
    with pytest.raises(ValueError, match="warmup_steps"):
        compile_optim_plan(_base_optim(scheduler=None, warmup_params={"warmup_steps": 100}), total_steps=100)
    # Reject non-empty scheduler_params on constant/null
    with pytest.raises(ValueError, match="unsupported"):
        compile_optim_plan(_base_optim(scheduler="constant", scheduler_params={"eta_min": 0.0}), total_steps=100)
    # Support null + warmup_params
    comp = _compile_optim_plan(
        _base_optim(scheduler=None, warmup_params={"warmup_epochs": 1}),
        total_steps=100,
        steps_per_epoch=20,
    )
    assert comp.uses_phase_epoch_suffix is True
    assert comp.warmup_reset_step == 20
    assert [p.name for p in comp.plan.phases] == ["warmup", "main"]
    assert comp.plan.phases[0].end_step == 20
    assert comp.plan.phases[1].curve == "constant"


def test_shorthand_expr_linear_one_minus_sqrt_step_multi_step():
    expr_plan = compile_optim_plan(
        _base_optim(scheduler="expr", scheduler_params={"expr": "1 - u", "T_max": 5}),
        total_steps=10,
    )
    assert [p.name for p in expr_plan.phases] == ["main", "hold"]
    assert math.isclose(expr_plan.lr_at(0), 1e-3, rel_tol=1e-12)
    assert math.isclose(expr_plan.lr_at(5), 0.0, rel_tol=1e-12)
    assert expr_plan.lr_at(8) == 0.0

    lin_plan = compile_optim_plan(
        _base_optim(scheduler="linear", scheduler_params={"start_factor": 1.0, "end_factor": 0.2}),
        total_steps=10,
    )
    assert math.isclose(lin_plan.lr_at(10), 2e-4, rel_tol=1e-12)

    sqrt_plan = compile_optim_plan(
        _base_optim(scheduler="one_minus_sqrt", scheduler_params={"eta_min": 0.0}),
        total_steps=16,
    )
    assert math.isclose(sqrt_plan.lr_at(4), 5e-4, rel_tol=1e-12)

    step_plan = compile_optim_plan(
        _base_optim(scheduler="step", scheduler_params={"step_size": 3, "gamma": 0.5}),
        total_steps=10,
    )
    assert math.isclose(step_plan.lr_at(0), 1e-3, rel_tol=1e-12)
    assert math.isclose(step_plan.lr_at(3), 5e-4, rel_tol=1e-12)
    assert math.isclose(step_plan.lr_at(10), 1e-3 * (0.5**3), rel_tol=1e-12)

    ms_plan = compile_optim_plan(
        _base_optim(scheduler="multi_step", scheduler_params={"milestones": [2, 4, 4, 8], "gamma": 0.5}),
        total_steps=10,
    )
    assert ms_plan.phases[0].milestones == (2, 4, 4, 8)
    assert math.isclose(ms_plan.lr_at(4), 1e-3 * (0.5**3), rel_tol=1e-12)
    assert math.isclose(ms_plan.lr_at(10), 1e-3 * (0.5**4), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Curve-discriminated serialization & wire format (no "version" key)
# ---------------------------------------------------------------------------


def test_curve_discriminated_serialization_and_round_trip():
    plan = compile_optim_plan(
        _base_optim(
            phases={
                "s": {"steps": 10, "scheduler": "step", "scheduler_params": {"step_size": 3, "gamma": 0.5}},
                "m": {
                    "steps": 10,
                    "scheduler": "multi_step",
                    "scheduler_params": {"milestones": [2, 2, 6], "gamma": 0.2},
                },
                "e": {"steps": 5, "scheduler": "expr", "scheduler_params": {"expr": "1 - u"}},
                "c": {"steps": 5, "scheduler": "constant"},
            }
        ),
        total_steps=30,
    )
    payload = plan.to_dict()
    assert set(payload["phases"][0]) >= {"step_size", "gamma"}
    assert "milestones" not in payload["phases"][0] and "curve_expr" not in payload["phases"][0]
    assert set(payload["phases"][1]) >= {"milestones", "gamma"}
    assert payload["phases"][1]["milestones"] == [2, 2, 6]
    assert "step_size" not in payload["phases"][1] and "curve_expr" not in payload["phases"][1]
    assert "curve_expr" in payload["phases"][2]
    assert "step_size" not in payload["phases"][2] and "milestones" not in payload["phases"][2]
    assert not ({"curve_expr", "step_size", "milestones", "gamma"} & set(payload["phases"][3]))

    restored = OptimPlan.from_dict(payload)
    assert restored == plan
    assert "step(step_size=3" in format_plan_summary(plan)
    assert "multi_step(milestones=[2, 2, 6]" in format_plan_summary(plan)

    # Extra curve key on wrong curve must fail fast.
    bad = plan.to_dict()
    bad["phases"][3]["gamma"] = 0.1
    with pytest.raises(ValueError, match="unsupported"):
        OptimPlan.from_dict(bad)

    # Mismatched discrete end_lr must fail fast.
    with pytest.raises(ValueError, match="discrete curve endpoint"):
        OptimPlan(
            (
                OptimPhase(
                    name="bad",
                    end_step=10,
                    optimizer="adamw",
                    optimizer_params={
                        "lr": 1e-3,
                        "weight_decay": 0.0,
                        "betas": (0.9, 0.999),
                        "eps": 1e-8,
                        "amsgrad": False,
                    },
                    reset_optimizer=False,
                    ema_decay=None,
                    curve="step",
                    start_lr=1e-3,
                    end_lr=1e-3,  # wrong, should be 1e-3 * 0.5**3
                    step_size=3,
                    gamma=0.5,
                ),
            )
        )


# ---------------------------------------------------------------------------
# Fork boundary rules (constant, step, multi_step)
# ---------------------------------------------------------------------------


def test_fork_boundary_extension_on_keep_and_rejection_on_committed_action():
    model = _TinyModel()
    groups = ParamGroupLayout.from_model(model)

    # Case 1: constant tail completed at boundary with parent_action == "keep"
    parent_keep = compile_optim_plan(
        _base_optim(
            phases={
                "p1": {"steps": 4, "scheduler": "constant"},
                "p2": {"steps": 4, "scheduler": "constant"},
            }
        ),
        total_steps=8,
    )
    ctrl = OptimController.from_fresh(parent_keep, groups)
    for _ in range(4):
        _step_model(ctrl, model)
    plan_state = ctrl.plan_state_dict()
    assert "version" not in plan_state
    assert set(plan_state) == expected_plan_state_keys(parent_keep)

    # Reject legacy "version" key cleanly.
    legacy = dict(plan_state, version=1)
    with pytest.raises(ValueError, match="unsupported"):
        validate_plan_checkpoint_state(
            requested_plan=parent_keep,
            param_group_names_hash=groups.param_group_names_hash,
            plan_state=legacy,
            global_step=4,
        )

    # Extending p1 from 4 -> 10 at exact boundary global_step=4 succeeds because action_at(4) == "keep".
    child_extended = compile_optim_plan(
        _base_optim(
            phases={
                "p1": {"steps": 10, "scheduler": "constant"},
            }
        ),
        total_steps=10,
    )
    resumed = OptimController.from_checkpoint(
        child_extended,
        groups,
        optimizer_state=ctrl.optimizer.state_dict(),
        plan_state=plan_state,
        global_step=4,
        allow_future_edit=True,
    )
    assert resumed.completed_steps == 4
    assert resumed.phase_name == "p1"

    # Case 2: discrete step curve extended while active (end > global_step)
    parent_step = compile_optim_plan(
        _base_optim(scheduler="step", scheduler_params={"step_size": 3, "gamma": 0.5}),
        total_steps=6,
    )
    ctrl_step = OptimController.from_fresh(parent_step, groups)
    for _ in range(4):
        _step_model(ctrl_step, model)
    child_step = compile_optim_plan(
        _base_optim(scheduler="step", scheduler_params={"step_size": 3, "gamma": 0.5}),
        total_steps=12,
    )
    resumed_step = OptimController.from_checkpoint(
        child_step,
        groups,
        optimizer_state=ctrl_step.optimizer.state_dict(),
        plan_state=ctrl_step.plan_state_dict(),
        global_step=4,
        allow_future_edit=True,
    )
    assert math.isclose(resumed_step.current_lr(), 5e-4, rel_tol=1e-12)
    assert math.isclose(child_step.lr_at(12), 1e-3 * (0.5**4), rel_tol=1e-12)

    # Case 3: committed switch/reset at end == global_step MUST reject extending p1.
    parent_reset = compile_optim_plan(
        _base_optim(
            phases={
                "p1": {"steps": 4, "scheduler": "constant"},
                "p2": {"steps": 4, "scheduler": "constant", "reset_optimizer": True},
            }
        ),
        total_steps=8,
    )
    ctrl_reset = OptimController.from_fresh(parent_reset, groups)
    for _ in range(4):
        _step_model(ctrl_reset, model)
    with pytest.raises(ValueError, match="executed history"):
        OptimController.from_checkpoint(
            child_extended,
            groups,
            optimizer_state=ctrl_reset.optimizer.state_dict(),
            plan_state=ctrl_reset.plan_state_dict(),
            global_step=4,
            allow_future_edit=True,
        )


# ---------------------------------------------------------------------------
# Optimizers: rmsprop, adam, sgd, hybrid_muon, EMA, and authoritative clock
# ---------------------------------------------------------------------------


def test_rmsprop_in_place_and_reset_transitions():
    model = _TinyModel()
    groups = ParamGroupLayout.from_model(model)

    # In-place alpha/eps/weight_decay/positive-momentum update allowed.
    plan = compile_optim_plan(
        _base_optim(
            optimizer="rmsprop",
            optimizer_params={"lr": 1e-3, "alpha": 0.99, "eps": 1e-8, "momentum": 0.5, "centered": False},
            phases={
                "p1": {"steps": 2, "scheduler": "constant"},
                "p2": {
                    "steps": 2,
                    "scheduler": "constant",
                    "optimizer_params": {"alpha": 0.95, "eps": 1e-6, "momentum": 0.9, "weight_decay": 0.02},
                },
            },
        ),
        total_steps=4,
    )
    ctrl = OptimController.from_fresh(plan, groups)
    assert isinstance(ctrl.optimizer, torch.optim.RMSprop)
    _step_model(ctrl, model)
    _step_model(ctrl, model)
    assert ctrl.phase_name == "p2"
    assert ctrl.optimizer.param_groups[0]["alpha"] == 0.95
    assert ctrl.optimizer.param_groups[0]["eps"] == 1e-6
    assert ctrl.optimizer.param_groups[0]["momentum"] == 0.9

    # Toggling momentum 0 -> positive without reset_optimizer must fail fast.
    with pytest.raises(ValueError, match="reset_optimizer"):
        compile_optim_plan(
            _base_optim(
                optimizer="rmsprop",
                optimizer_params={"lr": 1e-3, "momentum": 0.0},
                phases={
                    "p1": {"steps": 2, "scheduler": "constant"},
                    "p2": {"steps": 2, "scheduler": "constant", "optimizer_params": {"momentum": 0.5}},
                },
            ),
            total_steps=4,
        )

    # Toggling centered False -> True without reset_optimizer must fail fast.
    with pytest.raises(ValueError, match="reset_optimizer"):
        compile_optim_plan(
            _base_optim(
                optimizer="rmsprop",
                optimizer_params={"lr": 1e-3, "centered": False},
                phases={
                    "p1": {"steps": 2, "scheduler": "constant"},
                    "p2": {"steps": 2, "scheduler": "constant", "optimizer_params": {"centered": True}},
                },
            ),
            total_steps=4,
        )


def test_adam_sgd_hybrid_muon_round_trip_and_clock():
    model = _TinyModel()
    groups = ParamGroupLayout.from_model(model, include_hybrid=True)
    ema_seen: list[float] = []

    plan = compile_optim_plan(
        _base_optim(
            optimizer="adam",
            optimizer_params={"lr": 1e-3, "weight_decay": 0.0},
            ema_params={"ema": True, "ema_decay": 0.99},
            phases={
                "p1": {"steps": 2, "scheduler": "constant"},
                "p2": {
                    "steps": 2,
                    "scheduler": "constant",
                    "optimizer": "sgd",
                    "optimizer_params": {"lr": 1e-2, "momentum": 0.9},
                    "ema_decay": 0.95,
                },
                "p3": {
                    "steps": 2,
                    "scheduler": "constant",
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 2e-2},
                },
            },
        ),
        total_steps=6,
    )
    ctrl = OptimController.from_fresh(plan, groups, set_ema_decay=ema_seen.append)
    assert ema_seen == [0.99]

    # Authoritative clock requires exact consecutive int.
    with pytest.raises(ValueError, match="completed_steps"):
        ctrl.after_update(2)
    with pytest.raises(ValueError, match="completed_steps"):
        ctrl.after_update(True)  # type: ignore[arg-type]

    # step_once delegates cleanly.
    ctrl.zero_grad()
    model.head(model.norm(model.proj(torch.randn(2, 4)))).sum().backward()
    ctrl.step()
    ctrl.step_once()
    assert ctrl.completed_steps == 1

    for _ in range(4):
        _step_model(ctrl, model)
    assert ctrl.phase_name == "p3"
    assert isinstance(ctrl.optimizer, HybridMuon)
    assert ema_seen[-1] == 0.95

    state = ctrl.plan_state_dict()
    assert "hybrid_layout_hash" in state
    assert "version" not in state
    resumed = OptimController.from_checkpoint(
        plan,
        groups,
        optimizer_state=ctrl.optimizer.state_dict(),
        plan_state=state,
        global_step=5,
        set_ema_decay=ema_seen.append,
    )
    assert isinstance(resumed.optimizer, HybridMuon)
    assert resumed.completed_steps == 5


def test_lean_live_optimizer_validation_checks_orphans_and_fresh():
    model = _TinyModel()
    groups = ParamGroupLayout.from_model(model)
    plan = compile_optim_plan(_base_optim(scheduler="constant"), total_steps=5)
    ctrl = OptimController.from_fresh(plan, groups)

    # Fresh empty state passes.
    validate_live_optimizer_state(ctrl.optimizer, fresh_expected=True)

    # Orphan parameter key fails.
    orphan = nn.Parameter(torch.zeros(1))
    ctrl.optimizer.state[orphan] = {}
    with pytest.raises(ValueError, match="orphan"):
        validate_live_optimizer_state(ctrl.optimizer, fresh_expected=True)
    del ctrl.optimizer.state[orphan]

    # Non-empty state when fresh_expected=True fails.
    _step_model(ctrl, model)
    with pytest.raises(ValueError, match="empty optimizer state"):
        validate_live_optimizer_state(ctrl.optimizer, fresh_expected=True)


# ---------------------------------------------------------------------------
# Edge cases: warmup validation, epoch suffixes, fork guards, rmsprop, curves
# ---------------------------------------------------------------------------


def test_warmup_params_precedence_and_validation_edge_cases():
    # warmup_steps takes precedence over valid warmup_epochs (even without steps_per_epoch).
    plan = compile_optim_plan(
        _base_optim(scheduler="cosine", warmup_params={"warmup_steps": 5, "warmup_epochs": 2}),
        total_steps=20,
    )
    assert plan.phases[0].name == "warmup"
    assert plan.phases[0].end_step == 5

    # Invalid warmup_epochs is rejected even when warmup_steps > 0.
    for bad_epochs in (True, False, -1, 0.0, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError, match="warmup_epochs"):
            compile_optim_plan(
                _base_optim(scheduler="cosine", warmup_params={"warmup_steps": 5, "warmup_epochs": bad_epochs}),
                total_steps=20,
                steps_per_epoch=4,
            )

    # Float warmup_steps: 0.0 is rejected consistently with non-zero floats.
    with pytest.raises(ValueError, match="warmup_steps"):
        compile_optim_plan(
            _base_optim(scheduler="cosine", warmup_params={"warmup_steps": 0.0}),
            total_steps=20,
        )

    # warmup_epochs: 1e308 raises ValueError (not OverflowError).
    with pytest.raises(ValueError, match="warmup_epochs"):
        compile_optim_plan(
            _base_optim(scheduler="cosine", warmup_params={"warmup_epochs": 1e308}),
            total_steps=20,
            steps_per_epoch=4,
        )

    # warmup_factor=0.0 rejected when active, allowed when inactive.
    with pytest.raises(ValueError, match="warmup_factor"):
        compile_optim_plan(
            _base_optim(scheduler="cosine", warmup_params={"warmup_steps": 5, "warmup_factor": 0.0}),
            total_steps=20,
        )
    inactive = compile_optim_plan(
        _base_optim(scheduler="cosine", warmup_params={"warmup_steps": 0, "warmup_factor": 0.0}),
        total_steps=20,
    )
    assert [p.name for p in inactive.phases] == ["main"]


def test_epoch_suffixes_on_step_size_milestones_and_t_max():
    step_comp = _compile_optim_plan(
        _base_optim(scheduler="step", scheduler_params={"step_size": "1epoch", "gamma": 0.5}),
        total_steps=40,
        steps_per_epoch=10,
    )
    assert step_comp.uses_phase_epoch_suffix is True
    assert step_comp.plan.phases[0].step_size == 10

    ms_comp = _compile_optim_plan(
        _base_optim(scheduler="multi_step", scheduler_params={"milestones": ["1epoch", "2epoch"], "gamma": 0.5}),
        total_steps=40,
        steps_per_epoch=10,
    )
    assert ms_comp.uses_phase_epoch_suffix is True
    assert ms_comp.plan.phases[0].milestones == (10, 20)

    tmax_comp = _compile_optim_plan(
        _base_optim(scheduler="cosine", scheduler_params={"T_max": "1epoch", "eta_min": 1e-5}),
        total_steps=40,
        steps_per_epoch=10,
    )
    assert tmax_comp.uses_phase_epoch_suffix is True
    assert tmax_comp.plan.phases[0].end_step == 10
    assert tmax_comp.plan.phases[1].name == "hold"

    # Missing steps_per_epoch must fail fast for each.
    with pytest.raises(ValueError, match="steps_per_epoch"):
        compile_optim_plan(
            _base_optim(scheduler="step", scheduler_params={"step_size": "1epoch", "gamma": 0.5}),
            total_steps=40,
        )
    with pytest.raises(ValueError, match="steps_per_epoch"):
        compile_optim_plan(
            _base_optim(scheduler="multi_step", scheduler_params={"milestones": ["1epoch"], "gamma": 0.5}),
            total_steps=40,
        )
    with pytest.raises(ValueError, match="steps_per_epoch"):
        compile_optim_plan(
            _base_optim(scheduler="cosine", scheduler_params={"T_max": "1epoch"}),
            total_steps=40,
        )


def test_fork_drop_executed_phase_multi_step_extend_and_discrete_mutation_reject():
    model = _TinyModel()
    groups = ParamGroupLayout.from_model(model)

    # Fork dropping an executed phase fails fast.
    parent_two = compile_optim_plan(
        _base_optim(
            phases={
                "p1": {"steps": 2, "scheduler": "constant"},
                "p2": {"steps": 4, "scheduler": "constant"},
            }
        ),
        total_steps=6,
    )
    ctrl_two = OptimController.from_fresh(parent_two, groups)
    for _ in range(3):
        _step_model(ctrl_two, model)
    child_one = compile_optim_plan(
        _base_optim(phases={"p1": {"steps": 6, "scheduler": "constant"}}),
        total_steps=6,
    )
    with pytest.raises(ValueError, match="executed history"):
        OptimController.from_checkpoint(
            child_one,
            groups,
            optimizer_state=ctrl_two.optimizer.state_dict(),
            plan_state=ctrl_two.plan_state_dict(),
            global_step=3,
            allow_future_edit=True,
        )

    # multi_step fork extension succeeds while mutating milestones or gamma fails.
    parent_ms = compile_optim_plan(
        _base_optim(scheduler="multi_step", scheduler_params={"milestones": [2, 5], "gamma": 0.5}),
        total_steps=6,
    )
    ctrl_ms = OptimController.from_fresh(parent_ms, groups)
    for _ in range(3):
        _step_model(ctrl_ms, model)
    child_ms_ext = compile_optim_plan(
        _base_optim(scheduler="multi_step", scheduler_params={"milestones": [2, 5], "gamma": 0.5}),
        total_steps=10,
    )
    resumed_ms = OptimController.from_checkpoint(
        child_ms_ext,
        groups,
        optimizer_state=ctrl_ms.optimizer.state_dict(),
        plan_state=ctrl_ms.plan_state_dict(),
        global_step=3,
        allow_future_edit=True,
    )
    assert resumed_ms.completed_steps == 3
    assert math.isclose(child_ms_ext.lr_at(10), 1e-3 * 0.25, rel_tol=1e-12)

    for bad_params in (
        {"milestones": [2, 6], "gamma": 0.5},
        {"milestones": [2, 5], "gamma": 0.2},
    ):
        child_ms_bad = compile_optim_plan(
            _base_optim(scheduler="multi_step", scheduler_params=bad_params),
            total_steps=10,
        )
        with pytest.raises(ValueError, match="executed history"):
            OptimController.from_checkpoint(
                child_ms_bad,
                groups,
                optimizer_state=ctrl_ms.optimizer.state_dict(),
                plan_state=ctrl_ms.plan_state_dict(),
                global_step=3,
                allow_future_edit=True,
            )

    # step curve mutating step_size or gamma on fork fails.
    parent_step = compile_optim_plan(
        _base_optim(scheduler="step", scheduler_params={"step_size": 2, "gamma": 0.5}),
        total_steps=6,
    )
    ctrl_step = OptimController.from_fresh(parent_step, groups)
    for _ in range(3):
        _step_model(ctrl_step, model)
    for bad_step_params in (
        {"step_size": 3, "gamma": 0.5},
        {"step_size": 2, "gamma": 0.1},
    ):
        child_step_bad = compile_optim_plan(
            _base_optim(scheduler="step", scheduler_params=bad_step_params),
            total_steps=10,
        )
        with pytest.raises(ValueError, match="executed history"):
            OptimController.from_checkpoint(
                child_step_bad,
                groups,
                optimizer_state=ctrl_step.optimizer.state_dict(),
                plan_state=ctrl_step.plan_state_dict(),
                global_step=3,
                allow_future_edit=True,
            )


def test_rmsprop_momentum_positive_to_zero_reject_and_reset_success():
    model = _TinyModel()
    groups = ParamGroupLayout.from_model(model)

    with pytest.raises(ValueError, match="reset_optimizer"):
        compile_optim_plan(
            _base_optim(
                optimizer="rmsprop",
                optimizer_params={"lr": 1e-3, "momentum": 0.5},
                phases={
                    "p1": {"steps": 2, "scheduler": "constant"},
                    "p2": {"steps": 2, "scheduler": "constant", "optimizer_params": {"momentum": 0.0}},
                },
            ),
            total_steps=4,
        )

    plan_reset = compile_optim_plan(
        _base_optim(
            optimizer="rmsprop",
            optimizer_params={"lr": 1e-3, "momentum": 0.5},
            phases={
                "p1": {"steps": 2, "scheduler": "constant"},
                "p2": {
                    "steps": 2,
                    "scheduler": "constant",
                    "optimizer_params": {"momentum": 0.0},
                    "reset_optimizer": True,
                },
            },
        ),
        total_steps=4,
    )
    ctrl = OptimController.from_fresh(plan_reset, groups)
    _step_model(ctrl, model)
    _step_model(ctrl, model)
    assert ctrl.phase_name == "p2"
    assert ctrl.optimizer.param_groups[0]["momentum"] == 0.0
    assert ctrl.optimizer.state == {}


def test_linear_eta_min_end_factor_mutual_exclusion_and_expr_t_max_exceeds_budget():
    with pytest.raises(ValueError, match="mutually exclusive"):
        compile_optim_plan(
            _base_optim(scheduler="linear", scheduler_params={"eta_min": 0.0, "end_factor": 0.1}),
            total_steps=10,
        )

    with pytest.raises(ValueError, match="exceeds post-warmup budget"):
        compile_optim_plan(
            _base_optim(
                scheduler="expr",
                scheduler_params={"expr": "1 - u", "T_max": 9},
                warmup_params={"warmup_steps": 2},
            ),
            total_steps=10,
        )
