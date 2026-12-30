"""Resume trajectories, fork history and optimizer checkpoint integrity."""

import copy
from dataclasses import replace

import pytest
import torch
from torch import nn

from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController,
    OptimPhasePlan,
    ParamGroupLayout,
    compile_optim_phase_plan,
    validate_phase_checkpoint_state,
)
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA


class Model(nn.Linear):
    def no_decay(self):
        return ["bias"]


def schedule(optimizer="adamw", curve="linear", end=4, lr=0.01, wd=0.2, decay=0.8, expr="1 - u"):
    params = {}
    if curve == "linear":
        params = {"start_factor": 0.1}
    elif curve == "expr":
        params = {"expr": expr}
    return compile_optim_phase_plan(
        {
            "optimizer": optimizer,
            "optimizer_params": {"lr": 0.05},
            "ema_params": {"ema": True, "ema_decay": 0.5},
            "phases": {
                "first": {
                    "steps": end,
                    "scheduler": curve,
                    "scheduler_params": params,
                },
                "last": {"scheduler": "cosine", "optimizer_params": {"lr": lr, "weight_decay": wd}, "ema_decay": decay},
            },
        },
        effective_budget=8,
    )


def fresh(plan):
    model = Model(2, 1).double()
    ema = qEMA(model)
    controller = OptimPhaseController.from_fresh(plan, ParamGroupLayout.from_model(model), set_ema_decay=ema.set_decay)
    return model, ema, controller


def advance(model, ema, controller, stop):
    while controller.completed_steps < stop:
        controller.zero_grad()
        model(torch.tensor([0.5, -1.0], dtype=torch.double)).square().sum().backward()
        controller.step()
        ema.update()
        controller.after_update()


def checkpoint(controller):
    return dict(
        global_step=controller.completed_steps,
        phase_state=controller.phase_state_dict(),
        optimizer_state=copy.deepcopy(controller.optimizer.state_dict()),
    )


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("step", [2, 4, 6, 8])
@pytest.mark.parametrize("optimizer", ["adamw", "adam", "sgd"])
def test_round_trip_matches_uninterrupted_updates(step, optimizer):
    _round_trip(schedule(optimizer), step)


def _round_trip(plan, step):
    model, ema, controller = fresh(plan)
    advance(model, ema, controller, step)
    payload = checkpoint(controller)
    original = copy.deepcopy(payload)
    clone = copy.deepcopy(model)
    shadow = qEMA(clone)
    shadow.load_state_dict(ema.state_dict())
    restored = OptimPhaseController.from_checkpoint(
        plan, ParamGroupLayout.from_model(clone), **payload, set_ema_decay=shadow.set_decay
    )
    assert all(g["initial_lr"] == plan.lr_at(step) for g in restored.optimizer.param_groups)
    for s in range(step, plan.budget + 1):
        advance(model, ema, controller, s)
        advance(clone, shadow, restored, s)
        assert restored.phase_state_dict() == controller.phase_state_dict()
        assert restored.current_lr() == controller.current_lr() == plan.lr_at(s)
        assert restored.phase_index == controller.phase_index == plan.phase_index_at(s)
        exact(clone.state_dict(), model.state_dict())
        exact(shadow.state_dict(), ema.state_dict())
        exact(restored.optimizer.state_dict()["state"], controller.optimizer.state_dict()["state"])
    exact(payload["optimizer_state"], original["optimizer_state"])
    assert payload["phase_state"] == original["phase_state"]


@pytest.fixture
def saved():
    plan = schedule()
    model, ema, controller = fresh(plan)
    advance(model, ema, controller, 4)
    return plan, ParamGroupLayout.from_model(model), checkpoint(controller)


@pytest.mark.parametrize(
    "patch, step",
    [
        ({"version": True}, 4),
        ({"version": 2}, 4),
        ({"completed_steps": True}, 1),
        ({"completed_steps": 1}, True),
        ({"completed_steps": -1}, -1),
        ({"completed_steps": 3}, 4),
        ({"completed_steps": 9}, 9),
        ({"param_group_names_hash": "wrong"}, 4),
        ({"plan": None}, 4),
        ({"extra": 0}, 4),
    ],
)
def test_invalid_metadata_fails_before_binding_ema(saved, patch, step):
    plan, groups, payload = saved
    payload["global_step"] = step
    payload["phase_state"].update(patch)
    calls = []
    with pytest.raises(ValueError):
        OptimPhaseController.from_checkpoint(plan, groups, **payload, set_ema_decay=calls.append)
    assert calls == []


@pytest.mark.parametrize(
    "damage",
    [
        lambda p: p.update(optimizer_state=None),
        lambda p: p.update(phase_state=None),
        lambda p: p["phase_state"].pop("version"),
        lambda p: p["optimizer_state"].update(state=[]),
        lambda p: p["optimizer_state"].pop("param_groups"),
        lambda p: p["optimizer_state"]["param_groups"].pop(),
        lambda p: p["optimizer_state"]["param_groups"].__setitem__(0, None),
        lambda p: p["optimizer_state"]["param_groups"][0].update(params=[]),
        lambda p: p["optimizer_state"]["param_groups"][0].update(params=[1]),
        lambda p: p["optimizer_state"]["param_groups"][0].update(params=[False]),
        lambda p: p["optimizer_state"]["param_groups"][0].update(params=(0,)),
        lambda p: p["optimizer_state"]["state"].update({99: {}}),
        lambda p: p["optimizer_state"]["param_groups"][1].update(weight_decay=0.2),
    ],
)
def test_malformed_payload(saved, damage):
    plan, groups, payload = saved
    damage(payload)
    calls = []
    with pytest.raises(ValueError):
        OptimPhaseController.from_checkpoint(plan, groups, **payload, set_ema_decay=calls.append)
    assert not calls


@pytest.mark.parametrize(
    "optimizer,key,value",
    [
        ("adamw", "betas", (0.8, 0.9)),
        ("adam", "eps", 0.2),
        ("adamw", "amsgrad", True),
        ("sgd", "momentum", 0.5),
        ("sgd", "dampening", 0.5),
        ("sgd", "nesterov", True),
        ("adamw", "lr", 0.3),
        ("sgd", "weight_decay", 0.9),
    ],
)
@pytest.mark.parametrize("remove", [False, True])
def test_group_key_integrity(optimizer, key, value, remove):
    plan = schedule(optimizer)
    model, _, controller = fresh(plan)
    payload = checkpoint(controller)
    group = payload["optimizer_state"]["param_groups"][0]
    if remove:
        del group[key]
    else:
        group[key] = value
    with pytest.raises(ValueError, match=key):
        OptimPhaseController.from_checkpoint(
            plan, ParamGroupLayout.from_model(model), **payload, set_ema_decay=[].append
        )


def test_swapped_adam_parameter_ids_rejected():
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)).double()
    plan = schedule("adam")
    groups = ParamGroupLayout.from_model(model)
    ema = qEMA(model)
    controller = OptimPhaseController.from_fresh(plan, groups, set_ema_decay=ema.set_decay)
    advance(model, ema, controller, 1)
    payload = checkpoint(controller)
    state = payload["optimizer_state"]
    assert state["state"][0]["exp_avg"].shape == state["state"][1]["exp_avg"].shape
    assert state["param_groups"][0]["params"] == [0, 1]
    state["param_groups"][0]["params"].reverse()
    with pytest.raises(ValueError, match="parameter IDs"):
        OptimPhaseController.from_checkpoint(plan, groups, **payload, set_ema_decay=ema.set_decay)


@pytest.mark.parametrize(
    "optimizer,key,value",
    [
        ("adamw", "maximize", True),
        ("adamw", "capturable", True),
        ("adamw", "differentiable", True),
        ("adamw", "foreach", True),
        ("adamw", "foreach", False),
        ("adamw", "fused", True),
        ("adamw", "fused", 0),
        ("adamw", "decoupled_weight_decay", False),
        ("adamw", "decoupled_weight_decay", 1),
        ("adam", "decoupled_weight_decay", True),
        ("sgd", "decoupled_weight_decay", True),
    ],
)
def test_invalid_optimizer_mode(optimizer, key, value):
    plan = schedule(optimizer)
    model, ema, controller = fresh(plan)
    payload = checkpoint(controller)
    payload["optimizer_state"]["param_groups"][0][key] = value
    with pytest.raises(ValueError, match="optimizer mode"):
        OptimPhaseController.from_checkpoint(
            plan, ParamGroupLayout.from_model(model), **payload, set_ema_decay=ema.set_decay
        )


def test_adamw_accepts_missing_decoupled_weight_decay(saved):
    plan, groups, payload = saved
    for group in payload["optimizer_state"]["param_groups"]:
        group.pop("decoupled_weight_decay", None)
    restored = OptimPhaseController.from_checkpoint(plan, groups, **payload, set_ema_decay=[].append)
    exact(restored.optimizer.state_dict()["state"], payload["optimizer_state"]["state"])


@pytest.mark.parametrize(
    "key, value",
    [
        ("exp_avg", torch.zeros(3)),
        ("exp_avg_sq", torch.zeros(3)),
        ("step", True),
        ("step", torch.ones(2)),
        ("step", torch.tensor(float("nan"))),
        ("step", -1),
        ("step", 1.5),
    ],
)
def test_invalid_adam_state(saved, key, value):
    plan, groups, payload = saved
    payload["optimizer_state"]["state"][0][key] = value
    with pytest.raises(ValueError, match=key):
        OptimPhaseController.from_checkpoint(plan, groups, **payload, set_ema_decay=[].append)


@pytest.mark.parametrize(
    "action, key, value",
    [("reset", "max_exp_avg_sq", None), ("sgd", "momentum_buffer", torch.zeros(3)), ("sgd", "momentum_buffer", None)],
)
def test_invalid_optimizer_buffer_after_rebuild(action, key, value):
    plan = _boundary(action, **({"amsgrad": True} if action == "reset" else {"momentum": 0.9}))
    model, ema, controller = fresh(plan)
    advance(model, ema, controller, 3)
    payload = checkpoint(controller)
    entry = payload["optimizer_state"]["state"][0]
    if action == "reset":
        del entry[key]
    else:
        entry[key] = value
    with pytest.raises(ValueError, match=key):
        OptimPhaseController.from_checkpoint(
            plan, ParamGroupLayout.from_model(model), **payload, set_ema_decay=[].append
        )


@pytest.mark.parametrize("action, step", [("keep", 0), ("reset", 2), ("adam", 2)])
def test_fresh_optimizer_rejects_stale_moments(action, step):
    plan = _boundary(action)
    model, ema, controller = fresh(plan)
    advance(model, ema, controller, step)
    payload = checkpoint(controller)
    advance(model, ema, controller, step + 1)
    payload["optimizer_state"]["state"] = controller.optimizer.state_dict()["state"]
    with pytest.raises(ValueError, match="empty optimizer state"):
        OptimPhaseController.from_checkpoint(
            plan, ParamGroupLayout.from_model(model), **payload, set_ema_decay=[].append
        )


@pytest.mark.parametrize("lazy", [{}, {1: {}}, None])
def test_lazy_adam_state(saved, lazy):
    plan, groups, payload = saved
    state = payload["optimizer_state"]["state"]
    if lazy is None:
        del state[1]
    else:
        payload["optimizer_state"]["state"] = lazy
    restored = OptimPhaseController.from_checkpoint(plan, groups, **payload, set_ema_decay=[].append)
    exact(restored.optimizer.state_dict()["state"], payload["optimizer_state"]["state"])


def test_stale_momentum_rejected():
    plan = schedule("sgd")
    model, _, controller = fresh(plan)
    payload = checkpoint(controller)
    payload["optimizer_state"]["state"][0] = {"momentum_buffer": torch.zeros_like(model.weight)}
    with pytest.raises(ValueError, match="momentum_buffer"):
        OptimPhaseController.from_checkpoint(
            plan, ParamGroupLayout.from_model(model), **payload, set_ema_decay=[].append
        )


@pytest.mark.parametrize("change", ["class", "count", "identity", "order", "lr", "weight_decay", "eps"])
def test_save_detects_external_mutation(change):
    model = nn.Linear(2, 1)
    controller = OptimPhaseController.from_fresh(
        schedule(), ParamGroupLayout.from_model(model), set_ema_decay=[].append
    )
    groups = controller.optimizer.param_groups
    if change == "class":
        controller._optimizer = torch.optim.Adam(model.parameters())
    elif change == "count":
        groups.pop()
    elif change == "identity":
        groups[0]["params"][0] = nn.Parameter(model.weight.clone())
    elif change == "order":
        groups[0]["params"].reverse()
    else:
        groups[0][change] = 0.7
    with pytest.raises(RuntimeError):
        controller.phase_state_dict()


def validate(parent, child, step, fork=True, digest="hash"):
    return validate_phase_checkpoint_state(
        requested_plan=child,
        param_group_names_hash=digest,
        global_step=step,
        allow_future_edit=fork,
        phase_state=dict(version=1, completed_steps=step, param_group_names_hash=digest, plan=parent.to_dict()),
    )


def test_resume_requires_exact_normalized_plan():
    plan = schedule()
    renamed = OptimPhasePlan((replace(plan.phases[0], name="renamed"), plan.phases[1]))
    assert validate(plan, renamed, 2, False) == plan
    with pytest.raises(ValueError, match="matching"):
        validate(plan, schedule(lr=0.2), 2, False)
    with pytest.raises(ValueError, match="budget"):
        validate(plan, OptimPhasePlan(plan.phases[:1]), 5)
    for digest in ("", None, 1):
        with pytest.raises(ValueError, match="hash"):
            validate(plan, plan, 2, digest=digest)


@pytest.mark.parametrize("curve", ["constant", "linear", "cosine", "one_minus_sqrt", "expr"])
def test_completed_phase_including_exact_end_is_immutable(curve):
    parent = schedule(curve=curve)
    for end in (3, 5):
        with pytest.raises(ValueError, match="history"):
            validate(parent, schedule(curve=curve, end=end), 4)
    assert validate(parent, schedule(curve=curve, lr=0.3), 4) == parent


@pytest.mark.parametrize("curve", ["linear", "cosine", "one_minus_sqrt", "expr"])
def test_partial_ramp_cannot_change_duration(curve):
    with pytest.raises(ValueError, match="history"):
        validate(schedule(curve=curve), schedule(curve=curve, end=5), 2)


def test_expr_same_endpoint_substitution_rejected_on_resume_and_fork():
    parent = schedule(curve="expr", expr="1 - u")
    child = schedule(curve="expr", expr="(1 - u) ** 2")
    assert parent.phases[0].start_lr == child.phases[0].start_lr
    assert parent.phases[0].end_lr == child.phases[0].end_lr
    assert parent.plan_digest != child.plan_digest
    with pytest.raises(ValueError, match="matching"):
        validate(parent, child, 2, fork=False)
    with pytest.raises(ValueError, match="history"):
        validate(parent, child, 2, fork=True)


@pytest.mark.parametrize(("tail_curve", "tail_params"), [("one_minus_sqrt", {}), ("expr", {"expr": "1 - u"})])
def test_fork_truncates_constant_into_new_curves(tail_curve, tail_params):
    parent = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.05},
            "phases": {"hold": {"scheduler": "constant", "steps": 8}},
        },
        effective_budget=8,
    )
    child = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.05},
            "phases": {
                "hold": {"scheduler": "constant", "steps": 4},
                "cool": {"scheduler": tail_curve, "steps": 4, "scheduler_params": tail_params},
            },
        },
        effective_budget=8,
    )
    assert validate(parent, child, 4, fork=True) == parent


def test_partial_constant_may_change_only_unexecuted_duration():
    parent = schedule(curve="constant")
    for end in (2, 4, 6):
        assert validate(parent, schedule(curve="constant", end=end), 2) == parent
    for child in (
        schedule(curve="constant", end=1),
        schedule(),
        OptimPhasePlan((replace(parent.phases[0], ema_decay=0.7),)),
    ):
        with pytest.raises(ValueError, match="history"):
            validate(parent, child, 2)


def test_zero_step_fork_can_choose_independent_optimizer(monkeypatch):
    monkeypatch.setattr(torch.optim.SGD, "load_state_dict", lambda *_: pytest.fail("cross-type load"))
    model, ema, controller = fresh(schedule())
    child = schedule("sgd", curve="constant")
    restored = OptimPhaseController.from_checkpoint(
        child,
        ParamGroupLayout.from_model(model),
        **checkpoint(controller),
        allow_future_edit=True,
        set_ema_decay=ema.set_decay,
    )
    assert type(restored.optimizer) is torch.optim.SGD
    assert restored.current_lr() == 0.05
    assert restored.phase_state_dict()["plan"] == child.to_dict()


@pytest.mark.parametrize("flag", ["false", 1])
def test_allow_future_edit_requires_bool(saved, flag):
    plan, groups, payload = saved
    with pytest.raises(ValueError, match="allow_future_edit"):
        validate(plan, plan, 4, fork=flag)
    with pytest.raises(ValueError, match="allow_future_edit"):
        OptimPhaseController.from_checkpoint(plan, groups, **payload, allow_future_edit=flag, set_ema_decay=[].append)


@pytest.mark.parametrize("step", [0, 2, 4])
def test_fork_rejects_corrupt_parent_lr(step):
    model, ema, controller = fresh(schedule())
    advance(model, ema, controller, step)
    payload = checkpoint(controller)
    payload["optimizer_state"]["param_groups"][0]["lr"] = 0.99
    with pytest.raises(ValueError, match=r"param_groups\[0\]\.lr mismatch"):
        OptimPhaseController.from_checkpoint(
            schedule(lr=0.3),
            ParamGroupLayout.from_model(model),
            **payload,
            allow_future_edit=True,
            set_ema_decay=ema.set_decay,
        )


def test_boundary_fork_validates_parent_then_applies_child_values(saved):
    _, groups, payload = saved
    child = schedule(lr=0.3, wd=0.4, decay=0.95)
    calls = []
    restored = OptimPhaseController.from_checkpoint(
        child, groups, **payload, allow_future_edit=True, set_ema_decay=calls.append
    )
    assert calls == [0.95]
    assert [g["weight_decay"] for g in restored.optimizer.param_groups] == [0.4, 0.0]
    assert all(g["lr"] == g["initial_lr"] == 0.3 for g in restored.optimizer.param_groups)
    exact(restored.optimizer.state_dict()["state"], payload["optimizer_state"]["state"])
    payload["optimizer_state"]["param_groups"][0]["weight_decay"] = 0.4
    with pytest.raises(ValueError, match="weight_decay"):
        OptimPhaseController.from_checkpoint(
            child, groups, **payload, allow_future_edit=True, set_ema_decay=calls.append
        )
    assert calls == [0.95]


def _boundary(action, *, root="adamw", decay=0.6, **params):
    return compile_optim_phase_plan(
        {
            "optimizer": root,
            "optimizer_params": {"lr": 0.01},
            "ema_params": {"ema": True},
            "phases": {
                "first": {"scheduler": "constant", "steps": 2},
                "next": {
                    "scheduler": "linear",
                    "scheduler_params": {"start_factor": 0.5},
                    "optimizer": root if action in ("keep", "reset") else action,
                    "reset_optimizer": action == "reset",
                    "ema_decay": decay,
                    "optimizer_params": {"lr": 0.04, **params},
                },
            },
        },
        effective_budget=6,
    )


@pytest.mark.parametrize("action", ["sgd", "reset"])
@pytest.mark.parametrize("step", [1, 2, 3])
def test_rebuild_trajectory(action, step, monkeypatch):
    plan = _boundary(action, **({"momentum": 0.8} if action == "sgd" else {"amsgrad": True}))
    init = torch.optim.AdamW.__init__
    calls = []

    def count(self, *args, **kwargs):
        calls.append(1)
        init(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "__init__", count)
    _round_trip(plan, step)
    if action == "sgd" and step >= 2:
        assert len(calls) == 1  # Only the uninterrupted run starts in AdamW.


@pytest.mark.parametrize(
    ("before", "after", "loads"),
    [("keep", "keep", 1), ("keep", "reset", 0), ("keep", "sgd", 0), ("reset", "reset", 1), ("sgd", "sgd", 1)],
)
def test_fork_actions(monkeypatch, before, after, loads):
    model, ema, c = fresh(_boundary(before))
    advance(model, ema, c, 2)
    payload = checkpoint(c)
    options = {"momentum": 0.8, "nesterov": True} if after == "sgd" else {"eps": 1e-5}
    child = _boundary(after, decay=0.7, lr=0.08, weight_decay=0.3, **options)
    calls = []
    load = torch.optim.Optimizer.load_state_dict

    def observe(self, state):
        calls.append(type(self))
        return load(self, state)

    monkeypatch.setattr(torch.optim.Optimizer, "load_state_dict", observe)
    groups = ParamGroupLayout.from_model(model)

    def fork():
        return OptimPhaseController.from_checkpoint(
            child, groups, **payload, allow_future_edit=True, set_ema_decay=ema.set_decay
        )

    restored = fork()
    assert calls == [type(restored.optimizer)] * loads
    assert restored.phase_state_dict()["plan"] == child.to_dict()
    assert ema.avg_fn.keywords["decay"] == 0.7
    assert all(g["lr"] == g["initial_lr"] == 0.04 for g in restored.optimizer.param_groups)
    exact(restored.optimizer.state_dict()["state"], payload["optimizer_state"]["state"] if loads else {})
    payload["optimizer_state"]["param_groups"][0]["lr"] = 1
    with pytest.raises(ValueError, match="lr mismatch"):
        fork()
    assert len(calls) == loads


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("reset", "delete"),
        ("sgd", "delete"),
        ("reset", "keep"),
        ("reset", "sgd"),
        ("sgd", "keep"),
        ("sgd", "reset"),
        ("sgd", "adam"),
    ],
)
def test_fork_cannot_undo_committed_action(before, after):
    parent = _boundary(before)
    child = OptimPhasePlan(parent.phases[:1]) if after == "delete" else _boundary(after)
    model, ema, c = fresh(parent)
    advance(model, ema, c, 2)
    with pytest.raises(ValueError, match="committed"):
        OptimPhaseController.from_checkpoint(
            child,
            ParamGroupLayout.from_model(model),
            **checkpoint(c),
            allow_future_edit=True,
            set_ema_decay=ema.set_decay,
        )


@pytest.mark.parametrize(
    ("action", "root", "before", "after"),
    [
        ("keep", "sgd", {"momentum": 0.8}, {"momentum": 0}),
        ("reset", "adamw", {}, {"amsgrad": True}),
        ("reset", "adamw", {}, {"betas": [0.8, 0.95]}),
        ("sgd", "adamw", {"momentum": 0.8}, {"momentum": 0}),
        ("adam", "adamw", {"amsgrad": True}, {"amsgrad": False}),
    ],
)
def test_fork_rechecks_state_compatibility(action, root, before, after):
    model, ema, c = fresh(_boundary(action, root=root, **before))
    advance(model, ema, c, 2)
    with pytest.raises(ValueError, match="reset_optimizer: true"):
        OptimPhaseController.from_checkpoint(
            _boundary(action, root=root, **after),
            ParamGroupLayout.from_model(model),
            **checkpoint(c),
            allow_future_edit=True,
            set_ema_decay=ema.set_decay,
        )


def test_keep_fork_constructs_child_then_rebinds_sgd_groups():
    model, ema, c = fresh(_boundary("keep", root="sgd", momentum=0.6, nesterov=True))
    advance(model, ema, c, 2)
    child = _boundary("keep", root="sgd", momentum=0.9, dampening=0.2)
    restored = OptimPhaseController.from_checkpoint(
        child, ParamGroupLayout.from_model(model), **checkpoint(c), allow_future_edit=True, set_ema_decay=ema.set_decay
    )
    assert restored.optimizer.defaults["momentum"] == 0.9
    for group in restored.optimizer.param_groups:
        assert (group["momentum"], group["dampening"], group["nesterov"]) == (0.9, 0.2, False)
    advance(model, ema, restored, 3)
    assert all("momentum_buffer" in restored.optimizer.state[p] for p in model.parameters())


@pytest.mark.parametrize("action", ["sgd", "reset"])
@pytest.mark.parametrize("parent_end", [2, 5], ids=["extend_exhausted", "truncate_constant"])
def test_fork_introduces_rebuild_at_saved_step(action, parent_end, monkeypatch):
    child = _boundary(action)
    parent = OptimPhasePlan((replace(child.phases[0], end_step=parent_end),))
    model, ema, controller = fresh(parent)
    advance(model, ema, controller, 2)
    payload = checkpoint(controller)
    assert payload["optimizer_state"]["state"]
    monkeypatch.setattr(torch.optim.Optimizer, "load_state_dict", lambda *_: pytest.fail("loaded discarded state"))
    restored = OptimPhaseController.from_checkpoint(
        child, ParamGroupLayout.from_model(model), **payload, allow_future_edit=True, set_ema_decay=ema.set_decay
    )
    assert type(restored.optimizer) is (torch.optim.SGD if action == "sgd" else torch.optim.AdamW)
    assert not restored.optimizer.state
    assert restored.completed_steps == 2 and restored.phase_index == 1
    assert restored.current_lr() == 0.02
    assert ema.avg_fn.keywords["decay"] == 0.6
    assert restored.phase_state_dict()["plan"] == child.to_dict()
    advance(model, ema, restored, 3)
    assert restored.current_lr() == child.lr_at(3)
