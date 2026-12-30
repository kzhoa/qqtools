"""Standalone phase boundaries with real optimizer and averaging updates."""

import ast
import hashlib
import inspect
import weakref

import pytest
import torch
from torch import nn

import qqtools.plugins.qpipeline as pipeline
from qqtools.plugins.qpipeline.entry_utils import phased_optim
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController,
    ParamGroupLayout,
    compile_optim_phase_plan,
)
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA


class SplitLinear(nn.Linear):
    def no_decay(self):
        return ["bias"]


def schedule(ema=False):
    return compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.1, "betas": [0.75, 0.95]},
            "ema_params": {"ema": ema, "ema_decay": 0.75},
            "phases": {
                "warm": {"steps": 2, "scheduler": "linear", "scheduler_params": {"start_factor": 0.5}},
                "stable": {"steps": 2, "scheduler": "constant"},
                "cool": {
                    "scheduler": "cosine",
                    "scheduler_params": {"eta_min": 0.01},
                    "optimizer_params": {"lr": 0.04, "weight_decay": 0.2},
                    "ema_decay": 0.25 if ema else None,
                },
            },
        },
        effective_budget=6,
    )


def test_layout_tracks_logical_names_and_identity_in_order():
    model = SplitLinear(2, 1)
    layout = ParamGroupLayout.from_model(model, optim_model=nn.Sequential(model))
    assert layout.group_names == (("weight",), ("bias",))
    assert layout.groups == ((model.weight,), (model.bias,))
    assert layout.decay_group_indices == (0,)
    assert layout.no_decay_group_indices == (1,)
    assert layout.param_group_names_hash == hashlib.sha256(b'[["weight"],["bias"]]').hexdigest()
    for other in (SplitLinear(2, 1), nn.ParameterList([model.bias, model.weight])):
        with pytest.raises(ValueError, match="identity or order"):
            ParamGroupLayout.from_model(model, optim_model=other)


def test_layout_ignores_frozen_and_invalid_names():
    model = SplitLinear(2, 1)
    model.bias.requires_grad_(False)
    model.no_decay = lambda: ["missing", "bias"]
    with pytest.warns(UserWarning, match="missing"):
        layout = ParamGroupLayout.from_model(model)
    assert layout.groups == ((model.weight,),)
    assert layout.no_decay_group_indices == ()
    with pytest.raises(ValueError, match="trainable"):
        ParamGroupLayout.from_model(model.requires_grad_(False))


def test_layout_hash_preserves_declaration_order_and_deduplicates():
    def layout(names):
        model = nn.Module()
        for name in names:
            model.register_parameter(name, nn.Parameter(torch.ones(1)))
        model.tied = model.a
        return ParamGroupLayout.from_model(model)

    first, second = layout("ba"), layout("ab")
    assert first.group_names == (("b", "a"),)
    assert first.param_group_names_hash != second.param_group_names_hash


def test_all_exempt_keeps_empty_first_group_through_step():
    model = SplitLinear(2, 1)
    model.no_decay = lambda: ["weight", "bias"]
    layout = ParamGroupLayout.from_model(model)
    assert layout.group_names == ((), ("weight", "bias"))
    controller = OptimPhaseController.from_fresh(schedule(), layout)
    model(torch.ones(2)).sum().backward()
    controller.step()
    controller.after_update()
    assert len(controller.optimizer.state) == 2


def test_factory_and_callback_requirements():
    layout = ParamGroupLayout.from_model(nn.Linear(2, 1))
    with pytest.raises(TypeError, match="from_fresh"):
        OptimPhaseController()
    for plan, groups, callback in [
        (None, layout, None),
        (schedule(), None, None),
        (schedule(), ParamGroupLayout(((),), ((),), (0,), (), "a"), None),
        (schedule(True), layout, None),
        (schedule(True), layout, 1),
        (schedule(), layout, list.append),
    ]:
        with pytest.raises(ValueError):
            OptimPhaseController.from_fresh(plan, groups, set_ema_decay=callback)


def test_real_updates_rebind_ema_only_after_boundary_update():
    model = SplitLinear(2, 1).double()
    ema = qEMA(model)
    calls = []

    def rebind(decay):
        calls.append((ema.n_averaged.item(), decay))
        ema.set_decay(decay)

    controller = OptimPhaseController.from_fresh(
        schedule(True), ParamGroupLayout.from_model(model), set_ema_decay=rebind
    )
    assert controller.optimizer.defaults["betas"] == (0.75, 0.95)
    expected = None
    for s, lr in enumerate([0.05, 0.075, 0.1, 0.1, 0.04, 0.025, 0.01]):
        assert controller.completed_steps == s
        assert controller.phase_index == min(2, s // 2)
        assert controller.phase_name == ("warm", "stable", "cool")[controller.phase_index]
        assert controller.current_lr() == pytest.approx(lr)
        groups = controller.optimizer.param_groups
        assert [g["lr"] for g in groups] == pytest.approx([lr, lr])
        assert [g["initial_lr"] for g in groups] == [[0.05] * 2, [0.1] * 2, [0.04] * 2][controller.phase_index]
        assert [g["weight_decay"] for g in groups] == [0.2 if s >= 4 else 0, 0]
        if s == 6:
            break
        controller.zero_grad()
        assert model.weight.grad is None
        model(torch.ones(2, dtype=torch.double)).sum().backward()
        controller.step()
        ema.update()
        weight = model.weight.detach()
        expected = weight.clone() if expected is None else expected.lerp(weight, 0.25 if s < 4 else 0.75)
        controller.after_update()
        assert torch.equal(ema.module.weight, expected)
        assert ema.n_averaged.item() == s + 1
    assert calls == [(0, 0.75), (4, 0.25)]
    assert controller.current_lr() == 0.01
    assert controller.optimizer.state[model.weight]["step"].item() == 6
    with pytest.raises(RuntimeError, match="budget"):
        controller.after_update()


def test_standalone_import_boundaries():
    tree = ast.parse(inspect.getsource(phased_optim))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.add(node.module or "")
    forbidden = {
        "runner",
        "task",
        "agent",
        "ckp_manager",
        "distributed",
        "logging",
        "RunningAgent",
        "qTaskBase",
        "CheckpointManager",
        "EvaluationResult",
    }
    assert all(forbidden.isdisjoint(name.split(".")) for name in imports)


def test_lazy_public_exports():
    for name in (
        "OptimPhase",
        "OptimPhasePlan",
        "ParamGroupLayout",
        "compile_optim_phase_plan",
        "OptimPhaseController",
    ):
        assert pipeline._lazy_exports[name] == (".entry_utils.phased_optim", name)
        assert getattr(pipeline, name) is getattr(phased_optim, name)


def _controller(*patches, set_decay=None):
    model = SplitLinear(2, 1)
    phases = {f"p{i}": dict(scheduler="constant", steps=1, **patch) for i, patch in enumerate(({}, *patches))}
    plan = compile_optim_phase_plan(
        dict(optimizer="adamw", optimizer_params={"lr": 0.1}, phases=phases, ema_params={"ema": set_decay is not None}),
        effective_budget=len(phases),
    )
    return model, OptimPhaseController.from_fresh(plan, ParamGroupLayout.from_model(model), set_ema_decay=set_decay)


def _update(model, controller):
    controller.zero_grad()
    model(torch.ones(2)).sum().backward()
    controller.step()


def test_live_switch_and_in_place_options():
    model, c = _controller(
        dict(optimizer_params={"eps": 1e-6}),
        dict(optimizer="sgd", optimizer_params={"lr": 0.02, "weight_decay": 0.3}),
        dict(optimizer_params={"momentum": 0.5, "dampening": 0.1}),
        dict(optimizer_params={"momentum": 0.8, "dampening": 0, "nesterov": True}),
        dict(optimizer="adam", optimizer_params={"lr": 0.03}),
    )
    for i, kind in enumerate(
        [torch.optim.AdamW, torch.optim.SGD, torch.optim.SGD, torch.optim.SGD, torch.optim.Adam], 1
    ):
        _update(model, c)
        old = weakref.ref(c.optimizer)
        tensors = [weakref.ref(t) for entry in c.optimizer.state.values() for t in entry.values()]
        c.after_update()
        assert type(c.optimizer) is kind
        c.phase_state_dict()
        if i in (2, 5):
            assert old() is None and tensors and all(ref() is None for ref in tensors)
            assert not c.optimizer.state and all(p.grad is None for p in model.parameters())
            assert [g["weight_decay"] for g in c.optimizer.param_groups] == [0.3 if i == 2 else 0, 0]
        else:
            assert c.optimizer is old() and all(ref() is not None for ref in tensors)
    _update(model, c)
    assert c.optimizer.state[model.weight]["step"] == 1


@pytest.mark.parametrize("fail", [False, True])
def test_reset_drops_moments_before_construction(monkeypatch, fail):
    decays = []
    model, c = _controller(dict(reset_optimizer=True, ema_decay=0.8), set_decay=decays.append)
    _update(model, c)
    old = weakref.ref(c.optimizer)
    moment = weakref.ref(c.optimizer.state[model.weight]["exp_avg"])
    build = c._build_optimizer

    def checked(phase):
        assert c._optimizer is None and old() is moment() is None
        assert model.weight.grad is None
        if fail:
            raise RuntimeError("construction failed")
        return build(phase)

    monkeypatch.setattr(c, "_build_optimizer", checked)
    if fail:
        with pytest.raises(RuntimeError, match="construction failed"):
            c.after_update()
        for operation in (lambda: c.optimizer, c.zero_grad, c.step, c.current_lr, c.after_update, c.phase_state_dict):
            with pytest.raises(RuntimeError, match="Optimizer is unavailable after a failed rebuild"):
                operation()
        assert c.completed_steps == 1
        assert decays == [0.99]
    else:
        c.after_update()
        assert decays == [0.99, 0.8]
        assert not c.optimizer.state
        _update(model, c)
        assert c.optimizer.state[model.weight]["step"] == 1


def test_live_adamw_requires_decoupled_key_when_supported():
    _, c = _controller()
    if "decoupled_weight_decay" in c.optimizer.defaults:
        del c.optimizer.param_groups[0]["decoupled_weight_decay"]
        with pytest.raises(RuntimeError, match="optimizer mode"):
            c.phase_state_dict()
    else:
        c.phase_state_dict()


@pytest.mark.parametrize(
    ("expr", "anchor_lr"),
    [
        ("1 / abs(0.501 - u)", 0.1),
        ("(u - 0.501) ** 2 - 1e-7", 0.1),
        ("1e305 / (abs(u - 0.501) + 0.001)", 2.0),
    ],
)
def test_expr_unsampled_runtime_failure_detaches_optimizer(expr, anchor_lr):
    model = SplitLinear(2, 1)
    plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": anchor_lr},
            "phases": {"cool": {"steps": 1000, "scheduler": "expr", "scheduler_params": {"expr": expr}}},
        },
        effective_budget=1000,
    )
    c = OptimPhaseController.from_fresh(plan, ParamGroupLayout.from_model(model))
    c._completed_steps = 500
    with pytest.raises(ValueError) as exc_info:
        c.after_update()
    msg = str(exc_info.value)
    assert "cool" in msg and "501" in msg and "1000" in msg and "0.501" in msg
    assert c._optimizer is None
    assert c.completed_steps == 501
    for op in (lambda: c.optimizer, c.zero_grad, c.step, c.current_lr, c.after_update, c.phase_state_dict):
        with pytest.raises(RuntimeError, match="Optimizer is unavailable"):
            op()


@pytest.mark.parametrize(("fail_zero", "fail_clear"), [(True, False), (False, True), (True, True)])
def test_drop_optimizer_detach_first_preserves_primary_error(monkeypatch, fail_zero, fail_clear):
    model = SplitLinear(2, 1)
    plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 0.1},
            "phases": {
                "cool": {"steps": 1000, "scheduler": "expr", "scheduler_params": {"expr": "1 / abs(0.501 - u)"}}
            },
        },
        effective_budget=1000,
    )
    c = OptimPhaseController.from_fresh(plan, ParamGroupLayout.from_model(model))
    old = c.optimizer
    c._completed_steps = 500
    if fail_zero:
        monkeypatch.setattr(old, "zero_grad", lambda **_: (_ for _ in ()).throw(RuntimeError("zero_grad boom")))
    if fail_clear:

        class BrokenState(dict):
            def clear(self):
                raise RuntimeError("clear boom")

        old.state = BrokenState()
    with pytest.raises(ValueError, match="cool") as exc_info:
        c.after_update()
    notes = "\n".join(getattr(exc_info.value, "__notes__", []))
    assert c._optimizer is None
    assert c.completed_steps == 501
    if fail_zero:
        assert "zero_grad boom" in notes
    if fail_clear:
        assert "clear boom" in notes
    # Idempotent when called again.
    c._drop_optimizer()


def test_drop_optimizer_without_primary_error_raises_first_cleanup_error(monkeypatch):
    model, c = _controller()
    old = c.optimizer
    monkeypatch.setattr(old, "zero_grad", lambda **_: (_ for _ in ()).throw(RuntimeError("zero boom")))

    class BrokenState(dict):
        def clear(self):
            raise RuntimeError("clear boom")

    old.state = BrokenState()
    with pytest.raises(RuntimeError, match="zero boom") as exc_info:
        c._drop_optimizer()
    assert c._optimizer is None
    assert "clear boom" in "\n".join(getattr(exc_info.value, "__notes__", []))


def test_exhausted_budget_precondition_is_non_destructive():
    model, c = _controller()
    _update(model, c)
    c.after_update()
    assert c.completed_steps == 1
    with pytest.raises(RuntimeError, match="budget"):
        c.after_update()
    assert c._optimizer is not None
    assert c.completed_steps == 1
    assert c.current_lr() == 0.1
