"""Unit tests for ScheduleFreeAdamW config, OptimPlan guardrails, typed config, and qConfigGen."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
import torch
from torch import nn

import qqtools as qt
from qqtools.plugins.qConfigGen.pts.optimizerPt import parse_optimizer_input
from qqtools.plugins.qpipeline.entry_utils.optim_plan import OptimPhase, OptimPlan, compile_optim_plan
from qqtools.plugins.qpipeline.entry_utils.optimizer import (
    normalize_schedule_free_adamw_params,
    prepare_optimizer,
    validate_schedule_free_optim_config,
)
from qqtools.plugins.qpipeline.entry_utils.scheduler import PlanScheduler, PlateauPolicy, PlateauSpec, prepare_scheduler
from qqtools.plugins.qpipeline.qconfig import (
    DataLoaderConfig,
    EarlyStopConfig,
    EmaParamsConfig,
    OptimConfig,
    RunnerConfig,
    ScheduleFreeAdamWParamsConfig,
    TaskConfig,
    qConfig,
)
from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import BoundRuntime, OptimSession
from qqtools.torch.optim import ScheduleFreeAdamW


class _SimpleDecayModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)

    def no_decay(self):
        return ["fc.bias"]


def _base_sf_optim(**overrides):
    cfg = {
        "loss": "mse",
        "optimizer": "schedule_free_adamw",
        "optimizer_params": {"lr": 0.0025, "warmup_steps": 10},
        "scheduler": None,
        "ema_params": {"ema": False},
    }
    cfg.update(overrides)
    return cfg


def test_prepare_optimizer_schedule_free_no_decay_and_defaults() -> None:
    model = _SimpleDecayModel()
    args = qt.qDict({"optim": _base_sf_optim(optimizer_params={"lr": 0.0025, "weight_decay": 0.05})})
    opt = prepare_optimizer(args, model)
    assert isinstance(opt, ScheduleFreeAdamW)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.05
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert opt.is_training is False
    assert opt.step_count == 0

    # Omitted weight_decay resolves to 0.0 per ADR-QPIPELINE-0008.
    args_zero = qt.qDict({"optim": _base_sf_optim(optimizer_params={"lr": 0.0025})})
    opt_zero = prepare_optimizer(args_zero, model)
    assert all(g["weight_decay"] == 0.0 for g in opt_zero.param_groups)

    with pytest.raises(ValueError, match="1e-08"):
        normalize_schedule_free_adamw_params({"lr": 1e-9}, require_min_root_lr=True)
    with pytest.raises(ValueError, match="unsupported"):
        normalize_schedule_free_adamw_params({"lr": 0.0025, "amsgrad": True})


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"phases": {"p0": {"scheduler": "constant"}}},
        {"scheduler": "warmup(10) -> stable()"},
        {"scheduler": "constant"},
        {"scheduler": "cosine"},
        {"scheduler": "plateau"},
        {"scheduler": None, "scheduler_params": {"step_on": "optimizer_step"}},
        {"warmup_params": {"warmup_steps": 5}},
        {"warmup_params": {"warmup_steps": None}},
        {"warmup_params": {"warmup_steps": "1epoch"}},
        {"warmup_params": {"warmup_steps": "0epoch"}},
        {"warmup_params": {"warmup_epochs": 1}},
        {"warmup_params": {"warmup_epochs": None}},
        {"warmup_params": {"warmup_factor": None}},
        {"ema_params": {"ema": True, "ema_decay": 0.99}},
        {"optimizer_params": {"lr": 0.0025, "amsgrad": True}},
    ],
)
def test_upfront_config_rejection_across_all_entry_surfaces(bad_overrides) -> None:
    model = _SimpleDecayModel()
    raw_optim = _base_sf_optim(**bad_overrides)
    args = qt.qDict({"optim": raw_optim, "runner": {"run_mode": "step", "max_steps": 20}})

    with pytest.raises(ValueError):
        validate_schedule_free_optim_config(raw_optim)
    with pytest.raises(ValueError):
        compile_optim_plan(raw_optim, total_steps=20, steps_per_epoch=4)

    # prepare_optimizer MUST reject invalid SF configs upfront (before resolving phase overrides).
    with pytest.raises(ValueError):
        prepare_optimizer(args, model)

    # prepare_scheduler MUST reject BEFORE PlateauPolicy / PlanScheduler can mutate optimizer LR!
    sf_opt = ScheduleFreeAdamW(model.parameters(), lr=0.0025)
    with pytest.raises(ValueError):
        prepare_scheduler(args, sf_opt)
    assert sf_opt.param_groups[0]["lr"] == 0.0025

    # Direct PlateauPolicy construction with ScheduleFreeAdamW MUST reject before mutating LR.
    with pytest.raises(ValueError, match="PlateauPolicy"):
        PlateauPolicy(sf_opt, PlateauSpec(base_lr=0.0025, warmup_steps=5))
    assert sf_opt.param_groups[0]["lr"] == 0.0025

    # Deferred PlanScheduler MUST reject on construction (even without total_steps).
    if bad_overrides.get("scheduler") != "plateau":
        with pytest.raises(ValueError):
            PlanScheduler(raw_optim, sf_opt)

    # OptimSession._classify MUST reject for both YAML and injected ScheduleFreeAdamW.
    with pytest.raises(ValueError):
        OptimSession(args)._classify()
    with pytest.raises(ValueError):
        OptimSession(args, optimizer=sf_opt)._classify()


def test_conflicting_runner_args_rejected_even_with_valid_plan_scheduler() -> None:
    model = _SimpleDecayModel()
    good_args = qt.qDict({"optim": _base_sf_optim(), "runner": {"run_mode": "step", "max_steps": 20}})
    bad_args = qt.qDict({"optim": _base_sf_optim(scheduler="cosine"), "runner": {"run_mode": "step", "max_steps": 20}})
    opt = prepare_optimizer(good_args, model)
    sched = prepare_scheduler(good_args, opt)
    assert isinstance(sched, PlanScheduler)
    with pytest.raises(ValueError, match="external schedulers"):
        OptimSession(bad_args, optimizer=opt, scheduler=sched)._classify()


def test_bound_runtime_and_optim_plan_invariants() -> None:
    model = _SimpleDecayModel()
    sf = ScheduleFreeAdamW(model.parameters(), lr=0.0025)
    torch_sched = torch.optim.lr_scheduler.StepLR(sf, step_size=2)
    with pytest.raises(ValueError, match="external scheduler"):
        BoundRuntime(sf, torch_sched, step_on="optimizer_step")

    # PlanScheduler rejects mismatched ScheduleFreeAdamW optimizer recipe before mutating LR.
    adamw_cfg = {"optimizer": "adamw", "optimizer_params": {"lr": 0.004}, "scheduler": None}
    sf_mismatch = ScheduleFreeAdamW(model.parameters(), lr=0.01)
    with pytest.raises(ValueError, match="Cannot adopt"):
        PlanScheduler(adamw_cfg, sf_mismatch, explicit_total_steps=10)
    assert sf_mismatch.param_groups[0]["lr"] == 0.01

    # Zero external warmup (strict int 0; float 0.0 rejected consistently) + empty scheduler_params + null/"" allowed.
    with pytest.raises(ValueError, match="warmup_epochs"):
        validate_schedule_free_optim_config(_base_sf_optim(warmup_params={"warmup_epochs": 0.0}))
    for disabled_sched in (None, ""):
        plan = compile_optim_plan(
            _base_sf_optim(
                scheduler=disabled_sched,
                scheduler_params={},
                warmup_params={"warmup_steps": 0, "warmup_epochs": 0, "warmup_factor": 0.1},
            ),
            total_steps=20,
        )
        assert len(plan.phases) == 1
        assert plan.has_schedule_free is True
        assert plan.phases[0].curve == "constant"
        assert plan.phases[0].ema_decay is None

    # Direct OptimPlan construction enforces single-leaf constant no-EMA invariant.
    sf_params = normalize_schedule_free_adamw_params({"lr": 0.0025})
    with pytest.raises(ValueError, match="curve='constant'"):
        OptimPlan(
            (
                OptimPhase(
                    name="main",
                    end_step=10,
                    optimizer="schedule_free_adamw",
                    optimizer_params=sf_params,
                    reset_optimizer=False,
                    ema_decay=None,
                    curve="cosine",
                    start_lr=0.0025,
                    end_lr=0.0,
                ),
            )
        )
    with pytest.raises(ValueError, match="EMA"):
        OptimPlan(
            (
                OptimPhase(
                    name="main",
                    end_step=10,
                    optimizer="schedule_free_adamw",
                    optimizer_params=sf_params,
                    reset_optimizer=False,
                    ema_decay=0.99,
                    curve="constant",
                    start_lr=0.0025,
                    end_lr=0.0025,
                ),
            )
        )
    with pytest.raises(ValueError, match="single-phase"):
        OptimPlan(
            (
                OptimPhase(
                    name="p0",
                    end_step=5,
                    optimizer="schedule_free_adamw",
                    optimizer_params=sf_params,
                    reset_optimizer=False,
                    ema_decay=None,
                    curve="constant",
                    start_lr=0.0025,
                    end_lr=0.0025,
                ),
                OptimPhase(
                    name="p1",
                    end_step=10,
                    optimizer="adamw",
                    optimizer_params={
                        "lr": 0.001,
                        "weight_decay": 0.0,
                        "betas": (0.9, 0.999),
                        "eps": 1e-8,
                        "amsgrad": False,
                    },
                    reset_optimizer=False,
                    ema_decay=None,
                    curve="constant",
                    start_lr=0.001,
                    end_lr=0.001,
                ),
            )
        )


def test_typed_config_and_draft07_schema(tmp_path: Path) -> None:
    cfg = OptimConfig(
        loss="mse",
        optimizer="schedule_free_adamw",
        optimizer_params=ScheduleFreeAdamWParamsConfig(lr=0.0025, warmup_steps=500),
        scheduler=None,
        ema_params=EmaParamsConfig(ema=False),
    )
    assert cfg.optimizer_params.weight_decay == 0.0
    assert cfg.optimizer_params.weight_lr_power == 2.0

    typed_args = qConfig(
        seed=0,
        log_dir=str(tmp_path / "typed_run"),
        optim=cfg,
        runner=RunnerConfig(
            early_stop=EarlyStopConfig(enabled=False),
            run_mode="step",
            max_steps=2,
            eval_interval=2,
            save_interval=2,
        ),
        task=TaskConfig(dataset="toy", dataloader=DataLoaderConfig(batch_size=4)),
    )
    typed_opt = prepare_optimizer(typed_args, _SimpleDecayModel())
    assert isinstance(typed_opt, ScheduleFreeAdamW)

    # Parse helper checks
    assert parse_optimizer_input("500", 0, param_name="warmup_steps", optimizer_name="schedule_free_adamw") == 500
    assert parse_optimizer_input(
        "0.9, 0.999", [0.9, 0.999], param_name="betas", optimizer_name="schedule_free_adamw"
    ) == [
        0.9,
        0.999,
    ]
    with pytest.raises(ValueError):
        parse_optimizer_input("0.0, 0.999", [0.9, 0.999], param_name="betas", optimizer_name="schedule_free_adamw")

    # Draft-07 schema checks (using modern referencing.Registry across all definitions)
    from referencing import Registry, Resource

    schema_dir = Path("src/qqtools/plugins/qConfigGen/schemas").resolve()
    resources = []
    for schema_file in sorted(schema_dir.rglob("*.json")):
        doc = json.loads(schema_file.read_text(encoding="utf-8"))
        resources.append((schema_file.as_uri(), Resource.from_contents(doc)))
        if "$id" in doc:
            resources.append((doc["$id"], Resource.from_contents(doc)))
    registry = Registry().with_resources(resources)
    optim_schema = json.loads((schema_dir / "definitions/optim.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft7Validator(optim_schema, registry=registry)

    valid_doc = _base_sf_optim()
    validator.validate(valid_doc)
    validator.validate(_base_sf_optim(scheduler="", scheduler_params={}, warmup_params={"warmup_steps": 0}))

    invalid_docs = [
        _base_sf_optim(scheduler="cosine"),
        _base_sf_optim(scheduler="constant"),
        _base_sf_optim(scheduler="warmup(10) -> stable()"),
        _base_sf_optim(scheduler_params={"step_on": "optimizer_step"}),
        _base_sf_optim(warmup_params={"warmup_steps": 10}),
        _base_sf_optim(warmup_params={"warmup_steps": None}),
        _base_sf_optim(warmup_params={"warmup_steps": "1epoch"}),
        _base_sf_optim(warmup_params={"warmup_epochs": None}),
        _base_sf_optim(warmup_params={"warmup_factor": None}),
        _base_sf_optim(ema_params={"ema": True, "ema_decay": 0.99}),
        _base_sf_optim(phases={"p0": {"scheduler": "constant"}}),
        _base_sf_optim(optimizer_params={"lr": 0.0025, "betas": [0.0, 0.999]}),
        _base_sf_optim(optimizer_params={"lr": 0.0025, "amsgrad": False}),
        {"loss": "mse", "optimizer": "adamw", "optimizer_params": {"lr": 0.001, "warmup_steps": 10}},
    ]
    for doc in invalid_docs:
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(doc)
