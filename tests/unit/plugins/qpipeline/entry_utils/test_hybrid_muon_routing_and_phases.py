"""Unit tests for HybridMuon pipeline routing, decay hooks, clocks, phases, and qConfigGen."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.no_decay import (
    collect_no_muon_params,
    compute_optimizer_param_group_names_hash,
    hash_param_group_names,
    partition_hybrid_params,
)
from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
    OptimPhaseController,
    ParamGroupLayout,
    compile_optim_phase_plan,
    validate_phase_checkpoint_state,
)
from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler
from qqtools.plugins.qpipeline.entry_utils.type_qconfig import (
    HybridMuonParamsConfig,
    OptimConfig,
    OptimizerParamsConfig,
)
from qqtools.torch.optim import HybridMuon


class _BoundaryShapesModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_1x16 = nn.Parameter(torch.randn(1, 16))
        self.w_16x1 = nn.Parameter(torch.randn(16, 1))
        self.w_2x16 = nn.Parameter(torch.randn(2, 16))
        self.w_16x2 = nn.Parameter(torch.randn(16, 2))
        self.w_3x16 = nn.Parameter(torch.randn(3, 16))
        self.w_16x3 = nn.Parameter(torch.randn(16, 3))
        self.w_7x16 = nn.Parameter(torch.randn(7, 16))
        self.w_16x7 = nn.Parameter(torch.randn(16, 7))
        self.w_8x16 = nn.Parameter(torch.randn(8, 16))
        self.w_16x8 = nn.Parameter(torch.randn(16, 8))
        self.w_8x8 = nn.Parameter(torch.randn(8, 8))
        self.embed = nn.Embedding(32, 16)
        self.emb_bag = nn.EmbeddingBag(32, 16)
        self.ln = nn.LayerNorm((8, 8))
        if hasattr(nn, "RMSNorm"):
            self.rmsnorm = nn.RMSNorm((8, 8))
        self.rbf = nn.Parameter(torch.randn(16, 16))
        self.frozen_mat = nn.Parameter(torch.randn(16, 16), requires_grad=False)

    def no_muon(self):
        return {"rbf"}

    def no_decay(self):
        return (name for name, p in self.named_parameters() if p.ndim < 2 or name == "w_8x8")


def test_pipeline_auto_routing_boundaries_norms_embeddings_and_hooks():
    model = _BoundaryShapesModel()
    part = partition_hybrid_params(model)

    muon_names = set(part.slot_names[0]) | set(part.slot_names[1])
    adamw_names = set(part.slot_names[2]) | set(part.slot_names[3])

    assert muon_names == {"w_8x16", "w_16x8", "w_8x8"}
    assert set(part.slot_names[0]) == {"w_8x16", "w_16x8"}
    assert set(part.slot_names[1]) == {"w_8x8"}
    for narrow in ("w_1x16", "w_16x1", "w_2x16", "w_16x2", "w_3x16", "w_16x3", "w_7x16", "w_16x7"):
        assert narrow in adamw_names
    assert "embed.weight" in adamw_names
    assert "emb_bag.weight" in adamw_names
    assert "ln.weight" in adamw_names
    if hasattr(nn, "RMSNorm"):
        assert "rmsnorm.weight" in adamw_names
    assert "rbf" in adamw_names
    assert "frozen_mat" not in muon_names and "frozen_mat" not in adamw_names


def test_reversed_weight_tied_embedding_and_alias_exclusion():
    class _ReversedTiedModel(nn.Module):
        def __init__(self):
            super().__init__()
            # Register linear head BEFORE embedding so canonical name is head.weight.
            self.head = nn.Linear(16, 32, bias=False)
            self.embed = nn.Embedding(32, 16)
            self.head.weight = self.embed.weight
            self.hidden = nn.Linear(16, 16, bias=False)
            self.alias_a = nn.Linear(16, 16, bias=False)
            self.alias_b = nn.Linear(16, 16, bias=False)
            self.alias_b.weight = self.alias_a.weight

        def no_muon(self):
            # Declare non-canonical alias name; must still exclude canonical alias_a.weight.
            return ["alias_b.weight"]

    model = _ReversedTiedModel()
    part = partition_hybrid_params(model)
    muon_names = set(part.slot_names[0]) | set(part.slot_names[1])
    adamw_names = set(part.slot_names[2]) | set(part.slot_names[3])

    assert muon_names == {"hidden.weight"}
    assert "head.weight" in adamw_names
    assert "alias_a.weight" in adamw_names


def test_independent_deep_hooks_iterables_and_validation():
    class _Child(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(16, 16))
            self.w2 = nn.Parameter(torch.randn(16, 16))

        def no_muon(self):
            return ["w1"]

        def no_decay(self):
            return ["w2"]

    class _Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = _Child()

        def no_muon_deep(self):
            # Prunes Muon walk into child only; must NOT prune child.no_decay().
            return (x for x in ("child.w2",))

    model = _Parent()
    part = partition_hybrid_params(model)
    assert part.slot_names == (
        ("child.w1",),  # Muon + decay (child.no_muon pruned by parent.no_muon_deep)
        (),
        (),
        ("child.w2",),  # AdamW + no_decay (child.no_decay still walked!)
    )

    # Reject bare str, bytes, dict, non-iterable, empty string in no_muon hooks.
    for bad_return in ("w1", b"w1", {"w1": True}, 123, [""], ["   "], [123]):

        class _BadHook(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(torch.randn(8, 8))

            def no_muon(self):
                return bad_return

        with pytest.raises(ValueError, match="no_muon"):
            collect_no_muon_params(_BadHook())

    # Unknown names emit warnings in deterministic sorted order.
    class _UnknownHook(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))

        def no_muon(self):
            return {"zeta", "alpha"}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        partition_hybrid_params(_UnknownHook())
    messages = [str(w.message) for w in caught]
    assert len(messages) == 2
    assert "alpha" in messages[0] and "zeta" in messages[1]


def test_prepare_optimizer_slots_zero_decay_all_muon_all_adamw_and_logs():
    class _AllMuon(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))

    class _AllAdamW(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = nn.Parameter(torch.randn(16))

    class _Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))
            self.b = nn.Parameter(torch.randn(16))

        def no_decay(self):
            return {"b"}

    info_logs: list[str] = []
    debug_logs: list[str] = []

    class _FakeLogger:
        def info(self, msg):
            info_logs.append(msg)

        def debug(self, msg):
            debug_logs.append(msg)

    base_args = qt.qDict(
        {
            "optim": {
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 1e-3, "weight_decay": 0.0, "adamw_lr_scale": 0.5},
            }
        }
    )

    opt_muon = prepare_optimizer(base_args, _AllMuon(), logger=_FakeLogger())
    assert isinstance(opt_muon, HybridMuon)
    assert len(opt_muon.param_groups) == 1 and opt_muon.param_groups[0]["use_muon"] is True

    opt_adamw = prepare_optimizer(base_args, _AllAdamW(), logger=_FakeLogger())
    assert isinstance(opt_adamw, HybridMuon)
    assert len(opt_adamw.param_groups) == 1 and opt_adamw.param_groups[0]["use_muon"] is False

    # Even at weight_decay=0.0, roles stay distinct (decay_exempt False vs True).
    opt_mixed = prepare_optimizer(base_args, _Mixed(), logger=_FakeLogger())
    assert len(opt_mixed.param_groups) == 2
    assert (opt_mixed.param_groups[0]["use_muon"], opt_mixed.param_groups[0]["decay_exempt"]) == (True, False)
    assert (opt_mixed.param_groups[1]["use_muon"], opt_mixed.param_groups[1]["decay_exempt"]) == (False, True)
    assert any("muon_coverage=" in msg and "adamw_lr_scale=0.5" in msg for msg in info_logs)
    assert any("HybridMuon slot" in msg for msg in debug_logs)

    # Reject unknown optimizer_params keys and root lr < 1e-8.
    bad_key_args = qt.qDict({"optim": {"optimizer": "hybrid_muon", "optimizer_params": {"lr": 1e-3, "dampening": 0.0}}})
    with pytest.raises(ValueError, match="optim.optimizer_params.dampening"):
        prepare_optimizer(bad_key_args, _Mixed())
    bad_lr_args = qt.qDict({"optim": {"optimizer": "hybrid_muon", "optimizer_params": {"lr": 1e-9}}})
    with pytest.raises(ValueError, match="optim.optimizer_params.lr"):
        prepare_optimizer(bad_lr_args, _Mixed())


def test_single_scheduler_clock_cosine_step_multistep_plateau_and_expr():
    model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 3))

    def _build(sched_name, sched_params, warmup_steps=0):
        args = qt.qDict(
            {
                "optim": {
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-3, "adamw_lr_scale": 0.5},
                    "scheduler": sched_name,
                    "scheduler_params": sched_params,
                    "warmup_params": {"warmup_steps": warmup_steps, "warmup_factor": 0.1},
                }
            }
        )
        opt = prepare_optimizer(args, model)
        sched = prepare_scheduler(args, opt)
        return opt, sched

    # Cosine with warmup: both groups share master lr; cosine floor 1e-4 -> effective AdamW floor 5e-5.
    opt, sched = _build("cosine", {"T_max": 4, "eta_min": 1e-4}, warmup_steps=2)
    assert len(opt.param_groups) == 2
    for _ in range(6):
        opt.step()
        sched.step_after_optimizer_update()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-4)
    assert opt.param_groups[1]["lr"] * opt.param_groups[1]["adamw_lr_scale"] == pytest.approx(5e-5)

    # StepLR, MultiStepLR, qSafeExprLR, Plateau all drive identical master LR across groups.
    for name, params in (
        ("step", {"step_size": 2, "gamma": 0.5}),
        ("multi_step", {"milestones": [2, 4], "gamma": 0.5}),
        ("expr", {"expr": "1 / (1 + u)", "T_max": 4}),
    ):
        opt, sched = _build(name, params)
        for _ in range(4):
            opt.step()
            sched.step_after_optimizer_update()
        assert opt.param_groups[0]["lr"] == pytest.approx(opt.param_groups[1]["lr"])

    opt_p, sched_p = _build("plateau", {"mode": "min", "factor": 0.5, "patience": 1, "min_lr": 1e-5})
    for val in (1.0, 1.0, 1.0):
        sched_p.step_main(metrics=val)
    assert opt_p.param_groups[0]["lr"] == pytest.approx(opt_p.param_groups[1]["lr"])
    assert opt_p.param_groups[0]["lr"] < 1e-3


def test_phased_plan_dsl_equivalence_in_place_and_reset_rules():
    optim_dsl = {
        "optimizer": "hybrid_muon",
        "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01},
        "phases": {
            "stage1": {
                "steps": 6,
                "scheduler": "warmup(2, start_factor=0.1) -> stable() -> cosine(2, eta_min=1e-4)",
            },
            "stage2": {
                "steps": 4,
                "optimizer_params": {"ns_dtype": "float32", "adamw_lr_scale": 0.5, "nesterov": False, "ns_steps": 3},
                "scheduler": "constant",
            },
            "stage3": {
                "optimizer": "adamw",
                "optimizer_params": {"lr": 1e-4},
                "scheduler": "constant",
            },
        },
    }
    optim_flat = {
        "optimizer": "hybrid_muon",
        "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01},
        "phases": {
            "p0": {"steps": 2, "scheduler": "linear", "scheduler_params": {"start_factor": 0.1, "end_factor": 1.0}},
            "p1": {"steps": 2, "scheduler": "constant"},
            "p2": {"steps": 2, "scheduler": "cosine", "scheduler_params": {"eta_min": 1e-4}},
            "p3": {
                "steps": 4,
                "optimizer_params": {"ns_dtype": "float32", "adamw_lr_scale": 0.5, "nesterov": False, "ns_steps": 3},
                "scheduler": "constant",
            },
            "p4": {"optimizer": "adamw", "optimizer_params": {"lr": 1e-4}, "scheduler": "constant"},
        },
    }
    plan_dsl = compile_optim_phase_plan(optim_dsl, effective_budget=14)
    plan_flat = compile_optim_phase_plan(optim_flat, effective_budget=14)
    assert plan_dsl.plan_digest == plan_flat.plan_digest
    assert plan_dsl.has_hybrid_muon is True
    assert plan_dsl.action_at(10) == "switch:hybrid_muon->adamw"

    # Changing momentum, betas, or amsgrad in-place requires reset_optimizer: true.
    for key, val in (("momentum", 0.9), ("betas", [0.85, 0.99]), ("amsgrad", True)):
        bad = {
            "optimizer": "hybrid_muon",
            "optimizer_params": {"lr": 1e-3},
            "phases": {
                "a": {"steps": 3, "scheduler": "constant"},
                "b": {"steps": 3, "optimizer_params": {key: val}, "scheduler": "constant"},
            },
        }
        with pytest.raises(ValueError, match=f"{key}.*reset_optimizer"):
            compile_optim_phase_plan(bad, effective_budget=6)
        good = {
            **bad,
            "phases": {
                "a": {"steps": 3, "scheduler": "constant"},
                "b": {"steps": 3, "optimizer_params": {key: val}, "reset_optimizer": True, "scheduler": "constant"},
            },
        }
        plan_good = compile_optim_phase_plan(good, effective_budget=6)
        assert plan_good.action_at(3) == "reset:hybrid_muon"

    # Switch to/from hybrid_muon requires explicit lr and forbids reset_optimizer.
    with pytest.raises(ValueError, match="lr is required"):
        compile_optim_phase_plan(
            {
                "optimizer": "adamw",
                "optimizer_params": {"lr": 1e-3},
                "phases": {
                    "a": {"steps": 2, "scheduler": "constant"},
                    "b": {"steps": 2, "optimizer": "hybrid_muon", "scheduler": "constant"},
                },
            },
            effective_budget=4,
        )

    # Root HybridMuon LR must satisfy >= 1e-8 even in phased compilation, while phase anchors may reach 0.0.
    with pytest.raises(ValueError, match="optim.optimizer_params.lr"):
        compile_optim_phase_plan(
            {
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 0.0},
                "phases": {"a": {"steps": 2, "scheduler": "constant"}},
            },
            effective_budget=2,
        )
    zero_anchor_plan = compile_optim_phase_plan(
        {
            "optimizer": "hybrid_muon",
            "optimizer_params": {"lr": 1e-3},
            "phases": {
                "a": {"steps": 2, "scheduler": "constant"},
                "b": {"steps": 2, "optimizer_params": {"lr": 0.0}, "scheduler": "constant"},
            },
        },
        effective_budget=4,
    )
    assert zero_anchor_plan.lr_at(2) == 0.0


def test_phased_hybrid_layout_hash_and_all_four_fork_combinations():
    class _Model(nn.Module):
        def __init__(self, exclude_w: bool = False):
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))
            self.b = nn.Parameter(torch.randn(16))
            self._exclude_w = exclude_w
            self.muon_hook_calls = 0

        def no_muon(self):
            self.muon_hook_calls += 1
            return ["w"] if self._exclude_w else []

        def no_decay(self):
            return ["b"]

    # Single-param move from Muon -> AdamW changes hybrid_layout_hash even when compact names match!
    class _SingleW(nn.Module):
        def __init__(self, exclude: bool):
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))
            self._exclude = exclude

        def no_muon(self):
            return ["w"] if self._exclude else []

    p_muon = partition_hybrid_params(_SingleW(False))
    p_adam = partition_hybrid_params(_SingleW(True))
    assert p_muon.group_names == (("w",),) == p_adam.group_names
    assert hash_param_group_names(p_muon.group_names) == hash_param_group_names(p_adam.group_names)
    assert p_muon.hybrid_layout_hash != p_adam.hybrid_layout_hash

    # Native-only plan never calls no_muon hooks and omits hybrid_layout_hash.
    m_native = _Model()
    native_plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01},
            "phases": {"a": {"steps": 4, "scheduler": "constant"}, "b": {"steps": 4, "scheduler": "constant"}},
        },
        effective_budget=8,
    )
    native_layout = ParamGroupLayout.from_model(m_native, include_hybrid=native_plan.has_hybrid_muon)
    assert m_native.muon_hook_calls == 0
    assert native_layout.hybrid is None
    ctrl_native = OptimPhaseController.from_fresh(native_plan, native_layout)
    for _ in range(2):
        (m_native.w.sum() + m_native.b.sum()).backward()
        ctrl_native.step()
        ctrl_native.after_update()
        ctrl_native.zero_grad()
    native_ps = ctrl_native.phase_state_dict()
    assert "hybrid_layout_hash" not in native_ps

    # Fork 1: Native parent -> Native child.
    ctrl_f1 = OptimPhaseController.from_checkpoint(
        native_plan,
        native_layout,
        optimizer_state=ctrl_native.optimizer.state_dict(),
        phase_state=native_ps,
        global_step=2,
        allow_future_edit=True,
    )
    assert "hybrid_layout_hash" not in ctrl_f1.phase_state_dict()

    # Fork 2: Native parent -> Hybrid child (future hybrid stage).
    child_hybrid_plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01},
            "phases": {
                "a": {"steps": 4, "scheduler": "constant"},
                "b": {
                    "steps": 4,
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 2e-3},
                    "scheduler": "constant",
                },
            },
        },
        effective_budget=8,
    )
    hybrid_layout = ParamGroupLayout.from_model(m_native, include_hybrid=True)
    ctrl_f2 = OptimPhaseController.from_checkpoint(
        child_hybrid_plan,
        hybrid_layout,
        optimizer_state=ctrl_native.optimizer.state_dict(),
        phase_state=native_ps,
        global_step=2,
        allow_future_edit=True,
    )
    # Even while native leaf 'a' is active, child's own save emits hybrid_layout_hash!
    ps_f2 = ctrl_f2.phase_state_dict()
    assert ps_f2["hybrid_layout_hash"] == hybrid_layout.hybrid_layout_hash
    # Advance across boundary into HybridMuon phase 'b'.
    for _ in range(2):
        (m_native.w.sum() + m_native.b.sum()).backward()
        ctrl_f2.step()
        ctrl_f2.after_update()
        ctrl_f2.zero_grad()
    assert isinstance(ctrl_f2.optimizer, HybridMuon)

    # Fork 3: Hybrid parent (dormant future hybrid) -> Native child.
    # Reconstruct parent hybrid layout and validate BOTH hashes before dropping hybrid stage.
    bad_ps = dict(ps_f2, hybrid_layout_hash="deadbeef")
    with pytest.raises(ValueError, match="hybrid_layout_hash mismatch"):
        validate_phase_checkpoint_state(
            requested_plan=native_plan,
            param_group_names_hash=hybrid_layout.param_group_names_hash,
            phase_state=bad_ps,
            global_step=2,
            allow_future_edit=True,
            hybrid_layout_hash=hybrid_layout.hybrid_layout_hash,
        )
    ctrl_f3 = OptimPhaseController.from_checkpoint(
        native_plan,
        hybrid_layout,
        optimizer_state=ctrl_native.optimizer.state_dict(),
        phase_state=ps_f2,
        global_step=2,
        allow_future_edit=True,
    )
    # Child is native-only -> emits only 4 native keys on its next save!
    assert "hybrid_layout_hash" not in ctrl_f3.phase_state_dict()

    # Fork 4: Hybrid parent -> Hybrid child (active hybrid with in-place patch).
    child_hybrid_2 = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01},
            "phases": {
                "a": {"steps": 4, "scheduler": "constant"},
                "b": {
                    "steps": 4,
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 2e-3, "adamw_lr_scale": 0.25},
                    "scheduler": "constant",
                },
            },
        },
        effective_budget=8,
    )
    ctrl_f4 = OptimPhaseController.from_checkpoint(
        child_hybrid_2,
        hybrid_layout,
        optimizer_state=ctrl_f2.optimizer.state_dict(),
        phase_state=ctrl_f2.phase_state_dict(),
        global_step=4,
        allow_future_edit=True,
    )
    assert isinstance(ctrl_f4.optimizer, HybridMuon)
    assert ctrl_f4.optimizer.param_groups[0]["adamw_lr_scale"] == pytest.approx(0.25)


def test_typed_config_and_wizard():
    # Typed config union preserves native defaults & supports HybridMuonParamsConfig.
    cfg_native = OptimConfig("mse", "adamw", OptimizerParamsConfig(lr=1e-3))
    cfg_hybrid = OptimConfig("mse", "hybrid_muon", HybridMuonParamsConfig(lr=1e-3))
    assert cfg_native.optimizer_params.weight_decay == 0.0
    assert cfg_hybrid.optimizer_params.momentum == 0.95
    assert cfg_hybrid.optimizer_params.ns_dtype == "auto"

    # Wizard prompts for hybrid_muon + phased mode.
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_optimizer_params

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.optimizerPt.prompt",
            side_effect=["hybrid_muon", "", "", "", "", "", "", "", "", "", ""],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        res = prompt_optimizer_params()
    assert res["optimizer"] == "hybrid_muon"
    assert res["optimizer_params"]["weight_decay"] == 0.0
    assert res["optimizer_params"]["ns_dtype"] == "auto"
    assert res["optimizer_params"]["adamw_lr_scale"] == 1.0

    templates: list[str] = []
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=["phased"]),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        sched_res = prompt_lr_scheduler_params(optimizer="hybrid_muon", templates_out=templates)
    assert sched_res == {} and templates == ["optim_phases"]


def test_hybrid_muon_config_schema():
    schema_dir = Path(__file__).resolve().parents[5] / "src/qqtools/plugins/qConfigGen/schemas"
    optim_doc = json.loads((schema_dir / "definitions/optim.json").read_text(encoding="utf-8"))
    assert "hybrid_muon" in optim_doc["properties"]["optimizer"]["enum"]
    assert "hybrid_muon" in optim_doc["properties"]["phases"]["additionalProperties"]["properties"]["optimizer"]["enum"]
    assert {"ns_steps", "ns_dtype", "adamw_lr_scale"} <= set(optim_doc["properties"]["optimizer_params"]["properties"])

    jsonschema = pytest.importorskip("jsonschema")
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT7

    resources = []
    for path in [schema_dir / "qConfigSchema.json", *(schema_dir / "definitions").glob("*.json")]:
        doc = json.loads(path.read_text(encoding="utf-8"))
        uri = path.as_uri()
        if path.name == "qConfigSchema.json":
            doc = {**doc, "$id": uri}
        resources.append((uri, Resource.from_contents(doc, default_specification=DRAFT7)))
    root_doc = json.loads((schema_dir / "qConfigSchema.json").read_text(encoding="utf-8"))
    root_doc["$id"] = (schema_dir / "qConfigSchema.json").as_uri()
    validator = jsonschema.Draft7Validator(root_doc, registry=Registry().with_resources(resources))

    base = {
        "seed": 1,
        "log_dir": "./logs",
        "task": {"dataset": "custom", "dataloader": {"batch_size": 8}},
        "runner": {
            "run_mode": "step",
            "max_steps": 100,
            "eval_interval": 10,
            "early_stop": {"enabled": False},
        },
        "optim": {
            "loss": "mse",
            "optimizer": "hybrid_muon",
            "optimizer_params": {"lr": 1e-3, "weight_decay": 0.01, "ns_dtype": "auto", "adamw_lr_scale": 0.5},
            "scheduler": "warmup(10) -> stable() -> cosine(20, eta_min=1e-4)",
        },
    }
    assert validator.is_valid(base), list(validator.iter_errors(base))

    # Inherited nesterov: false with explicit hybrid_muon phase setting momentum: 0 and reset_optimizer: true is valid.
    inherited_zero_mom = {
        **base,
        "optim": {
            "loss": "mse",
            "optimizer": "hybrid_muon",
            "optimizer_params": {"lr": 1e-3, "momentum": 0.5, "nesterov": False},
            "phases": {
                "a": {"steps": 50, "scheduler": "constant"},
                "b": {
                    "steps": 50,
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"momentum": 0.0},
                    "reset_optimizer": True,
                    "scheduler": "constant",
                },
            },
        },
    }
    assert validator.is_valid(inherited_zero_mom), list(validator.iter_errors(inherited_zero_mom))

    # Reject dampening on hybrid_muon, momentum==0 with default nesterov=True, and hybrid keys on adamw.
    bad_damp = {**base, "optim": {**base["optim"], "optimizer_params": {"lr": 1e-3, "dampening": 0.0}}}
    assert not validator.is_valid(bad_damp)
    bad_mom0 = {**base, "optim": {**base["optim"], "optimizer_params": {"lr": 1e-3, "momentum": 0.0}}}
    assert not validator.is_valid(bad_mom0)
    ok_mom0 = {
        **base,
        "optim": {**base["optim"], "optimizer_params": {"lr": 1e-3, "momentum": 0.0, "nesterov": False}},
    }
    assert validator.is_valid(ok_mom0), list(validator.iter_errors(ok_mom0))
    bad_adamw = {
        **base,
        "optim": {"loss": "mse", "optimizer": "adamw", "optimizer_params": {"lr": 1e-3, "ns_steps": 5}},
    }
    assert not validator.is_valid(bad_adamw)
