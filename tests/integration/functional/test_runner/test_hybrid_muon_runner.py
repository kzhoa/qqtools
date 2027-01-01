"""Integration tests for HybridMuon in train_runner: standard, phased, qEMA, forks, and recovery."""

from __future__ import annotations

import copy
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState
from qqtools.torch.optim import HybridMuon
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


class _HybridModel(nn.Module):
    def __init__(self, *, exclude_fc1: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(8, 12)
        self.norm = nn.LayerNorm(12)
        self.fc2 = nn.Linear(12, 1)
        self._exclude_fc1 = exclude_fc1

    def forward(self, x):
        return self.fc2(torch.relu(self.norm(self.fc1(x))))

    def no_muon(self):
        return ["fc1.weight"] if self._exclude_fc1 else []

    def no_decay(self):
        return ["fc1.bias", "norm.weight", "norm.bias", "fc2.bias"]


class _VectorTask(TinyTask):
    def __init__(self, num_samples: int = 32, num_features: int = 8, seed: int = 123):
        torch.manual_seed(seed)
        super().__init__(num_samples=num_samples, num_features=num_features)


def _std_args(*, optimizer="hybrid_muon", lr=1e-2, ckp_file=None, resume_mode="resume", ema=False, auto_offload=False):
    opt_params = (
        {"lr": lr, "weight_decay": 0.01, "adamw_lr_scale": 0.5}
        if optimizer == "hybrid_muon"
        else {"lr": lr, "weight_decay": 0.01}
    )
    args = qt.qDict(
        {
            "device": "cpu",
            "rank": 0,
            "ckp_file": str(ckp_file) if ckp_file else None,
            "render_type": "plain",
            "runner": {
                "resume_mode": resume_mode,
                "checkpoint": {"regular_latest_only": False},
            },
            "optim": {
                "loss": "mse",
                "optimizer": optimizer,
                "optimizer_params": opt_params,
                "scheduler": "cosine",
                "scheduler_params": {"T_max": 6, "eta_min": 1e-4},
                "ema_params": {"ema": ema, "ema_decay": 0.9, "auto_offload": auto_offload},
            },
        }
    )
    return args


def _run_train(save_dir: Path, args, model, task, *, max_steps=4, eval_interval=2, save_interval=2, ema_model=None):
    return train_runner(
        model,
        task,
        nn.MSELoss(),
        args=args,
        logger=Mock(),
        save_dir=str(save_dir),
        distributed=False,
        run_mode="step",
        max_steps=max_steps,
        eval_interval=eval_interval,
        save_interval=save_interval,
        ema_model=ema_model,
        auto_offload=bool(args.optim.ema_params.auto_offload),
        log_granularity=None,
        observation_plugins=(),
    )


def test_standard_hybrid_muon_with_qema_and_resume_parity(tmp_path):
    torch.manual_seed(0)
    m_full = _HybridModel()
    m_part = copy.deepcopy(m_full)
    ema_full = qEMA(m_full, decay=0.9, device="cpu")
    ema_part = qEMA(m_part, decay=0.9, device="cpu")

    # Uninterrupted 4-step run with qEMA + auto_offload=True.
    _run_train(
        tmp_path / "full",
        _std_args(ema=True, auto_offload=True),
        m_full,
        _VectorTask(),
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        ema_model=ema_full,
    )

    # Split 2 + 2 steps via checkpoint resume.
    _run_train(
        tmp_path / "part",
        _std_args(ema=True, auto_offload=True),
        m_part,
        _VectorTask(),
        max_steps=2,
        eval_interval=2,
        save_interval=2,
        ema_model=ema_part,
    )
    ckp_path = sorted((tmp_path / "part").glob("epoch*_step2.pt"))[0]
    m_resumed = _HybridModel()
    ema_resumed = qEMA(m_resumed, decay=0.9, device="cpu")
    _run_train(
        tmp_path / "part",
        _std_args(ckp_file=ckp_path, ema=True, auto_offload=True),
        m_resumed,
        _VectorTask(),
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        ema_model=ema_resumed,
    )

    for (k1, v1), (k2, v2) in zip(m_full.state_dict().items(), m_resumed.state_dict().items(), strict=True):
        assert k1 == k2
        assert torch.allclose(v1, v2, atol=1e-6, rtol=1e-6)
    for (k1, v1), (k2, v2) in zip(ema_full.state_dict().items(), ema_resumed.state_dict().items(), strict=True):
        assert k1 == k2
        assert torch.allclose(v1, v2, atol=1e-6, rtol=1e-6)


def test_standard_bidirectional_qqtools_kind_and_corrupt_restore_no_mutation(tmp_path):
    # All-Muon single-matrix model produces IDENTICAL param-group names to native AdamW!
    class _SingleMatrix(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))

        def forward(self, x):
            return (x @ self.w[:, :8].T).mean(dim=-1, keepdim=True)

    torch.manual_seed(1)
    m_hm = _SingleMatrix()
    opt_hm = HybridMuon([{"params": [m_hm.w], "use_muon": True}], lr=1e-3, weight_decay=0.0)
    mgr_hm = CheckpointManager(str(tmp_path / "hm"))
    hm_ckp = mgr_hm.save(RunningState(global_step=0), m_hm, _VectorTask(), optimizer=opt_hm)

    m_native = _SingleMatrix()
    opt_native = torch.optim.AdamW([{"params": [m_native.w], "lr": 1e-3, "weight_decay": 0.0}])
    mgr_native = CheckpointManager(str(tmp_path / "native"))
    native_ckp = mgr_native.save(RunningState(global_step=0), m_native, _VectorTask(), optimizer=opt_native)
    mgr = CheckpointManager(str(tmp_path / "load"))

    # Direction 1: HybridMuon checkpoint into native AdamW -> REJECT before mutating model weights.
    target_native = _SingleMatrix()
    orig_native_w = target_native.w.detach().clone()
    with pytest.raises(ValueError, match="qqtools_kind"):
        mgr.load(
            hm_ckp,
            torch.device("cpu"),
            target_native,
            _VectorTask(),
            optimizer=torch.optim.AdamW(target_native.parameters(), lr=1e-3),
        )
    assert torch.equal(target_native.w.detach(), orig_native_w)

    # Direction 2: Untagged native AdamW checkpoint into HybridMuon -> REJECT before mutating model weights.
    target_hm = _SingleMatrix()
    orig_hm_w = target_hm.w.detach().clone()
    with pytest.raises(ValueError, match="qqtools_kind"):
        mgr.load(
            native_ckp,
            torch.device("cpu"),
            target_hm,
            _VectorTask(),
            optimizer=HybridMuon([{"params": [target_hm.w], "use_muon": True}], lr=1e-3),
        )
    assert torch.equal(target_hm.w.detach(), orig_hm_w)

    # Direction 3: Missing optimizer_param_group_names_hash or mismatched role rejected before mutating model.
    payload = torch.load(hm_ckp, map_location="cpu")
    payload.pop("optimizer_param_group_names_hash")
    no_hash_path = tmp_path / "no_hash.pt"
    torch.save(payload, no_hash_path)
    with pytest.raises(ValueError, match="optimizer_param_group_names_hash"):
        mgr.load(
            str(no_hash_path),
            torch.device("cpu"),
            target_hm,
            _VectorTask(),
            optimizer=HybridMuon([{"params": [target_hm.w], "use_muon": True}], lr=1e-3),
        )
    assert torch.equal(target_hm.w.detach(), orig_hm_w)

    # Role mismatch (saved use_muon=True vs live use_muon=False).
    with pytest.raises(ValueError, match="use_muon mismatch"):
        mgr.load(
            hm_ckp,
            torch.device("cpu"),
            target_hm,
            _VectorTask(),
            optimizer=HybridMuon([{"params": [target_hm.w], "use_muon": False}], lr=1e-3),
        )
    assert torch.equal(target_hm.w.detach(), orig_hm_w)


def test_promoted_bf16_state_survives_checkpoint_disk_roundtrip(tmp_path):
    torch.manual_seed(7)
    model = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
    opt = HybridMuon([{"params": [model.weight], "use_muon": True}], lr=1e-3)
    model.weight.grad = torch.randn_like(model.weight)
    opt.step()

    exact_buf = opt.state[model.weight]["momentum_buffer"].clone() + 3.14159e-5
    opt.state[model.weight]["momentum_buffer"].copy_(exact_buf)

    mgr = CheckpointManager(str(tmp_path))
    ckp = mgr.save(RunningState(global_step=1), model, _VectorTask(), optimizer=opt)

    model2 = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
    opt2 = HybridMuon([{"params": [model2.weight], "use_muon": True}], lr=1e-3)
    mgr.load(ckp, torch.device("cpu"), model2, _VectorTask(), optimizer=opt2)
    assert opt2.state[model2.weight]["momentum_buffer"].dtype == torch.float32
    assert torch.equal(opt2.state[model2.weight]["momentum_buffer"], exact_buf)


def test_phased_runner_hybrid_switch_and_parent_hybrid_to_native_fork(tmp_path):
    torch.manual_seed(3)
    parent_args = qt.qDict(
        {
            "device": "cpu",
            "rank": 0,
            "ckp_file": None,
            "render_type": "plain",
            "runner": {"resume_mode": "resume", "checkpoint": {"regular_latest_only": False}},
            "optim": {
                "loss": "mse",
                "optimizer": "adamw",
                "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
                "scheduler": "",
                "ema_params": {"ema": False, "auto_offload": False},
                "phases": {
                    "warm": {"steps": 3, "scheduler": "constant"},
                    "muon": {
                        "steps": 2,
                        "optimizer": "hybrid_muon",
                        "optimizer_params": {"lr": 1e-2, "adamw_lr_scale": 0.5},
                        "scheduler": "constant",
                    },
                    "polish": {
                        "steps": 2,
                        "optimizer": "adamw",
                        "optimizer_params": {"lr": 5e-3},
                        "scheduler": "cosine",
                        "scheduler_params": {"eta_min": 1e-4},
                    },
                },
            },
        }
    )

    m_parent = _HybridModel()
    _run_train(
        tmp_path / "parent", parent_args, m_parent, _VectorTask(), max_steps=7, eval_interval=99, save_interval=2
    )

    ckp_step2 = sorted((tmp_path / "parent").glob("epoch*_step2.pt"))[0]
    ckp_step4 = sorted((tmp_path / "parent").glob("epoch*_step4.pt"))[0]
    saved_2 = torch.load(ckp_step2, map_location="cpu")
    assert "hybrid_layout_hash" in saved_2["optim_phase_state"]

    # Fork from hybrid parent at step 2 (inside 'warm', dormant future hybrid stage) into native-only child!
    native_child_args = copy.deepcopy(parent_args)
    native_child_args.ckp_file = str(ckp_step2)
    native_child_args.runner.resume_mode = "fork"
    native_child_args.optim.phases = qt.qDict(
        {
            "warm": {"steps": 2, "scheduler": "constant"},
            "cont": {"steps": 2, "scheduler": "cosine", "scheduler_params": {"eta_min": 1e-4}},
        }
    )
    # Dormant hybrid layout mismatch (exclude_fc1=True) must be rejected before loading weights!
    m_wrong_layout = _HybridModel(exclude_fc1=True)
    orig_w = m_wrong_layout.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="hybrid_layout_hash mismatch"):
        _run_train(
            tmp_path / "fork_bad",
            native_child_args,
            m_wrong_layout,
            _VectorTask(),
            max_steps=4,
            eval_interval=99,
            save_interval=2,
        )
    assert torch.equal(m_wrong_layout.fc1.weight.detach(), orig_w)

    # Matching model succeeds and emits only 4 native keys on child's next save!
    m_child = _HybridModel(exclude_fc1=False)
    _run_train(
        tmp_path / "fork_native",
        native_child_args,
        m_child,
        _VectorTask(),
        max_steps=4,
        eval_interval=99,
        save_interval=2,
    )
    child_ckp = sorted((tmp_path / "fork_native").glob("epoch*_step4.pt"))[0]
    child_ps = torch.load(child_ckp, map_location="cpu")["optim_phase_state"]
    assert "hybrid_layout_hash" not in child_ps

    # Resume parent cleanly from step 4 (mid-hybrid_muon, crossing hybrid_muon -> adamw at step 5) to step 7.
    resume_args = copy.deepcopy(parent_args)
    resume_args.ckp_file = str(ckp_step4)
    m_resume = _HybridModel()
    _run_train(
        tmp_path / "parent_resume", resume_args, m_resume, _VectorTask(), max_steps=7, eval_interval=99, save_interval=2
    )
    for (k1, v1), (k2, v2) in zip(m_parent.state_dict().items(), m_resume.state_dict().items(), strict=True):
        assert k1 == k2
        assert torch.allclose(v1, v2, atol=1e-6, rtol=1e-6)


def test_lazy_and_torch_free_root_imports_in_clean_interpreter():
    code = (
        "import sys, qqtools, qqtools.plugins.qConfigGen; "
        "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
        "assert 'qqtools.torch.optim' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_closing_review_regressions_restore_save_scheduler_and_oneshot_hooks(tmp_path):
    from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler

    # 1. Standard resume rejects optimizer_state_dict=None for HybridMuon before mutating weights.
    model = _HybridModel()
    opt = HybridMuon(
        [
            {"params": [model.fc1.weight], "use_muon": True, "decay_exempt": False, "weight_decay": 0.1},
            {
                "params": [model.fc1.bias, model.norm.weight, model.norm.bias, model.fc2.weight, model.fc2.bias],
                "use_muon": False,
                "decay_exempt": True,
                "weight_decay": 0.0,
            },
        ],
        lr=1e-2,
        weight_decay=0.1,
    )
    mgr = CheckpointManager(str(tmp_path / "ckp"))
    ckp_path = mgr.save(RunningState(global_step=2), model, _VectorTask(), optimizer=opt)

    none_opt_payload = torch.load(ckp_path, map_location="cpu")
    none_opt_payload["optimizer_state_dict"] = None
    none_opt_path = tmp_path / "none_opt.pt"
    torch.save(none_opt_payload, none_opt_path)
    target = _HybridModel()
    orig_w = target.fc1.weight.detach().clone()
    target_opt = HybridMuon(
        [
            {"params": [target.fc1.weight], "use_muon": True, "decay_exempt": False, "weight_decay": 0.1},
            {
                "params": [target.fc1.bias, target.norm.weight, target.norm.bias, target.fc2.weight, target.fc2.bias],
                "use_muon": False,
                "decay_exempt": True,
                "weight_decay": 0.0,
            },
        ],
        lr=1e-2,
        weight_decay=0.1,
    )
    with pytest.raises(ValueError, match="missing 'optimizer_state_dict'"):
        mgr.load(str(none_opt_path), torch.device("cpu"), target, _VectorTask(), optimizer=target_opt)
    assert torch.equal(target.fc1.weight.detach(), orig_w)

    # 2. Missing weight_decay in saved exempt group is rejected instead of inheriting constructor decay 0.1.
    missing_wd_payload = torch.load(ckp_path, map_location="cpu")
    missing_wd_payload["optimizer_state_dict"]["param_groups"][1].pop("weight_decay")
    missing_wd_path = tmp_path / "missing_wd.pt"
    torch.save(missing_wd_payload, missing_wd_path)
    with pytest.raises(ValueError, match="missing required HybridMuon option"):
        mgr.load(str(missing_wd_path), torch.device("cpu"), target, _VectorTask(), optimizer=target_opt)
    assert torch.equal(target.fc1.weight.detach(), orig_w)

    # 3. Save rejects orphan state key, missing decay_exempt, and foreign optimizer parameter.
    bad_orphan_opt = HybridMuon([{"params": [model.fc1.weight], "use_muon": True}], lr=1e-2)
    bad_orphan_opt.state[nn.Parameter(torch.randn(8, 8))] = {"momentum_buffer": torch.zeros(8, 8)}
    with pytest.raises(ValueError, match="orphan"):
        mgr.save(RunningState(global_step=1), model, _VectorTask(), optimizer=bad_orphan_opt)

    bad_role_opt = HybridMuon([{"params": [model.fc1.weight], "use_muon": True}], lr=1e-2)
    bad_role_opt.param_groups[0].pop("decay_exempt")
    with pytest.raises(ValueError, match="decay_exempt"):
        mgr.save(RunningState(global_step=1), model, _VectorTask(), optimizer=bad_role_opt)

    foreign_opt = HybridMuon([{"params": [nn.Parameter(torch.randn(8, 8))], "use_muon": True}], lr=1e-2)
    with pytest.raises(ValueError, match="not belonging to model"):
        mgr.save(RunningState(global_step=1), model, _VectorTask(), optimizer=foreign_opt)

    # 4. Scheduler restore rejects divergent qSafeExprLR base_lrs, mismatched warmup clock, and non-int StepLR last_epoch.
    expr_args = qt.qDict(
        {
            "optim": {
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 1e-2},
                "scheduler": "expr",
                "scheduler_params": {"expr": "1 / (1 + u)", "T_max": 10},
                "warmup_params": {"warmup_steps": 4, "warmup_factor": 0.1},
            }
        }
    )
    expr_sched = prepare_scheduler(expr_args, opt)
    expr_ckp = mgr.save(RunningState(global_step=0), model, _VectorTask(), optimizer=opt, scheduler=expr_sched)
    bad_expr = torch.load(expr_ckp, map_location="cpu")
    bad_expr["scheduler_state_dict"]["main"]["base_lrs"] = [0.008, 0.04]
    bad_expr["scheduler_state_dict"]["main"]["_last_lr"] = [0.008, 0.04]
    bad_expr_path = tmp_path / "bad_expr.pt"
    torch.save(bad_expr, bad_expr_path)
    target_expr_sched = prepare_scheduler(expr_args, target_opt)
    with pytest.raises(ValueError, match="base_lrs"):
        mgr.load(
            str(bad_expr_path),
            torch.device("cpu"),
            target,
            _VectorTask(),
            optimizer=target_opt,
            scheduler=target_expr_sched,
        )

    step_args = qt.qDict(
        {
            "optim": {
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 1e-2},
                "scheduler": "step",
                "scheduler_params": {"step_size": 2, "gamma": 0.5},
                "warmup_params": {"warmup_steps": 4, "warmup_factor": 0.1},
            }
        }
    )
    opt_step = HybridMuon(
        [
            {"params": [model.fc1.weight], "use_muon": True, "decay_exempt": False, "weight_decay": 0.1},
            {
                "params": [model.fc1.bias, model.norm.weight, model.norm.bias, model.fc2.weight, model.fc2.bias],
                "use_muon": False,
                "decay_exempt": True,
                "weight_decay": 0.0,
            },
        ],
        lr=1e-2,
        weight_decay=0.1,
    )
    target_opt_step = HybridMuon(
        [
            {"params": [target.fc1.weight], "use_muon": True, "decay_exempt": False, "weight_decay": 0.1},
            {
                "params": [target.fc1.bias, target.norm.weight, target.norm.bias, target.fc2.weight, target.fc2.bias],
                "use_muon": False,
                "decay_exempt": True,
                "weight_decay": 0.0,
            },
        ],
        lr=1e-2,
        weight_decay=0.1,
    )
    step_sched = prepare_scheduler(step_args, opt_step)
    step_ckp = mgr.save(RunningState(global_step=0), model, _VectorTask(), optimizer=opt_step, scheduler=step_sched)
    bad_warmup = torch.load(step_ckp, map_location="cpu")
    bad_warmup["scheduler_state_dict"]["current_step"] = 4  # contradicts warmup.last_epoch == 0
    bad_warmup_path = tmp_path / "bad_warmup.pt"
    torch.save(bad_warmup, bad_warmup_path)
    target_step_sched = prepare_scheduler(step_args, target_opt_step)
    with pytest.raises(ValueError, match="current_step"):
        mgr.load(
            str(bad_warmup_path),
            torch.device("cpu"),
            target,
            _VectorTask(),
            optimizer=target_opt_step,
            scheduler=target_step_sched,
        )

    bad_step_epoch = torch.load(step_ckp, map_location="cpu")
    bad_step_epoch["scheduler_state_dict"]["main"]["last_epoch"] = "bad"
    bad_step_path = tmp_path / "bad_step.pt"
    torch.save(bad_step_epoch, bad_step_path)
    with pytest.raises(ValueError, match="last_epoch"):
        mgr.load(
            str(bad_step_path),
            torch.device("cpu"),
            target,
            _VectorTask(),
            optimizer=target_opt_step,
            scheduler=target_step_sched,
        )

    # 5. One-shot iterators in no_muon()/no_decay() are consumed once across startup + construction.
    class _OneShotModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 12)
            self.fc2 = nn.Linear(12, 1)
            self._muon_iter = iter(["fc1.weight"])
            self._decay_iter = iter(["fc1.bias", "fc2.bias"])

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

        def no_muon(self):
            return self._muon_iter

        def no_decay(self):
            return self._decay_iter

    oneshot_m = _OneShotModel()
    logs: list[str] = []

    class _CapLogger:
        def info(self, msg, **kwargs):
            logs.append(str(msg))

        def debug(self, msg, **kwargs):
            pass

        def warning(self, msg, **kwargs):
            pass

        def error(self, msg, **kwargs):
            pass

    train_runner(
        oneshot_m,
        _VectorTask(),
        nn.MSELoss(),
        args=_std_args(),
        logger=_CapLogger(),
        save_dir=str(tmp_path / "oneshot_std"),
        distributed=False,
        run_mode="step",
        max_steps=1,
        eval_interval=99,
        save_interval=99,
        log_granularity=None,
        observation_plugins=(),
    )
    # fc1.weight stayed excluded from Muon (0 muon tensors) despite one-shot iterator!
    assert any("muon_coverage=0/" in line for line in logs)

    # Phased HybridMuon also emits routing summary and consumes one-shot hooks once.
    phased_logs: list[str] = []
    oneshot_phased = _OneShotModel()

    class _CapPhasedLogger(_CapLogger):
        def info(self, msg, **kwargs):
            phased_logs.append(str(msg))

    phased_args = qt.qDict(
        {
            "device": "cpu",
            "rank": 0,
            "ckp_file": None,
            "render_type": "plain",
            "runner": {"checkpoint": {"regular_latest_only": False}},
            "optim": {
                "loss": "mse",
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
                "scheduler": "",
                "ema_params": {"ema": False, "auto_offload": False},
                "phases": {"a": {"steps": 1, "scheduler": "constant"}},
            },
        }
    )
    train_runner(
        oneshot_phased,
        _VectorTask(),
        nn.MSELoss(),
        args=phased_args,
        logger=_CapPhasedLogger(),
        save_dir=str(tmp_path / "oneshot_phased"),
        distributed=False,
        run_mode="step",
        max_steps=1,
        eval_interval=99,
        save_interval=99,
        log_granularity=None,
        observation_plugins=(),
    )
    assert any("muon_coverage=0/" in line and "adamw_no_decay=2(" in line for line in phased_logs)


def test_closing_review_v2_scheduler_save_restore_and_tuple_guards(tmp_path):
    """Cover P1/P2 findings from closing review #2: clocks/LRs, pre-save parity, LambdaLR, tuple guard, guard membership."""
    from qqtools.plugins.qpipeline.entry_utils.optimizer import prepare_optimizer
    from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
        OptimPhaseController,
        ParamGroupLayout,
        compile_optim_phase_plan,
    )
    from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointPlugin, CheckpointPolicy
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_setup import StandardOptimRuntime

    def _make_model_and_opt(lr: float = 1e-2):
        m = _HybridModel()
        args = qt.qDict({"optim": {"optimizer": "hybrid_muon", "optimizer_params": {"lr": lr, "weight_decay": 0.05}}})
        return m, prepare_optimizer(args, m)

    mgr_step = CheckpointManager(str(tmp_path / "ckp_step"))
    mgr_plat = CheckpointManager(str(tmp_path / "ckp_plat"))
    mgr_dis = CheckpointManager(str(tmp_path / "ckp_dis"))
    mgr_nat = CheckpointManager(str(tmp_path / "ckp_nat"))
    mgr = CheckpointManager(str(tmp_path / "ckp_misc"))

    # 1. Standard restore rejects StepLR clock drift (last_epoch=2 at global_step=1) before mutating model.
    m_step, opt_step = _make_model_and_opt()
    step_args = qt.qDict(
        {
            "optim": {
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 1e-2},
                "scheduler": "step",
                "scheduler_params": {"step_size": 2, "gamma": 0.5},
            }
        }
    )
    sched_step = prepare_scheduler(step_args, opt_step)
    loss = m_step(torch.randn(4, 8)).pow(2).mean()
    loss.backward()
    opt_step.step()
    sched_step.step_after_optimizer_update()
    step_ckp = mgr_step.save(
        RunningState(global_step=1), m_step, _VectorTask(), optimizer=opt_step, scheduler=sched_step
    )

    bad_clock = torch.load(step_ckp, map_location="cpu")
    bad_clock["scheduler_state_dict"]["main"]["last_epoch"] = 2
    bad_clock_path = tmp_path / "bad_clock.pt"
    torch.save(bad_clock, bad_clock_path)
    tgt_m, tgt_opt = _make_model_and_opt()
    tgt_sched = prepare_scheduler(step_args, tgt_opt)
    w_before = tgt_m.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="disagrees with completed global_step"):
        mgr.load(str(bad_clock_path), torch.device("cpu"), tgt_m, _VectorTask(), optimizer=tgt_opt, scheduler=tgt_sched)
    assert torch.equal(tgt_m.fc1.weight.detach(), w_before)

    # 2. Standard restore rejects Plateau and disabled-scheduler master LR tampering before mutating model.
    m_plat, opt_plat = _make_model_and_opt()
    plat_args = qt.qDict(
        {
            "optim": {
                "optimizer": "hybrid_muon",
                "optimizer_params": {"lr": 1e-2},
                "scheduler": "plateau",
                "scheduler_params": {"factor": 0.5, "patience": 1},
            }
        }
    )
    sched_plat = prepare_scheduler(plat_args, opt_plat)
    sched_plat.step_main(1.0)
    plat_ckp = mgr_plat.save(
        RunningState(global_step=1), m_plat, _VectorTask(), optimizer=opt_plat, scheduler=sched_plat
    )
    bad_plat = torch.load(plat_ckp, map_location="cpu")
    for g in bad_plat["optimizer_state_dict"]["param_groups"]:
        g["lr"] = 2.0
    bad_plat_path = tmp_path / "bad_plat.pt"
    torch.save(bad_plat, bad_plat_path)
    tgt_m2, tgt_opt2 = _make_model_and_opt()
    tgt_plat = prepare_scheduler(plat_args, tgt_opt2)
    w_before2 = tgt_m2.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="disagrees with saved master lr"):
        mgr.load(str(bad_plat_path), torch.device("cpu"), tgt_m2, _VectorTask(), optimizer=tgt_opt2, scheduler=tgt_plat)
    assert torch.equal(tgt_m2.fc1.weight.detach(), w_before2)

    m_dis, opt_dis = _make_model_and_opt()
    dis_args = qt.qDict({"optim": {"optimizer": "hybrid_muon", "optimizer_params": {"lr": 1e-2}, "scheduler": ""}})
    sched_dis = prepare_scheduler(dis_args, opt_dis)
    dis_ckp = mgr_dis.save(RunningState(global_step=1), m_dis, _VectorTask(), optimizer=opt_dis, scheduler=sched_dis)
    bad_dis = torch.load(dis_ckp, map_location="cpu")
    for g in bad_dis["optimizer_state_dict"]["param_groups"]:
        g["lr"] = 2.0
    bad_dis_path = tmp_path / "bad_dis.pt"
    torch.save(bad_dis, bad_dis_path)
    tgt_m3, tgt_opt3 = _make_model_and_opt()
    tgt_dis = prepare_scheduler(dis_args, tgt_opt3)
    w_before3 = tgt_m3.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="disagrees with initial lr"):
        mgr.load(str(bad_dis_path), torch.device("cpu"), tgt_m3, _VectorTask(), optimizer=tgt_opt3, scheduler=tgt_dis)
    assert torch.equal(tgt_m3.fc1.weight.detach(), w_before3)

    # 3. Scheduler-family mismatch (StepLR checkpoint -> configured LambdaLR) rejects BEFORE mutating model.
    with pytest.warns(FutureWarning, match="deprecated"):
        lambda_args = qt.qDict(
            {
                "optim": {
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-2},
                    "scheduler": "lambda",
                    "scheduler_params": {"lr_lambda": lambda epoch: 0.5**epoch},
                }
            }
        )
        tgt_m_lam, tgt_opt_lam = _make_model_and_opt()
        tgt_lam = prepare_scheduler(lambda_args, tgt_opt_lam)
    w_before_lam = tgt_m_lam.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="lr_lambdas"):
        mgr.load(str(step_ckp), torch.device("cpu"), tgt_m_lam, _VectorTask(), optimizer=tgt_opt_lam, scheduler=tgt_lam)
    assert torch.equal(tgt_m_lam.fc1.weight.detach(), w_before_lam)

    # Native AdamW StepLR -> LambdaLR also fails before mutating weights.
    m_nat_src = _HybridModel()
    opt_nat_src = torch.optim.AdamW(m_nat_src.parameters(), lr=1e-2)
    sched_nat_step = prepare_scheduler(step_args, opt_nat_src)
    nat_step_ckp = mgr_nat.save(
        RunningState(global_step=0), m_nat_src, _VectorTask(), optimizer=opt_nat_src, scheduler=sched_nat_step
    )
    m_nat_tgt = _HybridModel()
    opt_nat_tgt = torch.optim.AdamW(m_nat_tgt.parameters(), lr=1e-2)
    with pytest.warns(FutureWarning, match="deprecated"):
        sched_nat_lam = prepare_scheduler(lambda_args, opt_nat_tgt)
    w_nat_before = m_nat_tgt.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="lr_lambdas"):
        mgr.load(
            str(nat_step_ckp),
            torch.device("cpu"),
            m_nat_tgt,
            _VectorTask(),
            optimizer=opt_nat_tgt,
            scheduler=sched_nat_lam,
        )
    assert torch.equal(m_nat_tgt.fc1.weight.detach(), w_nat_before)

    # 4. Native AdamW restore rejects HybridMuon checkpoint even when param_groups is converted to a tuple.
    tuple_payload = torch.load(dis_ckp, map_location="cpu")
    tuple_payload["optimizer_state_dict"]["param_groups"] = tuple(tuple_payload["optimizer_state_dict"]["param_groups"])
    tuple_payload.pop("optimizer_param_group_names_hash", None)
    tuple_path = tmp_path / "tuple_hybrid.pt"
    torch.save(tuple_payload, tuple_path)
    m_nat_tuple = _HybridModel()
    opt_nat_tuple = torch.optim.AdamW(
        [
            {"params": [m_nat_tuple.fc1.weight]},
            {
                "params": [
                    m_nat_tuple.fc1.bias,
                    m_nat_tuple.norm.weight,
                    m_nat_tuple.norm.bias,
                    m_nat_tuple.fc2.weight,
                    m_nat_tuple.fc2.bias,
                ]
            },
        ],
        lr=1e-2,
    )
    w_tuple_before = m_nat_tuple.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="qqtools_kind"):
        mgr.load(str(tuple_path), torch.device("cpu"), m_nat_tuple, _VectorTask(), optimizer=opt_nat_tuple)
    assert torch.equal(m_nat_tuple.fc1.weight.detach(), w_tuple_before)

    # 5. Pre-save validation rejects state[p]=None, mutated decay_exempt, bad scheduler base_lrs,
    #    non-empty step-0 phased state, and foreign params in CheckpointPlugin._guard_save_nan.
    m_bad, opt_bad = _make_model_and_opt()
    opt_bad.state[m_bad.fc1.weight] = None  # type: ignore[assignment]
    with pytest.raises(ValueError, match="mapping"):
        mgr.save(RunningState(global_step=0), m_bad, _VectorTask(), optimizer=opt_bad)

    m_role, opt_role = _make_model_and_opt()
    opt_role.param_groups[0]["decay_exempt"] = not opt_role.param_groups[0]["decay_exempt"]
    with pytest.raises(ValueError, match="role mismatch"):
        mgr.save(RunningState(global_step=0), m_role, _VectorTask(), optimizer=opt_role)

    m_base, opt_base = _make_model_and_opt()
    sched_base = prepare_scheduler(step_args, opt_base)
    sched_base.main_scheduler.base_lrs = [0.99] * len(opt_base.param_groups)
    with pytest.raises(ValueError, match="base_lrs"):
        mgr.save(RunningState(global_step=0), m_base, _VectorTask(), optimizer=opt_base, scheduler=sched_base)

    # Non-empty phased optimizer state at completed_steps == 0 rejected before save.
    m_phased = _HybridModel()
    plan = compile_optim_phase_plan(
        {
            "optimizer": "hybrid_muon",
            "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
            "phases": {"p0": {"steps": 2, "scheduler": "constant"}},
        },
        effective_budget=2,
    )
    layout = ParamGroupLayout.from_model(m_phased, include_hybrid=True)
    controller = OptimPhaseController.from_fresh(plan, layout)
    controller.optimizer.state[m_phased.fc1.weight] = {"momentum_buffer": torch.zeros_like(m_phased.fc1.weight)}
    with pytest.raises(RuntimeError, match="empty optimizer state"):
        controller.phase_state_dict()

    # CheckpointPlugin._guard_save_nan rejects foreign optimizer parameters before gather/persistence.
    m_guard, opt_guard = _make_model_and_opt()
    runtime = StandardOptimRuntime(opt_guard, None)
    plugin = CheckpointPlugin.from_runtime(
        optim_runtime=runtime,
        checkpoint_manager=mgr,
        model=m_guard,
        task=_VectorTask(),
        state=RunningState(global_step=0),
        policy=CheckpointPolicy(
            save_interval=1,
            restore_path=None,
            completion_save=False,
            keep_only_latest_regular=False,
        ),
        optimizer=opt_guard,
    )
    opt_guard.param_groups[0]["params"][0] = nn.Parameter(torch.randn_like(m_guard.fc1.weight))
    with pytest.raises(RuntimeError, match="not belonging to model"):
        plugin._guard_save_nan(0.5)


def test_closing_review_v3_recovery_clocks_binding_expectations_and_schedulers(tmp_path):
    """Cover P1/P2 findings from closing review #3 with unchanged-weight and parity assertions."""
    from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
        OptimPhaseController,
        ParamGroupLayout,
        compile_optim_phase_plan,
    )
    from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler, qWarmupScheduler
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import (
        CheckpointManager,
        CheckpointPlugin,
        CheckpointPolicy,
    )
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_setup import StandardOptimRuntime

    mgr = CheckpointManager(str(tmp_path))

    def _make_model_and_opt(wd: float = 0.01):
        m = _HybridModel()
        args = qt.qDict({"optim": {"optimizer": "hybrid_muon", "optimizer_params": {"lr": 1e-2, "weight_decay": wd}}})
        return m, prepare_optimizer(args, m)

    # P1 #1a: LambdaLR with invalid lr_lambdas=[42] is rejected before model or optimizer mutation.
    m_lam, opt_lam = _make_model_and_opt()
    lam_sched = qWarmupScheduler(
        opt_lam, 0, 1.0, torch.optim.lr_scheduler.LambdaLR(opt_lam, lr_lambda=lambda e: 0.9**e)
    )
    loss = (m_lam(torch.randn(4, 8)) ** 2).mean()
    loss.backward()
    opt_lam.step()
    lam_sched.step_after_optimizer_update()
    lam_ckp = mgr.save(RunningState(global_step=1), m_lam, _VectorTask(), optimizer=opt_lam, scheduler=lam_sched)

    bad_lam = torch.load(lam_ckp, map_location="cpu")
    bad_lam["scheduler_state_dict"]["main"]["lr_lambdas"] = [42] * len(opt_lam.param_groups)
    bad_lam_path = tmp_path / "bad_lambda_elem.pt"
    torch.save(bad_lam, bad_lam_path)
    m_tgt, opt_tgt = _make_model_and_opt()
    tgt_lam = qWarmupScheduler(opt_tgt, 0, 1.0, torch.optim.lr_scheduler.LambdaLR(opt_tgt, lr_lambda=lambda e: 0.9**e))
    w_before = m_tgt.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="lr_lambdas"):
        mgr.load(str(bad_lam_path), torch.device("cpu"), m_tgt, _VectorTask(), optimizer=opt_tgt, scheduler=tgt_lam)
    assert torch.equal(m_tgt.fc1.weight.detach(), w_before)
    assert len(opt_tgt.state) == 0

    # P1 #1b: Saved group initial_lr=None is rejected before model or optimizer mutation.
    bad_init = torch.load(lam_ckp, map_location="cpu")
    bad_init["optimizer_state_dict"]["param_groups"][0]["initial_lr"] = None
    bad_init_path = tmp_path / "bad_init_none.pt"
    torch.save(bad_init, bad_init_path)
    with pytest.raises(ValueError, match="initial_lr"):
        mgr.load(str(bad_init_path), torch.device("cpu"), m_tgt, _VectorTask(), optimizer=opt_tgt, scheduler=tgt_lam)
    assert torch.equal(m_tgt.fc1.weight.detach(), w_before)
    assert len(opt_tgt.state) == 0

    # P1 #1c: Model shape mismatch on second parameter is rejected before copying the first parameter.
    bad_shape = torch.load(lam_ckp, map_location="cpu")
    bad_shape["model_state_dict"]["fc1.bias"] = torch.zeros(999)
    bad_shape_path = tmp_path / "bad_model_shape.pt"
    torch.save(bad_shape, bad_shape_path)
    with pytest.raises(ValueError, match="shape mismatch"):
        mgr.load(str(bad_shape_path), torch.device("cpu"), m_tgt, _VectorTask(), optimizer=opt_tgt, scheduler=tgt_lam)
    assert torch.equal(m_tgt.fc1.weight.detach(), w_before)
    assert len(opt_tgt.state) == 0

    # P1 #2: Missing state.global_step rejected even when top-level global_step exists; step-0 non-empty state rejected.
    missing_nested_step = torch.load(lam_ckp, map_location="cpu")
    missing_nested_step["state"].pop("global_step")
    missing_nested_path = tmp_path / "missing_nested_step.pt"
    torch.save(missing_nested_step, missing_nested_path)
    with pytest.raises(ValueError, match="state.global_step"):
        mgr.load(
            str(missing_nested_path), torch.device("cpu"), m_tgt, _VectorTask(), optimizer=opt_tgt, scheduler=tgt_lam
        )
    assert torch.equal(m_tgt.fc1.weight.detach(), w_before)

    with pytest.raises(ValueError, match="empty optimizer state"):
        mgr.save(RunningState(global_step=0), m_lam, _VectorTask(), optimizer=opt_lam)

    step0_populated = torch.load(lam_ckp, map_location="cpu")
    step0_populated["global_step"] = 0
    step0_populated["state"]["global_step"] = 0
    step0_populated["scheduler_state_dict"] = None
    step0_path = tmp_path / "step0_populated.pt"
    torch.save(step0_populated, step0_path)
    with pytest.raises(ValueError, match="empty optimizer state"):
        mgr.load(str(step0_path), torch.device("cpu"), m_tgt, _VectorTask(), optimizer=opt_tgt)

    # P1 #3: Phased checkpoint guard rejects replaced model weight even with identical shape and name.
    m_phased = _HybridModel()
    plan = compile_optim_phase_plan(
        {
            "optimizer": "hybrid_muon",
            "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
            "phases": {"p0": {"steps": 4, "scheduler": "constant"}},
        },
        effective_budget=4,
    )
    layout = ParamGroupLayout.from_model(m_phased, include_hybrid=True)
    ctrl = OptimPhaseController.from_fresh(plan, layout)
    (m_phased(torch.randn(4, 8)) ** 2).mean().backward()
    ctrl.step()
    ctrl.after_update()
    m_phased.fc1.weight = nn.Parameter(m_phased.fc1.weight.detach().clone())
    phased_plugin = CheckpointPlugin.from_runtime(
        optim_runtime=ctrl,
        checkpoint_manager=mgr,
        model=m_phased,
        task=_VectorTask(),
        state=RunningState(global_step=1),
        policy=CheckpointPolicy(
            save_interval=1, restore_path=None, completion_save=False, keep_only_latest_regular=False
        ),
    )
    with pytest.raises(RuntimeError, match="no longer matches current model"):
        phased_plugin._guard_save_nan(0.5)
    with pytest.raises(ValueError, match="not belonging to model"):
        mgr.save(
            RunningState(global_step=1),
            m_phased,
            _VectorTask(),
            optimizer=ctrl.optimizer,
            optim_phase_state=ctrl.phase_state_dict(),
        )

    # P1 #4: Standard runtime-backed pre-save rejects mutated weight_decay and reversed in-group param order.
    m_drift, opt_drift = _make_model_and_opt(wd=0.01)
    rt_drift = StandardOptimRuntime(opt_drift, None, model=m_drift)
    plug_drift = CheckpointPlugin.from_runtime(
        optim_runtime=rt_drift,
        checkpoint_manager=mgr,
        model=m_drift,
        task=_VectorTask(),
        state=RunningState(global_step=0),
        policy=CheckpointPolicy(
            save_interval=1, restore_path=None, completion_save=False, keep_only_latest_regular=False
        ),
    )
    opt_drift.param_groups[0]["weight_decay"] = 0.5
    with pytest.raises(RuntimeError, match="weight_decay drifted"):
        plug_drift._guard_save_nan(0.5)
    opt_drift.param_groups[0]["weight_decay"] = 0.01
    aux_idx = next(i for i, g in enumerate(opt_drift.param_groups) if len(g["params"]) >= 2)
    opt_drift.param_groups[aux_idx]["params"].reverse()
    with pytest.raises(RuntimeError, match="drifted from construction"):
        plug_drift._guard_save_nan(0.5)

    # P2 #6: StandardOptimRuntime rejects divergent master LRs at binding and before step().
    m_div, opt_div = _make_model_and_opt()
    div_sched = qWarmupScheduler(
        opt_div,
        0,
        1.0,
        torch.optim.lr_scheduler.LambdaLR(
            opt_div,
            lr_lambda=[
                lambda e, idx=i: (0.5 if idx == 0 else 1.0) ** (e + 1) for i in range(len(opt_div.param_groups))
            ],
        ),
    )
    with pytest.raises(ValueError, match="single shared master lr"):
        StandardOptimRuntime(opt_div, div_sched, model=m_div)

    m_div2, opt_div2 = _make_model_and_opt()
    div_sched2 = qWarmupScheduler(
        opt_div2,
        0,
        1.0,
        torch.optim.lr_scheduler.LambdaLR(
            opt_div2,
            lr_lambda=[
                lambda e, idx=i: 1.0 if e == 0 else (0.5 if idx == 0 else 1.0)
                for i in range(len(opt_div2.param_groups))
            ],
        ),
    )
    rt_div2 = StandardOptimRuntime(opt_div2, div_sched2, model=m_div2)
    (m_div2(torch.randn(4, 8)) ** 2).mean().backward()
    rt_div2.step()
    rt_div2.after_update()  # Diverges group LRs at epoch=1.
    rt_div2.zero_grad()
    (m_div2(torch.randn(4, 8)) ** 2).mean().backward()
    with pytest.raises(ValueError, match="single shared master lr"):
        rt_div2.step()

    # P2 #7a: Valid LambdaLR(0.5 ** (e + 1)) with warmup_steps=2 saves and restores cleanly at warmup completion.
    m_wlam, opt_wlam = _make_model_and_opt()
    wlam_sched = qWarmupScheduler(
        opt_wlam, 2, 0.1, torch.optim.lr_scheduler.LambdaLR(opt_wlam, lr_lambda=lambda e: 0.5 ** (e + 1))
    )
    for step_idx in range(1, 3):
        opt_wlam.zero_grad()
        (m_wlam(torch.randn(4, 8)) ** 2).mean().backward()
        opt_wlam.step()
        wlam_sched.step_after_optimizer_update()
    wlam_ckp = mgr.save(RunningState(global_step=2), m_wlam, _VectorTask(), optimizer=opt_wlam, scheduler=wlam_sched)
    m_wlam_r, opt_wlam_r = _make_model_and_opt()
    wlam_sched_r = qWarmupScheduler(
        opt_wlam_r, 2, 0.1, torch.optim.lr_scheduler.LambdaLR(opt_wlam_r, lr_lambda=lambda e: 0.5 ** (e + 1))
    )
    mgr.load(str(wlam_ckp), torch.device("cpu"), m_wlam_r, _VectorTask(), optimizer=opt_wlam_r, scheduler=wlam_sched_r)
    assert math.isclose(opt_wlam_r.param_groups[0]["lr"], 0.005, rel_tol=1e-9)

    # P2 #8: Native AdamW leaf inside a mixed phased plan rejects missing exp_avg in phase_state_dict().
    m_mix = _HybridModel()
    mix_plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
            "phases": {
                "p0": {"steps": 2, "scheduler": "constant"},
                "p1": {
                    "steps": 2,
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
                    "scheduler": "constant",
                },
            },
        },
        effective_budget=4,
    )
    mix_layout = ParamGroupLayout.from_model(m_mix, include_hybrid=True)
    mix_ctrl = OptimPhaseController.from_fresh(mix_plan, mix_layout)
    (m_mix(torch.randn(4, 8)) ** 2).mean().backward()
    mix_ctrl.step()
    mix_ctrl.after_update()
    mix_ctrl.optimizer.state[m_mix.fc1.weight].pop("exp_avg")
    with pytest.raises(RuntimeError, match="exp_avg"):
        mix_ctrl.phase_state_dict()


def test_torch_and_optim_package_exports_are_lazy():
    """Importing NonFiniteGradientError from qqtools.torch.optim does not eagerly load torch or hybrid_muon."""
    import os

    src_dir = str(Path(__file__).resolve().parents[4] / "src")
    code = (
        "import sys; "
        "from qqtools.torch.optim import NonFiniteGradientError; "
        "assert issubclass(NonFiniteGradientError, FloatingPointError); "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'qqtools.torch.qdataset' not in sys.modules, 'qdataset eagerly imported'; "
        "assert 'qqtools.torch.optim.hybrid_muon' not in sys.modules, 'hybrid_muon eagerly imported'; "
        "import qqtools.torch as qt_torch, qqtools.torch.optim as qt_optim; "
        "assert 'HybridMuon' in dir(qt_optim) and 'NonFiniteGradientError' in dir(qt_optim); "
        "assert 'qSubView' in dir(qt_torch); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": src_dir},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_closing_review_v4_targeted_recovery_scheduler_and_step_guards(tmp_path):
    """Regression coverage for all 9 targeted fixes from closing review #4."""
    from torch.optim.lr_scheduler import ChainedScheduler, ConstantLR, LinearLR, ReduceLROnPlateau, SequentialLR, StepLR

    from qqtools.plugins.qpipeline.entry_utils.phased_optim import (
        OptimPhaseController,
        ParamGroupLayout,
        compile_optim_phase_plan,
    )
    from qqtools.plugins.qpipeline.entry_utils.scheduler import qWarmupScheduler
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import (
        CheckpointManager,
        CheckpointPlugin,
        CheckpointPolicy,
    )
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_setup import StandardOptimRuntime

    mgr = CheckpointManager(str(tmp_path / "ckp"))

    def _make_model_and_opt(wd: float = 0.01):
        m = _HybridModel()
        args = qt.qDict({"optim": {"optimizer": "hybrid_muon", "optimizer_params": {"lr": 1e-2, "weight_decay": wd}}})
        return m, prepare_optimizer(args, m)

    # P1 #1: Invalid Plateau threshold_mode='bad' / cooldown=-1 rejected before model or optimizer mutation.
    m_plat, opt_plat = _make_model_and_opt()
    plat_sched = qWarmupScheduler(opt_plat, 0, 1.0, ReduceLROnPlateau(opt_plat, mode="min", patience=1))
    (m_plat(torch.randn(4, 8)) ** 2).mean().backward()
    opt_plat.step()
    plat_sched.step_main(1.0)
    plat_ckp = mgr.save(RunningState(global_step=1), m_plat, _VectorTask(), optimizer=opt_plat, scheduler=plat_sched)
    for field, bad_val in (("threshold_mode", "bad"), ("cooldown", -1)):
        bad_plat = torch.load(plat_ckp, map_location="cpu")
        bad_plat["scheduler_state_dict"]["main"][field] = bad_val
        bad_path = tmp_path / f"bad_plat_{field}.pt"
        torch.save(bad_plat, bad_path)
        m_tgt, opt_tgt = _make_model_and_opt()
        tgt_plat = qWarmupScheduler(opt_tgt, 0, 1.0, ReduceLROnPlateau(opt_tgt, mode="min", patience=1))
        w_before = m_tgt.fc1.weight.detach().clone()
        with pytest.raises(ValueError, match=field):
            mgr.load(str(bad_path), torch.device("cpu"), m_tgt, _VectorTask(), optimizer=opt_tgt, scheduler=tgt_plat)
        assert torch.equal(m_tgt.fc1.weight.detach(), w_before)
        assert len(opt_tgt.state) == 0

    # P1 #1b: Plateau cooldown_counter > cooldown and warmup _step_count=None rejected before mutation.
    bad_cd = torch.load(plat_ckp, map_location="cpu")
    bad_cd["scheduler_state_dict"]["main"]["cooldown_counter"] = 5
    bad_cd_path = tmp_path / "bad_plat_cooldown_counter.pt"
    torch.save(bad_cd, bad_cd_path)
    m_cd, opt_cd = _make_model_and_opt()
    sched_cd = qWarmupScheduler(opt_cd, 0, 1.0, ReduceLROnPlateau(opt_cd, mode="min", patience=1))
    w_cd_before = m_cd.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="cooldown_counter"):
        mgr.load(str(bad_cd_path), torch.device("cpu"), m_cd, _VectorTask(), optimizer=opt_cd, scheduler=sched_cd)
    assert torch.equal(m_cd.fc1.weight.detach(), w_cd_before)
    assert len(opt_cd.state) == 0

    m_wstep, opt_wstep = _make_model_and_opt()
    sched_wstep = qWarmupScheduler(opt_wstep, 2, 0.1, StepLR(opt_wstep, step_size=2, gamma=0.5))
    (m_wstep(torch.randn(4, 8)) ** 2).mean().backward()
    opt_wstep.step()
    sched_wstep.step_after_optimizer_update()
    wstep_mgr = CheckpointManager(str(tmp_path / "wstep_ckp"))
    wstep_ckp = wstep_mgr.save(
        RunningState(global_step=1), m_wstep, _VectorTask(), optimizer=opt_wstep, scheduler=sched_wstep
    )
    bad_wstep = torch.load(wstep_ckp, map_location="cpu")
    bad_wstep["scheduler_state_dict"]["warmup"]["_step_count"] = None
    bad_wstep_path = tmp_path / "bad_warmup_step_count.pt"
    torch.save(bad_wstep, bad_wstep_path)
    m_wstep_t, opt_wstep_t = _make_model_and_opt()
    sched_wstep_t = qWarmupScheduler(opt_wstep_t, 2, 0.1, StepLR(opt_wstep_t, step_size=2, gamma=0.5))
    w_ws_before = m_wstep_t.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="_step_count"):
        mgr.load(
            str(bad_wstep_path),
            torch.device("cpu"),
            m_wstep_t,
            _VectorTask(),
            optimizer=opt_wstep_t,
            scheduler=sched_wstep_t,
        )
    assert torch.equal(m_wstep_t.fc1.weight.detach(), w_ws_before)
    assert len(opt_wstep_t.state) == 0

    # P2 #5 (v5): Missing batch_idx_in_epoch in standard HybridMuon checkpoint rejected before mutating weights.
    missing_cur = torch.load(plat_ckp, map_location="cpu")
    missing_cur["state"].pop("batch_idx_in_epoch")
    missing_cur_path = tmp_path / "missing_batch_idx.pt"
    torch.save(missing_cur, missing_cur_path)
    m_mc, opt_mc = _make_model_and_opt()
    sched_mc = qWarmupScheduler(opt_mc, 0, 1.0, ReduceLROnPlateau(opt_mc, mode="min", patience=1))
    w_mc_before = m_mc.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="state.batch_idx_in_epoch"):
        mgr.load(str(missing_cur_path), torch.device("cpu"), m_mc, _VectorTask(), optimizer=opt_mc, scheduler=sched_mc)
    assert torch.equal(m_mc.fc1.weight.detach(), w_mc_before)

    # P1 #4 (v5): Flipping target optimizer's construction role before restore fails BEFORE mutating weights.
    m_flip, opt_flip = _make_model_and_opt()
    sched_flip = qWarmupScheduler(opt_flip, 0, 1.0, ReduceLROnPlateau(opt_flip, mode="min", patience=1))
    opt_flip.param_groups[0]["use_muon"] = False
    w_flip_before = m_flip.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="role mismatch"):
        mgr.load(str(plat_ckp), torch.device("cpu"), m_flip, _VectorTask(), optimizer=opt_flip, scheduler=sched_flip)
    assert torch.equal(m_flip.fc1.weight.detach(), w_flip_before)

    # P1 #2: Standard resume rejects out-of-range batch_idx_in_epoch before overwriting model weights.
    m_cur = _HybridModel()
    log_dir = tmp_path / "cursor_run"
    _run_train(
        log_dir,
        _std_args(),
        m_cur,
        _VectorTask(num_samples=8),
        max_steps=1,
        eval_interval=100,
        save_interval=1,
    )
    saved_ckp = sorted(log_dir.glob("epoch*_step1.pt"))[0]
    bad_cur = torch.load(saved_ckp, map_location="cpu")
    bad_cur["state"]["batch_idx_in_epoch"] = 3  # exceeds len(train_loader) == 2
    bad_cur_path = log_dir / "bad_cursor.pt"
    torch.save(bad_cur, bad_cur_path)
    m_cur_tgt = _HybridModel()
    w_cur_before = m_cur_tgt.fc1.weight.detach().clone()
    with pytest.raises(ValueError, match="batch_idx_in_epoch"):
        _run_train(
            log_dir,
            _std_args(ckp_file=bad_cur_path),
            m_cur_tgt,
            _VectorTask(num_samples=8),
            max_steps=2,
            eval_interval=100,
            save_interval=1,
        )
    assert torch.equal(m_cur_tgt.fc1.weight.detach(), w_cur_before)

    # P1 #3: Phased native AdamW leaf rejects NaN exp_avg_sq on both save and restore.
    m_mix = _HybridModel()
    mix_plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
            "phases": {
                "p0": {"steps": 2, "scheduler": "constant"},
                "p1": {
                    "steps": 2,
                    "optimizer": "hybrid_muon",
                    "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
                    "scheduler": "constant",
                },
            },
        },
        effective_budget=4,
    )
    mix_layout = ParamGroupLayout.from_model(m_mix, include_hybrid=True)
    mix_ctrl = OptimPhaseController.from_fresh(mix_plan, mix_layout)
    (m_mix(torch.randn(4, 8)) ** 2).mean().backward()
    mix_ctrl.step()
    mix_ctrl.after_update()
    valid_phase_state = mix_ctrl.phase_state_dict()
    corrupt_opt_state = copy.deepcopy(mix_ctrl.optimizer.state_dict())
    corrupt_opt_state["state"][0]["exp_avg_sq"].fill_(float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        OptimPhaseController.from_checkpoint(
            mix_plan,
            mix_layout,
            optimizer_state=corrupt_opt_state,
            phase_state=valid_phase_state,
            global_step=1,
        )
    mix_ctrl.optimizer.state[m_mix.fc1.weight]["exp_avg_sq"].fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite"):
        mix_ctrl.phase_state_dict()
    # Direct CheckpointManager.save with phased state also rejects corrupted native AdamW moments.
    with pytest.raises(ValueError, match="Non-finite"):
        mgr.save(
            RunningState(global_step=1),
            m_mix,
            _VectorTask(),
            optimizer=mix_ctrl.optimizer,
            optim_phase_state=valid_phase_state,
        )

    # P1 #1 (v5): Native phased checkpoints preserve Complex64 AdamW and Sparse Embedding SGD compatibility.
    class _ComplexModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4, dtype=torch.complex64))

    m_cplx = _ComplexModel()
    cplx_plan = compile_optim_phase_plan(
        {
            "optimizer": "adamw",
            "optimizer_params": {"lr": 1e-2, "weight_decay": 0.01},
            "phases": {"p0": {"steps": 4, "scheduler": "constant"}},
        },
        effective_budget=4,
    )
    cplx_layout = ParamGroupLayout.from_model(m_cplx)
    cplx_ctrl = OptimPhaseController.from_fresh(cplx_plan, cplx_layout)
    m_cplx.w.grad = torch.randn_like(m_cplx.w)
    cplx_ctrl.step()
    cplx_ctrl.after_update()
    cplx_ps = cplx_ctrl.phase_state_dict()
    cplx_restored = OptimPhaseController.from_checkpoint(
        cplx_plan,
        cplx_layout,
        optimizer_state=cplx_ctrl.optimizer.state_dict(),
        phase_state=cplx_ps,
        global_step=1,
    )
    assert cplx_restored.completed_steps == 1

    class _SparseEmbModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 4, sparse=True)

    m_sp = _SparseEmbModel()
    sp_plan = compile_optim_phase_plan(
        {
            "optimizer": "sgd",
            "optimizer_params": {"lr": 1e-2, "momentum": 0.9},
            "phases": {"p0": {"steps": 4, "scheduler": "constant"}},
        },
        effective_budget=4,
    )
    sp_layout = ParamGroupLayout.from_model(m_sp)
    sp_ctrl = OptimPhaseController.from_fresh(sp_plan, sp_layout)
    m_sp.emb(torch.tensor([1, 3])).sum().backward()
    sp_ctrl.step()
    sp_ctrl.after_update()
    sp_ps = sp_ctrl.phase_state_dict()
    sp_restored = OptimPhaseController.from_checkpoint(
        sp_plan,
        sp_layout,
        optimizer_state=sp_ctrl.optimizer.state_dict(),
        phase_state=sp_ps,
        global_step=1,
    )
    assert sp_restored.completed_steps == 1

    # P2 #6: Direct CheckpointManager.save rejects group initial_lr=None.
    m_init, opt_init = _make_model_and_opt()
    opt_init.param_groups[0]["initial_lr"] = None
    with pytest.raises(ValueError, match="initial_lr"):
        mgr.save(RunningState(global_step=0), m_init, _VectorTask(), optimizer=opt_init)

    # P2 #7: Injected composite schedulers (SequentialLR and ChainedScheduler) save and restore cleanly.
    for kind in ("sequential", "chained"):
        m_comp, opt_comp = _make_model_and_opt()
        if kind == "sequential":
            main_comp = SequentialLR(
                opt_comp,
                [LinearLR(opt_comp, start_factor=0.5, total_iters=2), StepLR(opt_comp, step_size=2, gamma=0.5)],
                milestones=[2],
            )
        else:
            main_comp = ChainedScheduler(
                [ConstantLR(opt_comp, factor=0.5, total_iters=2), StepLR(opt_comp, step_size=2, gamma=0.5)],
                optimizer=opt_comp,
            )
        sched_comp = qWarmupScheduler(opt_comp, 0, 1.0, main_comp)
        (m_comp(torch.randn(4, 8)) ** 2).mean().backward()
        opt_comp.step()
        sched_comp.step_after_optimizer_update()
        comp_ckp = mgr.save(
            RunningState(global_step=1), m_comp, _VectorTask(), optimizer=opt_comp, scheduler=sched_comp
        )
        m_comp_r, opt_comp_r = _make_model_and_opt()
        if kind == "sequential":
            main_comp_r = SequentialLR(
                opt_comp_r,
                [LinearLR(opt_comp_r, start_factor=0.5, total_iters=2), StepLR(opt_comp_r, step_size=2, gamma=0.5)],
                milestones=[2],
            )
        else:
            main_comp_r = ChainedScheduler(
                [ConstantLR(opt_comp_r, factor=0.5, total_iters=2), StepLR(opt_comp_r, step_size=2, gamma=0.5)],
                optimizer=opt_comp_r,
            )
        sched_comp_r = qWarmupScheduler(opt_comp_r, 0, 1.0, main_comp_r)
        mgr.load(
            str(comp_ckp), torch.device("cpu"), m_comp_r, _VectorTask(), optimizer=opt_comp_r, scheduler=sched_comp_r
        )
        assert math.isclose(opt_comp_r.param_groups[0]["lr"], opt_comp.param_groups[0]["lr"], rel_tol=1e-12)

    # P2 #9: Missing lr in multi-group StandardOptimRuntime raises ValueError (not KeyError).
    m_lr, opt_lr = _make_model_and_opt()
    rt_lr = StandardOptimRuntime(opt_lr, None, model=m_lr)
    opt_lr.param_groups[1].pop("lr")
    with pytest.raises(ValueError, match="missing required HybridMuon option 'lr'"):
        rt_lr.step()
