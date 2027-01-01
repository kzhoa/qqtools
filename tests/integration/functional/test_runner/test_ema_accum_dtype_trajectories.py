"""End-to-end trajectories and restore guarantees for qEMA accum_dtype."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

import qqtools as qt
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.ema_context import EMAOffloadContext
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState
from tests.helpers.qpipeline import TinyTask

pytestmark = pytest.mark.integration


def _make_model(seed: int = 123, dtype: torch.dtype = torch.float32) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 1)).to(dtype=dtype)


def _make_args(
    *,
    device: str = "cpu",
    ckp_file: str | Path | None = None,
    resume_mode: str = "resume",
    phases: dict | None = None,
    ema_params: dict | None = None,
) -> qt.qDict:
    optim: dict = {
        "optimizer": "adamw",
        "optimizer_params": {"lr": 0.01, "weight_decay": 0.01},
        "scheduler": "",
    }
    if phases is not None:
        optim["phases"] = phases
    if ema_params is not None:
        optim["ema_params"] = ema_params
    return qt.qDict(
        {
            "device": device,
            "rank": 0,
            "ckp_file": str(ckp_file) if ckp_file is not None else None,
            "render_type": "plain",
            "runner": {
                "resume_mode": resume_mode,
                "checkpoint": {"regular_latest_only": False},
                "early_stop": {"enabled": False},
            },
            "optim": optim,
        }
    )


class _CastTinyTask(TinyTask):
    def __init__(self, num_samples: int = 32, *, seed: int = 0, dtype: torch.dtype = torch.float32):
        torch.manual_seed(seed)
        super().__init__(num_samples=num_samples)
        self._dtype = dtype

    def batch_forward(self, model, batch_data):
        return {
            "pred": model(batch_data["x"].to(self._dtype)),
            "target": batch_data["y"].to(self._dtype),
        }


def _run(
    save_dir: Path,
    args: qt.qDict,
    model: nn.Module,
    ema_model: qEMA | None,
    *,
    max_steps: int,
    save_interval: int = 2,
    auto_offload: bool = False,
    optimizer=None,
    scheduler=None,
    task: TinyTask | None = None,
    dtype: torch.dtype = torch.float32,
):
    return train_runner(
        model=model,
        task=task if task is not None else _CastTinyTask(num_samples=32, seed=0, dtype=dtype),
        loss_fn=nn.MSELoss(),
        optimizer=optimizer,
        scheduler=scheduler,
        args=args,
        logger=Mock(),
        save_dir=str(save_dir),
        max_steps=max_steps,
        run_mode="step",
        eval_interval=1 if auto_offload else 99,
        auto_offload=auto_offload,
        save_interval=save_interval,
        ema_model=ema_model,
        log_granularity=None,
        observation_plugins=(),
    )


def _assert_ema_exact(actual: qEMA, expected: qEMA) -> None:
    assert actual.accum_dtype == expected.accum_dtype
    torch.testing.assert_close(actual.n_averaged, expected.n_averaged, rtol=0, atol=0)
    torch.testing.assert_close(actual.state_dict(), expected.state_dict(), rtol=0, atol=0)
    for (k1, p1), (k2, p2) in zip(actual.module.named_parameters(), expected.module.named_parameters()):
        assert k1 == k2
        assert p1.dtype == p2.dtype == torch.float32
        torch.testing.assert_close(p1, p2, rtol=0, atol=0)


def _phase_checkpoint(save_dir: Path, step: int) -> Path:
    matches = sorted(save_dir.glob(f"epoch*_step{step}.pt"))
    assert len(matches) == 1, f"Expected single step-{step} checkpoint in {save_dir}, got {matches}"
    return matches[0]


@pytest.mark.parametrize("auto_offload", [False, True])
def test_standard_resume_fp64_trajectory_exact_equality(tmp_path, auto_offload):
    ema_cfg = {"ema": True, "ema_decay": 0.999, "accum_dtype": "float64"}

    ref_model = _make_model()
    ref_ema = qEMA(ref_model, decay=0.999, device="cpu", accum_dtype=torch.float64)
    _run(tmp_path / "ref", _make_args(ema_params=ema_cfg), ref_model, ref_ema, max_steps=6, save_interval=3)

    ckpt = _phase_checkpoint(tmp_path / "ref", 3)
    res_model = _make_model(seed=999)
    res_ema = qEMA(res_model, decay=0.999, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "resumed",
        _make_args(ckp_file=ckpt, ema_params=ema_cfg),
        res_model,
        res_ema,
        max_steps=6,
        save_interval=6,
        auto_offload=auto_offload,
    )
    torch.testing.assert_close(res_model.state_dict(), ref_model.state_dict(), rtol=0, atol=0)

    assert all(t.dtype == torch.float64 for t in res_ema._precision.accum.values())
    assert int(res_ema.n_averaged.item()) == 6
    _assert_ema_exact(res_ema, ref_ema)


def test_phased_resume_fp64_across_transition_exact_equality(tmp_path):
    phases = {
        "p1": {"scheduler": "constant", "steps": 3, "ema_decay": 0.99},
        "p2": {
            "scheduler": "cosine",
            "steps": 3,
            "ema_decay": 0.999,
            "optimizer": "sgd",
            "optimizer_params": {"lr": 0.005, "momentum": 0.0},
        },
    }
    ema_cfg = {"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"}

    ref_model = _make_model()
    ref_ema = qEMA(ref_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "ref",
        _make_args(phases=phases, ema_params=ema_cfg),
        ref_model,
        ref_ema,
        max_steps=6,
        save_interval=3,
    )

    ckpt = _phase_checkpoint(tmp_path / "ref", 3)
    res_model = _make_model(seed=999)
    res_ema = qEMA(res_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "resumed",
        _make_args(ckp_file=ckpt, phases=phases, ema_params=ema_cfg),
        res_model,
        res_ema,
        max_steps=6,
        save_interval=6,
    )

    assert res_ema.avg_fn.keywords["decay"] == 0.999
    assert int(res_ema.n_averaged.item()) == 6
    _assert_ema_exact(res_ema, ref_ema)


def test_phased_fork_fp64_matches_child_reference_and_lerp(tmp_path):
    parent_phases = {
        "p1": {"scheduler": "constant", "steps": 3, "ema_decay": 0.99},
        "p2": {"scheduler": "constant", "steps": 3, "ema_decay": 0.995},
    }
    child_phases = {
        "p1": {"scheduler": "constant", "steps": 3, "ema_decay": 0.99},
        "p2": {
            "scheduler": "cosine",
            "steps": 3,
            "ema_decay": 0.9,
            "optimizer": "sgd",
            "optimizer_params": {"lr": 0.02, "momentum": 0.0},
        },
    }
    ema_cfg = {"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"}

    parent_model = _make_model()
    parent_ema = qEMA(parent_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "parent",
        _make_args(phases=parent_phases, ema_params=ema_cfg),
        parent_model,
        parent_ema,
        max_steps=6,
        save_interval=3,
    )

    ref_model = _make_model()
    ref_ema = qEMA(ref_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "child_ref",
        _make_args(phases=child_phases, ema_params=ema_cfg),
        ref_model,
        ref_ema,
        max_steps=6,
        save_interval=3,
    )

    ckpt = _phase_checkpoint(tmp_path / "parent", 3)
    fork_model = _make_model(seed=999)
    fork_ema = qEMA(fork_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "child_fork",
        _make_args(ckp_file=ckpt, resume_mode="fork", phases=child_phases, ema_params=ema_cfg),
        fork_model,
        fork_ema,
        max_steps=6,
        save_interval=6,
    )

    _assert_ema_exact(fork_ema, ref_ema)

    # Verify the ACTUAL first child update after loading the fork checkpoint matches
    # prev_accum.lerp(src_after_step.to(torch.float64), 1 - child_decay).
    loaded_ckpt = torch.load(ckpt, map_location="cpu")
    prev_accum = {
        k.removeprefix("module."): v.detach().clone().to(torch.float64)
        for k, v in loaded_ckpt["ema_state_dict"].items()
        if k.startswith("module.")
    }
    one_step_phases = {
        "p1": child_phases["p1"],
        "p2": {**child_phases["p2"], "steps": 1},
    }
    step_model = _make_model(seed=999)
    step_ema = qEMA(step_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "child_fork_one_step",
        _make_args(ckp_file=ckpt, resume_mode="fork", phases=one_step_phases, ema_params=ema_cfg),
        step_model,
        step_ema,
        max_steps=4,
        save_interval=4,
    )
    assert step_ema.avg_fn.keywords["decay"] == 0.9
    for name, param in step_model.named_parameters():
        expected = prev_accum[name].lerp(param.detach().to(torch.float64), 1 - 0.9)
        torch.testing.assert_close(step_ema._precision.accum[name], expected, rtol=0, atol=0)


def test_lossless_widening_and_narrowing_rejection_before_mutation(tmp_path):
    # 1. FP32 EMA checkpoint widens losslessly into FP64 accum_dtype
    src_model = _make_model()
    src_ema_fp32 = qEMA(src_model, decay=0.99, device="cpu")
    _run(
        tmp_path / "src_fp32",
        _make_args(ema_params={"ema": True, "ema_decay": 0.99}),
        src_model,
        src_ema_fp32,
        max_steps=4,
        save_interval=2,
    )
    fp32_ckpt = _phase_checkpoint(tmp_path / "src_fp32", 2)

    wide_model = _make_model(seed=777)
    wide_ema = qEMA(wide_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "widened",
        _make_args(ckp_file=fp32_ckpt, ema_params={"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"}),
        wide_model,
        wide_ema,
        max_steps=4,
        save_interval=4,
    )
    assert wide_ema.accum_dtype == torch.float64
    assert int(wide_ema.n_averaged.item()) == 4

    # 2. FP64 EMA checkpoint rejected in standard (Python-injected) mode BEFORE mutating model or optimizer LR
    fp64_model = _make_model()
    fp64_opt = torch.optim.SGD(fp64_model.parameters(), lr=0.05)
    fp64_ema = qEMA(fp64_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    fp64_std_args = _make_args(ema_params={"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"})
    fp64_std_args.optim.scheduler = None
    _run(
        tmp_path / "src_fp64",
        fp64_std_args,
        fp64_model,
        fp64_ema,
        max_steps=4,
        save_interval=2,
        optimizer=fp64_opt,
    )
    fp64_ckpt = _phase_checkpoint(tmp_path / "src_fp64", 2)

    bad_model = _make_model(seed=555)
    before_weights = {k: v.detach().clone() for k, v in bad_model.state_dict().items()}
    bad_opt = torch.optim.SGD(bad_model.parameters(), lr=0.123)
    bad_ema = qEMA(bad_model, decay=0.99, device="cpu")
    std_args = _make_args(ckp_file=fp64_ckpt, ema_params={"ema": True, "ema_decay": 0.99})
    std_args.optim.scheduler = None
    with pytest.raises(ValueError, match="Cannot losslessly load EMA parameter"):
        _run(tmp_path / "reject_std", std_args, bad_model, bad_ema, max_steps=4, optimizer=bad_opt)
    assert bad_opt.param_groups[0]["lr"] == 0.123
    for k, v in bad_model.state_dict().items():
        torch.testing.assert_close(v, before_weights[k], rtol=0, atol=0)

    # 3 & 4. FP64 EMA checkpoint rejected in phased resume and fork modes BEFORE mutating model or phase controller
    phases = {"p1": {"scheduler": "constant", "steps": 4, "ema_decay": 0.99}}
    p_src_model = _make_model()
    p_src_ema = qEMA(p_src_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "phased_fp64",
        _make_args(phases=phases, ema_params={"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"}),
        p_src_model,
        p_src_ema,
        max_steps=4,
        save_interval=2,
    )
    p_fp64_ckpt = _phase_checkpoint(tmp_path / "phased_fp64", 2)

    for mode, seed in (("resume", 444), ("fork", 333)):
        rej_model = _make_model(seed=seed)
        rej_before = {k: v.detach().clone() for k, v in rej_model.state_dict().items()}
        rej_ema = qEMA(rej_model, decay=0.99, device="cpu")
        with (
            patch(
                "qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime.OptimController.from_checkpoint"
            ) as from_ckpt_spy,
            pytest.raises(ValueError, match="Cannot losslessly load EMA parameter"),
        ):
            _run(
                tmp_path / f"reject_{mode}",
                _make_args(
                    ckp_file=p_fp64_ckpt,
                    resume_mode=mode,
                    phases=phases,
                    ema_params={"ema": True, "ema_decay": 0.99},
                ),
                rej_model,
                rej_ema,
                max_steps=4,
            )
        from_ckpt_spy.assert_not_called()
        for k, v in rej_model.state_dict().items():
            torch.testing.assert_close(v, rej_before[k], rtol=0, atol=0)


def test_standard_restore_reads_checkpoint_exactly_once(tmp_path):
    ema_cfg = {"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"}
    src_model = _make_model()
    src_ema = qEMA(src_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(tmp_path / "src", _make_args(ema_params=ema_cfg), src_model, src_ema, max_steps=4, save_interval=2)
    ckpt = _phase_checkpoint(tmp_path / "src", 2)

    real_load = torch.load
    with patch("qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager.torch.load", wraps=real_load) as load_spy:
        res_model = _make_model(seed=321)
        res_ema = qEMA(res_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
        _run(
            tmp_path / "dst",
            _make_args(ckp_file=ckpt, ema_params=ema_cfg),
            res_model,
            res_ema,
            max_steps=4,
            save_interval=4,
        )
    assert load_spy.call_count == 1
    assert load_spy.call_args.kwargs.get("map_location") == "cpu"


def test_standard_restore_preserves_extra_state_and_batchnorm(tmp_path):
    class _ExtraStateModule(nn.Module):
        def __init__(self, extra_vals=()):
            super().__init__()
            self.linear = nn.Linear(6, 4)
            self.bn = nn.BatchNorm1d(4)
            self.head = nn.Linear(4, 1)
            self.meta = {"tag": "init"}
            self.extra_tensor = torch.tensor(extra_vals, dtype=torch.float32)

        def get_extra_state(self):
            return {"meta": dict(self.meta), "extra_tensor": self.extra_tensor.clone()}

        def set_extra_state(self, state):
            self.meta = dict(state["meta"])
            self.extra_tensor = state["extra_tensor"].clone()

        def forward(self, x):
            return self.head(self.bn(self.linear(x)))

    model = _ExtraStateModule([3.0, 4.0])
    model.meta = {"tag": "saved"}
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    ema = qEMA(model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    manager = CheckpointManager(str(tmp_path / "ckp"))
    ckpt_path = manager.save(
        RunningState(epoch=1, global_step=2), model, TinyTask(num_samples=8), optimizer=opt, ema_model=ema
    )

    # Drop num_batches_tracked and mark bn metadata version=1 to simulate a legacy BatchNorm state dict.
    legacy_payload = torch.load(ckpt_path, map_location="cpu")
    legacy_payload["model_state_dict"].pop("bn.num_batches_tracked")
    legacy_payload["model_state_dict"]._metadata["bn"] = {"version": 1}
    legacy_ckpt = tmp_path / "ckp" / "legacy_bn.pt"
    torch.save(legacy_payload, legacy_ckpt)

    restored = _ExtraStateModule([])
    assert restored.extra_tensor.shape == (0,)
    restored_opt = torch.optim.SGD(restored.parameters(), lr=0.01)
    restored_ema = qEMA(restored, decay=0.99, device="cpu", accum_dtype=torch.float64)
    state = RunningState()
    manager.load(
        str(legacy_ckpt),
        torch.device("cpu"),
        restored,
        TinyTask(num_samples=8),
        optimizer=restored_opt,
        ema_model=restored_ema,
        state=state,
    )
    assert restored.meta == {"tag": "saved"}
    assert restored.extra_tensor.shape == (2,)
    torch.testing.assert_close(restored.extra_tensor, torch.tensor([3.0, 4.0]), rtol=0, atol=0)
    assert restored_ema.module.extra_tensor.shape == (2,)
    torch.testing.assert_close(restored_ema.module.extra_tensor, torch.tensor([3.0, 4.0]), rtol=0, atol=0)
    assert state.global_step == 2


@pytest.mark.parametrize(
    ("configured", "injected", "should_pass"),
    [
        (None, None, True),
        (None, torch.float32, True),
        (None, torch.float64, True),
        ("float32", None, False),
        ("float32", torch.float32, True),
        ("float32", torch.float64, False),
        ("float64", None, False),
        ("float64", torch.float32, False),
        ("float64", torch.float64, True),
    ],
)
def test_direct_runner_ema_accum_dtype_injection_matrix(tmp_path, configured, injected, should_pass):
    dtype = torch.float16 if injected == torch.float32 else torch.float32
    model = _make_model(dtype=dtype)
    ema_model = qEMA(model, decay=0.99, device="cpu", accum_dtype=injected)
    ema_cfg: dict = {"ema": True, "ema_decay": 0.99}
    if configured is not None:
        ema_cfg["accum_dtype"] = configured
    args = _make_args(ema_params=ema_cfg)
    if should_pass:
        result = _run(tmp_path, args, model, ema_model, max_steps=1, save_interval=1, dtype=dtype)
        assert result["final_step"] == 1
    else:
        with pytest.raises(ValueError, match="does not match"):
            _run(tmp_path, args, model, ema_model, max_steps=1, save_interval=1, dtype=dtype)


@pytest.mark.parametrize("phased", [False, True])
def test_null_checkpoint_payload_rejected_without_fresh_fallback(tmp_path, phased):
    null_ckpt = tmp_path / "null_payload.pt"
    torch.save(None, null_ckpt)
    phases = {"p1": {"scheduler": "constant", "steps": 4}} if phased else None
    model = _make_model()
    with pytest.raises(ValueError, match="Checkpoint payload must be a mapping"):
        _run(
            tmp_path / f"run_{'phased' if phased else 'std'}",
            _make_args(ckp_file=null_ckpt, phases=phases),
            model,
            ema_model=None,
            max_steps=4,
            save_interval=4,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CPU-staged VRAM check")
def test_cuda_restore_keeps_fp64_ema_state_off_cuda(tmp_path):
    class _ScalarTask(TinyTask):
        def __init__(self, marker_value: float = 0.0):
            super().__init__(num_samples=16)
            self.marker = torch.tensor([marker_value], device="cuda")

        def state_dict(self):
            return {"marker": self.marker}

        def load_state_dict(self, state_dict):
            self.marker = state_dict["marker"]

    ema_cfg = {"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"}
    src_model = _make_model().cuda()
    src_ema = qEMA(src_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    _run(
        tmp_path / "src_cuda",
        _make_args(device="cuda", ema_params=ema_cfg),
        src_model,
        src_ema,
        max_steps=4,
        save_interval=2,
        task=_ScalarTask(42.0),
    )
    ckpt = _phase_checkpoint(tmp_path / "src_cuda", 2)

    dst_model = _make_model(seed=101).cuda()
    dst_ema = qEMA(dst_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    dst_task = _ScalarTask(0.0)
    _run(
        tmp_path / "dst_cuda",
        _make_args(device="cuda", ckp_file=ckpt, ema_params=ema_cfg),
        dst_model,
        dst_ema,
        max_steps=4,
        save_interval=4,
        task=dst_task,
    )
    assert all(p.device.type == "cuda" for p in dst_model.parameters())
    assert dst_task.marker.device.type == "cuda"
    assert dst_task.marker.item() == 42.0
    assert all(t.device.type == "cpu" and t.dtype == torch.float64 for t in dst_ema._precision.accum.values())
    assert all(p.device.type == "cpu" for p in dst_ema.module.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_restore_moves_model_extra_state_to_cuda_and_keeps_ema_on_cpu(tmp_path):
    class _CudaExtraStateModel(nn.Module):
        def __init__(self, scale: float):
            super().__init__()
            self.linear = nn.Linear(6, 1)
            self.extra_scale = torch.tensor([scale], dtype=torch.float32)

        def get_extra_state(self):
            return self.extra_scale.detach().clone()

        def set_extra_state(self, state):
            self.extra_scale = state

        def forward(self, x):
            return self.linear(x) * self.extra_scale

    src_model = _CudaExtraStateModel(3.5).cuda()
    src_model.extra_scale = src_model.extra_scale.cuda()
    src_opt = torch.optim.SGD(src_model.parameters(), lr=0.01)
    src_ema = qEMA(src_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    manager = CheckpointManager(str(tmp_path / "ckp"))
    ckpt_path = manager.save(
        RunningState(epoch=1, global_step=2),
        src_model,
        TinyTask(num_samples=8),
        optimizer=src_opt,
        ema_model=src_ema,
    )

    dst_model = _CudaExtraStateModel(0.0).cuda()
    dst_opt = torch.optim.SGD(dst_model.parameters(), lr=0.01)
    dst_ema = qEMA(dst_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    manager.load(
        ckpt_path,
        torch.device("cuda"),
        dst_model,
        TinyTask(num_samples=8),
        optimizer=dst_opt,
        ema_model=dst_ema,
        state=RunningState(),
    )
    assert dst_model.extra_scale.device.type == "cuda"
    torch.testing.assert_close(dst_model.extra_scale.cpu(), torch.tensor([3.5]), rtol=0, atol=0)
    x = torch.randn(2, 6, device="cuda")
    out = dst_model(x)
    assert out.device.type == "cuda"
    assert all(p.device.type == "cpu" for p in dst_ema.module.parameters())
    assert all(t.device.type == "cpu" and t.dtype == torch.float64 for t in dst_ema._precision.accum.values())

    ctx = EMAOffloadContext(
        main_model=dst_model, ema_model=dst_ema, device=torch.device("cuda"), logger=Mock(), auto_offload=True
    )
    with ctx(dst_model, use_ema=True) as active:
        ema_out = active(x)
        assert active is dst_model
        shadow = dst_ema.module.linear
        expected_ema_out = nn.functional.linear(x, shadow.weight.cuda(), shadow.bias.cuda()) * 3.5
        torch.testing.assert_close(ema_out, expected_ema_out, rtol=0, atol=0)
        assert all(t.device.type == "cpu" and t.dtype == torch.float64 for t in dst_ema._precision.accum.values())
    assert all(p.device.type == "cpu" for p in dst_ema.module.parameters())
    assert all(t.device.type == "cpu" and t.dtype == torch.float64 for t in dst_ema._precision.accum.values())

    # Independent evaluation (auto_offload=False) must also succeed after restore because
    # unregistered _extra_state was restored onto the evaluation device.
    indep_ctx = EMAOffloadContext(
        main_model=dst_model, ema_model=dst_ema, device=torch.device("cuda"), logger=Mock(), auto_offload=False
    )
    with indep_ctx(dst_model, use_ema=True) as active:
        assert active is dst_ema
        indep_out = active(x)
        torch.testing.assert_close(indep_out, expected_ema_out, rtol=0, atol=0)
    assert all(p.device.type == "cpu" for p in dst_ema.module.parameters())


def _extract_tag_src(repo_root: Path, tag: str, dest: Path) -> Path | None:
    import subprocess
    import tarfile

    probe = subprocess.run(["git", "rev-parse", "--verify", tag], cwd=repo_root, capture_output=True, text=True)
    if probe.returncode != 0:
        return None
    tar_path = dest.with_suffix(".tar")
    dest.mkdir(parents=True, exist_ok=True)
    with tar_path.open("wb") as fh:
        subprocess.run(["git", "archive", "--format=tar", tag, "src"], cwd=repo_root, check=True, stdout=fh)
    with tarfile.open(tar_path) as tf:
        tf.extractall(dest, filter="data")
    return dest / "src"


def _run_tag_subprocess(src_dir: Path, repo_root: Path, tmp_path: Path, expected_version: str, code: str):
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir)
    wrapper = (
        f"import sys\n"
        f"from pathlib import Path\n"
        f"sys.path = [p for p in sys.path if p != {str(repo_root / 'src')!r}]\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        f"import qqtools\n"
        f"assert Path(qqtools.__file__).resolve().is_relative_to(Path({str(src_dir)!r}).resolve()), qqtools.__file__\n"
        f"assert qqtools.__version__ == {expected_version!r}, f'Expected {expected_version}, got {{qqtools.__version__}}'\n"
        + code
    )
    return subprocess.run(
        [sys.executable, "-c", wrapper], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
    )


_V155_COMMON_PREAMBLE = """
import torch
from torch import nn
from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

class _DummyTask:
    def has_implemented(self, name): return False
    def state_dict(self): return {}
    def load_state_dict(self, sd): pass

def _build(seed, accum_dtype):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 1))
    ema = qEMA(model, decay=0.99, device="cpu", accum_dtype=accum_dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10)
    return model, ema, opt, sched
"""


def test_cross_version_v155_ema_checkpoint_interop(tmp_path):
    repo_root = Path(__file__).resolve().parents[4]
    v155_src = _extract_tag_src(repo_root, "v1.5.5", tmp_path / "v155")
    assert v155_src is not None, (
        "Expected git tag v1.5.5 to be available for live cross-version EMA interoperability test"
    )
    use_cuda = torch.cuda.is_available()

    # (i) Real v1.5.5 writes native and FP64 checkpoints -> HEAD restores on CPU & GPU with exact tensor equality.
    for accum_name, accum_dtype in ((None, None), ("float64", torch.float64)):
        v155_dir = tmp_path / f"v155_saved_{accum_name or 'native'}"
        v155_dir.mkdir()
        accum_expr = "torch.float64" if accum_dtype is torch.float64 else "None"
        save_code = (
            _V155_COMMON_PREAMBLE
            + f"""
model, ema, opt, sched = _build(123, {accum_expr})
ema.update()
with torch.no_grad():
    for p in model.parameters():
        p.add_(0.2)
ema.update()
path = CheckpointManager({str(v155_dir)!r}).save(
    RunningState(epoch=1, global_step=2), model, _DummyTask(), optimizer=opt, scheduler=sched, ema_model=ema
)
print("PATH:" + path)
"""
        )
        save_proc = _run_tag_subprocess(v155_src, repo_root, tmp_path, "1.5.5", save_code)
        assert save_proc.returncode == 0, save_proc.stdout + save_proc.stderr
        v155_ckpt = next(
            line.removeprefix("PATH:") for line in save_proc.stdout.splitlines() if line.startswith("PATH:")
        )
        saved_ema_sd = torch.load(v155_ckpt, map_location="cpu")["ema_state_dict"]

        target_devices = [torch.device("cpu")] + ([torch.device("cuda", 0)] if use_cuda else [])
        for ema_dev in target_devices:
            dst_model = _make_model(seed=999).to(ema_dev)
            dst_ema = qEMA(dst_model, decay=0.99, device=ema_dev, accum_dtype=accum_dtype)
            dst_opt = torch.optim.AdamW(dst_model.parameters(), lr=0.01)
            dst_sched = torch.optim.lr_scheduler.StepLR(dst_opt, step_size=10)
            with pytest.raises(ValueError, match="Incompatible training checkpoint from qqtools <1.6.0"):
                CheckpointManager(str(tmp_path / f"head_restore_{accum_name}_{ema_dev.type}")).load(
                    v155_ckpt,
                    ema_dev,
                    dst_model,
                    TinyTask(num_samples=8),
                    optimizer=dst_opt,
                    scheduler=dst_sched,
                    ema_model=dst_ema,
                    state=RunningState(),
                )
            dst_ema.load_state_dict(saved_ema_sd)
            assert int(dst_ema.n_averaged.item()) == 2
            assert dst_ema.device == ema_dev
            assert dst_ema.module[0].weight.device == ema_dev
            restored_sd = dst_ema.state_dict()
            assert restored_sd.keys() == saved_ema_sd.keys()
            for key, expected_val in saved_ema_sd.items():
                assert restored_sd[key].dtype == expected_val.dtype
                torch.testing.assert_close(restored_sd[key].cpu(), expected_val.cpu(), rtol=0, atol=0)

    # (ii) HEAD writes native & FP64 GPU-resident (or CPU) EMA checkpoints -> real v1.5.5 restores exact tensors.
    head_dev = torch.device("cuda", 0) if use_cuda else torch.device("cpu")
    for accum_name, accum_dtype in ((None, None), ("float64", torch.float64)):
        head_model = _make_model(seed=321).to(head_dev)
        head_ema = qEMA(head_model, decay=0.99, device=head_dev, accum_dtype=accum_dtype)
        head_ema.update()
        with torch.no_grad():
            for p in head_model.parameters():
                p.add_(0.25)
        head_ema.update()
        head_opt = torch.optim.AdamW(head_model.parameters(), lr=0.01)
        head_sched = torch.optim.lr_scheduler.StepLR(head_opt, step_size=10)
        head_ckpt = CheckpointManager(str(tmp_path / f"head_saved_{accum_name or 'native'}")).save(
            RunningState(epoch=1, global_step=2),
            head_model,
            TinyTask(num_samples=8),
            optimizer=head_opt,
            scheduler=head_sched,
            ema_model=head_ema,
        )
        accum_expr = "torch.float64" if accum_dtype is torch.float64 else "None"
        verify_code = (
            _V155_COMMON_PREAMBLE
            + f"""
model, ema, opt, sched = _build(999, {accum_expr})
st = RunningState()
CheckpointManager({str(tmp_path / f"v155_restore_{accum_name or 'native'}")!r}).load(
    {head_ckpt!r}, torch.device("cpu"), model, _DummyTask(), optimizer=opt, scheduler=sched, ema_model=ema, state=st
)
saved_ema_sd = torch.load({head_ckpt!r}, map_location="cpu")["ema_state_dict"]
restored_sd = ema.state_dict()
assert int(ema.n_averaged.item()) == 2 and st.global_step == 2
assert restored_sd.keys() == saved_ema_sd.keys()
for key, expected_val in saved_ema_sd.items():
    assert restored_sd[key].dtype == expected_val.dtype
    torch.testing.assert_close(restored_sd[key].cpu(), expected_val.cpu(), rtol=0, atol=0)
print("V155_RESTORE_OK")
"""
        )
        verify_proc = _run_tag_subprocess(v155_src, repo_root, tmp_path, "1.5.5", verify_code)
        assert verify_proc.returncode == 0, verify_proc.stdout + verify_proc.stderr
        assert "V155_RESTORE_OK" in verify_proc.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("direction", ["cpu_to_model", "model_to_cpu"])
@pytest.mark.parametrize("resume_mode", ["resume", "fork"])
@pytest.mark.parametrize("accum_dtype_cfg", [None, "float64"])
def test_bidirectional_cpu_gpu_ema_placement_across_phase_and_fork(tmp_path, direction, resume_mode, accum_dtype_cfg):
    accum_dtype = torch.float64 if accum_dtype_cfg == "float64" else None
    src_dev_cfg, dst_dev_cfg = ("cpu", "model") if direction == "cpu_to_model" else ("model", "cpu")
    parent_phases = {
        "p1": {"scheduler": "constant", "steps": 2, "ema_decay": 0.9},
        "p2": {"scheduler": "constant", "steps": 2, "ema_decay": 0.5},
    }
    child_phases = (
        parent_phases
        if resume_mode == "resume"
        else {
            "p1": {"scheduler": "constant", "steps": 2, "ema_decay": 0.9},
            "p2": {"scheduler": "constant", "steps": 2, "ema_decay": 0.25},
        }
    )

    # Uninterrupted reference on GPU following the child schedule.
    ref_model = _make_model().cuda()
    ref_ema = qEMA(ref_model, decay=0.9, device=None, accum_dtype=accum_dtype)
    ref_ema_cfg = {"ema": True, "ema_decay": 0.9, "device": "model", "accum_dtype": accum_dtype_cfg}
    _run(
        tmp_path / "ref",
        _make_args(device="cuda", phases=child_phases, ema_params=ref_ema_cfg),
        ref_model,
        ref_ema,
        max_steps=4,
        save_interval=2,
    )

    # Parent run saves at phase boundary step 2 with src_dev_cfg.
    parent_model = _make_model().cuda()
    parent_ema_dev = torch.device("cpu") if src_dev_cfg == "cpu" else None
    parent_ema = qEMA(parent_model, decay=0.9, device=parent_ema_dev, accum_dtype=accum_dtype)
    parent_ema_cfg = {"ema": True, "ema_decay": 0.9, "device": src_dev_cfg, "accum_dtype": accum_dtype_cfg}
    _run(
        tmp_path / "parent",
        _make_args(device="cuda", phases=parent_phases, ema_params=parent_ema_cfg),
        parent_model,
        parent_ema,
        max_steps=4,
        save_interval=2,
    )
    ckpt = _phase_checkpoint(tmp_path / "parent", 2)
    saved_step2_ema = torch.load(ckpt, map_location="cpu")["ema_state_dict"]

    # Resume or fork from step 2 switching placement to dst_dev_cfg (stopping at step 3 first, then step 4).
    child_model = _make_model(seed=999).cuda()
    child_ema_dev = torch.device("cpu") if dst_dev_cfg == "cpu" else None
    child_ema = qEMA(child_model, decay=0.9, device=child_ema_dev, accum_dtype=accum_dtype)
    child_ema_cfg = {"ema": True, "ema_decay": 0.9, "device": dst_dev_cfg, "accum_dtype": accum_dtype_cfg}

    # Verify exact pre-update restore before first child step.
    child_dir = tmp_path / f"child_{resume_mode}"
    _run(
        child_dir,
        _make_args(
            device="cuda", ckp_file=ckpt, resume_mode=resume_mode, phases=child_phases, ema_params=child_ema_cfg
        ),
        child_model,
        child_ema,
        max_steps=4,
        save_interval=1,
    )
    expected_dev_type = "cuda" if dst_dev_cfg == "model" else "cpu"
    assert all(p.device.type == expected_dev_type for p in child_ema.module.parameters())
    assert int(child_ema.n_averaged.item()) == int(ref_ema.n_averaged.item()) == 4

    # Verify first child update (step 3) against exact analytical lerp from saved step-2 EMA.
    step3_ckpt = torch.load(_phase_checkpoint(child_dir, 3), map_location="cpu")
    step3_ema = step3_ckpt["ema_state_dict"]
    step3_model = step3_ckpt["model_state_dict"]
    expected_decay = 0.5 if resume_mode == "resume" else 0.25
    assert int(step3_ema["n_averaged"].item()) == 3
    for name, model_val in step3_model.items():
        ema_key = f"module.{name}"
        prev = saved_step2_ema[ema_key]
        expected_step3 = prev.lerp(model_val.to(dtype=prev.dtype), 1.0 - expected_decay)
        torch.testing.assert_close(step3_ema[ema_key], expected_step3, rtol=1e-6, atol=1e-6)

    for key, ref_val in ref_ema.state_dict().items():
        torch.testing.assert_close(child_ema.state_dict()[key].cpu(), ref_val.cpu(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("with_ema", [True, False])
def test_direct_runner_rejects_model_device_with_effective_auto_offload_on_cpu(tmp_path, with_ema):
    model = _make_model()
    ema = qEMA(model, decay=0.99, device="cpu") if with_ema else None
    args = _make_args(ema_params={"ema": with_ema, "ema_decay": 0.99, "device": "model", "auto_offload": False})
    with pytest.raises(ValueError, match="device='model'.*auto_offload=True"):
        _run(tmp_path / f"cpu_conflict_{with_ema}", args, model, ema, max_steps=1, save_interval=1, auto_offload=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_direct_runner_cuda_ema_placement_guards(tmp_path):
    from qqtools.plugins.qpipeline.entry_utils.type_qconfig import EmaParamsConfig

    cuda_model = _make_model().cuda()
    cuda_ema = qEMA(cuda_model, decay=0.99, device=None)

    # Direct train_runner(ema_model=gpu_ema) with default EmaParamsConfig(ema=True) succeeds when auto_offload=False.
    args_dc = _make_args(device="cuda")
    args_dc.optim.ema_params = EmaParamsConfig(ema=True, ema_decay=0.99)
    res = _run(tmp_path / "dc_gpu_ok", args_dc, cuda_model, cuda_ema, max_steps=1, save_interval=1)
    assert res["final_step"] == 1

    # auto_offload=True with CUDA ema.module (including cpu-constructed FP64 EMA moved via .to('cuda')) fails fast.
    moved_ema = qEMA(cuda_model, decay=0.99, device="cpu", accum_dtype=torch.float64).to("cuda")
    with pytest.raises(ValueError, match="auto_offload=True with non-CPU EMA"):
        _run(
            tmp_path / "moved_offload",
            _make_args(device="cuda", ema_params={"ema": True, "ema_decay": 0.99, "accum_dtype": "float64"}),
            cuda_model,
            moved_ema,
            max_steps=1,
            save_interval=1,
            auto_offload=True,
        )

    # Explicit device='model' with CPU-injected EMA on CUDA training fails fast.
    cpu_ema = qEMA(cuda_model, decay=0.99, device="cpu")
    with pytest.raises(ValueError, match="device='model' requires EMA on cuda"):
        _run(
            tmp_path / "model_cfg_cpu_ema",
            _make_args(device="cuda", ema_params={"ema": True, "ema_decay": 0.99, "device": "model"}),
            cuda_model,
            cpu_ema,
            max_steps=1,
            save_interval=1,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("bad_component", "expected_pattern"),
    [
        ("module", "local CUDA EMA placement.*EMA module tensor"),
        ("counter", "local CUDA EMA placement.*EMA n_averaged buffer"),
        ("accum", "local CUDA EMA placement.*EMA accumulator"),
    ],
)
def test_distributed_startup_rejects_non_local_cuda_ema_components(bad_component, expected_pattern):
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode

    cuda_model = _make_model().cuda()
    if bad_component == "module":
        ema_model = qEMA(cuda_model, decay=0.99, device="cuda:0")
    elif bad_component == "counter":
        ema_model = qEMA(_make_model(), decay=0.99, device="cpu")
        ema_model.n_averaged = ema_model.n_averaged.to("cuda:0")
    else:
        ema_model = qEMA(cuda_model, decay=0.99, device="cuda:0", accum_dtype=torch.float64).to("cpu")

    setup = OptimSession(_make_args(device="cuda:0", ema_params={"ema": True, "ema_decay": 0.99}))
    dist_cfg = RunConfig(
        device=torch.device("cuda", 1),
        distributed=True,
        use_ema=True,
        run_mode=RunMode.STEP,
        max_steps=1,
        eval_interval=1,
    )
    with pytest.raises(ValueError, match=expected_pattern):
        setup.startup_descriptor(
            config=dist_cfg,
            task=TinyTask(num_samples=8),
            model=cuda_model,
            restore_path=None,
            save_interval=1,
            completion_save=False,
            uses_epoch_suffix=False,
            inferred_steps=False,
            ema_model=ema_model,
            auto_offload=False,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_startup_descriptor_distinguishes_projection_and_accumulator_and_rejects_mixed_ddp_projection():
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode

    class _ParamAndBufModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 1)
            self.register_buffer("buf", torch.ones(2))

        def forward(self, x):
            return self.linear(x)

    cuda_model = _ParamAndBufModel().cuda()
    setup = OptimSession(_make_args(device="cuda:0", ema_params={"ema": True, "ema_decay": 0.99}))
    dist_cfg = RunConfig(
        device=torch.device("cuda", 0),
        distributed=True,
        use_ema=True,
        run_mode=RunMode.STEP,
        max_steps=1,
        eval_interval=1,
    )
    common = dict(
        config=dist_cfg,
        task=TinyTask(num_samples=8),
        model=cuda_model,
        restore_path=None,
        save_interval=1,
        completion_save=False,
        uses_epoch_suffix=False,
        inferred_steps=False,
        auto_offload=False,
    )

    # Case 1: CPU projection + local CUDA accumulator -> ("cpu", "model").
    ema_cpu_proj_cuda_acc = qEMA(cuda_model, decay=0.99, device="cuda:0", accum_dtype=torch.float64)
    ema_cpu_proj_cuda_acc.module.to("cpu")
    desc_1 = setup.startup_descriptor(ema_model=ema_cpu_proj_cuda_acc, **common)
    assert desc_1[13][-1] == ("cpu", "model")

    # Case 2: Local CUDA projection + CPU accumulator -> ("model", "cpu").
    ema_cuda_proj_cpu_acc = qEMA(cuda_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    ema_cuda_proj_cpu_acc.module.to("cuda:0")
    desc_2 = setup.startup_descriptor(ema_model=ema_cuda_proj_cpu_acc, **common)
    assert desc_2[13][-1] == ("model", "cpu")
    assert desc_1 != desc_2

    # Case 3: Unsupported mixed projection (CPU params + local CUDA buffer) fails fast at distributed startup.
    ema_mixed_proj = qEMA(cuda_model, decay=0.99, device="cpu", accum_dtype=torch.float64)
    ema_mixed_proj.module._buffers["buf"] = ema_mixed_proj.module._buffers["buf"].to("cuda:0")
    with pytest.raises(ValueError, match="mixed-device EMA module placement"):
        setup.startup_descriptor(ema_model=ema_mixed_proj, **common)

    # Case 4: Empty precision-mode EMA vacuously satisfies explicit device='model' on CUDA (Python-injected).
    empty_model = torch.nn.Identity().cuda()
    empty_fp64_ema = qEMA(empty_model, decay=0.99, device=None, accum_dtype=torch.float64)
    setup_model = OptimSession(
        _make_args(device="cuda:0", ema_params={"ema": True, "ema_decay": 0.99, "device": "model"}),
        optimizer=torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=0.01),
        runtime_kind="bound",
    )
    desc_empty = setup_model.startup_descriptor(
        ema_model=empty_fp64_ema,
        **{**common, "model": empty_model},
    )
    assert desc_empty[13][-1] == ("empty", None)
