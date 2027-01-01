"""Unit and numerical tests for ``qqtools.torch.optim.ScheduleFreeAdamW``."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from qqtools.torch.optim import NonFiniteGradientError, ScheduleFreeAdamW
from qqtools.torch.optim.schedule_free_adamw import SCHEDULE_FREE_ADAMW_KIND


def _reference_three_sequence_step(
    x: torch.Tensor,
    z: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    *,
    k: int,
    weight_sum: float,
    lr_max: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    warmup_steps: int,
    r: float,
    weight_lr_power: float,
):
    """Explicit three-sequence (x, y, z) FP64 reference update matching Defazio et al."""
    n = k + 1
    eta = lr * (n / warmup_steps if (warmup_steps > 0 and n <= warmup_steps) else 1.0)
    L = max(lr_max, eta)
    w = (n**r) * (L**weight_lr_power)
    S = weight_sum + w
    c = w / S
    y = beta1 * x + (1.0 - beta1) * z
    v_new = beta2 * v + (1.0 - beta2) * g.square()
    d = g / (torch.sqrt(v_new / (1.0 - beta2**n)) + eps) + weight_decay * y
    z_new = z - eta * d
    x_new = (1.0 - c) * x + c * z_new
    y_new = beta1 * x_new + (1.0 - beta1) * z_new
    return x_new, y_new, z_new, v_new, n, S, L


def test_optim_public_export_surface() -> None:
    import qqtools
    import qqtools.torch
    import qqtools.torch.optim

    assert "ScheduleFreeAdamW" in qqtools.torch.optim.__all__
    assert "ScheduleFreeAdamW" in dir(qqtools.torch.optim)
    assert not hasattr(qqtools, "ScheduleFreeAdamW")
    assert not hasattr(qqtools.torch, "ScheduleFreeAdamW")


def test_fp64_scalar_oracle_exact_value() -> None:
    p = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    opt = ScheduleFreeAdamW([p], lr=0.01, warmup_steps=2, weight_decay=0.1)
    assert opt.is_training is False
    assert opt.step_count == 0
    assert opt.param_groups[0]["qqtools_kind"] == SCHEDULE_FREE_ADAMW_KIND

    opt.train()
    assert opt.is_training is True
    for g_val in (0.5, -0.25):
        p.grad = torch.tensor([g_val], dtype=torch.float64)
        opt.step()

    opt.eval()
    assert opt.is_training is False
    assert opt.step_count == 2
    assert abs(p.item() - 0.998764803725) < 1e-11


@pytest.mark.parametrize("warmup_steps", [0, 1, 4])
def test_explicit_three_sequence_oracle_and_variable_lr(warmup_steps: int) -> None:
    torch.manual_seed(42)
    p = nn.Parameter(torch.randn(5, 4, dtype=torch.float64))
    x_ref = p.detach().clone()
    z_ref = p.detach().clone()
    v_ref = torch.zeros_like(p)
    k_ref, s_ref, l_ref = 0, 0.0, -1.0

    opt = ScheduleFreeAdamW(
        [p],
        lr=0.005,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=0.05,
        warmup_steps=warmup_steps,
        r=0.5,
        weight_lr_power=2.0,
    )
    opt.train()
    lrs = [0.005, 0.005, 0.002, 0.008, 0.001]
    for step_idx, cur_lr in enumerate(lrs):
        opt.param_groups[0]["lr"] = cur_lr
        g = torch.randn_like(p)
        p.grad = g.clone()
        opt.step()
        x_ref, y_ref, z_ref, v_ref, k_ref, s_ref, l_ref = _reference_three_sequence_step(
            x_ref,
            z_ref,
            v_ref,
            g,
            k=k_ref,
            weight_sum=s_ref,
            lr_max=l_ref,
            lr=cur_lr,
            beta1=0.9,
            beta2=0.99,
            eps=1e-8,
            weight_decay=0.05,
            warmup_steps=warmup_steps,
            r=0.5,
            weight_lr_power=2.0,
        )
        assert opt.step_count == k_ref
        assert math.isclose(opt.param_groups[0]["weight_sum"], s_ref, rel_tol=1e-13, abs_tol=1e-15)
        assert math.isclose(opt.param_groups[0]["lr_max"], l_ref, rel_tol=1e-13, abs_tol=1e-15)
        assert torch.allclose(p, y_ref, atol=1e-12, rtol=1e-12)
        assert torch.allclose(opt.state[p]["z"], z_ref, atol=1e-12, rtol=1e-12)
        assert torch.allclose(opt.state[p]["exp_avg_sq"], v_ref, atol=1e-12, rtol=1e-12)
        if step_idx % 2 == 1:
            opt.eval()
            assert torch.allclose(p, x_ref, atol=1e-12, rtol=1e-12)
            opt.train()
            assert torch.allclose(p, y_ref, atol=1e-12, rtol=1e-12)


def test_missing_gradients_and_same_mode_idempotence() -> None:
    p_active = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    p_idle = nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float64))
    opt = ScheduleFreeAdamW([p_active, p_idle], lr=0.01, warmup_steps=2)

    # Same-mode eval().eval() is zero-write idempotent.
    assert opt.eval() is opt
    assert opt.is_training is False

    # Step with all missing gradients still advances group scalars and leaves state empty.
    assert opt.train() is opt
    assert opt.train() is opt
    opt.step()
    assert opt.step_count == 1
    assert opt.param_groups[0]["weight_sum"] > 0.0
    assert opt.param_groups[0]["lr_max"] > 0.0
    assert len(opt.state) == 0

    # Active gradient updates only p_active; p_idle stays untouched without state entry.
    idle_before = p_idle.detach().clone()
    p_active.grad = torch.tensor([0.5, -0.5], dtype=torch.float64)
    opt.step()
    assert opt.step_count == 2
    assert p_active in opt.state
    assert p_idle not in opt.state
    assert torch.equal(p_idle, idle_before)

    # Repeated eval()/eval() and train()/train() perform zero extra writes.
    opt.eval()
    x_snap = p_active.detach().clone()
    opt.eval()
    assert torch.equal(p_active, x_snap)
    opt.train()
    y_snap = p_active.detach().clone()
    opt.train()
    assert torch.equal(p_active, y_snap)


def test_fp32_500_consecutive_round_trips_and_adverse_beta_interleaved_oracle() -> None:
    torch.manual_seed(7)
    p32 = nn.Parameter(torch.randn(64, 32, dtype=torch.float32) * 3.0)
    opt32 = ScheduleFreeAdamW([p32], lr=0.0025, warmup_steps=5)
    opt32.train()
    for _ in range(10):
        p32.grad = torch.randn_like(p32)
        opt32.step()
    opt32.eval()

    x0 = p32.detach().clone()
    z0 = opt32.state[p32]["z"].clone()
    v0 = opt32.state[p32]["exp_avg_sq"].clone()
    k0 = opt32.step_count
    ws0 = opt32.param_groups[0]["weight_sum"]
    lm0 = opt32.param_groups[0]["lr_max"]
    ptr0 = p32.data_ptr()

    for _ in range(500):
        opt32.train()
        opt32.eval()

    assert p32.data_ptr() == ptr0
    assert torch.equal(opt32.state[p32]["z"], z0)
    assert torch.equal(opt32.state[p32]["exp_avg_sq"], v0)
    assert opt32.step_count == k0
    assert opt32.param_groups[0]["weight_sum"] == ws0
    assert opt32.param_groups[0]["lr_max"] == lm0
    scale = max(float(x0.abs().max().item()), float(z0.abs().max().item()), 1.0)
    max_drift = float((p32 - x0).abs().max().item())
    assert max_drift <= 5e-4 * scale

    # Adverse beta1 (0.1) + large scale + interleaved step/eval vs FP64 oracle.
    torch.manual_seed(11)
    init = (torch.randn(16, 16, dtype=torch.float64) * 50.0).to(torch.float32)
    p_lo = nn.Parameter(init.clone())
    p_hi = nn.Parameter(init.to(torch.float64))
    opt_lo = ScheduleFreeAdamW([p_lo], lr=0.01, betas=(0.1, 0.99), warmup_steps=3, weight_decay=0.01)
    opt_hi = ScheduleFreeAdamW([p_hi], lr=0.01, betas=(0.1, 0.99), warmup_steps=3, weight_decay=0.01)
    opt_lo.train()
    opt_hi.train()
    for _ in range(15):
        g = torch.randn(16, 16, dtype=torch.float32)
        p_lo.grad = g.clone()
        p_hi.grad = g.to(torch.float64)
        opt_lo.step()
        opt_hi.step()
        opt_lo.eval()
        opt_hi.eval()
        assert torch.allclose(p_lo.to(torch.float64), p_hi, rtol=1e-4, atol=1e-3)
        opt_lo.train()
        opt_hi.train()


def test_eval_step_rejection_and_closure_contract() -> None:
    p = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
    opt = ScheduleFreeAdamW([p], lr=0.01)
    closure_called = False

    def closure():
        nonlocal closure_called
        closure_called = True
        p.grad = torch.ones_like(p)
        return torch.tensor(1.0)

    with pytest.raises(RuntimeError, match="train mode"):
        opt.step(closure)
    assert closure_called is False

    opt.train()
    loss = opt.step(closure)
    assert closure_called is True
    assert float(loss.item()) == 1.0
    assert opt.step_count == 1

    def failing_closure():
        raise KeyError("closure boom")

    with pytest.raises(KeyError, match="closure boom"):
        opt.step(failing_closure)
    assert opt.step_count == 1
    assert not opt.is_invalidated


def test_nonfinite_gradient_zero_mutation_and_failure_precedence() -> None:
    p1 = nn.Parameter(torch.tensor([1.0, -1.0], dtype=torch.float32))
    p2 = nn.Parameter(torch.tensor([2.0, 0.5], dtype=torch.float32))
    opt = ScheduleFreeAdamW([{"params": [p1], "lr": 0.01}, {"params": [p2], "lr": 0.02}], warmup_steps=2)
    opt.train()

    # Step 1 populates state on p1 only (p2 has no grad yet).
    p1.grad = torch.tensor([0.25, -0.5], dtype=torch.float32)
    opt.step()

    p1_snap = p1.detach().clone()
    p2_snap = p2.detach().clone()
    z1_snap = opt.state[p1]["z"].clone()
    v1_snap = opt.state[p1]["exp_avg_sq"].clone()
    groups_snap = [(g["k"], g["weight_sum"], g["lr_max"], g["train_mode"]) for g in opt.param_groups]

    # Last param in last group has NaN grad -> NonFiniteGradientError with zero mutation & no empty defaultdict entry.
    p1.grad = torch.tensor([0.1, 0.2], dtype=torch.float32)
    p2.grad = torch.tensor([0.3, float("nan")], dtype=torch.float32)
    with pytest.raises(NonFiniteGradientError):
        opt.step()

    assert torch.equal(p1, p1_snap)
    assert torch.equal(p2, p2_snap)
    assert torch.equal(opt.state[p1]["z"], z1_snap)
    assert torch.equal(opt.state[p1]["exp_avg_sq"], v1_snap)
    assert p2 not in opt.state
    assert [(g["k"], g["weight_sum"], g["lr_max"], g["train_mode"]) for g in opt.param_groups] == groups_snap
    assert not opt.is_invalidated

    # Existing state corruption takes precedence (FloatingPointError, NOT NonFiniteGradientError).
    opt.state[p1]["z"][0] = float("inf")
    with pytest.raises(FloatingPointError) as exc_info:
        opt.step()
    assert type(exc_info.value) is FloatingPointError
    assert not opt.is_invalidated

    # Scalar overflow (large r=1024.0 at step n=2) raises FloatingPointError with zero writes.
    p3 = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    opt_ov = ScheduleFreeAdamW([p3], lr=0.01, r=1024.0)
    opt_ov.train()
    p3.grad = torch.tensor([0.1], dtype=torch.float64)
    opt_ov.step()  # n=1: 1**1024 == 1.0 ok
    snap3 = p3.detach().clone()
    p3.grad = torch.tensor([0.1], dtype=torch.float64)
    with pytest.raises(FloatingPointError) as exc_ov:
        opt_ov.step()  # n=2: 2**1024 overflows
    assert type(exc_ov.value) is FloatingPointError
    assert torch.equal(p3, snap3)
    assert opt_ov.step_count == 1


def test_post_write_invalidation_blocks_reuse() -> None:
    p = nn.Parameter(torch.tensor([3.0e38], dtype=torch.float32))
    opt = ScheduleFreeAdamW([p], lr=3.0e38, betas=(0.9, 0.999))
    opt.train()
    p.grad = torch.tensor([-1.0], dtype=torch.float32)
    with pytest.raises(FloatingPointError):
        opt.step()
    assert opt.is_invalidated is True
    with pytest.raises(RuntimeError, match="invalidated"):
        opt.step()
    with pytest.raises(RuntimeError, match="invalidated"):
        opt.eval()
    with pytest.raises(RuntimeError, match="invalidated"):
        opt.state_dict()
    with pytest.raises(RuntimeError, match="invalidated"):
        opt.validate_live_integrity()


def test_raw_state_dict_round_trip_both_modes_and_storage_aliasing() -> None:
    for mode in ("train", "eval"):
        p = nn.Parameter(torch.tensor([1.5, -0.5], dtype=torch.float64))
        opt = ScheduleFreeAdamW([p], lr=0.01, warmup_steps=3)
        opt.train()
        for _ in range(3):
            p.grad = torch.tensor([0.2, -0.3], dtype=torch.float64)
            opt.step()
        if mode == "eval":
            opt.eval()
        sd = copy.deepcopy(opt.state_dict())
        p_snap = p.detach().clone()

        p_new = nn.Parameter(p_snap.clone())
        opt_new = ScheduleFreeAdamW([p_new], lr=0.05, warmup_steps=0)
        opt_new.load_state_dict(sd)
        assert opt_new.is_training is (mode == "train")
        assert opt_new.step_count == 3
        assert torch.equal(p_new, p_snap)
        assert torch.equal(opt_new.state[p_new]["z"], opt.state[p]["z"])
        assert torch.equal(opt_new.state[p_new]["exp_avg_sq"], opt.state[p]["exp_avg_sq"])

    # Overlapping writable storage views MUST be rejected; disjoint views are permitted.
    base = torch.arange(6, dtype=torch.float64)
    p_a = nn.Parameter(base[:4])
    p_b = nn.Parameter(base[2:])
    with pytest.raises(ValueError, match="overlapping writable storage"):
        ScheduleFreeAdamW([p_a, p_b], lr=0.01)

    p_left = nn.Parameter(base[:3])
    p_right = nn.Parameter(base[3:])
    opt_disjoint = ScheduleFreeAdamW([p_left, p_right], lr=0.01)
    opt_disjoint.train()
    p_left.grad = torch.ones(3, dtype=torch.float64)
    p_right.grad = torch.full((3,), -0.5, dtype=torch.float64)
    opt_disjoint.step()
    opt_disjoint.eval()
    assert torch.isfinite(p_left).all() and torch.isfinite(p_right).all()

    # Internally overlapping strided view and partial-byte aliases MUST be rejected.
    base_strided = torch.arange(8, dtype=torch.float64)
    p_self_overlap = nn.Parameter(base_strided.as_strided((2, 2), (1, 1)))
    with pytest.raises(ValueError, match="overlapping writable storage"):
        ScheduleFreeAdamW([p_self_overlap], lr=0.01)

    raw_buf = bytearray(16)
    p_unaligned_0 = nn.Parameter(torch.frombuffer(raw_buf, dtype=torch.float32, count=2, offset=0))
    p_unaligned_1 = nn.Parameter(torch.frombuffer(raw_buf, dtype=torch.float32, count=2, offset=1))
    with pytest.raises(ValueError, match="overlapping writable storage"):
        ScheduleFreeAdamW([p_unaligned_0, p_unaligned_1], lr=0.01)


def test_option_dtype_and_state_validation_rejections() -> None:
    p = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    with pytest.raises(ValueError, match="lr"):
        ScheduleFreeAdamW([p], lr=0.0)
    with pytest.raises(ValueError, match="betas"):
        ScheduleFreeAdamW([p], lr=0.01, betas=(0.0, 0.999))
    with pytest.raises(ValueError, match="betas"):
        ScheduleFreeAdamW([p], lr=0.01, betas=(1e-320, 0.999))
    with pytest.raises(ValueError, match="betas"):
        ScheduleFreeAdamW([p], lr=0.01, betas=(0.9, 1.0))
    with pytest.raises(ValueError, match="eps"):
        ScheduleFreeAdamW([p], lr=0.01, eps=1e-12)
    with pytest.raises(ValueError, match="warmup_steps"):
        ScheduleFreeAdamW([p], lr=0.01, warmup_steps=True)
    with pytest.raises(ValueError, match="warmup_steps"):
        ScheduleFreeAdamW([p], lr=0.01, warmup_steps=-1)
    with pytest.raises(ValueError, match="r"):
        ScheduleFreeAdamW([p], lr=0.01, r=-0.1)
    with pytest.raises(ValueError, match="weight_lr_power"):
        ScheduleFreeAdamW([p], lr=0.01, weight_lr_power=-1.0)
    with pytest.raises(ValueError, match="float32 or float64"):
        ScheduleFreeAdamW([nn.Parameter(torch.ones(2, dtype=torch.bfloat16))], lr=0.01)
    with pytest.raises(ValueError, match="float32 or float64"):
        ScheduleFreeAdamW([nn.Parameter(torch.ones(2, dtype=torch.float16))], lr=0.01)
    with pytest.raises(ValueError, match="Duplicate"):
        ScheduleFreeAdamW([{"params": [p]}, {"params": [p]}], lr=0.01)
    with pytest.raises(ValueError, match="empty parameter list"):
        ScheduleFreeAdamW([], lr=0.01)
    with pytest.raises(ValueError, match="at least one parameter"):
        ScheduleFreeAdamW([{"params": []}], lr=0.01)

    # Corrupt load_state_dict rejections (unpaired keys, negative variance, bad k=0 sentinels).
    opt = ScheduleFreeAdamW([p], lr=0.01)
    opt.train()
    p.grad = torch.ones_like(p)
    opt.step()
    opt.eval()
    good_sd = opt.state_dict()

    bad_unpaired = copy.deepcopy(good_sd)
    del bad_unpaired["state"][0]["exp_avg_sq"]
    with pytest.raises(ValueError, match="state keys"):
        opt.load_state_dict(bad_unpaired)

    bad_neg = copy.deepcopy(good_sd)
    bad_neg["state"][0]["exp_avg_sq"].fill_(-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        opt.load_state_dict(bad_neg)

    bad_zero = copy.deepcopy(good_sd)
    bad_zero["param_groups"][0]["k"] = 0
    with pytest.raises(ValueError, match="weight_sum"):
        opt.load_state_dict(bad_zero)


def test_negative_variance_precedence_fp32_scalar_overflow_and_batched_sync_count() -> None:
    # 1. Negative exp_avg_sq + NaN gradient raises FloatingPointError (NOT ValueError or NonFiniteGradientError).
    p = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
    opt = ScheduleFreeAdamW([p], lr=0.01)
    opt.train()
    p.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
    opt.step()
    opt.state[p]["exp_avg_sq"][0] = -1e-6
    p.grad = torch.tensor([float("nan"), 0.1], dtype=torch.float32)
    with pytest.raises(FloatingPointError) as exc_neg:
        opt.step()
    assert type(exc_neg.value) is FloatingPointError
    assert not opt.is_invalidated

    # 1b. Corrupted state on a parameter with grad=None still raises FloatingPointError before NaN grad on another param.
    p_a = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    p_b = nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
    opt_ab = ScheduleFreeAdamW([p_a, p_b], lr=0.01)
    opt_ab.train()
    p_a.grad = torch.tensor([0.5], dtype=torch.float32)
    p_b.grad = torch.tensor([0.5], dtype=torch.float32)
    opt_ab.step()
    opt_ab.state[p_b]["exp_avg_sq"][0] = -1e-6
    p_a.grad = torch.tensor([float("nan")], dtype=torch.float32)
    p_b.grad = None
    with pytest.raises(FloatingPointError) as exc_missing_grad:
        opt_ab.step()
    assert type(exc_missing_grad.value) is FloatingPointError
    assert opt_ab.step_count == 1
    assert not opt_ab.is_invalidated

    # 2. FP32 working-dtype overflow (lr=1e40, weight_decay=1e100) and non-zero underflow-to-zero
    #    (lr=1e-46, weight_decay=1e-46, beta2=1e-46) raise FloatingPointError BEFORE modifying state,
    #    while exact FP32 subnormal lr=1e-45 and exact zero weight_decay=0.0 / beta2=0.0 succeed.
    for kw in (
        {"lr": 1e40},
        {"lr": 0.01, "weight_decay": 1e100},
        {"lr": 1e-46},
        {"lr": 0.01, "weight_decay": 1e-46},
        {"lr": 0.01, "betas": (0.9, 1e-46)},
    ):
        p_ov = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        opt_ov = ScheduleFreeAdamW([p_ov], **kw)
        opt_ov.train()
        p_ov.grad = torch.tensor([0.5], dtype=torch.float32)
        with pytest.raises(FloatingPointError) as exc_ov:
            opt_ov.step()
        assert type(exc_ov.value) is FloatingPointError
        assert len(opt_ov.state) == 0
        assert opt_ov.step_count == 0
        assert not opt_ov.is_invalidated

    p_sub = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    opt_sub = ScheduleFreeAdamW([p_sub], lr=1e-45, betas=(0.9, 0.0), weight_decay=0.0)
    opt_sub.train()
    p_sub.grad = torch.tensor([0.5], dtype=torch.float32)
    opt_sub.step()
    assert opt_sub.step_count == 1

    # 2b. FP32 eval() projection scalar overflow (beta1=1e-41 -> 1 - 1/beta1 overflows float32) rejects pre-write
    #     without mutating a preceding normal group or invalidating the optimizer.
    p_g0 = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    p_g1 = nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float32))
    opt_proj_ov = ScheduleFreeAdamW(
        [{"params": [p_g0], "betas": (0.9, 0.999)}, {"params": [p_g1], "betas": (1e-41, 0.999)}],
        lr=0.01,
    )
    opt_proj_ov.train()
    p_g0.grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
    p_g1.grad = torch.tensor([0.25, -0.25], dtype=torch.float32)
    opt_proj_ov.step()
    p_g0_snap = p_g0.detach().clone()
    p_g1_snap = p_g1.detach().clone()
    with pytest.raises(FloatingPointError, match="projection weight"):
        opt_proj_ov.eval()
    assert opt_proj_ov.is_training is True
    assert not opt_proj_ov.is_invalidated
    assert torch.equal(p_g0, p_g0_snap)
    assert torch.equal(p_g1, p_g1_snap)

    # 3. Steady-state 32-parameter step(), eval(), and validate_live_integrity() perform O(1) host-device syncs (not O(N)).
    params = [nn.Parameter(torch.randn(8, 8, dtype=torch.float32)) for _ in range(32)]
    opt_many = ScheduleFreeAdamW(params, lr=0.01)
    opt_many.train()
    for param in params:
        param.grad = torch.randn_like(param)
    opt_many.step()  # initialize state
    for param in params:
        param.grad = torch.randn_like(param)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        opt_many.step()
    counts = {evt.key: evt.count for evt in prof.key_averages()}
    assert counts.get("aten::item", 0) <= 4
    assert counts.get("aten::any", 0) <= 4

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof_eval:
        opt_many.eval()
    eval_counts = {evt.key: evt.count for evt in prof_eval.key_averages()}
    assert eval_counts.get("aten::item", 0) <= 4
    assert eval_counts.get("aten::any", 0) <= 4

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof_val:
        opt_many.validate_live_integrity(require_eval_mode=True)
    val_counts = {evt.key: evt.count for evt in prof_val.key_averages()}
    assert val_counts.get("aten::item", 0) <= 4
    assert val_counts.get("aten::any", 0) <= 4

    # 4. Live non-finite parameter rejected by validate_live_integrity().
    params[0].data[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        opt_many.validate_live_integrity(require_eval_mode=True)
