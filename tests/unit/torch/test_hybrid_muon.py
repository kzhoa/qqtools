"""Unit and numerical tests for ``qqtools.torch.optim.HybridMuon`` and ``NonFiniteGradientError``."""

from __future__ import annotations

import copy
import math
from unittest import mock

import pytest
import torch
import torch.nn as nn

from qqtools.torch.optim import HybridMuon, NonFiniteGradientError
from qqtools.torch.optim.hybrid_muon import HYBRID_MUON_KIND, _cuda_supports_native_bf16


def _make_hybrid_pair(dtype=torch.float32, device="cpu"):
    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(16, 12, dtype=dtype, device=device))
    b = nn.Parameter(torch.randn(16, dtype=dtype, device=device))
    return w, b


def test_constructor_validation_and_group_metadata():
    w, b = _make_hybrid_pair()
    opt = HybridMuon(
        [
            {"params": [w], "use_muon": True},
            {"params": [b], "use_muon": False, "weight_decay": 0.0},
        ],
        lr=1e-3,
        weight_decay=0.01,
    )
    assert opt.param_groups[0]["qqtools_kind"] == HYBRID_MUON_KIND
    assert opt.param_groups[1]["qqtools_kind"] == HYBRID_MUON_KIND
    assert opt.param_groups[0]["use_muon"] is True
    assert opt.param_groups[0]["decay_exempt"] is False
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert opt.param_groups[1]["use_muon"] is False
    assert opt.param_groups[1]["decay_exempt"] is False
    assert opt.param_groups[1]["weight_decay"] == 0.0

    # Explicit decay_exempt=True does NOT override explicit Python weight_decay.
    opt_explicit = HybridMuon(
        [{"params": [w], "use_muon": True, "decay_exempt": True, "weight_decay": 0.05}],
        lr=1e-3,
    )
    assert opt_explicit.param_groups[0]["decay_exempt"] is True
    assert opt_explicit.param_groups[0]["weight_decay"] == pytest.approx(0.05)

    # Manual eligibility accepts small nondegenerate 2D matrices (min(shape) == 2).
    small_2x2 = nn.Parameter(torch.randn(2, 2))
    small_2x7 = nn.Parameter(torch.randn(2, 7))
    small_7x2 = nn.Parameter(torch.randn(7, 2))
    opt_small = HybridMuon([{"params": [small_2x2, small_2x7, small_7x2], "use_muon": True}], lr=1e-3)
    assert len(opt_small.param_groups[0]["params"]) == 3

    # Reject raw parameter iterable, missing use_muon, duplicates, empty set, bad shapes/dtypes.
    with pytest.raises(TypeError, match="use_muon"):
        HybridMuon([w, b], lr=1e-3)
    with pytest.raises(ValueError, match="use_muon"):
        HybridMuon([{"params": [w]}], lr=1e-3)
    with pytest.raises(ValueError, match="Duplicate"):
        HybridMuon([{"params": [w], "use_muon": True}, {"params": [w], "use_muon": False}], lr=1e-3)
    with pytest.raises(ValueError, match="empty"):
        HybridMuon([{"params": [], "use_muon": True}], lr=1e-3)
    for bad_shape in ((16,), (1, 16), (16, 1), (4, 4, 4)):
        bad_p = nn.Parameter(torch.randn(*bad_shape))
        with pytest.raises(ValueError, match="2D matrix"):
            HybridMuon([{"params": [bad_p], "use_muon": True}], lr=1e-3)

    # Reject bad hyperparameters and booleans masquerading as numbers.
    with pytest.raises(ValueError, match="lr"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=True)
    with pytest.raises(ValueError, match="lr"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=float("nan"))
    with pytest.raises(ValueError, match="nesterov"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, momentum=0.0, nesterov=True)
    with pytest.raises(ValueError, match="momentum"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, momentum=1.0)
    with pytest.raises(ValueError, match="ns_steps"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, ns_steps=True)
    with pytest.raises(ValueError, match="ns_steps"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, ns_steps=0)
    with pytest.raises(ValueError, match="ns_dtype"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, ns_dtype="float16")
    with pytest.raises(ValueError, match="eps"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, eps=1e-12)
    with pytest.raises(ValueError, match="adamw_lr_scale"):
        HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, adamw_lr_scale=0.0)

    # Sparse & complex tensors rejected.
    sparse_p = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4))
    with pytest.raises(ValueError, match="sparse"):
        HybridMuon([{"params": [sparse_p], "use_muon": False}], lr=1e-3)
    complex_p = nn.Parameter(torch.randn(4, 4, dtype=torch.complex64))
    with pytest.raises(ValueError, match="complex"):
        HybridMuon([{"params": [complex_p], "use_muon": False}], lr=1e-3)


@pytest.mark.parametrize("shape", [(32, 8), (8, 32), (16, 16), (2, 8), (8, 2)])
@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_numerical_shapes_momentum_and_matched_rms(shape, nesterov):
    torch.manual_seed(123)
    p = nn.Parameter(torch.randn(*shape, dtype=torch.float64))
    p_orig = p.detach().clone()
    ptr_before = p.data_ptr()
    lr = 0.01
    wd = 0.1
    opt = HybridMuon(
        [{"params": [p], "use_muon": True}],
        lr=lr,
        weight_decay=wd,
        momentum=0.9,
        nesterov=nesterov,
        ns_steps=5,
        ns_dtype="auto",
    )
    g = torch.randn(*shape, dtype=torch.float64)
    p.grad = g.clone()
    opt.step()

    assert p.data_ptr() == ptr_before
    assert torch.equal(p.grad, g)
    assert torch.isfinite(p).all()

    # Implied step direction O from P_new = (1 - lr * wd) * P_orig - lr * 0.2 * sqrt(max(A, B)) * O
    implied_delta = (1.0 - lr * wd) * p_orig - p.detach()
    implied_o = implied_delta / (lr * 0.2 * math.sqrt(max(shape)))
    # Singular values of quintic NS orthogonalization should cluster tightly around 1.
    svals = torch.linalg.svdvals(implied_o)
    assert torch.all(svals > 0.5) and torch.all(svals < 1.5)
    # Effective update RMS of 0.2 * sqrt(max(A,B)) * O is near 0.2.
    scaled_rms = (implied_delta / lr).pow(2).mean().sqrt().item()
    assert 0.12 < scaled_rms < 0.28


@pytest.mark.parametrize("grad_scale", [0.0, 1e-30, 1e30])
def test_muon_zero_tiny_and_extreme_gradients_are_finite(grad_scale):
    torch.manual_seed(7)
    p = nn.Parameter(torch.randn(12, 8, dtype=torch.float32))
    p_before = p.detach().clone()
    opt = HybridMuon([{"params": [p], "use_muon": True}], lr=1e-2, weight_decay=0.0, momentum=0.9, nesterov=True)
    p.grad = torch.randn_like(p) * grad_scale
    opt.step()

    assert torch.isfinite(p).all()
    assert torch.isfinite(opt.state[p]["momentum_buffer"]).all()
    if grad_scale == 0.0:
        assert torch.equal(p.detach(), p_before)
    elif grad_scale == 1e30:
        # Overflow-free normalization yields bounded step regardless of 1e30 grad magnitude.
        step_rms = (p.detach() - p_before).pow(2).mean().sqrt().item()
        assert 1e-4 < step_rms < 1e-1


def test_muon_zero_momentum_without_nesterov():
    torch.manual_seed(5)
    p = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
    opt = HybridMuon([{"params": [p], "use_muon": True}], lr=1e-2, momentum=0.0, nesterov=False)
    p.grad = torch.randn_like(p)
    opt.step()
    assert torch.isfinite(p).all()
    assert torch.equal(opt.state[p]["momentum_buffer"], p.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("adamw_lr_scale", [1.0, 0.25])
def test_auxiliary_adamw_matches_torch_adamw(dtype, amsgrad, adamw_lr_scale):
    torch.manual_seed(99)
    p_hybrid = nn.Parameter(torch.randn(20, dtype=dtype))
    p_ref = nn.Parameter(p_hybrid.detach().clone())

    lr = 2e-3
    wd = 0.05
    betas = (0.85, 0.98)
    eps = 1e-7

    opt_hybrid = HybridMuon(
        [{"params": [p_hybrid], "use_muon": False}],
        lr=lr,
        weight_decay=wd,
        betas=betas,
        eps=eps,
        amsgrad=amsgrad,
        adamw_lr_scale=adamw_lr_scale,
    )
    opt_ref = torch.optim.AdamW(
        [p_ref],
        lr=lr * adamw_lr_scale,
        weight_decay=wd,
        betas=betas,
        eps=eps,
        amsgrad=amsgrad,
        foreach=False,
    )

    for _ in range(5):
        g = torch.randn_like(p_hybrid)
        p_hybrid.grad = g.clone()
        p_ref.grad = g.clone()
        opt_hybrid.step()
        opt_ref.step()

    tol = 1e-12 if dtype == torch.float64 else 1e-6
    assert torch.allclose(p_hybrid.detach(), p_ref.detach(), rtol=tol, atol=tol)
    assert opt_hybrid.state[p_hybrid]["step"] == 5


def test_missing_grad_vs_zero_grad_and_zero_lr():
    w1, b1 = _make_hybrid_pair()
    w2 = nn.Parameter(torch.randn(16, 12))
    w1_orig = w1.detach().clone()
    w2_orig = w2.detach().clone()
    b1_orig = b1.detach().clone()

    opt = HybridMuon(
        [
            {"params": [w1, w2], "use_muon": True},
            {"params": [b1], "use_muon": False},
        ],
        lr=0.0,
        weight_decay=0.1,
    )
    # w2 has grad=None -> untouched, no state allocated.
    # w1 and b1 have present grads at lr=0.0 -> state advances, weights untouched.
    w1.grad = torch.ones_like(w1)
    b1.grad = torch.zeros_like(b1)
    opt.step()

    assert w2 not in opt.state
    assert w1 in opt.state
    assert b1 in opt.state and opt.state[b1]["step"] == 1
    assert torch.equal(w1.detach(), w1_orig)
    assert torch.equal(w2.detach(), w2_orig)
    assert torch.equal(b1.detach(), b1_orig)


def test_closure_and_enclosing_autocast_disabled():
    w, b = _make_hybrid_pair()
    opt = HybridMuon([{"params": [w], "use_muon": True}, {"params": [b], "use_muon": False}], lr=1e-3)
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        assert torch.is_grad_enabled()
        opt.zero_grad()
        loss = (w.pow(2).sum() + b.pow(2).sum()) * 0.5
        loss.backward()
        return loss

    # Compare step under enclosing CPU BF16 autocast against plain FP32 step.
    w_ref = nn.Parameter(w.detach().clone())
    b_ref = nn.Parameter(b.detach().clone())
    opt_ref = HybridMuon([{"params": [w_ref], "use_muon": True}, {"params": [b_ref], "use_muon": False}], lr=1e-3)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ret = opt.step(closure)
    assert calls == 1
    assert ret is not None

    w_ref.grad = w.grad.clone()
    b_ref.grad = b.grad.clone()
    opt_ref.step()
    assert torch.equal(w.detach(), w_ref.detach())
    assert torch.equal(b.detach(), b_ref.detach())


def test_ns_dtype_fp32_preservation_and_explicit_bfloat16_rejection():
    w, b = _make_hybrid_pair()
    opt_auto = HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3, ns_dtype="auto")
    w_f32 = nn.Parameter(w.detach().clone())
    opt_f32 = HybridMuon([{"params": [w_f32], "use_muon": True}], lr=1e-3, ns_dtype="float32")
    g = torch.randn_like(w)
    w.grad = g.clone()
    w_f32.grad = g.clone()
    opt_auto.step()
    opt_f32.step()
    assert torch.equal(w.detach(), w_f32.detach())

    # Explicit BF16 rejected on CPU before closure or writes (including all-auxiliary models).
    for group_spec in ([{"params": [w], "use_muon": True}], [{"params": [b], "use_muon": False}]):
        opt_bf16 = HybridMuon(group_spec, lr=1e-3, ns_dtype="bfloat16")
        closure_called = False

        def fail_closure():
            nonlocal closure_called
            closure_called = True
            return torch.tensor(0.0)

        with pytest.raises(ValueError, match="native BF16"):
            opt_bf16.step(fail_closure)
        assert not closure_called

    # Existing structural state corruption is rejected BEFORE closure execution.
    opt_bad_state = HybridMuon([{"params": [w], "use_muon": True}], lr=1e-3)
    opt_bad_state.state[w]["momentum_buffer"] = torch.zeros(2, 2)
    closure_ran = False

    def closure_should_not_run():
        nonlocal closure_ran
        closure_ran = True
        return torch.tensor(0.0)

    with pytest.raises(ValueError, match="momentum_buffer mismatch"):
        opt_bad_state.step(closure_should_not_run)
    assert not closure_ran

    # Standalone load_state_dict rejects reordered parameter IDs [1, 0] and missing saved options.
    m1 = nn.Parameter(torch.randn(8, 8))
    m2 = nn.Parameter(torch.randn(8, 8))
    opt_pair = HybridMuon([{"params": [m1, m2], "use_muon": True}], lr=1e-3, weight_decay=0.1)
    m1.grad = torch.randn_like(m1)
    m2.grad = torch.randn_like(m2)
    opt_pair.step()
    sd_pair = opt_pair.state_dict()
    reordered = copy.deepcopy(sd_pair)
    reordered["param_groups"][0]["params"] = [1, 0]
    with pytest.raises(ValueError, match="sequential integer parameter ID"):
        opt_pair.load_state_dict(reordered)
    missing_wd = copy.deepcopy(sd_pair)
    missing_wd["param_groups"][0].pop("weight_decay")
    with pytest.raises(ValueError, match="missing required HybridMuon option"):
        opt_pair.load_state_dict(missing_wd)

    # Unavailable capability detection (TypeError on including_emulation) treated as unsupported.
    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.device"),
        mock.patch("torch.cuda.is_bf16_supported", side_effect=TypeError("unexpected keyword")),
    ):
        assert _cuda_supports_native_bf16(torch.device("cuda:0")) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_fp32_auto_preservation_and_explicit_bf16():
    torch.manual_seed(11)
    w_auto = nn.Parameter(torch.randn(16, 16, device="cuda", dtype=torch.float32))
    w_f32 = nn.Parameter(w_auto.detach().clone())
    g = torch.randn_like(w_auto)

    opt_auto = HybridMuon([{"params": [w_auto], "use_muon": True}], lr=1e-3, ns_dtype="auto")
    opt_f32 = HybridMuon([{"params": [w_f32], "use_muon": True}], lr=1e-3, ns_dtype="float32")
    w_auto.grad = g.clone()
    w_f32.grad = g.clone()
    opt_auto.step()
    opt_f32.step()
    # Non-narrowing: FP32 under ns_dtype="auto" stays FP32 even on BF16-capable CUDA GPUs.
    assert torch.equal(w_auto.detach(), w_f32.detach())

    if _cuda_supports_native_bf16(torch.device("cuda:0")):
        w_bf = nn.Parameter(w_auto.detach().clone())
        opt_bf = HybridMuon([{"params": [w_bf], "use_muon": True}], lr=1e-3, ns_dtype="bfloat16")
        w_bf.grad = g.clone()
        opt_bf.step()
        assert torch.isfinite(w_bf).all()
        assert opt_bf.state[w_bf]["momentum_buffer"].dtype == torch.float32


def test_promoted_state_load_state_dict_avoids_low_precision_downgrade():
    torch.manual_seed(42)
    w = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    b = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    opt = HybridMuon(
        [{"params": [w], "use_muon": True}, {"params": [b], "use_muon": False}],
        lr=1e-3,
        amsgrad=True,
    )
    w.grad = torch.randn_like(w)
    b.grad = torch.randn_like(b)
    opt.step()

    # Inject sub-BF16 precision detail into FP32 promoted state to verify zero BF16 round-trip.
    exact_buf = opt.state[w]["momentum_buffer"].clone() + 1.234567e-5
    exact_exp_avg = opt.state[b]["exp_avg"].clone() + 2.345678e-5
    opt.state[w]["momentum_buffer"].copy_(exact_buf)
    opt.state[b]["exp_avg"].copy_(exact_exp_avg)

    sd = opt.state_dict()
    w2 = nn.Parameter(w.detach().clone())
    b2 = nn.Parameter(b.detach().clone())
    opt2 = HybridMuon(
        [{"params": [w2], "use_muon": True}, {"params": [b2], "use_muon": False}],
        lr=1e-3,
        amsgrad=True,
    )
    opt2.load_state_dict(sd)

    assert opt2.state[w2]["momentum_buffer"].dtype == torch.float32
    assert opt2.state[b2]["exp_avg"].dtype == torch.float32
    assert torch.equal(opt2.state[w2]["momentum_buffer"], exact_buf)
    assert torch.equal(opt2.state[b2]["exp_avg"], exact_exp_avg)

    # Corrupt state_dict rejected atomically without mutating live state.
    bad_sd = copy.deepcopy(sd)
    bad_sd["state"][1]["exp_avg_sq"] = -torch.ones_like(bad_sd["state"][1]["exp_avg_sq"])
    with pytest.raises(ValueError, match="non-negative"):
        opt2.load_state_dict(bad_sd)
    assert torch.equal(opt2.state[b2]["exp_avg"], exact_exp_avg)


def test_non_finite_gradient_zero_mutation_and_state_corruption_precedence():
    torch.manual_seed(21)
    w1 = nn.Parameter(torch.randn(8, 8))
    w2 = nn.Parameter(torch.randn(8, 8))
    b1 = nn.Parameter(torch.randn(8))
    b2 = nn.Parameter(torch.randn(8))

    opt = HybridMuon(
        [
            {"params": [w1, w2], "use_muon": True},
            {"params": [b1, b2], "use_muon": False},
        ],
        lr=1e-2,
        weight_decay=0.05,
    )

    # Warm up state on w1 and b1 only (leave w2 and b2 uninitialized to test defaultdict preservation).
    w1.grad = torch.randn_like(w1)
    b1.grad = torch.randn_like(b1)
    opt.step()

    w1_snap = w1.detach().clone()
    w2_snap = w2.detach().clone()
    b1_snap = b1.detach().clone()
    b2_snap = b2.detach().clone()
    w1_buf_snap = opt.state[w1]["momentum_buffer"].clone()
    b1_avg_snap = opt.state[b1]["exp_avg"].clone()
    b1_sq_snap = opt.state[b1]["exp_avg_sq"].clone()
    b1_step_snap = opt.state[b1]["step"]
    state_keys_snap = set(opt.state.keys())

    # Inject NaN into the LAST parameter of the LAST group.
    w1.grad = torch.randn_like(w1)
    w2.grad = torch.randn_like(w2)
    b1.grad = torch.randn_like(b1)
    b2.grad = torch.randn_like(b2)
    b2.grad[-1] = float("nan")

    with pytest.raises(NonFiniteGradientError) as exc_info:
        opt.step()
    assert isinstance(exc_info.value, FloatingPointError)

    # Exact preservation across all parameters, state keys, tensors, and counters.
    assert torch.equal(w1.detach(), w1_snap)
    assert torch.equal(w2.detach(), w2_snap)
    assert torch.equal(b1.detach(), b1_snap)
    assert torch.equal(b2.detach(), b2_snap)
    assert set(opt.state.keys()) == state_keys_snap
    assert w2 not in opt.state and b2 not in opt.state
    assert torch.equal(opt.state[w1]["momentum_buffer"], w1_buf_snap)
    assert torch.equal(opt.state[b1]["exp_avg"], b1_avg_snap)
    assert torch.equal(opt.state[b1]["exp_avg_sq"], b1_sq_snap)
    assert opt.state[b1]["step"] == b1_step_snap

    # Existing state corruption takes precedence over bad gradient -> plain FloatingPointError (NOT NonFiniteGradientError).
    opt.state[w1]["momentum_buffer"][0, 0] = float("inf")
    with pytest.raises(FloatingPointError) as exc_info2:
        opt.step()
    assert type(exc_info2.value) is FloatingPointError

    # Post-write cast overflow on FP16 raises plain FloatingPointError.
    p_fp16 = nn.Parameter(torch.full((8, 8), 60000.0, dtype=torch.float16))
    opt_fp16 = HybridMuon([{"params": [p_fp16], "use_muon": True}], lr=1e5, weight_decay=0.0)
    p_fp16.grad = torch.randn_like(p_fp16)
    with pytest.raises(FloatingPointError) as exc_info3:
        opt_fp16.step()
    assert type(exc_info3.value) is FloatingPointError


def test_fixed_seed_regression_convergence():
    torch.manual_seed(2027)
    x = torch.randn(64, 16)
    target = torch.sin(x[:, :3]) + 0.5 * x[:, 3:6]

    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.LayerNorm(32),
        nn.GELU(),
        nn.Linear(32, 32),
        nn.GELU(),
        nn.Linear(32, 3),
    )
    muon_params = [model[0].weight, model[3].weight]
    muon_ids = {id(p) for p in muon_params}
    adamw_params = [p for p in model.parameters() if id(p) not in muon_ids]
    opt = HybridMuon(
        [
            {"params": muon_params, "use_muon": True},
            {"params": adamw_params, "use_muon": False},
        ],
        lr=1e-2,
        weight_decay=1e-3,
    )

    initial_loss = nn.functional.mse_loss(model(x), target).item()
    for _ in range(80):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), target)
        loss.backward()
        opt.step()
    final_loss = nn.functional.mse_loss(model(x), target).item()
    assert final_loss < initial_loss * 0.1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_batched_shape_buckets_match_single_matrix_reference(dtype):
    from qqtools.torch.optim.hybrid_muon import _newton_schulz_orthogonalize, _work_dtype_for

    torch.manual_seed(314)
    # Mix square, tall (16x8), and wide (8x16) so tall+wide share the (8, 16) oriented bucket,
    # plus zero, tiny, and extreme gradients in the same bucket!
    shapes = [(12, 12), (12, 12), (16, 8), (8, 16), (16, 8), (8, 16)]
    scales = [1.0, 0.0, 1.0, 1e-25 if dtype != torch.bfloat16 else 1e-4, 1e20 if dtype != torch.bfloat16 else 1e3, 1.0]
    batched_params = [nn.Parameter(torch.randn(*s, dtype=dtype)) for s in shapes]
    ref_params = [nn.Parameter(p.detach().clone()) for p in batched_params]
    grads = [torch.randn_like(p) * sc for p, sc in zip(batched_params, scales, strict=True)]

    lr, wd, momentum = 0.01, 0.05, 0.9
    opt_batched = HybridMuon(
        [{"params": batched_params, "use_muon": True}],
        lr=lr,
        weight_decay=wd,
        momentum=momentum,
        nesterov=True,
        ns_steps=5,
        ns_dtype="auto",
    )
    # Reference: one independent HybridMuon per single parameter (forces B == 1 single-matrix path).
    ref_opts = [
        HybridMuon(
            [{"params": [p], "use_muon": True}],
            lr=lr,
            weight_decay=wd,
            momentum=momentum,
            nesterov=True,
            ns_steps=5,
            ns_dtype="auto",
        )
        for p in ref_params
    ]

    for _ in range(3):
        for p_b, p_r, g in zip(batched_params, ref_params, grads, strict=True):
            p_b.grad = g.clone()
            p_r.grad = g.clone()
        opt_batched.step()
        for ro in ref_opts:
            ro.step()

    atol = 1e-12 if dtype == torch.float64 else (1e-5 if dtype == torch.float32 else 2e-2)
    rtol = 1e-12 if dtype == torch.float64 else (1e-5 if dtype == torch.float32 else 2e-2)
    for p_b, p_r in zip(batched_params, ref_params, strict=True):
        assert torch.allclose(p_b.detach(), p_r.detach(), rtol=rtol, atol=atol)

    # Also verify direct _newton_schulz_orthogonalize single-matrix oracle parity.
    work_dt = _work_dtype_for(batched_params[0])
    out_ref = _newton_schulz_orthogonalize(grads[2].to(dtype=work_dt), ns_steps=5, ns_dtype=work_dt, work_dtype=work_dt)
    assert torch.isfinite(out_ref).all()


def test_batched_chunking_and_non_contiguous_strided_grad():
    torch.manual_seed(77)
    params = [nn.Parameter(torch.randn(16, 16)) for _ in range(5)]
    ref_params = [nn.Parameter(p.detach().clone()) for p in params]
    # Include a non-contiguous transposed gradient tensor.
    base_grads = [torch.randn(16, 16).T for _ in range(5)]
    assert not base_grads[0].is_contiguous()

    # Force small chunk boundary (2 matrices per chunk) to exercise multi-chunk path.
    opt_chunked = HybridMuon([{"params": params, "use_muon": True}], lr=1e-2, weight_decay=0.01)
    ref_opts = [HybridMuon([{"params": [p], "use_muon": True}], lr=1e-2, weight_decay=0.01) for p in ref_params]

    for p_c, p_r, g in zip(params, ref_params, base_grads, strict=True):
        p_c.grad = g.clone()
        p_r.grad = g.clone()

    with mock.patch("qqtools.torch.optim.hybrid_muon._MAX_NS_BUCKET_BYTES", 2 * 16 * 16 * 4):
        opt_chunked.step()
    for ro in ref_opts:
        ro.step()

    for p_c, p_r in zip(params, ref_params, strict=True):
        assert torch.allclose(p_c.detach(), p_r.detach(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_muon", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_storage_aliased_parameters_preserve_sequential_updates(use_muon: bool, dtype: torch.dtype):
    """Distinct nn.Parameter instances sharing storage must not lose updates on CPU or CUDA."""
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        # Exact probe: two parameters sharing an all-ones tensor, identical grads, lr=0.1, wd=0.0.
        base = torch.ones((4, 4), device=dev, dtype=dtype)
        p1 = nn.Parameter(base)
        p2 = nn.Parameter(base)
        assert p1 is not p2
        assert p1.untyped_storage().data_ptr() == p2.untyped_storage().data_ptr()

        grad = torch.ones((4, 4), device=dev, dtype=dtype)
        p1.grad = grad.clone()
        p2.grad = grad.clone()

        opt = HybridMuon(
            [{"params": [p1, p2], "use_muon": use_muon}],
            lr=0.1,
            weight_decay=0.0,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            ns_dtype="float32",
        )
        opt.step()

        # Reference: sequential updates on the same shared tensor via two single-param optimizers.
        ref_base = torch.ones((4, 4), device=dev, dtype=dtype)
        r1 = nn.Parameter(ref_base)
        r2 = nn.Parameter(ref_base)
        r1.grad = grad.clone()
        r2.grad = grad.clone()
        for rp in (r1, r2):
            ref_opt = HybridMuon(
                [{"params": [rp], "use_muon": use_muon}],
                lr=0.1,
                weight_decay=0.0,
                momentum=0.95,
                nesterov=True,
                ns_steps=5,
                ns_dtype="float32",
            )
            ref_opt.step()

        atol = 1e-6 if dtype == torch.float32 else 2e-2
        assert torch.allclose(base, ref_base, atol=atol, rtol=1e-4)
        if not use_muon and dtype == torch.float32:
            # Sequential AdamW on ones with unit grads and lr=0.1 updates twice: 1.0 -> 0.9 -> 0.8.
            assert torch.allclose(base, torch.full_like(base, 0.8), atol=1e-5)


def test_fp16_cpu_under_bf16_autocast_finite_and_nan_grads():
    """Pre-write and post-write finite checks must disable enclosing autocast (FP16 CPU under BF16 autocast)."""
    w = nn.Parameter(torch.randn(4, 4, dtype=torch.float16))
    b = nn.Parameter(torch.randn(4, dtype=torch.float16))
    opt = HybridMuon(
        [{"params": [w], "use_muon": True}, {"params": [b], "use_muon": False}],
        lr=1e-2,
        weight_decay=0.01,
    )
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        w.grad = torch.randn_like(w)
        b.grad = torch.randn_like(b)
        opt.step()
    assert torch.isfinite(w).all() and torch.isfinite(b).all()

    w_snap = w.detach().clone()
    b_snap = b.detach().clone()
    buf_snap = opt.state[w]["momentum_buffer"].detach().clone()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        w.grad = torch.full_like(w, float("nan"))
        b.grad = torch.randn_like(b)
        with pytest.raises(NonFiniteGradientError):
            opt.step()
    assert torch.equal(w.detach(), w_snap)
    assert torch.equal(b.detach(), b_snap)
    assert torch.equal(opt.state[w]["momentum_buffer"], buf_snap)


@pytest.mark.parametrize("amsgrad", [False, True])
def test_auxiliary_adamw_chunking_parity_and_bounded_cuda_memory(amsgrad: bool):
    """Chunked auxiliary AdamW matches per-tensor updates and caps temporary CUDA scratch."""
    torch.manual_seed(123)
    params = [nn.Parameter(torch.randn(16, 16, dtype=torch.float16)) for _ in range(7)]
    ref_params = [nn.Parameter(p.detach().clone()) for p in params]
    grads = [torch.randn(16, 16, dtype=torch.float16) for _ in range(7)]

    opt_chunked = HybridMuon([{"params": params, "use_muon": False}], lr=1e-2, weight_decay=0.05, amsgrad=amsgrad)
    ref_opts = [
        HybridMuon([{"params": [p], "use_muon": False}], lr=1e-2, weight_decay=0.05, amsgrad=amsgrad)
        for p in ref_params
    ]

    for _ in range(2):
        for pc, pr, g in zip(params, ref_params, grads, strict=True):
            pc.grad = g.clone()
            pr.grad = g.clone()
        with mock.patch("qqtools.torch.optim.hybrid_muon._MAX_NS_BUCKET_BYTES", 2 * 16 * 16 * 4 * 3):
            opt_chunked.step()
        for ro in ref_opts:
            ro.step()

    for pc, pr in zip(params, ref_params, strict=True):
        assert torch.allclose(pc.detach(), pr.detach(), rtol=1e-3, atol=1e-3)

    if torch.cuda.is_available() and not amsgrad:
        dev = torch.device("cuda")
        aux_params = [nn.Parameter(torch.randn(512, 512, device=dev, dtype=torch.float16)) for _ in range(64)]
        for p in aux_params:
            p.grad = torch.randn_like(p)
        aux_opt = HybridMuon([{"params": aux_params, "use_muon": False}], lr=1e-3, weight_decay=0.01)
        aux_opt.step()  # Materialize steady-state FP32 moments.
        torch.cuda.synchronize(dev)
        baseline_bytes = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        aux_opt.step()
        torch.cuda.synchronize(dev)
        extra_peak_mib = (torch.cuda.max_memory_allocated(dev) - baseline_bytes) / (1024**2)
        # Unchunked 64x FP16 512x512 would allocate ~192 MiB scratch; chunked stays <= 24 MiB.
        assert extra_peak_mib < 24.0, f"Unexpected auxiliary scratch peak: {extra_peak_mib:.1f} MiB"


def test_state_none_entry_rejected_before_closure_and_writes():
    w = nn.Parameter(torch.randn(4, 4))
    w_before = w.detach().clone()
    opt = HybridMuon([{"params": [w], "use_muon": True}], lr=1e-2)
    opt.state[w] = None  # type: ignore[assignment]
    called = False

    def closure():
        nonlocal called
        called = True
        return torch.tensor(0.0)

    w.grad = torch.randn_like(w)
    with pytest.raises(ValueError, match="mapping"):
        opt.step(closure)
    assert not called
    assert torch.equal(w.detach(), w_before)


@pytest.mark.parametrize("missing_key", ["lr", "momentum", "ns_steps", "adamw_lr_scale", "decay_exempt"])
def test_missing_required_group_option_raises_value_error_not_key_error(missing_key: str):
    w = nn.Parameter(torch.randn(4, 4))
    w_before = w.detach().clone()
    opt = HybridMuon([{"params": [w], "use_muon": True}], lr=1e-2)
    opt.param_groups[0].pop(missing_key)
    called = False

    def closure():
        nonlocal called
        called = True
        return torch.tensor(0.0)

    w.grad = torch.randn_like(w)
    with pytest.raises(ValueError, match="missing required"):
        opt.step(closure)
    assert not called
    assert torch.equal(w.detach(), w_before)


def test_mutated_construction_role_rejected_in_step_before_closure():
    w = nn.Parameter(torch.randn(4, 4))
    w_before = w.detach().clone()
    opt = HybridMuon([{"params": [w], "use_muon": True}], lr=1e-2)
    opt.param_groups[0]["use_muon"] = False
    called = False

    def closure():
        nonlocal called
        called = True
        return torch.tensor(0.0)

    w.grad = torch.randn_like(w)
    with pytest.raises(ValueError, match="role mismatch"):
        opt.step(closure)
    assert not called
    assert torch.equal(w.detach(), w_before)


@pytest.mark.parametrize("use_muon", [True, False])
def test_scalar_overflow_raises_floating_point_error_not_runtime_error(use_muon: bool):
    p = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    opt = HybridMuon([{"params": [p], "use_muon": use_muon}], lr=1e40)
    p.grad = torch.ones_like(p)
    with pytest.raises(FloatingPointError) as exc_info:
        opt.step()
    assert not isinstance(exc_info.value, NonFiniteGradientError)


def test_adamw_eps_scalar_overflow_raises_floating_point_error():
    p = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    opt = HybridMuon([{"params": [p], "use_muon": False}], lr=1e-2, eps=1e40)
    p.grad = torch.ones_like(p)
    with pytest.raises(FloatingPointError) as exc_info:
        opt.step()
    assert not isinstance(exc_info.value, NonFiniteGradientError)


@pytest.mark.parametrize("via_dlpack", [False, True])
def test_mixed_muon_adamw_and_partial_view_storage_aliasing_preserves_sequential_order(via_dlpack: bool):
    """Overlapping AdamW-before-Muon views (including distinct-storage DLPack views) preserve sequential order."""
    torch.manual_seed(99)
    base = torch.randn(4, 8, dtype=torch.float32)
    v_adam = torch.from_dlpack(base[:, 2:6]) if via_dlpack else base[:, 2:6]
    v_muon = torch.from_dlpack(base[:, :4]) if via_dlpack else base[:, :4]
    p_adam = nn.Parameter(v_adam)
    p_muon = nn.Parameter(v_muon)

    # Confirm real memory overlap (and distinct storage base pointers under DLPack).
    p_adam_before = p_adam.data[0, 0].item()
    p_muon.data[0, 2] += 1.0
    assert p_adam.data[0, 0].item() == pytest.approx(p_adam_before + 1.0)
    p_muon.data[0, 2] -= 1.0
    if via_dlpack:
        assert p_adam.untyped_storage().data_ptr() != p_muon.untyped_storage().data_ptr()

    ref_base = base.detach().clone()
    ref_adam = nn.Parameter(ref_base[:, 2:6])
    ref_muon = nn.Parameter(ref_base[:, :4])

    # Put AdamW BEFORE Muon with nonzero weight_decay so reversed device-batching would diverge.
    opt_combined = HybridMuon(
        [
            {"params": [p_adam], "use_muon": False, "weight_decay": 0.1},
            {"params": [p_muon], "use_muon": True, "weight_decay": 0.1},
        ],
        lr=5e-2,
    )
    opt_ref_adam = HybridMuon([{"params": [ref_adam], "use_muon": False, "weight_decay": 0.1}], lr=5e-2)
    opt_ref_muon = HybridMuon([{"params": [ref_muon], "use_muon": True, "weight_decay": 0.1}], lr=5e-2)

    for _ in range(3):
        g_a = torch.randn_like(p_adam)
        g_m = torch.randn_like(p_muon)
        p_adam.grad = g_a.clone()
        p_muon.grad = g_m.clone()
        ref_adam.grad = g_a.clone()
        ref_muon.grad = g_m.clone()
        opt_combined.step()
        opt_ref_adam.step()
        opt_ref_muon.step()

    assert torch.allclose(base, ref_base, rtol=1e-6, atol=1e-6)
