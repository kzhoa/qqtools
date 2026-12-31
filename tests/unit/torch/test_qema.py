import pickle
import warnings
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.qcontext import ctx


class ContextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = ctx.get("mode", "default")
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("bias", torch.tensor(0.0))
        self.register_buffer("scale", torch.tensor(2.0 if self.mode == "alt" else 1.0), persistent=False)

    def forward(self, x):
        return self.scale * self.weight * x + self.bias


class Uncopyable:
    def __deepcopy__(self, memo):
        raise pickle.PickleError("ScriptFunction cannot be pickled")


@pytest.mark.parametrize("use_hook", [False, True])
def test_copy_preserves_resolved_context_and_independent_state(use_hook):
    with ctx(mode="alt"):
        model = ContextModel().double().eval()
    with torch.no_grad():
        model.weight.fill_(3)
        model.bias.fill_(5)

    if use_hook:
        model.resource = Uncopyable()

        def rebuild():
            with ctx(mode=model.mode):
                return ContextModel().double()

        model.clone_structure = Mock(side_effect=rebuild)

    with ctx(mode="default"), warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ema = qEMA(model, device="cpu").eval()
        assert ctx.get("mode") == "default"

    if use_hook:
        model.clone_structure.assert_called_once_with()
    assert ema.module.mode == "alt"
    assert ema.module.weight.device.type == "cpu"
    x = torch.tensor(2.0)
    torch.testing.assert_close(ema(x), torch.tensor(17.0, dtype=torch.float64))
    with torch.no_grad():
        ema.module.weight.zero_()
        ema.module.bias.zero_()
        ema.module.scale.zero_()
    assert model(x).item() == 17


def test_deepcopy_failure_explains_hook_and_preserves_cause():
    model = ContextModel()
    model.resource = Uncopyable()
    with pytest.raises(RuntimeError, match="clone_structure") as error:
        qEMA(model)
    assert isinstance(error.value.__cause__, pickle.PickleError)
    assert "ScriptFunction" in str(error.value.__cause__)


def test_clone_rejects_invalid_result_before_loading():
    model = ContextModel()
    model.load_state_dict = Mock()
    model.clone_structure = Mock(return_value=model)
    with pytest.raises(ValueError):
        qEMA(model)
    model.load_state_dict.assert_not_called()
    model.clone_structure.return_value = None
    with pytest.raises(TypeError):
        qEMA(model)


def test_clone_errors_and_strict_load_failures_propagate():
    model = ContextModel()
    model.clone_structure = Mock(side_effect=LookupError("bad config"))
    with pytest.raises(LookupError, match="bad config"):
        qEMA(model)
    model.clone_structure = nn.Identity
    with pytest.raises(RuntimeError, match="Unexpected key"):
        qEMA(model)


class Affine(nn.Module):
    def __init__(self, reverse=None):
        super().__init__()
        for name in ("b", "a") if reverse == "parameters" else ("a", "b"):
            self.register_parameter(name, nn.Parameter(torch.tensor(1.0 if name == "a" else 5.0)))
        for name in ("offset", "scale") if reverse == "buffers" else ("scale", "offset"):
            self.register_buffer(name, torch.tensor(float(name == "scale")), persistent=name == "scale")

    def forward(self, x):
        return (self.a * x + self.b) * self.scale + self.offset


@pytest.mark.parametrize("reverse,first,actual", [("parameters", "a", "b"), ("buffers", "scale", "offset")])
def test_strict_loading_can_hide_unsafe_update_order(reverse, first, actual):
    model = Affine()
    shadow = Affine(reverse)
    shadow.load_state_dict(model.state_dict(), strict=True)
    assert shadow(2).item() == model(2).item() == 7
    model.clone_structure = lambda: shadow
    with pytest.raises(ValueError, match=reverse) as error:
        qEMA(model)
    assert f"source {first!r}, shadow {actual!r}" in str(error.value)


@pytest.mark.parametrize("extra_on_source", [True, False])
def test_missing_or_extra_nonpersistent_buffer(extra_on_source):
    model = Affine()
    shadow = Affine()
    owner = model if extra_on_source else shadow
    owner.register_buffer("cache", torch.tensor(0), persistent=False)
    model.clone_structure = lambda: shadow
    with pytest.raises(ValueError, match="cache"):
        qEMA(model)


def test_first_update_and_strict_checkpoint_round_trip():
    model = Affine()
    model.clone_structure = Affine
    ema = qEMA(model)
    ema.update()
    assert ema(2).item() == 7
    restored = qEMA(Affine())
    restored.load_state_dict(ema.state_dict(), strict=True)
    assert restored.n_averaged.item() == 1
    assert restored(2).item() == 7


# QQTOOLS-COMPAT-0042
def test_legacy_reconstruction_warns_only_when_selected():
    model = ContextModel()
    with torch.no_grad():
        model.weight.fill_(3)
        model.bias.fill_(5)
    model.get_init_args = Mock(return_value={})
    model.resource = Uncopyable()
    with pytest.warns(FutureWarning, match="get_init_args") as caught:
        ema = qEMA(model)
    assert len(caught) == 1
    assert "clone_structure" in str(caught[0].message)
    assert "1.6.0" in str(caught[0].message)
    assert ema(2).item() == model(2).item()
    model.get_init_args.side_effect = LookupError("legacy failure")
    with pytest.warns(FutureWarning), pytest.raises(LookupError, match="legacy failure"):
        qEMA(model)
    model.clone_structure = ContextModel
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        qEMA(model)
    assert model.get_init_args.call_count == 2


def test_set_decay_preserves_shadow_and_update_count():
    model = ContextModel()
    ema = qEMA(model, decay=0.9)
    ema.update()
    shadow = ema.module
    before = {key: value.clone() for key, value in ema.state_dict().items()}
    ema.set_decay(0.25)
    assert ema.module is shadow
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)
    with torch.no_grad():
        model.weight.fill_(5)
    ema.update()
    assert ema.module.weight.item() == 4
    assert ema.n_averaged.item() == 2


@pytest.mark.parametrize("decay", [True, False, "0.5", None, 0, -0.1, 1, 2, float("nan"), float("inf"), -float("inf")])
def test_set_decay_rejects_invalid_values(decay):
    ema = qEMA(ContextModel())
    original = ema.avg_fn
    with pytest.raises(ValueError, match="decay"):
        ema.set_decay(decay)
    assert ema.avg_fn is original


class _MixedNativeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fp32 = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
        self.bf16 = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
        self.fp16 = nn.Parameter(torch.randn(4, 4, dtype=torch.float16))
        self.cplx = nn.Parameter(torch.randn(4, dtype=torch.complex64))
        self.conv = nn.Conv2d(2, 3, 3).to(memory_format=torch.channels_last)
        self.empty = nn.Parameter(torch.empty(0, dtype=torch.float32))
        self.register_buffer("step", torch.tensor(0, dtype=torch.int64))

    def forward(self, x):
        return x


@pytest.mark.parametrize(
    "device_type",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_native_vectorized_update_parity_and_reinit_on_zero_counter(device_type):
    torch.manual_seed(7)
    device = torch.device(device_type)
    model = _MixedNativeModel().to(device)
    ema = qEMA(model, decay=0.8, device=device)

    expected = {k: p.detach().clone() for k, p in model.named_parameters()}
    ema.update()
    assert ema.n_averaged.item() == 1
    for name, p in ema.module.named_parameters():
        torch.testing.assert_close(p, expected[name], rtol=0, atol=0)

    for step_idx, decay in enumerate((0.8, 0.25), start=1):
        if step_idx == 2:
            ema.set_decay(decay)
        with torch.no_grad():
            for p in model.parameters():
                if p.numel() > 0:
                    p.add_(0.5)
            model.step.fill_(step_idx)
        for name, p in model.named_parameters():
            expected[name].lerp_(p.detach(), 1.0 - decay)
        from unittest.mock import patch

        with patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as foreach_spy:
            ema.update()
            assert foreach_spy.call_count >= 1
        for name, p in ema.module.named_parameters():
            torch.testing.assert_close(p, expected[name], rtol=0, atol=0)
        assert ema.module.step.item() == step_idx

    # Direct mutation of n_averaged back to 0 must re-trigger first-update copy without stale cache.
    with torch.no_grad():
        ema.n_averaged.zero_()
        model.fp32.fill_(9.0)
    ema.update()
    assert ema.n_averaged.item() == 1
    torch.testing.assert_close(ema.module.fp32, torch.full_like(ema.module.fp32, 9.0), rtol=0, atol=0)


def test_native_foreach_eligibility_excludes_stepped_and_special_views():
    class _SpecialViewsModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.contig = nn.Parameter(torch.ones(4, 4))
            base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            self.stepped = nn.Parameter(base[:, ::2])
            self.neg_param = nn.Parameter(torch._neg_view(torch.ones(4)))
            self.conj_param = nn.Parameter(torch.tensor([1.0 + 2.0j, 3.0 - 1.0j]).conj())

        def clone_structure(self):
            shadow = _SpecialViewsModel()
            shadow.stepped = nn.Parameter(torch.zeros(4, 4)[:, ::2])
            shadow.neg_param = nn.Parameter(torch._neg_view(torch.zeros(4)))
            shadow.conj_param = nn.Parameter(torch.zeros(2, dtype=torch.complex64).conj())
            return shadow

    model = _SpecialViewsModel()
    ema = qEMA(model, decay=0.5, device="cpu")
    ema.update()
    with torch.no_grad():
        model.contig.fill_(3.0)
        model.stepped.fill_(5.0)
        model.neg_param.copy_(torch.full((4,), 3.0))
        model.conj_param.copy_(torch.tensor([3.0 + 4.0j, 5.0 - 3.0j]))

    seen_batched_shapes: list[tuple[int, ...]] = []
    orig_foreach = torch._foreach_lerp_

    def record_foreach(dsts, srcs, weight):
        seen_batched_shapes.extend(tuple(t.shape) for t in dsts)
        return orig_foreach(dsts, srcs, weight)

    from unittest.mock import patch

    with patch.object(torch, "_foreach_lerp_", side_effect=record_foreach):
        ema.update()

    # Only contiguous dense param entered _foreach_lerp_; stepped/neg/conj fell back cleanly to scalar lerp_.
    assert seen_batched_shapes == [(4, 4)]
    torch.testing.assert_close(ema.module.contig, torch.full((4, 4), 2.0), rtol=0, atol=0)
    torch.testing.assert_close(
        ema.module.stepped, (torch.arange(16, dtype=torch.float32).reshape(4, 4)[:, ::2] + 5.0) / 2.0
    )
    torch.testing.assert_close(ema.module.neg_param, torch.full((4,), 1.0), rtol=0, atol=0)
    torch.testing.assert_close(ema.module.conj_param, torch.tensor([2.0 + 1.0j, 4.0 - 1.0j]), rtol=0, atol=0)

    # PyTorch builds without removed Tensor.has_names() must remain foreach-eligible.
    import qqtools.plugins.qpipeline.entry_utils.qema as qema_mod

    with patch.object(qema_mod, "_HAS_TENSOR_HAS_NAMES", False):
        assert qema_mod._is_foreach_lerp_eligible(ema.module.contig.detach(), model.contig.detach())


def test_native_custom_avg_fn_and_multi_avg_fn_fallbacks():
    model = Affine()
    ema_custom = qEMA(model, decay=0.5)
    calls = []

    def custom_avg(avg, src, n):
        calls.append(int(n.item()))
        return src.clone()

    ema_custom.avg_fn = custom_avg
    ema_custom.update()
    with torch.no_grad():
        model.a.fill_(9.0)
    ema_custom.update()
    assert calls == [1, 1]
    assert ema_custom.module.a.item() == 9.0

    model2 = Affine()
    ema_multi = qEMA(model2, decay=0.5)
    multi_calls = []

    def custom_multi(avg_list, src_list, n):
        multi_calls.append((len(avg_list), int(n.item())))
        for a, s in zip(avg_list, src_list):
            a.copy_(s)

    ema_multi.avg_fn = None
    ema_multi.multi_avg_fn = custom_multi
    ema_multi.update()
    with torch.no_grad():
        model2.a.fill_(7.0)
    ema_multi.update()
    assert multi_calls == [(2, 1)]
    assert ema_multi.module.a.item() == 7.0


@pytest.mark.parametrize("use_buffers", [False, True])
def test_native_named_buffer_sync_preserves_split_aliases(use_buffers):
    class _AliasedBufferModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            buf_a = torch.tensor(2.0)
            self.register_buffer("a", buf_a)
            self.register_buffer("again", buf_a)
            self.register_buffer("b", torch.tensor(10.0))
            self.register_buffer("non_persist", torch.tensor(4.0), persistent=False)

    model = _AliasedBufferModel()
    ema = qEMA(model, decay=0.5, device="cpu", use_buffers=use_buffers)
    ema.update()

    # Simulate PyTorch .cuda().cpu() splitting aliased buffer 'again' from 'a' on EMA only.
    ema.module._buffers["again"] = ema.module._buffers["again"].clone()
    assert ema.module.a is not ema.module.again

    with torch.no_grad():
        model.a.fill_(2.0)
        model.b.fill_(12.0)
        model.non_persist.fill_(8.0)
    ema.update()

    assert ema.module.a.item() == pytest.approx(2.0)
    assert ema.module.again.item() == pytest.approx(2.0)
    expected_b = 11.0 if use_buffers else 12.0
    expected_np = 6.0 if use_buffers else 8.0
    assert ema.module.b.item() == pytest.approx(expected_b)
    assert ema.module.non_persist.item() == pytest.approx(expected_np)


def test_native_use_buffers_rejects_ambiguous_destination_and_copies_int_bool_buffers():
    class _BNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
            self.register_buffer("flag", torch.tensor([True, False]))

        def forward(self, x):
            return self.net(x)

    model = _BNModel()
    ema = qEMA(model, decay=0.5, device="cpu", use_buffers=True)
    ema.update()
    with torch.no_grad():
        model.net[1].running_mean.fill_(4.0)
        model.net[1].num_batches_tracked.fill_(7)
        model.flag.copy_(torch.tensor([False, True]))
    ema.update()
    torch.testing.assert_close(ema.module.net[1].running_mean, torch.full((4,), 2.0), rtol=0, atol=0)
    assert ema.module.net[1].num_batches_tracked.item() == 7
    assert torch.equal(ema.module.flag, torch.tensor([False, True]))

    # Distinct source buffers targeting the same aliased EMA destination must fail fast
    # for both use_buffers modes, even when initial values match, and before mutating parameters.
    class _AmbiguousModel(nn.Module):
        def __init__(self, tie_buffers: bool = True):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.0))
            shared = torch.tensor(1.0)
            self.register_buffer("a", shared)
            self.register_buffer("again", shared if tie_buffers else torch.tensor(1.0))

    for use_buffers in (False, True):
        # Constructor rejects clone_structure() collapsing distinct source buffers into one shadow buffer
        # BEFORE mutating the returned shadow's parameters.
        src = _AmbiguousModel(tie_buffers=False)
        with torch.no_grad():
            src.weight.fill_(7.0)
        returned_shadow = _AmbiguousModel(tie_buffers=True)
        src.clone_structure = lambda s=returned_shadow: s
        with pytest.raises(ValueError, match="ambiguous buffer destination"):
            qEMA(src, decay=0.5, device="cpu", use_buffers=use_buffers)
        assert returned_shadow.weight.item() == 0.0

        # Runtime split on source after update 1 rejects before mutating parameters or n_averaged.
        amb = _AmbiguousModel(tie_buffers=True)
        amb_ema = qEMA(amb, decay=0.5, device="cpu", use_buffers=use_buffers)
        amb_ema.update()
        with torch.no_grad():
            amb.weight.fill_(2.0)
            # Distinct tensor with the same value (1.0) must still be rejected by identity.
            amb._buffers["again"] = torch.tensor(1.0)
        with pytest.raises(ValueError, match="ambiguous buffer destination"):
            amb_ema.update()
        assert amb_ema.module.weight.item() == 0.0
        assert amb_ema.n_averaged.item() == 1

        # Buffer name mismatch after update 1 must also leave parameters untouched.
        amb._buffers["again"] = amb.a
        amb.register_buffer("extra", torch.tensor(3.0))
        with pytest.raises(ValueError, match="buffer names do not match"):
            amb_ema.update()
        assert amb_ema.module.weight.item() == 0.0
        assert amb_ema.n_averaged.item() == 1


def test_native_custom_averaging_rejects_split_buffer_aliases_before_mutation():
    class _SplitAliasModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            buf_a = torch.tensor(2.0)
            self.register_buffer("a", buf_a)
            self.register_buffer("again", buf_a)
            self.register_buffer("b", torch.tensor(3.0))

    model = _SplitAliasModel()
    ema = qEMA(model, decay=0.5, device="cpu")
    ema.module._buffers["again"] = ema.module._buffers["again"].clone()
    ema.avg_fn = lambda avg, src, n: src.clone()

    with torch.no_grad():
        model.weight.fill_(9.0)
        model.a.fill_(7.0)
        model.b.fill_(8.0)

    with pytest.raises(ValueError, match="buffers order mismatch"):
        ema.update()
    assert ema.module.weight.item() == 1.0
    assert ema.module.a.item() == 2.0
    assert ema.module.again.item() == 2.0
    assert ema.module.b.item() == 3.0
    assert ema.n_averaged.item() == 0


def test_native_wrapper_tensor_subclass_falls_back_to_scalar_lerp():
    class _WrapperTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, inner: torch.Tensor):
            return torch.Tensor._make_wrapper_subclass(
                cls, inner.size(), dtype=inner.dtype, device=inner.device, requires_grad=inner.requires_grad
            )

        def __init__(self, inner: torch.Tensor):
            self._inner = inner

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            unwrap = lambda x: x._inner if isinstance(x, cls) else x
            res = func(*(unwrap(a) for a in args), **{k: unwrap(v) for k, v in (kwargs or {}).items()})
            if func is torch.ops.aten.lerp_.Scalar or func is torch.ops.aten.copy_.default:
                return args[0]
            return cls(res) if isinstance(res, torch.Tensor) else res

    class _SubclassModel(nn.Module):
        def __init__(self, val: float = 1.0):
            super().__init__()
            self.w = nn.Parameter(_WrapperTensor(torch.full((4,), val)))

        def clone_structure(self):
            return _SubclassModel(0.0)

    model = _SubclassModel(1.0)
    ema = qEMA(model, decay=0.5, device="cpu")
    ema.update()
    with torch.no_grad():
        model.w._inner.fill_(5.0)
    ema.update()
    torch.testing.assert_close(ema.module.w._inner, torch.full((4,), 3.0), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_cuda_overlapping_parameter_storage_preserves_sequential_order():
    from unittest.mock import patch

    class _OverlappingParamModel(nn.Module):
        def __init__(self, device="cuda"):
            super().__init__()
            base = torch.zeros(4, device=device)
            self.p0 = nn.Parameter(base[:3])
            self.p1 = nn.Parameter(base[1:])

        def clone_structure(self):
            return _OverlappingParamModel(device=self.p0.device)

    model = _OverlappingParamModel(device="cuda")
    ema = qEMA(model, decay=0.5, device=None)
    ema.update()
    with torch.no_grad():
        model.p0.fill_(4.0)
        model.p1.fill_(4.0)

    with patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as foreach_spy:
        ema.update()
        foreach_spy.assert_not_called()

    # Sequential scalar lerp: p0 sets base[0:3] to 2, then p1 lerps base[1:3] from 2->3 and base[3] from 0->2.
    torch.testing.assert_close(ema.module.p0.cpu(), torch.tensor([2.0, 3.0, 3.0]), rtol=0, atol=0)
    torch.testing.assert_close(ema.module.p1.cpu(), torch.tensor([3.0, 3.0, 2.0]), rtol=0, atol=0)

    # Overlapping external-storage slices (distinct storage base pointers via DLPack) also stay sequential.
    class _DlpackOverlappingModel(nn.Module):
        def __init__(self, device="cuda"):
            super().__init__()
            self._base = torch.zeros(4, device=device)
            self.p0 = nn.Parameter(self._base[:3])
            self.p1 = nn.Parameter(torch.from_dlpack(self._base[1:]))

        def clone_structure(self):
            return _DlpackOverlappingModel(device=self.p0.device)

    dlpack_model = _DlpackOverlappingModel(device="cuda")
    dlpack_ema = qEMA(dlpack_model, decay=0.5, device=None)
    dlpack_ema.update()
    with torch.no_grad():
        dlpack_model.p0.fill_(4.0)
        dlpack_model.p1.fill_(4.0)
    with patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as foreach_spy:
        dlpack_ema.update()
        foreach_spy.assert_not_called()
    torch.testing.assert_close(dlpack_ema.module.p0.cpu(), torch.tensor([2.0, 3.0, 3.0]), rtol=0, atol=0)
    torch.testing.assert_close(dlpack_ema.module.p1.cpu(), torch.tensor([3.0, 3.0, 2.0]), rtol=0, atol=0)

    # Non-overlapping slices of a shared storage still safely use _foreach_lerp_.
    class _DisjointSharedStorageModel(nn.Module):
        def __init__(self, device="cuda"):
            super().__init__()
            base = torch.zeros(4, device=device)
            self.p0 = nn.Parameter(base[:2])
            self.p1 = nn.Parameter(base[2:])

        def clone_structure(self):
            return _DisjointSharedStorageModel(device=self.p0.device)

    disjoint_model = _DisjointSharedStorageModel(device="cuda")
    disjoint_ema = qEMA(disjoint_model, decay=0.5, device=None)
    disjoint_ema.update()
    with torch.no_grad():
        disjoint_model.p0.fill_(4.0)
        disjoint_model.p1.fill_(6.0)
    with patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as foreach_spy:
        disjoint_ema.update()
        assert foreach_spy.call_count == 1
    torch.testing.assert_close(disjoint_ema.module.p0.cpu(), torch.tensor([2.0, 2.0]), rtol=0, atol=0)
    torch.testing.assert_close(disjoint_ema.module.p1.cpu(), torch.tensor([3.0, 3.0]), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_cuda_constructor_rejects_cpu_tied_clone_before_move():
    class _DistinctBufModel(nn.Module):
        def __init__(self, tie_buffers: bool = False):
            super().__init__()
            self.w = nn.Parameter(torch.tensor(5.0))
            buf_a = torch.tensor(2.0)
            self.register_buffer("a", buf_a)
            self.register_buffer("b", buf_a if tie_buffers else torch.tensor(3.0))

    src = _DistinctBufModel(tie_buffers=False).cuda()
    cpu_tied_shadow = _DistinctBufModel(tie_buffers=True)
    with torch.no_grad():
        cpu_tied_shadow.w.fill_(0.0)
    src.clone_structure = lambda: cpu_tied_shadow

    # Must reject before load_state_dict and before .to(cuda) could split the tied CPU buffers.
    with pytest.raises(ValueError, match="ambiguous buffer destination"):
        qEMA(src, decay=0.5, device=None)
    assert cpu_tied_shadow.w.item() == 0.0
    assert cpu_tied_shadow.a.item() == 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_cuda_tied_buffers_and_unsigned_buffers():
    class _CudaBufferModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            shared = torch.tensor(1.0)
            self.register_buffer("a", shared)
            self.register_buffer("again", shared)
            self.register_buffer("u16", torch.tensor([1, 2], dtype=torch.uint16))
            self.register_buffer("u32", torch.tensor([3, 4], dtype=torch.uint32))
            self.register_buffer("u64", torch.tensor([5, 6], dtype=torch.uint64))

    model = _CudaBufferModel().cuda()
    # Re-tie buffers on CUDA (since Module.cuda() converts buffers independently).
    model._buffers["again"] = model.a
    assert model.a is model.again
    # Construction on CPU must succeed even when .to('cpu') splits tied CUDA buffers.
    ema_cpu = qEMA(model, decay=0.5, device="cpu")
    ema_gpu = qEMA(model, decay=0.5, device=None)
    assert ema_gpu.device.type == "cuda"
    for ema in (ema_cpu, ema_gpu):
        with torch.no_grad():
            model.w.fill_(1.0)
            model.a.fill_(1.0)
            model.u16.copy_(torch.tensor([1, 2], dtype=torch.uint16, device=model.u16.device))
        ema.update()
        with torch.no_grad():
            model.w.fill_(3.0)
            model.a.fill_(5.0)
            model.u16.fill_(9)
        ema.update()
        torch.testing.assert_close(ema.module.w.cpu(), torch.full((4,), 2.0), rtol=0, atol=0)
        assert ema.module.a.item() == pytest.approx(5.0)
        assert ema.module.again.item() == pytest.approx(5.0)
        assert torch.equal(ema.module.u16.cpu(), torch.tensor([9, 9], dtype=torch.uint16))
