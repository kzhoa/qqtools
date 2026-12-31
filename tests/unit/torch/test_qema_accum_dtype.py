from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from qqtools.plugins.qpipeline.entry_utils.qema import (
    ResolvedEmaParams,
    accum_dtype_to_name,
    qEMA,
    resolve_ema_params,
    validate_ema_state_dict,
)
from qqtools.plugins.qpipeline.entry_utils.type_qconfig import EmaParamsConfig
from qqtools.qdict import qDict


class ScalarModel(nn.Module):
    def __init__(self, value=1.0, dtype=torch.float32):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value, dtype=dtype))

    def forward(self, x):
        return self.weight * x


class MixedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w32 = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
        self.wbf16 = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
        self.frozen = nn.Parameter(torch.tensor(1.0, dtype=torch.float32), requires_grad=False)
        self.register_buffer("scale", torch.tensor(3.0, dtype=torch.float32))


class TiedModel(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.a = nn.Parameter(torch.tensor([1.0, 2.0], dtype=dtype))
        self.b = self.a


class SharedBufferModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        buf = torch.tensor([2.0, 3.0], dtype=torch.float32)
        self.register_buffer("a", buf)
        self.register_buffer("again", buf)


class BufferOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("buf", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("tmp", torch.tensor(3.0, dtype=torch.float32), persistent=False)


class ParameterlessModel(nn.Module):
    def forward(self, x):
        return x


class ZeroElementModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.empty_a = nn.Parameter(torch.empty(0, dtype=torch.float32))
        self.empty_b = nn.Parameter(torch.empty(0, dtype=torch.float32))
        self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))


class ComplexModel(nn.Module):
    def __init__(self, dtype=torch.complex64):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0 + 2.0j, -0.5 + 0.25j], dtype=dtype))


class ParentModule(nn.Module):
    def __init__(self, ema):
        super().__init__()
        self.prefix_param = nn.Parameter(torch.tensor(7.0))
        self.ema = ema


# ---------------------------------------------------------------------------
# resolve_ema_params & accum_dtype_to_name
# ---------------------------------------------------------------------------


def test_resolve_ema_params_valid_inputs():
    assert resolve_ema_params(None) == ResolvedEmaParams(False, 0.99, False, None)
    assert resolve_ema_params(None, default_auto_offload=True) == ResolvedEmaParams(False, 0.99, True, None)
    assert resolve_ema_params({"ema": True}) == ResolvedEmaParams(True, 0.99, False, None)
    assert resolve_ema_params({"auto_offload": True}).auto_offload is True
    assert resolve_ema_params(qDict({"ema": True, "ema_decay": 0.999, "accum_dtype": "float64"})) == ResolvedEmaParams(
        True, 0.999, False, torch.float64
    )
    cfg = EmaParamsConfig(ema=True, ema_decay=0.95, accum_dtype="float32")
    assert resolve_ema_params(cfg) == ResolvedEmaParams(True, 0.95, False, torch.float32, "cpu")
    assert resolve_ema_params({"accum_dtype": None}) == resolve_ema_params({})
    assert resolve_ema_params({"ema": True, "device": "cpu"}) == ResolvedEmaParams(True, 0.99, False, None, "cpu")
    assert resolve_ema_params({"ema": True, "device": "model"}) == ResolvedEmaParams(True, 0.99, False, None, "model")
    assert resolve_ema_params(EmaParamsConfig(ema=True, device="model")) == ResolvedEmaParams(
        True, 0.99, False, None, "model"
    )
    assert ResolvedEmaParams(True, 0.99, False, None).device == "cpu"


@pytest.mark.parametrize("raw", [[], 1, "x", SimpleNamespace(ema=True)])
def test_resolve_ema_params_rejects_non_mapping(raw):
    with pytest.raises(ValueError, match="optim.ema_params must be a mapping"):
        resolve_ema_params(raw)


@pytest.mark.parametrize(
    "raw,pattern",
    [
        ({"decay": 0.99}, r"optim\.ema_params\.decay is unsupported"),
        ({"ema": 1}, r"optim\.ema_params\.ema must be boolean"),
        ({"auto_offload": "yes"}, r"optim\.ema_params\.auto_offload must be boolean"),
        ({"ema_decay": None}, r"optim\.ema_params\.ema_decay"),
        ({"ema_decay": True}, r"optim\.ema_params\.ema_decay"),
        ({"ema_decay": 0}, r"optim\.ema_params\.ema_decay"),
        ({"ema_decay": 1}, r"optim\.ema_params\.ema_decay"),
        ({"ema_decay": float("nan")}, r"optim\.ema_params\.ema_decay"),
        ({"ema_decay": float("inf")}, r"optim\.ema_params\.ema_decay"),
        ({"ema": False, "accum_dtype": "fp64"}, r"optim\.ema_params\.accum_dtype"),
        ({"ema": False, "accum_dtype": "double"}, r"optim\.ema_params\.accum_dtype"),
        ({"ema": False, "accum_dtype": "float16"}, r"optim\.ema_params\.accum_dtype"),
        ({"ema": False, "accum_dtype": "bfloat16"}, r"optim\.ema_params\.accum_dtype"),
        ({"ema": False, "accum_dtype": True}, r"optim\.ema_params\.accum_dtype"),
        ({"ema": False, "accum_dtype": torch.float64}, r"optim\.ema_params\.accum_dtype"),
        ({"device": None}, r"optim\.ema_params\.device"),
        ({"device": True}, r"optim\.ema_params\.device"),
        ({"device": False}, r"optim\.ema_params\.device"),
        ({"device": "cuda"}, r"optim\.ema_params\.device"),
        ({"device": "cuda:0"}, r"optim\.ema_params\.device"),
        ({"device": "gpu"}, r"optim\.ema_params\.device"),
        ({"device": 0}, r"optim\.ema_params\.device"),
        ({"ema": False, "device": "cuda"}, r"optim\.ema_params\.device"),
        ({"ema": True, "device": "model", "auto_offload": True}, r"device='model'.*auto_offload=True"),
        ({"ema": False, "device": "model", "auto_offload": True}, r"device='model'.*auto_offload=True"),
    ],
)
def test_resolve_ema_params_rejects_invalid_values(raw, pattern):
    with pytest.raises(ValueError, match=pattern):
        resolve_ema_params(raw)


def test_accum_dtype_to_name():
    assert accum_dtype_to_name(None) is None
    assert accum_dtype_to_name(torch.float32) == "float32"
    assert accum_dtype_to_name(torch.float64) == "float64"
    for bad in ("float64", True, torch.float16, torch.bfloat16):
        with pytest.raises(ValueError, match="accum_dtype"):
            accum_dtype_to_name(bad)


# ---------------------------------------------------------------------------
# Numerical regression, precision promotion, eager projection & storage
# ---------------------------------------------------------------------------


def test_fp32_stagnation_regression_with_fp64_accumulator():
    decay = 0.999
    target = 1.00001
    steps = 1000

    native_model = ScalarModel(1.0, dtype=torch.float32)
    native_ema = qEMA(native_model, decay=decay, device="cpu")
    native_ema.update()

    fp64_model = ScalarModel(1.0, dtype=torch.float32)
    fp64_ema = qEMA(fp64_model, decay=decay, device="cpu", accum_dtype=torch.float64)
    assert fp64_ema.accum_dtype is torch.float64
    fp64_ema.update()

    ref = torch.tensor(1.0, dtype=torch.float64)
    with torch.no_grad():
        native_model.weight.fill_(target)
        fp64_model.weight.fill_(target)

    first_move_step = None
    target_f64 = fp64_model.weight.detach().to(torch.float64)
    for step in range(1, steps + 1):
        native_ema.update()
        fp64_ema.update()
        ref.lerp_(target_f64, 1 - decay)
        if first_move_step is None and fp64_ema.module.weight.item() != 1.0:
            first_move_step = step

    assert native_ema.module.weight.item() == 1.0
    assert fp64_ema.module.weight.dtype == torch.float32
    assert first_move_step == 6
    torch.testing.assert_close(fp64_ema.state_dict()["module.weight"], ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(fp64_ema.module.weight, ref.to(torch.float32), rtol=0, atol=0)


def test_bf16_and_mixed_promotion_and_frozen_params():
    bf16_model = ScalarModel(1.0, dtype=torch.bfloat16)
    bf16_ema = qEMA(bf16_model, decay=0.99, device="cpu", accum_dtype=torch.float32)
    assert bf16_ema.module.weight.dtype == torch.bfloat16
    assert bf16_ema.state_dict()["module.weight"].dtype == torch.float32

    mixed_model = MixedModel()
    mixed_ema = qEMA(mixed_model, decay=0.9, device="cpu", accum_dtype=torch.float64)
    mixed_ema.update()
    with torch.no_grad():
        mixed_model.w32.fill_(2.0)
        mixed_model.wbf16.fill_(3.0)
        mixed_model.frozen.fill_(5.0)
        mixed_model.scale.fill_(9.0)
    mixed_ema.update()

    assert mixed_ema.module.w32.dtype == torch.float32
    assert mixed_ema.module.wbf16.dtype == torch.bfloat16
    assert mixed_ema.module.frozen.dtype == torch.float32
    assert mixed_ema.module.scale.item() == 9.0

    sd = mixed_ema.state_dict()
    for name in ("w32", "wbf16", "frozen"):
        assert sd[f"module.{name}"].dtype == torch.float64
        torch.testing.assert_close(
            getattr(mixed_ema.module, name), sd[f"module.{name}"].to(getattr(mixed_ema.module, name).dtype)
        )


def test_independent_storage_on_same_device_same_dtype_init():
    model = ScalarModel(1.0, dtype=torch.float64)
    ema = qEMA(model, decay=0.9, device="cpu", accum_dtype=torch.float64)
    acc = ema._precision.accum["weight"]
    assert acc.untyped_storage().data_ptr() != ema.module.weight.untyped_storage().data_ptr()
    assert acc.untyped_storage().data_ptr() != model.weight.untyped_storage().data_ptr()

    ema.update()
    with torch.no_grad():
        model.weight.fill_(10.0)
    ema.update()
    torch.testing.assert_close(ema.module.weight, acc, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_native_same_dtype_complex_ema_round_trip(dtype):
    model = ComplexModel(dtype=dtype)
    ema = qEMA(model, decay=0.5, device="cpu")
    ema.update()
    with torch.no_grad():
        model.weight.add_(2.0 - 1.0j)
    ema.update()
    restored = qEMA(ComplexModel(dtype=dtype), decay=0.5, device="cpu")
    restored.load_state_dict(ema.state_dict(), strict=True)
    torch.testing.assert_close(restored.module.weight, ema.module.weight, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Tied weights, shared buffers, device movement & nested serialization
# ---------------------------------------------------------------------------


def test_tied_weights_single_update_and_alias_validation():
    model = TiedModel()
    ema = qEMA(model, decay=0.5, device="cpu", accum_dtype=torch.float64)
    assert ema._precision.alias_to_canonical == {"a": "a", "b": "a"}
    assert list(ema._precision.accum.keys()) == ["a"]

    ema.update()
    with torch.no_grad():
        model.a.add_(torch.tensor([1.0, 1.0]))
    ema.update()

    sd = ema.state_dict()
    assert torch.equal(sd["module.a"], sd["module.b"])
    assert sd["module.a"].dtype == torch.float64

    # Conflicting tied-alias values rejected before mutating EMA state.
    bad_value = {k: v.clone() for k, v in sd.items()}
    bad_value["module.b"] = bad_value["module.b"] + 1.0
    before = {k: v.clone() for k, v in ema.state_dict().items()}
    with pytest.raises(ValueError, match="tied aliases"):
        ema.load_state_dict(bad_value)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)

    # Conflicting tied-alias dtype rejected.
    bad_dtype = {k: v.clone() for k, v in sd.items()}
    bad_dtype["module.b"] = bad_dtype["module.b"].to(torch.float32)
    with pytest.raises(ValueError, match="tied aliases"):
        ema.load_state_dict(bad_dtype)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)


def test_shared_buffers_copy_by_full_registered_name():
    model = SharedBufferModel()
    ema = qEMA(model, decay=0.9, device="cpu", accum_dtype=torch.float64)
    ema.update()
    with torch.no_grad():
        model.a.fill_(42.0)
    ema.update()
    torch.testing.assert_close(ema.module.a, torch.tensor([42.0, 42.0]))
    torch.testing.assert_close(ema.module.again, torch.tensor([42.0, 42.0]))

    # Even if shadow buffer storages are split apart, both registered names are copied independently.
    ema.module.again = ema.module.again.clone()
    assert ema.module.a.untyped_storage().data_ptr() != ema.module.again.untyped_storage().data_ptr()
    with torch.no_grad():
        model.a.fill_(99.0)
    ema.update()
    torch.testing.assert_close(ema.module.a, torch.tensor([99.0, 99.0]))
    torch.testing.assert_close(ema.module.again, torch.tensor([99.0, 99.0]))


def test_device_normalization_mocked_cuda_index():
    model = ScalarModel()
    from qqtools.plugins.qpipeline.entry_utils.qema import _resolve_device

    with patch("torch.cuda.current_device", return_value=2):
        assert _resolve_device(model, "cuda") == torch.device("cuda", 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_device_move_keeps_accum_on_cpu():
    model = ScalarModel(1.0, dtype=torch.float32).cuda()
    ema = qEMA(model, decay=0.999, device="cpu", accum_dtype=torch.float64)
    ema.to("cuda")
    assert ema.module.weight.device.type == "cuda"
    assert ema.n_averaged.device.type == "cuda"
    assert ema._precision.accum["weight"].device.type == "cpu"
    assert ema._precision.accum["weight"].dtype == torch.float64

    ema.update()
    with torch.no_grad():
        model.weight.fill_(1.00001)
    ema.update()
    torch.testing.assert_close(
        ema.module.weight.cpu(), ema._precision.accum["weight"].to(torch.float32), rtol=0, atol=0
    )


def test_nested_module_serialization_and_assign_rejection():
    model = ScalarModel(1.0, dtype=torch.float32)
    ema = qEMA(model, decay=0.999, device="cpu", accum_dtype=torch.float64)
    ema.update()
    with torch.no_grad():
        model.weight.fill_(1.00001)
    ema.update()

    parent = ParentModule(ema)
    dest = {}
    sd = parent.state_dict(destination=dest, prefix="root.", keep_vars=True)
    assert sd is dest
    assert sd["root.ema.module.weight"].dtype == torch.float64
    assert not sd["root.ema.module.weight"].requires_grad
    assert ema.module.state_dict()["weight"].dtype == torch.float32

    fresh = ParentModule(
        qEMA(ScalarModel(0.0, dtype=torch.float32), decay=0.999, device="cpu", accum_dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="assign=True"):
        fresh.load_state_dict({k.removeprefix("root."): v for k, v in sd.items()}, assign=True)

    fresh.load_state_dict({k.removeprefix("root."): v for k, v in sd.items()}, strict=True)
    torch.testing.assert_close(
        fresh.ema.state_dict()["module.weight"], ema.state_dict()["module.weight"], rtol=0, atol=0
    )
    torch.testing.assert_close(fresh.ema.module.weight, ema.module.weight, rtol=0, atol=0)

    # Nested parent load_state_dict() narrowing rejection (FP64 -> native FP32).
    native_parent = ParentModule(qEMA(ScalarModel(0.0, dtype=torch.float32), decay=0.999, device="cpu"))
    native_before = {k: v.clone() for k, v in native_parent.state_dict().items()}
    with pytest.raises(ValueError, match="Cannot losslessly load"):
        native_parent.load_state_dict({k.removeprefix("root."): v for k, v in sd.items()}, strict=True)
    torch.testing.assert_close(native_parent.state_dict(), native_before, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Lossless conversion matrix & prevalidation before mutation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "saved_dtype,model_dtype,accum_dtype,allowed",
    [
        (torch.float16, torch.float16, None, True),
        (torch.float16, torch.bfloat16, None, False),
        (torch.float16, torch.float32, None, True),
        (torch.float16, torch.float32, torch.float64, True),
        (torch.bfloat16, torch.float16, None, False),
        (torch.bfloat16, torch.bfloat16, torch.float32, True),
        (torch.bfloat16, torch.float32, None, True),
        (torch.float32, torch.float16, None, False),
        (torch.float32, torch.bfloat16, None, False),
        (torch.float32, torch.bfloat16, torch.float32, True),
        (torch.float32, torch.float32, torch.float64, True),
        (torch.float64, torch.float32, None, False),
        (torch.float64, torch.float16, None, False),
        (torch.float64, torch.bfloat16, None, False),
        (torch.float64, torch.float32, torch.float64, True),
        (torch.float64, torch.float64, torch.float64, True),
    ],
)
def test_lossless_conversion_matrix(saved_dtype, model_dtype, accum_dtype, allowed):
    ema = qEMA(ScalarModel(1.0, dtype=model_dtype), device="cpu", accum_dtype=accum_dtype)
    before = {k: v.clone() for k, v in ema.state_dict().items()}
    sd = {
        "n_averaged": torch.tensor(1, dtype=torch.long),
        "module.weight": torch.tensor(2.5, dtype=saved_dtype),
    }
    if allowed:
        ema.load_state_dict(sd, strict=True)
        expected_dtype = accum_dtype if accum_dtype is not None else model_dtype
        assert ema.state_dict()["module.weight"].dtype == expected_dtype
        torch.testing.assert_close(ema.module.weight, ema.state_dict()["module.weight"].to(model_dtype), rtol=0, atol=0)
    else:
        with pytest.raises(ValueError, match="Cannot losslessly load"):
            ema.load_state_dict(sd, strict=True)
        torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)


@pytest.mark.parametrize("n_val", [0, 1])
def test_offline_bootstrapped_widening_load(n_val):
    ema = qEMA(ScalarModel(0.0, dtype=torch.float32), device="cpu", accum_dtype=torch.float64)
    sd = {
        "n_averaged": torch.tensor(n_val, dtype=torch.long),
        "module.weight": torch.tensor(3.0, dtype=torch.float32),
    }
    ema.load_state_dict(sd, strict=True)
    assert ema.n_averaged.item() == n_val
    assert ema.state_dict()["module.weight"].dtype == torch.float64
    assert ema.module.weight.item() == 3.0


def test_prevalidation_rejects_before_mutation():
    ema = qEMA(ScalarModel(1.0, dtype=torch.float32), device="cpu", accum_dtype=torch.float64)
    ema.update()
    before = {k: v.clone() for k, v in ema.state_dict().items()}

    # Missing key even under strict=False in precision mode.
    with pytest.raises(ValueError, match="missing"):
        ema.load_state_dict({"n_averaged": torch.tensor(2, dtype=torch.long)}, strict=False)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)

    # Unexpected key.
    bad_extra = {**before, "module.extra": torch.tensor(1.0)}
    with pytest.raises(ValueError, match="unexpected"):
        ema.load_state_dict(bad_extra, strict=True)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)

    # Invalid n_averaged (negative and sparse).
    bad_n = {**before, "n_averaged": torch.tensor(-1, dtype=torch.long)}
    with pytest.raises(ValueError, match="n_averaged"):
        ema.load_state_dict(bad_n, strict=True)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)

    bad_sparse_n = {**before, "n_averaged": torch.tensor(5, dtype=torch.long).to_sparse()}
    with pytest.raises(ValueError, match="n_averaged"):
        ema.load_state_dict(bad_sparse_n, strict=True)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)
    torch.testing.assert_close(ema._precision.accum["weight"], before["module.weight"], rtol=0, atol=0)
    torch.testing.assert_close(ema.module.weight, before["module.weight"].to(torch.float32), rtol=0, atol=0)
    torch.testing.assert_close(ema.n_averaged, before["n_averaged"], rtol=0, atol=0)

    # Shape mismatch.
    bad_shape = {**before, "module.weight": torch.tensor([1.0], dtype=torch.float64)}
    with pytest.raises(ValueError, match="shape mismatch"):
        ema.load_state_dict(bad_shape, strict=True)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)

    # Direct assign=True rejection in precision mode.
    with pytest.raises(ValueError, match="assign=True"):
        ema.load_state_dict(before, assign=True)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)

    # Non-string key rejected before mutating accum, module, or n_averaged.
    bad_non_str = {**before, 123: torch.tensor(1.0)}
    with pytest.raises(ValueError, match="keys must be strings"):
        ema.load_state_dict(bad_non_str, strict=True)
    torch.testing.assert_close(ema.state_dict(), before, rtol=0, atol=0)
    torch.testing.assert_close(ema.module.weight, before["module.weight"].to(torch.float32), rtol=0, atol=0)

    # Direct strict=True completeness check in native mode.
    native = qEMA(ScalarModel(1.0), device="cpu")
    native.update()
    native_before = {k: v.clone() for k, v in native.state_dict().items()}
    with pytest.raises(ValueError, match="missing"):
        native.load_state_dict({"n_averaged": torch.tensor(5, dtype=torch.long)}, strict=True)
    torch.testing.assert_close(native.state_dict(), native_before, rtol=0, atol=0)

    # Native strict=False allows valid partial load while rejecting narrowing on present keys.
    native.load_state_dict({"n_averaged": torch.tensor(5, dtype=torch.long)}, strict=False)
    assert native.n_averaged.item() == 5
    torch.testing.assert_close(native.module.weight, native_before["module.weight"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Cannot losslessly load"):
        native.load_state_dict({"module.weight": torch.tensor(2.0, dtype=torch.float64)}, strict=False)
    torch.testing.assert_close(native.module.weight, native_before["module.weight"], rtol=0, atol=0)

    # Non-mapping state_dict rejected by shared validator.
    with pytest.raises(ValueError, match="must be a mapping"):
        validate_ema_state_dict(ema, "not-a-dict")


# ---------------------------------------------------------------------------
# Conversion guards & constructor / update rejections
# ---------------------------------------------------------------------------


def test_precision_mode_rejects_dtype_and_meta_conversions():
    ema = qEMA(ScalarModel(1.0, dtype=torch.float32), device="cpu", accum_dtype=torch.float64)
    other = torch.tensor(0.0, dtype=torch.float16)

    for fn in (
        lambda: ema.half(),
        lambda: ema.float(),
        lambda: ema.double(),
        lambda: ema.bfloat16(),
        lambda: ema.type(torch.float64),
        lambda: ema.to_empty(device="cpu"),
        lambda: ema.to(dtype=torch.float64),
        lambda: ema.to(other),
        lambda: ema.to("meta"),
    ):
        with pytest.raises(ValueError):
            fn()
    assert ema.module.weight.dtype == torch.float32
    assert ema.module.weight.device.type == "cpu"
    assert ema.accum_dtype is torch.float64


def test_constructor_rejects_unsupported_inputs():
    with pytest.raises(ValueError, match="accum_dtype"):
        qEMA(ScalarModel(), accum_dtype="float64")
    with pytest.raises(ValueError, match="accum_dtype"):
        qEMA(ScalarModel(), accum_dtype=torch.float16)
    with pytest.raises(ValueError, match="use_buffers"):
        qEMA(ScalarModel(), use_buffers=True, accum_dtype=torch.float64)
    with pytest.raises(ValueError, match="narrow"):
        qEMA(ScalarModel(dtype=torch.float64), accum_dtype=torch.float32)
    with pytest.raises(ValueError, match="real float"):
        qEMA(ComplexModel(), accum_dtype=torch.float64)
    with pytest.raises(ValueError, match="meta"):
        qEMA(ScalarModel().to("meta"), accum_dtype=torch.float64)

    class SparseModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.eye(2).to_sparse())

    with pytest.raises(ValueError, match="strided"):
        qEMA(SparseModel(), accum_dtype=torch.float64)

    class SharedStorageParams(nn.Module):
        def __init__(self):
            super().__init__()
            base = torch.arange(4, dtype=torch.float32)
            self.p1 = nn.Parameter(base[:2])
            self.p2 = nn.Parameter(base[2:])

    with pytest.raises(ValueError, match="sharing storage"):
        qEMA(SharedStorageParams(), accum_dtype=torch.float64)

    class ParamBufferAlias(nn.Module):
        def __init__(self):
            super().__init__()
            base = torch.arange(4, dtype=torch.float32)
            self.p = nn.Parameter(base)
            self.register_buffer("b", base.view(2, 2))

    with pytest.raises(ValueError, match="sharing storage"):
        qEMA(ParamBufferAlias(), accum_dtype=torch.float64)

    # clone_structure breaking tied weights must be rejected.
    class BrokenTieModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.tensor(1.0))
            self.b = self.a

        def clone_structure(self):
            m = nn.Module()
            m.a = nn.Parameter(torch.tensor(1.0))
            m.b = nn.Parameter(torch.tensor(1.0))
            return m

    with pytest.raises(ValueError, match="topology"):
        qEMA(BrokenTieModel(), accum_dtype=torch.float64)

    class ExpandedBufferModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("expanded", torch.arange(3, dtype=torch.float32).expand(2, 3))

    with pytest.raises(ValueError, match="expanded buffer"):
        qEMA(ExpandedBufferModel(), accum_dtype=torch.float64)

    class QuantizedBufferModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("qbuf", torch.quantize_per_tensor(torch.tensor([1.0, 2.0]), 0.1, 0, torch.qint8))

    with pytest.raises(ValueError, match="quantized"):
        qEMA(QuantizedBufferModel(), accum_dtype=torch.float64)

    if hasattr(torch, "float8_e4m3fn"):

        class FP8ParamModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor([1.0], dtype=torch.float32).to(torch.float8_e4m3fn))

        with pytest.raises(ValueError, match="real float"):
            qEMA(FP8ParamModel(), accum_dtype=torch.float64)


# ---------------------------------------------------------------------------
# Boundary cases
# ---------------------------------------------------------------------------


def test_boundary_models_and_set_decay_and_update_guards():
    # Parameterless model falls back to CPU.
    p_ema = qEMA(ParameterlessModel(), accum_dtype=torch.float64)
    assert p_ema.device == torch.device("cpu")
    p_ema.update()
    assert p_ema.n_averaged.item() == 1

    # Buffer-only model with non-persistent buffer.
    b_model = BufferOnlyModel()
    b_ema = qEMA(b_model, accum_dtype=torch.float64)
    with torch.no_grad():
        b_model.buf.fill_(9.0)
        b_model.tmp.fill_(8.0)
    b_ema.update()
    assert b_ema.module.buf.item() == 9.0
    assert b_ema.module.tmp.item() == 8.0

    # Zero-element parameters and empty expanded buffers must not trigger false topology errors.
    z_model = ZeroElementModel()
    z_model.register_buffer("empty_exp", torch.empty(1, 0, dtype=torch.float32).expand(2, 0))
    z_ema = qEMA(z_model, accum_dtype=torch.float64)
    z_ema.update()
    assert z_ema.n_averaged.item() == 1

    # set_decay preserves _precision and n_averaged.
    model = ScalarModel(1.0, dtype=torch.float32)
    ema = qEMA(model, decay=0.9, device="cpu", accum_dtype=torch.float64)
    ema.update()
    precision_obj = ema._precision
    ema.set_decay(0.5)
    assert ema._precision is precision_obj
    assert ema.avg_fn.keywords["decay"] == 0.5
    assert ema.n_averaged.item() == 1

    # Mismatched shape or narrowed dtype during update_parameters raises cleanly.
    wrong_shape = ScalarModel()
    wrong_shape.weight = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    with pytest.raises(ValueError, match="shape mismatch"):
        ema.update_parameters(wrong_shape)

    narrow_ema = qEMA(ScalarModel(dtype=torch.float32), device="cpu", accum_dtype=torch.float32)
    with pytest.raises(ValueError, match="narrow"):
        narrow_ema.update_parameters(ScalarModel(dtype=torch.float64))


def test_update_precision_is_atomic_on_invalid_later_param_or_buffer():
    model = MixedModel()
    ema = qEMA(model, decay=0.5, device="cpu", accum_dtype=torch.float32)
    ema.update()
    before_sd = {k: v.clone() for k, v in ema.state_dict().items()}
    before_w32 = ema.module.w32.clone()

    # Second parameter invalid (shape mismatch) leaves first param accum, eval weight, and n_averaged intact.
    bad_param_model = MixedModel()
    with torch.no_grad():
        bad_param_model.w32.fill_(99.0)
    bad_param_model.wbf16 = nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="shape mismatch"):
        ema.update_parameters(bad_param_model)
    torch.testing.assert_close(ema.state_dict(), before_sd, rtol=0, atol=0)
    torch.testing.assert_close(ema.module.w32, before_w32, rtol=0, atol=0)

    # Buffer invalid (shape mismatch) leaves all param accums, eval weights, and n_averaged intact.
    bad_buf_model = MixedModel()
    with torch.no_grad():
        bad_buf_model.w32.fill_(99.0)
    bad_buf_model.register_buffer("scale", torch.zeros(2, dtype=torch.float32))
    with pytest.raises(ValueError, match="shape mismatch"):
        ema.update_parameters(bad_buf_model)
    torch.testing.assert_close(ema.state_dict(), before_sd, rtol=0, atol=0)
    torch.testing.assert_close(ema.module.w32, before_w32, rtol=0, atol=0)


@pytest.mark.parametrize("accum_dtype", [None, torch.float64])
def test_dynamic_tensor_extra_state_load_succeeds(accum_dtype):
    class _DynamicExtraStateModel(nn.Module):
        def __init__(self, values):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.extra = torch.tensor(values, dtype=torch.float32)

        def get_extra_state(self):
            return self.extra.clone()

        def set_extra_state(self, state):
            self.extra = state.clone()

    src_ema = qEMA(_DynamicExtraStateModel([1.0, 2.0]), device="cpu", accum_dtype=accum_dtype)
    dst_ema = qEMA(_DynamicExtraStateModel([]), device="cpu", accum_dtype=accum_dtype)
    assert dst_ema.module.extra.shape == (0,)
    dst_ema.load_state_dict(src_ema.state_dict(), strict=True)
    assert dst_ema.module.extra.shape == (2,)
    torch.testing.assert_close(dst_ema.module.extra, torch.tensor([1.0, 2.0]), rtol=0, atol=0)


@pytest.mark.parametrize("accum_dtype", [None, torch.float64])
def test_rejects_remapped_canonical_state_dict_keys(accum_dtype):
    model = ScalarModel(1.0, dtype=torch.float32)
    ema = qEMA(model, decay=0.9, device="cpu", accum_dtype=accum_dtype)
    ema.update()
    before_weight = ema.module.weight.clone()
    before_n = ema.n_averaged.clone()
    before_accum = ema._precision.accum["weight"].clone() if accum_dtype is not None else None

    def _rename_out(module, state_dict, prefix, local_metadata):
        state_dict[f"{prefix}kernel"] = state_dict.pop(f"{prefix}weight")

    def _rename_in(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        state_dict[f"{prefix}weight"] = state_dict.pop(f"{prefix}kernel")

    ema.module.register_state_dict_post_hook(_rename_out)
    ema.module.register_load_state_dict_pre_hook(_rename_in)

    if accum_dtype is not None:
        with pytest.raises(ValueError, match="canonical state_dict key"):
            ema.state_dict()
        remapped = {
            "n_averaged": torch.tensor(5, dtype=torch.long),
            "module.kernel": torch.tensor(9.0, dtype=torch.float64),
        }
        with pytest.raises(ValueError, match="canonical state_dict key"):
            ema.load_state_dict(remapped, strict=True)
        torch.testing.assert_close(ema.module.weight, before_weight, rtol=0, atol=0)
        torch.testing.assert_close(ema.n_averaged, before_n, rtol=0, atol=0)
        torch.testing.assert_close(ema._precision.accum["weight"], before_accum, rtol=0, atol=0)
    else:
        saved = ema.state_dict()
        assert "module.kernel" in saved and "module.weight" not in saved
        ema.load_state_dict(saved, strict=True)
        torch.testing.assert_close(ema.module.weight, before_weight, rtol=0, atol=0)
        torch.testing.assert_close(ema.n_averaged, before_n, rtol=0, atol=0)
