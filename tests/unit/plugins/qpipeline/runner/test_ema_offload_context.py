from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.runner_utils.ema_context import EMAOffloadContext


class _BufferOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([1.0, 2.0]))

    def forward(self, x):
        return x * self.scale


class _EmptyModel(nn.Module):
    def forward(self, x):
        return x


class _RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.calls: list[str] = []

    def cpu(self):
        self.calls.append("cpu")
        return super().cpu()

    def to(self, *args, **kwargs):
        self.calls.append(f"to:{args[0]}")
        return super().to(*args, **kwargs)


@pytest.mark.parametrize("accum_dtype", [None, torch.float64])
@pytest.mark.parametrize("auto_offload", [True, False])
def test_ema_offload_context_with_real_qema(accum_dtype, auto_offload):
    main_model = _RecordingModel()
    ema_model = qEMA(main_model, decay=0.9, device=torch.device("cpu"), accum_dtype=accum_dtype)
    target_device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if target_device.type == "cuda":
        main_model.to(target_device)
        main_model.calls.clear()

    ctx = EMAOffloadContext(
        main_model=main_model,
        ema_model=ema_model,
        device=target_device,
        logger=Mock(),
        auto_offload=auto_offload,
    )

    with ctx(main_model, use_ema=True) as active:
        assert active is ema_model
        if target_device.type == "cuda":
            assert next(ema_model.module.parameters()).device == target_device
            if accum_dtype is not None:
                assert ema_model._precision is not None
                for acc in ema_model._precision.accum.values():
                    assert acc.device.type == "cpu"
            expected_main_device = torch.device("cpu") if auto_offload else target_device
            assert next(main_model.parameters()).device == expected_main_device

    assert next(ema_model.module.parameters()).device.type == "cpu"
    assert next(main_model.parameters()).device == target_device
    if auto_offload:
        assert main_model.calls == ["cpu", f"to:{target_device}"]
    else:
        assert main_model.calls == []


def test_ema_offload_context_non_ema_and_none_ema():
    main_model = _RecordingModel()
    other_model = _RecordingModel()
    ctx_none = EMAOffloadContext(main_model=main_model, ema_model=None, device=torch.device("cpu"), auto_offload=True)
    with ctx_none(main_model, use_ema=True) as active:
        assert active is main_model
    assert main_model.calls == []

    ema_model = qEMA(main_model, decay=0.9, device=torch.device("cpu"))
    ctx = EMAOffloadContext(main_model=main_model, ema_model=ema_model, device=torch.device("cpu"), auto_offload=True)
    with ctx(other_model, use_ema=False) as active:
        assert active is other_model
    assert main_model.calls == []
    assert other_model.calls == []


def test_ema_offload_context_handles_buffer_only_and_parameterless_models():
    # Buffer-only qEMA (no parameters, only buffers including n_averaged).
    buf_model = _BufferOnlyModel()
    ema_model = qEMA(buf_model, decay=0.9, device=torch.device("cpu"))
    moved_devices = []
    original_to = ema_model.to

    def record_to(device, *args, **kwargs):
        moved_devices.append(torch.device(device))
        return ema_model

    ema_model.to = record_to
    try:
        ctx = EMAOffloadContext(
            main_model=buf_model, ema_model=ema_model, device=torch.device("meta"), auto_offload=False
        )
        with ctx(buf_model, use_ema=True) as active:
            assert active is ema_model
    finally:
        ema_model.to = original_to
    assert moved_devices == [torch.device("meta"), torch.device("cpu")]

    # Truly parameterless & bufferless module (neither parameters nor buffers).
    empty_model = _EmptyModel()
    empty_ema = _EmptyModel()
    empty_moved = []
    empty_ema.to = lambda device, *args, **kwargs: empty_moved.append(torch.device(device)) or empty_ema
    ctx_empty = EMAOffloadContext(
        main_model=empty_model, ema_model=empty_ema, device=torch.device("meta"), auto_offload=False
    )
    with ctx_empty(empty_model, use_ema=True) as active:
        assert active is empty_ema
    assert empty_moved == []


def _make_fake_cuda_context():
    main_model = _RecordingModel()
    ema_model = qEMA(main_model, decay=0.9, device=torch.device("cpu"))
    fake_device = torch.device("cuda", 0)
    ctx = EMAOffloadContext(main_model=main_model, ema_model=ema_model, device=fake_device, auto_offload=True)
    main_model.to = lambda *args, **kwargs: (main_model.calls.append(f"to:{args[0]}"), main_model)[1]
    return main_model, ema_model, fake_device, ctx


def test_ema_offload_context_entry_failure_propagates_and_restores_main_model():
    main_model, ema_model, fake_device, ctx = _make_fake_cuda_context()

    def failing_ema_to(*args, **kwargs):
        raise RuntimeError("ema entry move failed")

    ema_model.to = failing_ema_to
    with pytest.raises(RuntimeError, match="ema entry move failed"):
        with ctx(main_model, use_ema=True):
            pytest.fail("context body must not run when ema entry move fails")

    assert main_model.calls == ["cpu", f"to:{fake_device}"]


def test_ema_offload_context_exit_failure_propagates_and_restores_main_model():
    main_model, ema_model, fake_device, ctx = _make_fake_cuda_context()
    ema_calls = []

    def ema_to_fail_on_exit(device, *args, **kwargs):
        ema_calls.append(torch.device(device))
        if len(ema_calls) == 2:
            raise RuntimeError("ema exit move failed")
        return ema_model

    ema_model.to = ema_to_fail_on_exit
    with pytest.raises(RuntimeError, match="ema exit move failed"):
        with ctx(main_model, use_ema=True) as active:
            assert active is ema_model

    assert ema_calls == [fake_device, torch.device("cpu")]
    assert main_model.calls == ["cpu", f"to:{fake_device}"]


def test_ema_offload_context_empty_cache_failure_still_restores_main_model():
    main_model, _, fake_device, ctx = _make_fake_cuda_context()
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache", side_effect=RuntimeError("empty_cache failed")),
        pytest.raises(RuntimeError, match="empty_cache failed"),
    ):
        with ctx(main_model, use_ema=True):
            pytest.fail("context body must not run when empty_cache fails")

    assert main_model.calls == ["cpu", f"to:{fake_device}"]
