from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from qqtools.plugins.qpipeline.entry_utils.qema import qEMA
from qqtools.plugins.qpipeline.runner.runner_utils.ema_context import EMAOffloadContext, preserve_module_modes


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

    weight = main_model.weight
    with torch.no_grad():
        weight.fill_(2)
    ptr = weight.data_ptr()
    with ctx(main_model, use_ema=True) as active:
        assert active is (main_model if auto_offload else ema_model)
        assert main_model.weight is weight and weight.data_ptr() == ptr
        assert weight.device == target_device
        assert torch.all(weight == (1 if auto_offload else 2))
        if target_device.type == "cuda":
            assert ema_model.module.weight.device == (torch.device("cpu") if auto_offload else target_device)
            if accum_dtype is not None:
                assert ema_model._precision is not None
                for acc in ema_model._precision.accum.values():
                    assert acc.device.type == "cpu"

    assert ema_model.module.weight.device.type == "cpu"
    assert main_model.weight is weight and weight.data_ptr() == ptr
    assert weight.device == target_device and torch.all(weight == 2)
    assert main_model.calls == []


def test_ema_offload_context_leaves_main_model_in_place_by_default():
    model = _RecordingModel()
    ema = qEMA(model)
    ctx = EMAOffloadContext(model, ema, torch.device("cpu"))
    with ctx(model, use_ema=True) as active:
        assert active is ema
    assert model.calls == []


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
    with ctx(other_model, use_ema=True) as active:
        assert active is ema_model
    assert main_model.calls == other_model.calls == []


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


def test_swap_restores_mixed_modes_buffers_aliases_and_gradients_after_exception():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2), nn.Linear(2, 2))
    model[2].weight = model[0].weight
    model.register_buffer("scale", torch.ones(1), persistent=False)
    model[1].eval()
    ema = qEMA(model, accum_dtype=torch.float64)
    ctx = EMAOffloadContext(model, ema, torch.device("cpu"), auto_offload=True)
    weight = model[0].weight
    weight.grad = grad = torch.full_like(weight, 7.0)
    with torch.no_grad():
        weight.fill_(3)
        model[1].num_batches_tracked.fill_(9)
        model.scale.fill_(5)
    version = weight._version
    with pytest.raises(RuntimeError, match="forward failed"), ctx(model, True) as active:
        assert active is model
        assert active[2].weight is weight and weight._version == version + 1
        assert active.scale.item() == 1 and active[1].num_batches_tracked.item() == 0
        active.eval()
        with pytest.raises(RuntimeError, match="during an in-place"):
            with ctx(model, True):
                pytest.fail("unexpected re-entry")
        raise RuntimeError("forward failed")

    assert model.training and not model[1].training and model[2].training
    assert model[2].weight is weight and weight._version == version + 2
    assert weight.grad is grad and torch.all(grad == 7) and torch.all(weight == 3)
    assert model.scale.item() == 5 and model[1].num_batches_tracked.item() == 9
    assert ema.n_averaged.item() == 0 and ema.module.scale.item() == 1


@pytest.mark.parametrize(
    "issue", ["names", "dtype", "shape", "alias", "storage", "expanded", "overlap", "meta", "compiled"]
)
def test_unsafe_swap_rejected_before_any_write(issue):
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    ema = qEMA(model)
    if issue == "names":
        ema.module[1].register_buffer("extra", torch.zeros(1))
    elif issue == "dtype":
        ema.module[1].double()
    elif issue == "shape":
        ema.module[1].weight = nn.Parameter(torch.zeros(1))
    elif issue == "alias":
        ema.module[1].weight = ema.module[0].weight
    elif issue == "storage":
        ema.module[1].weight = nn.Parameter(model[1].weight.detach())
    elif issue == "expanded":
        model[1].weight = nn.Parameter(torch.ones(1, 2).expand(2, 2))
    elif issue == "overlap":
        model[1].weight = nn.Parameter(torch.zeros(3).as_strided((2, 2), (1, 1)))
    elif issue == "meta":
        model[1].weight = nn.Parameter(torch.empty(2, 2, device="meta"))
    else:
        model[1].compile(backend="eager")

    ctx = EMAOffloadContext(model, ema, torch.device("cpu"), auto_offload=True)
    version = model[0].weight._version
    with pytest.raises(ValueError, match="auto_offload=False"), ctx(model, True):
        pytest.fail("unsupported topology entered evaluation")
    assert model[0].weight._version == version


@pytest.mark.parametrize("offset", [4, 8])
def test_external_buffer_storage_ranges(offset):
    memory = bytearray(16)
    model = nn.Linear(1, 1)
    model.register_buffer("left", torch.frombuffer(memory, dtype=torch.float32, count=2))
    model.register_buffer("right", torch.frombuffer(memory, dtype=torch.float32, count=2, offset=offset))
    ctx = EMAOffloadContext(model, qEMA(model), torch.device("cpu"), auto_offload=True)
    version = model.weight._version
    if offset == 4:
        with pytest.raises(ValueError, match="shared storage"), ctx(model, True):
            pytest.fail("overlapping external buffers entered evaluation")
        assert model.weight._version == version
    else:
        with ctx(model, True) as active:
            active.left.add_(1)
            assert torch.count_nonzero(active.right) == 0
        assert torch.count_nonzero(model.left) == 0


def test_failed_install_restores_already_written_values():
    model = nn.Linear(2, 2)
    ema = qEMA(model)
    ctx = EMAOffloadContext(model, ema, torch.device("cpu"), auto_offload=True)
    with torch.no_grad():
        model.weight.fill_(4)
    copy = model.bias.copy_

    def fail_ema_only(src):
        if src is ema.module.bias:
            raise RuntimeError("install failed")
        return copy(src)

    with (
        patch.object(model.bias, "copy_", side_effect=fail_ema_only),
        pytest.raises(RuntimeError, match="install failed"),
    ):
        with ctx(model, True):
            pytest.fail("failed installation entered evaluation")
    assert torch.all(model.weight == 4)
    with ctx(model, True) as active:
        assert torch.equal(active.weight, ema.module.weight)


def test_failed_restore_preserves_original_error_and_prevents_reuse():
    model = nn.Linear(2, 2)
    ema = qEMA(model)
    ctx = EMAOffloadContext(model, ema, torch.device("cpu"), auto_offload=True)
    with patch.object(model.weight, "copy_", side_effect=[None, RuntimeError("restore failed")]):
        with pytest.raises(RuntimeError, match="restore failed") as exc, ctx(model, True):
            raise ValueError("loader failed")
    assert isinstance(exc.value.__context__, ValueError)
    with pytest.raises(RuntimeError, match="Restart"), ctx(model, False):
        pytest.fail("training model should be unusable")


@pytest.mark.parametrize("entry", [True, False])
def test_independent_ema_device_move_failures_propagate(entry):
    model = _RecordingModel()
    ema = qEMA(model)
    ctx = EMAOffloadContext(model, ema, torch.device("cuda", 0))
    failure = RuntimeError("move failed")
    with patch.object(ema, "to", side_effect=[failure] if entry else [ema, failure]) as move:
        with pytest.raises(RuntimeError, match="move failed"), ctx(model, True) as active:
            assert active is ema and not entry
    assert move.call_count == (1 if entry else 2)
    assert model.calls == []


def test_rebound_buffer_cannot_silently_survive_restore():
    model = _BufferOnlyModel()
    ctx = EMAOffloadContext(model, qEMA(model), torch.device("cpu"), auto_offload=True)
    with pytest.raises(RuntimeError, match="bindings changed"), ctx(model, True) as active:
        active.scale = active.scale.clone()
    with pytest.raises(RuntimeError, match="Restart"):
        ctx.check_ready()


def test_swap_backup_failure_does_not_touch_live_parameters():
    model = nn.Linear(2, 2)
    ema = qEMA(model)
    ctx = EMAOffloadContext(model, ema, torch.device("cpu"), auto_offload=True)
    version = model.weight._version
    with patch.object(model.bias, "detach", side_effect=MemoryError("CPU backup")):
        with pytest.raises(MemoryError, match="CPU backup"), ctx(model, True):
            pytest.fail("incomplete backup entered evaluation")
    assert model.weight._version == version
    ctx.check_ready()


@pytest.mark.parametrize("layout", ["channels_last", "transpose", "slice"])
def test_swap_noncontiguous_registered_tensors(layout):
    model = nn.Conv2d(2, 3, 3).to(memory_format=torch.channels_last)
    table = torch.arange(12).reshape(3, 4)
    model.register_buffer("table", table[:, ::2] if layout == "slice" else table.T)
    if layout == "transpose":
        model.weight = nn.Parameter(model.weight.transpose(2, 3))
    ema = qEMA(model)
    with torch.no_grad():
        model.weight.add_(3)
        model.table.add_(4)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    strides = (model.weight.stride(), model.table.stride())
    ctx = EMAOffloadContext(model, ema, torch.device("cpu"), auto_offload=True)
    with ctx(model, True) as active:
        torch.testing.assert_close(active.state_dict(), ema.module.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    assert (model.weight.stride(), model.table.stride()) == strides


def test_swap_never_calls_checkpoint_extra_state_hooks():
    class Model(nn.Linear):
        def get_extra_state(self):
            return {"version": 1}

    model = Model(2, 2)
    ema = qEMA(model)
    ctx = EMAOffloadContext(model, ema, torch.device("cpu"), auto_offload=True)
    with (
        patch.object(model, "get_extra_state", wraps=model.get_extra_state) as live,
        patch.object(ema.module, "get_extra_state", wraps=ema.module.get_extra_state) as shadow,
    ):
        with ctx(model, True) as active:
            assert active is model
        live.assert_not_called()
        shadow.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_swap_keeps_host_buffer_and_extra_state_on_their_devices():
    class Model(nn.Linear):
        def get_extra_state(self):
            return self.weight.new_ones(1)

    model = Model(2, 2).cuda()
    model.register_buffer("indices", torch.arange(3))
    ema = qEMA(model, device="cpu")
    assert model.get_extra_state().is_cuda and ema.module.get_extra_state().device.type == "cpu"
    model.indices.add_(4)
    ctx = EMAOffloadContext(model, ema, model.weight.device, auto_offload=True)
    with ctx(model, True) as active:
        assert active.weight.is_cuda and active.indices.device.type == "cpu"
        assert torch.equal(active.indices, torch.arange(3))
    assert torch.equal(model.indices, torch.arange(3) + 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ema_offload_context_unindexed_cuda_fast_path_and_mixed_device_guards():
    model = _RecordingModel().cuda()
    ema = qEMA(model, device=None)
    ctx = EMAOffloadContext(model, ema, torch.device("cuda"), auto_offload=False)
    with patch.object(ema, "to", wraps=ema.to) as move:
        with ctx(model, use_ema=True) as active:
            assert active is ema
        move.assert_not_called()

    # CUDA parameters + intentional CPU host buffer takes fast path without migrating host buffer.
    ema.module.register_buffer("host_idx", torch.arange(3))
    with patch.object(ema, "to", wraps=ema.to) as move:
        with ctx(model, use_ema=True) as active:
            assert active is ema
            assert ema.module.host_idx.device.type == "cpu"
        move.assert_not_called()
    assert ema.module.host_idx.device.type == "cpu"

    # Mixed off-device projection (CPU params + CUDA buffer) must fail before calling .to().
    mixed_model = _RecordingModel()
    mixed_ema = qEMA(mixed_model, device="cpu")
    mixed_ema.module.register_buffer("gpu_buf", torch.ones(2, device="cuda"))
    mixed_ctx = EMAOffloadContext(model, mixed_ema, torch.device("cuda"), auto_offload=False)
    with patch.object(mixed_ema, "to", wraps=mixed_ema.to) as move:
        with pytest.raises(ValueError, match="mixed-device EMA model"):
            with mixed_ctx(model, use_ema=True):
                pytest.fail("mixed off-device EMA should not enter evaluation")
        move.assert_not_called()
    assert mixed_ema.module.weight.device.type == "cpu"
    assert mixed_ema.module.gpu_buf.device.type == "cuda"


def test_preserve_module_modes_invokes_custom_train_and_handles_mixed_shared_dag():
    class CustomTrainLinear(nn.Linear):
        def __init__(self, in_features: int, out_features: int):
            super().__init__(in_features, out_features)
            self.train_calls: list[bool] = []

        def train(self, mode: bool = True):
            self.train_calls.append(mode)
            self.weight.requires_grad_(mode)
            return super().train(mode)

    # Normal exit restores custom train() side effects and allows subsequent gradient updates.
    layer = CustomTrainLinear(2, 1)
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    before = layer.weight.detach().clone()
    with preserve_module_modes(layer):
        layer.eval()
        assert layer.training is False
        assert layer.weight.requires_grad is False
    assert layer.training is True
    assert layer.weight.requires_grad is True
    assert layer.train_calls == [False, True]
    opt.zero_grad()
    loss = layer(torch.ones(1, 2)).sum()
    loss.backward()
    assert layer.weight.grad is not None
    opt.step()
    assert not torch.equal(layer.weight, before)

    # Exception inside evaluation still restores custom train() side effects.
    layer.train_calls.clear()
    with pytest.raises(RuntimeError, match="eval boom"):
        with preserve_module_modes(layer):
            layer.eval()
            assert layer.weight.requires_grad is False
            raise RuntimeError("eval boom")
    assert layer.training is True
    assert layer.weight.requires_grad is True
    assert layer.train_calls == [False, True]

    # Mixed submodule modes and shared-module DAG preserve each module's saved mode.
    shared = CustomTrainLinear(2, 2)
    branch_eval = nn.Sequential(shared)
    branch_train = nn.Sequential(shared)

    class SharedDagModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = branch_eval
            self.b = branch_train
            self.head = CustomTrainLinear(2, 1)

    dag = SharedDagModel()
    dag.train(True)
    dag.a.eval()
    dag.b.train(True)
    shared.eval()
    shared.train_calls.clear()
    dag.head.train_calls.clear()

    with preserve_module_modes(dag):
        dag.eval()
        assert dag.head.weight.requires_grad is False

    assert dag.training is True
    assert dag.a.training is False
    assert dag.b.training is True
    assert shared.training is False
    assert shared.weight.requires_grad is False
    assert dag.head.training is True
    assert dag.head.weight.requires_grad is True


def test_preserve_module_modes_releases_discarded_model_without_gc():
    import gc
    import weakref

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(3):
            model = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 1))
            weight_ref = weakref.ref(model[0].weight)
            with preserve_module_modes(model):
                model.eval()
            del model
            assert weight_ref() is None
    finally:
        if was_enabled:
            gc.enable()
