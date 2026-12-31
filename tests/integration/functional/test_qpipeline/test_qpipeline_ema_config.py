from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import qqtools as qt
import qqtools.plugins.qpipeline.qpipeline as qpipeline_module
from qqtools.plugins.qpipeline.qpipeline import qPipeline
from qqtools.plugins.qpipeline.runner.contracts import BoundaryDispatchError


class _DummyPipeline(qPipeline):
    @staticmethod
    def prepare_task(args):
        raise NotImplementedError

    @staticmethod
    def prepare_model(args):
        raise NotImplementedError


def _make_train_args(base_args, ema_params):
    args = base_args.copy()
    args["optim"] = qt.qDict({"loss": "mse", "ema_params": ema_params})
    return args


@pytest.mark.parametrize(
    ("accum_dtype_cfg", "expected_dtype"),
    [(None, None), ("float32", torch.float32), ("float64", torch.float64)],
)
def test_qpipeline_init_for_train_passes_accum_dtype_to_qema(
    base_args, tiny_task, tiny_model, accum_dtype_cfg, expected_dtype
):
    ema_params = {"ema": True, "ema_decay": 0.95}
    if accum_dtype_cfg is not None:
        ema_params["accum_dtype"] = accum_dtype_cfg
    args = _make_train_args(base_args, ema_params)
    pipe = _DummyPipeline(args, mode="train", task=tiny_task, model=tiny_model)
    assert pipe.ema_model is not None
    assert pipe.ema_model.accum_dtype == expected_dtype


@pytest.mark.parametrize("device_cfg", [None, "cpu", "model"])
def test_qpipeline_init_for_train_respects_ema_device(monkeypatch, base_args, tiny_task, tiny_model, device_cfg):
    seen_device_kwargs = []
    orig_qema = qpipeline_module.qEMA

    def spy_qema(*args, **kwargs):
        seen_device_kwargs.append(args[2] if len(args) >= 3 else kwargs.get("device"))
        return orig_qema(*args, **kwargs)

    monkeypatch.setattr(qpipeline_module, "qEMA", spy_qema)
    ema_params = {"ema": True, "ema_decay": 0.95}
    if device_cfg is not None:
        ema_params["device"] = device_cfg
    args = _make_train_args(base_args, ema_params)
    pipe = _DummyPipeline(args, mode="train", task=tiny_task, model=tiny_model)
    assert pipe.ema_model is not None
    expected_kwarg = None if device_cfg == "model" else torch.device("cpu")
    assert seen_device_kwargs == [expected_kwarg]
    expected_device = args.device if device_cfg == "model" else torch.device("cpu")
    assert pipe.ema_model.device == expected_device
    assert all(p.device == expected_device for p in pipe.ema_model.module.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("device_cfg", [None, "cpu", "model"])
def test_qpipeline_init_for_train_respects_ema_device_cuda(base_args, tiny_task, tiny_model, device_cfg):
    ema_params = {"ema": True, "ema_decay": 0.95}
    if device_cfg is not None:
        ema_params["device"] = device_cfg
    args = _make_train_args(base_args, ema_params)
    args["device"] = torch.device("cuda:0")
    cuda_model = tiny_model.to("cuda:0")
    pipe = _DummyPipeline(args, mode="train", task=tiny_task, model=cuda_model)
    assert pipe.ema_model is not None
    expected_device = torch.device("cuda:0") if device_cfg == "model" else torch.device("cpu")
    assert pipe.ema_model.device == expected_device
    assert all(p.device == expected_device for p in pipe.ema_model.module.parameters())


def test_qpipeline_init_for_train_rejects_model_device_with_auto_offload(base_args, tiny_task, tiny_model):
    args = _make_train_args(base_args, {"ema": True, "device": "model", "auto_offload": True})
    with pytest.raises(ValueError, match="device='model'.*auto_offload=True"):
        _DummyPipeline(args, mode="train", task=tiny_task, model=tiny_model)


def test_qpipeline_init_for_train_default_decay_allows_multiple_updates(base_args, tiny_task, tiny_model):
    args = _make_train_args(base_args, {"ema": True})
    pipe = _DummyPipeline(args, mode="train", task=tiny_task, model=tiny_model)
    assert pipe.ema_model is not None
    pipe.ema_model.update()
    pipe.ema_model.update()
    assert pipe.ema_model.n_averaged.item() == 2


@pytest.mark.parametrize(
    ("optim_section", "has_ema_model", "expected_auto_offload"),
    [
        ({"ema_params": {"auto_offload": False}}, True, False),
        (None, False, False),
    ],
)
def test_qpipeline_fit_works_when_init_for_train_bypassed(
    monkeypatch, base_args, optim_section, has_ema_model, expected_auto_offload
):
    captured = {}

    def fake_train_runner(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(qpipeline_module, "train_runner", fake_train_runner)
    args = base_args.copy()
    args.runner.update({"max_epochs": 1, "max_steps": 10, "clip_grad": None})
    if optim_section is None:
        args.pop("optim", None)
    else:
        args["optim"] = optim_section

    pipe = object.__new__(_DummyPipeline)
    pipe.args = args
    pipe.mode = "train"
    pipe.model = Mock()
    pipe.task = Mock()
    pipe.loss_fn = Mock()
    pipe.extra_ckp_caches = {}
    pipe.ema_model = Mock() if has_ema_model else None
    pipe.logger = Mock()

    assert pipe.fit() == {"ok": True}
    assert captured["auto_offload"] is expected_auto_offload


def _ddp_ema_boundary_worker(rank: int, world_size: int, init_file: str, result_queue) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        args = Mock()
        args.distributed = True
        args.init_file = None
        args.ckp_file = None
        ema_params = {"ema": True, "accum_dtype": "fp64"} if rank == 1 else {"ema": True, "accum_dtype": "float64"}
        args.get = lambda key, default=None: {"ema_params": ema_params} if key == "optim" else default

        pipe = object.__new__(_DummyPipeline)
        pipe.args = args
        pipe._ensure_runtime_ready = lambda: None
        pipe.task = Mock(has_implemented=lambda _name: False)
        pipe.model = torch.nn.Linear(2, 1)
        pipe.logger = Mock()
        pipe.ema_model = None
        pipe.prepare_loss = lambda _args: Mock()

        try:
            pipe.init_for_train()
        except BoundaryDispatchError as exc:
            result_queue.put((rank, "BoundaryDispatchError", str(exc)))
        else:
            result_queue.put((rank, "ok", ""))
    finally:
        dist.destroy_process_group()


def test_qpipeline_init_for_train_ema_failure_settles_across_ddp_ranks(tmp_path):
    init_file = str(tmp_path / "ddp_init")
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    mp.spawn(_ddp_ema_boundary_worker, args=(2, init_file, result_queue), nprocs=2, join=True)

    results = sorted(result_queue.get(timeout=10) for _ in range(2))
    assert results[0][0] == 0 and results[0][1] == "BoundaryDispatchError"
    assert results[1][0] == 1 and results[1][1] == "BoundaryDispatchError"
    assert "EMA initialization failed on rank 1" in results[0][2]
    assert "EMA initialization failed on rank 1" in results[1][2]
