from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import qqtools as qt
from qqtools.plugins.qpipeline import Stage, create_pipeline, load_checkpoint_weights, qPipeline
from qqtools.plugins.qpipeline.cmd_args import prepare_cmd_args
from qqtools.plugins.qpipeline.runner.contracts import BoundaryDispatchError
from qqtools.plugins.qpipeline.runner.eval_runner import evaluate_runner, infer_runner
from qqtools.plugins.qpipeline.runner.runner import train_runner
from qqtools.plugins.qpipeline.task.qtask import qTaskBase
from tests.helpers.qpipeline import TinyModel, TinyTask


class _DeterministicLinearModel(nn.Module):
    def __init__(self, in_dim: int = 4):
        super().__init__()
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.fc(x)


class _DeterministicEvalTask(qTaskBase):
    def __init__(self, seed: int = 123):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(16, 4, generator=gen)
        y = x[:, :1] * 2.0 + 0.5
        train_ds = torch.utils.data.TensorDataset(x[:8], y[:8])
        val_ds = torch.utils.data.TensorDataset(x[8:12], y[8:12])
        test_ds = torch.utils.data.TensorDataset(x[12:], y[12:])
        self.train_loader = torch.utils.data.DataLoader(train_ds, batch_size=4, shuffle=False)
        self.val_loader = torch.utils.data.DataLoader(val_ds, batch_size=4, shuffle=False)
        self.test_loader = torch.utils.data.DataLoader(test_ds, batch_size=4, shuffle=False)

    @staticmethod
    def pre_batch_forward(batch_data):
        x, y = batch_data
        return {"x": x, "y": y}

    def batch_forward(self, model, batch_data):
        return {"pred": model(batch_data["x"]), "target": batch_data["y"]}

    def batch_loss(self, out, batch_data, loss_fn=None):
        loss = nn.MSELoss()(out["pred"], out["target"])
        return {"loss": (loss, out["pred"].shape[0])}

    def batch_metric(self, out, batch_data):
        mse = nn.MSELoss()(out["pred"], out["target"])
        return {"mse": (mse, out["pred"].shape[0])}

    def post_metrics_to_value(self, result, *, stage: Stage):
        return float(result["mse"])


def _make_train_args(log_dir: Path, *, optimizer: str = "adamw", ema: bool = True, accum_dtype: str | None = None):
    ema_params = {"ema": ema, "ema_decay": 0.9, "device": "cpu"}
    if accum_dtype is not None:
        ema_params["accum_dtype"] = accum_dtype
    return qt.qDict(
        {
            "seed": 42,
            "log_dir": str(log_dir),
            "config_file": None,
            "print_freq": 10,
            "device": torch.device("cpu"),
            "rank": 0,
            "local_rank": 0,
            "distributed": False,
            "ddp_detect": False,
            "test": False,
            "render_type": "plain",
            "ckp_file": None,
            "init_file": None,
            "optim": {
                "optimizer": optimizer,
                "optimizer_params": {"lr": 0.2},
                "loss": "mse",
                "ema_params": ema_params if ema else {"ema": False},
            },
            "runner": {
                "run_mode": "epoch",
                "max_epochs": 2,
                "max_steps": None,
                "eval_interval": 1,
                "save_interval": 1,
                "clip_grad": None,
                "checkpoint": {
                    "target": "ema_val_metric" if ema else "val_metric",
                    "mode": "min",
                    "min_delta": 0.0,
                    "regular_latest_only": False,
                },
                "early_stop": {
                    "enabled": False,
                },
            },
            "task": {
                "dataset": "synthetic",
                "dataloader": {"batch_size": 4},
            },
        }
    )


def _train_and_find_checkpoint(tmp_path: Path, *, runtime_kind: str, accum_dtype: str | None) -> tuple[Path, Path]:
    log_dir = tmp_path / f"train_{runtime_kind}_{accum_dtype or 'native'}"
    args = _make_train_args(log_dir, ema=True, accum_dtype=accum_dtype)
    task = _DeterministicEvalTask()
    model = _DeterministicLinearModel()

    if runtime_kind == "plan":

        class _TrainPipe(qPipeline):
            @staticmethod
            def prepare_task(_args):
                return task

            @staticmethod
            def prepare_model(_args):
                return model

        pipe = _TrainPipe(args, mode="train")
        pipe.fit()
    else:
        from qqtools.plugins.qpipeline.entry_utils.qema import qEMA

        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        ema_model = qEMA(
            model,
            decay=0.9,
            device="cpu",
            accum_dtype=torch.float64 if accum_dtype == "float64" else None,
        )
        log_dir.mkdir(parents=True, exist_ok=True)
        train_runner(
            model=model,
            task=task,
            loss_fn=nn.MSELoss(),
            args=args,
            optimizer=optimizer,
            scheduler=None,
            max_epochs=2,
            save_dir=str(log_dir),
            ema_model=ema_model,
            run_mode="epoch",
            eval_interval=1,
            save_interval=1,
        )

    best_ckps = sorted(log_dir.glob("best_epoch*_step*.pt"))
    regular_ckps = sorted(log_dir.glob("epoch*_step*.pt"))
    assert best_ckps, f"Expected best checkpoint in {log_dir}"
    assert regular_ckps, f"Expected regular checkpoint in {log_dir}"
    ckpt_path = best_ckps[-1]
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert raw["optim_runtime_kind"] == runtime_kind
    assert "ema_state_dict" in raw and raw["ema_state_dict"] is not None
    # Ensure model and EMA weights actually diverged during training.
    assert not torch.allclose(raw["model_state_dict"]["fc.weight"], raw["ema_state_dict"]["module.fc.weight"].float())
    return ckpt_path, regular_ckps[-1]


@pytest.mark.parametrize(
    ("runtime_kind", "accum_dtype"),
    [
        ("plan", "float64"),
        ("bound", None),
    ],
)
def test_end_to_end_train_runner_ema_checkpoints_across_all_entrypoints(
    monkeypatch, tmp_path: Path, runtime_kind: str, accum_dtype: str | None
):
    ckpt_path, regular_ckpt_path = _train_and_find_checkpoint(
        tmp_path, runtime_kind=runtime_kind, accum_dtype=accum_dtype
    )
    # Regular checkpoint loads cleanly with both model and ema selections.
    reg_raw = torch.load(regular_ckpt_path, map_location="cpu", weights_only=True)
    reg_model_std = _DeterministicLinearModel()
    load_checkpoint_weights(reg_model_std, regular_ckpt_path, weights="model")
    assert torch.allclose(reg_model_std.fc.weight, reg_raw["model_state_dict"]["fc.weight"])
    reg_model_ema = _DeterministicLinearModel()
    load_checkpoint_weights(reg_model_ema, regular_ckpt_path, weights="ema")
    assert torch.allclose(reg_model_ema.fc.weight, reg_raw["ema_state_dict"]["module.fc.weight"].float())
    # Eval YAML intentionally omits optim.ema_params.accum_dtype.
    eval_cfg = tmp_path / f"eval_{runtime_kind}.yaml"
    eval_cfg.write_text(
        f"seed: 42\nlog_dir: {tmp_path / f'eval_logs_{runtime_kind}'}\nrender_type: plain\n",
        encoding="utf-8",
    )

    # 1. Direct load_checkpoint_weights + evaluate_runner + infer_runner
    direct_task = _DeterministicEvalTask()
    direct_model_std = _DeterministicLinearModel()
    direct_model_ema = _DeterministicLinearModel()
    load_checkpoint_weights(direct_model_std, ckpt_path, weights="model")
    load_checkpoint_weights(direct_model_ema, ckpt_path, weights="ema")

    base_eval_args = qt.qDict(
        {"device": torch.device("cpu"), "rank": 0, "distributed": False, "render_type": "plain", "print_freq": 10}
    )
    direct_std_eval = evaluate_runner(
        direct_model_std, direct_task, direct_task.val_loader, base_eval_args, stage=Stage.VAL
    )
    direct_ema_eval = evaluate_runner(
        direct_model_ema, direct_task, direct_task.val_loader, base_eval_args, stage=Stage.VAL
    )
    direct_ema_infer = infer_runner(direct_model_ema, direct_task, direct_task.test_loader, base_eval_args)
    assert direct_std_eval is not None and direct_ema_eval is not None and direct_ema_infer is not None
    assert direct_std_eval.target_value("val_metric") != pytest.approx(direct_ema_eval.target_value("val_metric"))
    assert direct_ema_eval.target_value("ema_val_metric") is None

    # 2. create_pipeline() CLI with --ckp-weights ema and --ckp-weights model
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval.py", "-c", str(eval_cfg), "--test", "--ckp", str(ckpt_path), "--ckp-weights", "ema"],
    )
    pipe_ema = create_pipeline(lambda _a: _DeterministicLinearModel(), lambda _a: _DeterministicEvalTask())
    pipe_ema_eval = pipe_ema.evaluate_once(pipe_ema.task.val_loader, stage=Stage.VAL)
    pipe_ema_infer = pipe_ema.infer(pipe_ema.task.test_loader)

    assert pipe_ema_eval is not None and pipe_ema_infer is not None
    assert pipe_ema_eval.models[0].variant == "standard"
    assert pipe_ema_eval.target_value("val_metric") == pytest.approx(direct_ema_eval.target_value("val_metric"))
    assert pipe_ema_eval.target_value("ema_val_metric") is None
    assert torch.allclose(pipe_ema_infer["pred"], direct_ema_infer["pred"])

    log_text_ema = (Path(pipe_ema.args.log_dir) / "debug.log").read_text(encoding="utf-8")
    assert "loaded checkpoint ema_state_dict" in log_text_ema

    # Reloading pipe_ema.model with ordinary weights stays consistent with evaluate_runner (no stale provenance).
    load_checkpoint_weights(pipe_ema.model, ckpt_path, weights="model")
    reloaded_eval = pipe_ema.evaluate_once(pipe_ema.task.val_loader, stage=Stage.VAL)
    assert reloaded_eval is not None
    assert reloaded_eval.models[0].variant == "standard"
    assert reloaded_eval.target_value("val_metric") == pytest.approx(direct_std_eval.target_value("val_metric"))

    # 3. prepare_cmd_args() + qPipeline subclass with default omitted --ckp-weights -> logs factual EMA hint
    eval_cfg_default = tmp_path / f"eval_default_{runtime_kind}.yaml"
    eval_cfg_default.write_text(
        f"seed: 42\nlog_dir: {tmp_path / f'eval_default_logs_{runtime_kind}'}\nrender_type: plain\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["eval.py", "-c", str(eval_cfg_default), "--test", "--ckp", str(ckpt_path)])
    cli_args = prepare_cmd_args()

    class _SubPipe(qPipeline):
        @staticmethod
        def prepare_task(_a):
            return _DeterministicEvalTask()

        @staticmethod
        def prepare_model(_a):
            return _DeterministicLinearModel()

    pipe_default = _SubPipe(cli_args, mode="test")
    default_eval = pipe_default.evaluate_once(pipe_default.task.val_loader, stage=Stage.VAL)
    assert default_eval is not None
    assert default_eval.target_value("val_metric") == pytest.approx(direct_std_eval.target_value("val_metric"))
    log_text_default = (Path(pipe_default.args.log_dir) / "debug.log").read_text(encoding="utf-8")
    assert "(ema_state_dict also available)" in log_text_default

    # 4. Programmatic qPipeline(args, mode="test", task=..., model=...)
    prog_args = qt.qDict(
        {
            "seed": 42,
            "log_dir": str(tmp_path / f"prog_logs_{runtime_kind}"),
            "config_file": None,
            "ckp_file": str(ckpt_path),
            "ckp_weights": "ema",
            "init_file": None,
            "ddp_detect": False,
            "render_type": "plain",
            "print_freq": 10,
        }
    )
    prog_task = _DeterministicEvalTask()
    prog_model = _DeterministicLinearModel()
    pipe_prog = qPipeline(prog_args, mode="test", task=prog_task, model=prog_model)
    prog_eval = pipe_prog.evaluate_once(prog_task.val_loader, stage=Stage.VAL)
    assert prog_eval is not None
    assert prog_eval.target_value("val_metric") == pytest.approx(direct_ema_eval.target_value("val_metric"))


def test_ema_export_and_init_train_model_warm_start_composition(tmp_path: Path):
    ckpt_path, _ = _train_and_find_checkpoint(tmp_path, runtime_kind="plan", accum_dtype="float64")

    # Export EMA weights as ordinary state_dict -> load via init_file
    exported_model = _DeterministicLinearModel()
    load_checkpoint_weights(exported_model, ckpt_path, weights="ema")
    export_path = tmp_path / "ema_exported.pt"
    torch.save(exported_model.state_dict(), export_path)

    test_args = qt.qDict(
        {
            "seed": 42,
            "log_dir": str(tmp_path / "export_test_logs"),
            "config_file": None,
            "ckp_file": None,
            "init_file": str(export_path),
            "ddp_detect": False,
            "render_type": "plain",
        }
    )
    loaded_pipe = qPipeline(test_args, mode="test", task=_DeterministicEvalTask(), model=_DeterministicLinearModel())
    assert torch.equal(loaded_pipe.model.fc.weight.detach().cpu(), exported_model.fc.weight)

    # Fresh training warm-start from EMA via qTaskBase.init_train_model()
    class _WarmStartTask(_DeterministicEvalTask):
        def init_train_model(self, model, args):
            load_checkpoint_weights(model, args.init_file, weights="ema")

    train_args = _make_train_args(tmp_path / "warm_start_logs", ema=True, accum_dtype=None)
    train_args.init_file = str(ckpt_path)
    warm_pipe = qPipeline(train_args, mode="train", task=_WarmStartTask(), model=_DeterministicLinearModel())
    assert torch.equal(warm_pipe.model.fc.weight.detach().cpu(), exported_model.fc.weight)
    assert warm_pipe.ema_model is not None
    assert torch.equal(warm_pipe.ema_model.module.fc.weight.detach().cpu(), exported_model.fc.weight)
    assert warm_pipe.ema_model.n_averaged.item() == 0


def test_schedule_free_checkpoint_rejects_ema_weights_without_fallback(tmp_path: Path):
    log_dir = tmp_path / "sf_train"
    args = _make_train_args(log_dir, optimizer="schedule_free_adamw", ema=False)
    pipe = qPipeline(args, mode="train", task=_DeterministicEvalTask(), model=_DeterministicLinearModel())
    pipe.fit()

    ckps = sorted(log_dir.glob("*.pt"))
    assert ckps
    sf_ckpt = ckps[-1]

    target = _DeterministicLinearModel()
    with torch.no_grad():
        target.fc.weight.fill_(77.0)
    orig = target.fc.weight.clone()

    with pytest.raises(ValueError, match="ema_state_dict"):
        load_checkpoint_weights(target, sf_ckpt, weights="ema")
    assert torch.equal(target.fc.weight, orig)


def test_qpipeline_ckp_weights_mode_and_file_validation(tmp_path: Path):
    ckpt_path, _ = _train_and_find_checkpoint(tmp_path, runtime_kind="plan", accum_dtype=None)

    # Train mode rejects non-None ckp_weights, including when mode="train" overrides args.test=True.
    for weights_val in ("model", "ema"):
        train_args = _make_train_args(tmp_path / f"reject_train_{weights_val}", ema=False)
        train_args.test = True
        train_args.ckp_file = str(ckpt_path)
        train_args.ckp_weights = weights_val
        with pytest.raises(ValueError, match="only supported in test mode"):
            qPipeline(train_args, mode="train", task=_DeterministicEvalTask(), model=_DeterministicLinearModel())

    # Test mode rejects explicit ckp_weights when ckp_file is missing (including init_file-only).
    init_only = tmp_path / "init_only.pt"
    torch.save(_DeterministicLinearModel().state_dict(), init_only)
    for weights_val in ("model", "ema"):
        test_args = qt.qDict(
            {
                "seed": 42,
                "log_dir": str(tmp_path / f"reject_no_ckp_{weights_val}"),
                "config_file": None,
                "ckp_file": None,
                "init_file": str(init_only),
                "ckp_weights": weights_val,
                "ddp_detect": False,
                "render_type": "plain",
            }
        )
        with pytest.raises(ValueError, match="requires args.ckp_file"):
            qPipeline(test_args, mode="test", task=_DeterministicEvalTask(), model=_DeterministicLinearModel())

    # Missing ckp_file with ckp_weights="ema" still fails fast before prepare_logdir creates log_dir.
    missing_log_dir = tmp_path / "missing_ckp_logdir"
    missing_args = qt.qDict(
        {
            "seed": 42,
            "log_dir": str(missing_log_dir),
            "config_file": None,
            "ckp_file": str(tmp_path / "does_not_exist.pt"),
            "ckp_weights": "ema",
            "init_file": None,
            "ddp_detect": False,
            "render_type": "plain",
        }
    )
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        qPipeline(missing_args, mode="test", task=_DeterministicEvalTask(), model=_DeterministicLinearModel())
    assert not missing_log_dir.exists()


class _FailingLoadModel(nn.Module):
    def __init__(self, *, should_fail: bool):
        super().__init__()
        self.fc = nn.Linear(4, 1)
        self.should_fail = should_fail

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if self.should_fail:
            raise RuntimeError("rank-local hook boom")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class _DummyDDPPipeline(qPipeline):
    @staticmethod
    def prepare_task(_args):
        return TinyTask()

    @staticmethod
    def prepare_model(_args):
        return TinyModel()


def _ddp_test_weight_worker(
    rank: int,
    world_size: int,
    init_file: str,
    scenario: str,
    good_ckpt: str,
    bad_ckpt: str,
    result_queue,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ckp_file = good_ckpt
        ckp_weights: str | None = "ema"
        model: nn.Module = _DeterministicLinearModel()

        if scenario == "disagree":
            ckp_weights = "ema" if rank == 0 else "model"
        elif scenario == "corrupt_rank1":
            ckp_file = bad_ckpt if rank == 1 else good_ckpt
        elif scenario == "hook_fail_rank1":
            model = _FailingLoadModel(should_fail=(rank == 1))

        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        args = qt.qDict(
            {
                "distributed": True,
                "ckp_file": ckp_file,
                "init_file": None,
                "ckp_weights": ckp_weights,
            }
        )
        pipe = object.__new__(_DummyDDPPipeline)
        pipe.args = args
        pipe.mode = "test"
        pipe._ensure_runtime_ready = lambda: None
        pipe.model = ddp_model
        pipe.task = None
        pipe.logger = qt.plugins.qpipeline.qlogger.ConsoleLogger(rank=rank)

        try:
            pipe.init_for_test()
        except BoundaryDispatchError as exc:
            result_queue.put((rank, "BoundaryDispatchError", str(exc)))
        else:
            # Exercise a real DDP backward pass after EMA weight load to confirm bucket binding stays intact.
            x = torch.full((2, 4), float(rank + 1))
            loss = pipe.model(x).sum()
            loss.backward()
            grad_sum = float(pipe.model.module.fc.weight.grad.sum().item())
            weight_sum = float(pipe.model.module.fc.weight.sum().item())
            result_queue.put((rank, "ok", (weight_sum, grad_sum)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("scenario", "expected_substr"),
    [
        ("ok", None),
        ("disagree", "test weight loading diverged across ranks"),
        ("corrupt_rank1", "test weight loading failed on rank 1"),
        ("hook_fail_rank1", "test weight loading failed on rank 1"),
    ],
)
def test_ddp_test_weight_loading_single_phase_settlement(tmp_path: Path, scenario: str, expected_substr: str | None):
    good_ckpt, _ = _train_and_find_checkpoint(tmp_path, runtime_kind="plan", accum_dtype="float64")
    expected_ema_weight_sum = float(
        torch.load(good_ckpt, map_location="cpu", weights_only=True)["ema_state_dict"]["module.fc.weight"]
        .to(torch.float32)
        .sum()
        .item()
    )
    bad_ckpt = tmp_path / "corrupt_ema.pt"
    raw = torch.load(good_ckpt, map_location="cpu", weights_only=True)
    raw["ema_state_dict"]["n_averaged"] = torch.tensor(-3, dtype=torch.long)
    torch.save(raw, bad_ckpt)

    init_file = str(tmp_path / f"ddp_init_{scenario}")
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    mp.spawn(
        _ddp_test_weight_worker,
        args=(2, init_file, scenario, str(good_ckpt), str(bad_ckpt), result_queue),
        nprocs=2,
        join=True,
    )
    results = sorted(result_queue.get(timeout=20) for _ in range(2))
    if scenario == "ok":
        assert results[0][1] == "ok" and results[1][1] == "ok"
        assert results[0][2][0] == pytest.approx(expected_ema_weight_sum)
        assert results[1][2][0] == pytest.approx(expected_ema_weight_sum)
        assert results[0][2][1] == pytest.approx(results[1][2][1])
    else:
        assert results[0][0] == 0 and results[0][1] == "BoundaryDispatchError"
        assert results[1][0] == 1 and results[1][1] == "BoundaryDispatchError"
        assert expected_substr is not None
        assert expected_substr in results[0][2]
        assert expected_substr in results[1][2]
