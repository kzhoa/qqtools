import argparse

import pytest
import torch

import qqtools as qt
from qqtools.plugins.qpipeline.cmd_args import apply_dotted_overrides, merge_basic_args, prepare_cmd_args
from qqtools.plugins.qpipeline.entry_utils.loss import (
    DDPMeanReducedLoss,
    FocalLoss,
    RMSELoss,
    parse_loss_name,
    prepare_loss,
)
from qqtools.plugins.qpipeline.entry_utils.optimizer import getCanonicalName, prepare_optimizer
from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler


def test_merge_basic_args_reads_yaml_and_keeps_extra(cmd_args_from_yaml, tmp_path):
    cmd_args = cmd_args_from_yaml("epoch_minimal.yaml", extra_flag="hello")
    args = merge_basic_args(cmd_args)

    assert args.runner.max_epochs == 3
    assert args.runner.run_mode == "epoch"
    assert args.extra_flag == "hello"
    assert args.log_dir == str(tmp_path / "logs")


def test_merge_basic_args_reads_checkpoint_regular_latest_only(cmd_args_from_yaml, tmp_path):
    config_path = tmp_path / "regular_latest_only.yaml"
    config_path.write_text(
        """
log_dir: ./logs
optim:
  optimizer: adam
  optimizer_params:
    lr: 0.001
  loss: mse
runner:
  run_mode: epoch
  max_epochs: 3
  eval_interval: 1
  early_stop:
    patience: 2
  checkpoint:
    regular_latest_only: false
task:
  dataset: dummy
  dataloader:
    batch_size: 2
""".strip(),
        encoding="utf-8",
    )
    cmd_args = cmd_args_from_yaml(config_path.name)
    cmd_args.config = str(config_path)

    args = merge_basic_args(cmd_args)

    assert args.runner.checkpoint.regular_latest_only is False


def test_apply_dotted_overrides_updates_existing_nested_int(base_args):
    apply_dotted_overrides(base_args, ["--runner.max_epochs", "32"], set(), set())

    assert base_args.runner.max_epochs == 32


def test_apply_dotted_overrides_equals_form_and_nested_creation(base_args):
    apply_dotted_overrides(base_args, ["--task.dataloader.eval_batch_size=16"], set(), set())

    assert base_args.task.dataloader.eval_batch_size == 16


def test_apply_dotted_overrides_type_aware_string_preserves_type(base_args):
    base_args.task = qt.qDict({"run_id": "007"})

    apply_dotted_overrides(base_args, ["--task.run_id", "42"], set(), set())

    assert base_args.task.run_id == "42"


def test_apply_dotted_overrides_generic_bool_autocast_uses_str2bool_vocabulary(base_args):
    apply_dotted_overrides(base_args, ["--task.debug", "yes"], set(), set())

    assert base_args.task.debug is True


def test_apply_dotted_overrides_generic_autocast_keeps_numeric_one_as_int(base_args):
    apply_dotted_overrides(base_args, ["--task.num_workers", "1"], set(), set())

    assert base_args.task.num_workers == 1
    assert isinstance(base_args.task.num_workers, int)


def test_apply_dotted_overrides_flag_only_existing_bool_sets_true(base_args):
    base_args.runner.fast_dev_run = False

    apply_dotted_overrides(base_args, ["--runner.fast_dev_run"], set(), set())

    assert base_args.runner.fast_dev_run is True


def test_apply_dotted_overrides_precedence_over_yaml(cmd_args_from_yaml):
    cmd_args = cmd_args_from_yaml("epoch_minimal.yaml")
    args = merge_basic_args(cmd_args)

    apply_dotted_overrides(args, ["--runner.max_epochs", "7"], set(), set())

    assert args.runner.max_epochs == 7


def test_apply_dotted_overrides_reject_duplicate_keys(base_args):
    with pytest.raises(ValueError, match="Duplicate dotted override key 'task.lr'"):
        apply_dotted_overrides(base_args, ["--task.lr", "0.001", "--task.lr=0.0005"], set(), set())


def test_apply_dotted_overrides_reject_invalid_segment(base_args):
    with pytest.raises(ValueError, match="Invalid override key 'task.bad-key'"):
        apply_dotted_overrides(base_args, ["--task.bad-key", "1"], set(), set())


def test_apply_dotted_overrides_reject_excessive_depth(base_args):
    with pytest.raises(ValueError, match="exceeds max depth 8"):
        apply_dotted_overrides(base_args, ["--a.b.c.d.e.f.g.h.i", "1"], set(), set())


def test_apply_dotted_overrides_reject_path_collision(base_args):
    base_args.task = qt.qDict({"name": "demo"})

    with pytest.raises(ValueError, match="Invalid override path 'task.name.value'"):
        apply_dotted_overrides(base_args, ["--task.name.value", "x"], set(), set())


def test_apply_dotted_overrides_reject_flag_only_non_bool_target(base_args):
    base_args.task = qt.qDict({"val_split": "val_id"})

    with pytest.raises(ValueError, match="Flag-only override requires boolean target for 'task.val_split'"):
        apply_dotted_overrides(base_args, ["--task.val_split"], set(), set())


def test_apply_dotted_overrides_reject_invalid_typed_cast(base_args):
    base_args.task = qt.qDict({"epochs": 10})

    with pytest.raises(ValueError, match="Invalid int override for 'task.epochs' with value 'abc'"):
        apply_dotted_overrides(base_args, ["--task.epochs", "abc"], set(), set())


def test_apply_dotted_overrides_reject_parser_owned_exact_path(base_args):
    with pytest.raises(ValueError, match="Override key 'config' is reserved by the explicit parser"):
        apply_dotted_overrides(base_args, ["--config", "foo.yaml"], {"config"}, {"config"})


def test_apply_dotted_overrides_reject_reserved_top_level_subpath(base_args):
    with pytest.raises(ValueError, match="targets reserved top-level key 'config'"):
        apply_dotted_overrides(base_args, ["--config.path", "foo.yaml"], {"config"}, {"config"})


def test_apply_dotted_overrides_allows_negative_values_via_equals_form(base_args):
    apply_dotted_overrides(base_args, ["--task.threshold=-0.5"], set(), set())

    assert base_args.task.threshold == pytest.approx(-0.5)


def test_prepare_cmd_args_patch_consumes_known_flag_not_override(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
log_dir: ./logs
runner:
  max_epochs: 3
task:
  val_split: val_id
""".strip(),
        encoding="utf-8",
    )

    def patch(parser: argparse.ArgumentParser):
        parser.add_argument("--lr", type=float, default=None)
        return parser

    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "--lr",
            "0.01",
            "--task.val_split",
            "val_ood",
        ],
    )

    args = prepare_cmd_args(patch=patch)

    assert args.lr == pytest.approx(0.01)
    assert args.task.val_split == "val_ood"


def test_prepare_cmd_args_negative_value_requires_equals_form(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("log_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "--task.threshold",
            "-0.5",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        prepare_cmd_args()

    assert exc_info.value.code == 2


def test_prepare_cmd_args_negative_value_requires_equals_form_reports_argparse_error(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("log_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "--task.threshold",
            "-0.5",
        ],
    )

    with pytest.raises(SystemExit):
        prepare_cmd_args()

    assert "unrecognized arguments: -0.5" in capsys.readouterr().err


def test_prepare_cmd_args_rejects_unknown_non_dotted_flag(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("log_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "--unknown",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        prepare_cmd_args()

    assert exc_info.value.code == 2
    assert "unrecognized arguments: --unknown" in capsys.readouterr().err


def test_prepare_cmd_args_rejects_unknown_non_dotted_flag_with_value(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("log_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "--configx",
            "1",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        prepare_cmd_args()

    assert exc_info.value.code == 2
    assert "unrecognized arguments: --configx" in capsys.readouterr().err


def test_prepare_cmd_args_rejects_unknown_short_flag(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("log_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "-x",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        prepare_cmd_args()

    assert exc_info.value.code == 2
    assert "unrecognized arguments: -x" in capsys.readouterr().err


def test_prepare_cmd_args_rejects_unknown_positional_arg(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("log_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "extra",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        prepare_cmd_args()

    assert exc_info.value.code == 2
    assert "unrecognized arguments: extra" in capsys.readouterr().err


def test_prepare_cmd_args_rejects_trailing_unknown_positional_after_override(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("log_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--config",
            str(config_path),
            "--task.threshold",
            "0.5",
            "extra",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        prepare_cmd_args()

    assert exc_info.value.code == 2
    assert "unrecognized arguments: extra" in capsys.readouterr().err


def test_optimizer_name_invalid_raises_keyerror():
    with pytest.raises(KeyError):
        getCanonicalName("nonexistent_optim")


def test_prepare_optimizer_invalid_optim_raises(tiny_model):
    args = qt.qDict({"optim": {"optimizer": "invalid", "optimizer_params": {"lr": 1.0e-3}}})
    with pytest.raises(KeyError):
        prepare_optimizer(args, tiny_model)


def test_parse_loss_name_unknown_raises():
    with pytest.raises(NotImplementedError):
        parse_loss_name("unknown_loss")


def test_parse_loss_name_rmse_returns_rmse_loss():
    loss_fn = parse_loss_name("rmse")

    assert isinstance(loss_fn, RMSELoss)

    input_tensor = torch.tensor([1.0, 3.0])
    target_tensor = torch.tensor([1.0, 1.0])
    loss = loss_fn(input_tensor, target_tensor)

    assert torch.isclose(loss, torch.tensor((2.0**0.5)))


def test_parse_loss_name_rmse_ddp_returns_ddp_rmse_loss():
    with pytest.raises(NotImplementedError, match="rmse is not supported in DDP"):
        parse_loss_name("rmse", dpp=True)


def test_parse_loss_name_focal_ddp_returns_ddp_focal_loss():
    loss_fn = parse_loss_name("focal", dpp=True)

    assert isinstance(loss_fn, DDPMeanReducedLoss)
    assert isinstance(loss_fn.loss_fn, FocalLoss)
    assert loss_fn.loss_fn.reduction == "sum"


def test_parse_loss_name_focal_returns_mean_focal_loss():
    loss_fn = parse_loss_name("focal")

    assert isinstance(loss_fn, FocalLoss)
    assert loss_fn.reduction == "mean"


def test_prepare_loss_comboloss_success():
    args = qt.qDict(
        {
            "distributed": False,
            "optim": {
                "loss": "comboloss",
                "loss_params": {
                    "energy": ["mse", 1.0],
                    "force": ["l1", 0.5],
                },
            },
        }
    )
    loss_fn = prepare_loss(args)
    assert isinstance(loss_fn, torch.nn.Module)
    assert isinstance(loss_fn.loss_fns, torch.nn.ModuleDict)
    assert callable(loss_fn)


def test_prepare_loss_comboloss_none_loss_params_raises():
    args = qt.qDict(
        {
            "distributed": False,
            "optim": {
                "loss": "comboloss",
                "loss_params": None,
            },
        }
    )

    with pytest.raises(ValueError, match="optim.loss_params is required"):
        prepare_loss(args)


def test_prepare_loss_single_rmse_success():
    args = qt.qDict(
        {
            "distributed": False,
            "optim": {
                "loss": "rmse",
            },
        }
    )

    loss_fn = prepare_loss(args)

    assert isinstance(loss_fn, RMSELoss)


def test_comboloss_forwards_kwargs_to_child_losses():
    class CaptureLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kwargs = None

        def forward(self, input, target, **kwargs):
            self.kwargs = kwargs
            return ((input - target) ** 2).mean()

    from qqtools.plugins.qpipeline.entry_utils.loss import ComboLoss

    child_loss = CaptureLoss()
    combo = ComboLoss({"energy": child_loss}, {"energy": 1.0})

    combo({"energy": torch.tensor([1.0])}, {"energy": torch.tensor([0.0])}, natoms=torch.tensor([3]))

    assert child_loss.kwargs == {"natoms": torch.tensor([3])}


def test_comboloss_rejects_empty_loss_fns():
    from qqtools.plugins.qpipeline.entry_utils.loss import ComboLoss

    with pytest.raises(AssertionError, match="loss_fns must not be empty"):
        ComboLoss({}, {})


def test_prepare_scheduler_unknown_scheduler_raises(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "unknown",
            "scheduler_params": qt.qDict(),
            "warmup_params": qt.qDict(),
        }
    )

    with pytest.raises(ValueError):
        prepare_scheduler(args, optimizer)


def test_prepare_scheduler_lambda_scheduler_success(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "lambda",
            "scheduler_params": qt.qDict({"lr_lambda": "lambda epoch: 0.95 ** epoch"}),
            "warmup_params": qt.qDict({"warmup_steps": 2, "warmup_factor": 0.2}),
        }
    )

    with pytest.warns(FutureWarning, match=r"1\.6\.0") as record:
        scheduler = prepare_scheduler(args, optimizer)

    assert len(record) == 1
    assert "eval()" in str(record[0].message)
    assert "trusted inputs" in str(record[0].message)

    for _ in range(2):
        optimizer.zero_grad()
        tiny_model(torch.randn(2, 6)).sum().backward()
        optimizer.step()
        scheduler.step_after_optimizer_update()

    scheduler.step_main(metrics=1.0)
    assert scheduler is not None
    assert hasattr(scheduler, "main_scheduler")


@pytest.mark.parametrize("step_on", ["optimizer_step", "valid_end"])
def test_train_runner_programmatic_lambda_matches_legacy_config_trajectory(base_args, tmp_path, step_on):
    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.entry_utils.scheduler import qWarmupScheduler
    from qqtools.plugins.qpipeline.runner.runner import train_runner

    def _run_case(name: str, *, use_programmatic: bool) -> list[float]:
        torch.manual_seed(123)
        model = TinyModel()
        task = TinyTask(num_samples=32, num_features=6)
        loss_fn = torch.nn.MSELoss()
        args = base_args.copy()
        args.log_dir = str(tmp_path / name)
        args.runner = qt.qDict(
            {
                "run_mode": "epoch",
                "max_epochs": 4,
                "eval_interval": 1,
                "early_stop": {"enabled": False},
            }
        )
        args.optim = qt.qDict(
            {
                "optimizer": "sgd",
                "optimizer_params": qt.qDict({"lr": 1.0e-2}),
                "scheduler": "lambda",
                "scheduler_params": qt.qDict({"lr_lambda": "lambda step: 0.5 ** step", "step_on": step_on}),
                "warmup_params": qt.qDict({"warmup_steps": 2, "warmup_factor": 0.2}),
            }
        )

        lrs: list[float] = []
        orig_step = torch.optim.SGD.step

        def _recording_step(self, *s_args, **s_kwargs):
            result = orig_step(self, *s_args, **s_kwargs)
            lrs.append(float(self.param_groups[0]["lr"]))
            return result

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch.optim.SGD, "step", _recording_step)
            if use_programmatic:
                optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-2)
                main_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 0.5**step)
                scheduler = qWarmupScheduler(
                    optimizer,
                    warmup_steps=2,
                    warmup_factor=0.2,
                    main_scheduler=main_scheduler,
                    step_on=step_on,
                )
                train_runner(
                    model=model,
                    task=task,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    args=args,
                    max_epochs=4,
                    run_mode="epoch",
                    eval_interval=1,
                    save_dir=str(tmp_path / name),
                )
            else:
                with pytest.warns(FutureWarning, match=r"1\.6\.0"):
                    train_runner(
                        model=model,
                        task=task,
                        loss_fn=loss_fn,
                        args=args,
                        max_epochs=4,
                        run_mode="epoch",
                        eval_interval=1,
                        save_dir=str(tmp_path / name),
                    )
        return lrs

    legacy_lrs = _run_case(f"legacy_{step_on}", use_programmatic=False)
    programmatic_lrs = _run_case(f"prog_{step_on}", use_programmatic=True)

    assert len(legacy_lrs) > 2
    assert programmatic_lrs == pytest.approx(legacy_lrs, rel=0.0, abs=1e-12)
    # Confirm warmup started below base lr and schedule actually decayed afterward
    assert legacy_lrs[0] == pytest.approx(2.0e-3)
    assert legacy_lrs[-1] < 1.0e-2


def test_train_runner_standard_expr_optimizer_step_epoch_suffix_and_resume(base_args, tmp_path):
    import math

    from conftest import TinyModel, TinyTask
    from torch.utils.data import DataLoader

    from qqtools.plugins.qpipeline.runner.runner import train_runner

    base_lr = 1.0e-2
    expr = "1 / sqrt(1 + 9 * u)"

    def _make_task():
        torch.manual_seed(123)
        task = TinyTask(num_samples=32, num_features=6)
        task.train_loader = DataLoader(task.train_loader.dataset, batch_size=8, shuffle=False)
        return task

    def _make_args(log_dir, ckp_file=None):
        args = base_args.copy()
        args.log_dir = str(log_dir)
        args.ckp_file = str(ckp_file) if ckp_file is not None else None
        args.runner = qt.qDict(
            {
                "run_mode": "epoch",
                "max_epochs": 5,
                "eval_interval": 1,
                "save_interval": 1,
                "checkpoint": {"regular_latest_only": False},
                "early_stop": {"enabled": False},
            }
        )
        args.optim = qt.qDict(
            {
                "optimizer": "sgd",
                "optimizer_params": qt.qDict({"lr": base_lr}),
                "scheduler": "expr",
                "scheduler_params": qt.qDict({"expr": expr, "T_max": "2epoch", "step_on": "optimizer_step"}),
                "warmup_params": qt.qDict({"warmup_steps": 2, "warmup_factor": 0.2}),
            }
        )
        return args

    def _run(log_dir, ckp_file=None):
        torch.manual_seed(999)
        model = TinyModel()
        task = _make_task()
        loss_fn = torch.nn.MSELoss()
        args = _make_args(log_dir, ckp_file=ckp_file)
        lrs: list[float] = []
        orig_step = torch.optim.SGD.step

        def _recording_step(self, *s_args, **s_kwargs):
            result = orig_step(self, *s_args, **s_kwargs)
            lrs.append(float(self.param_groups[0]["lr"]))
            return result

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch.optim.SGD, "step", _recording_step)
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                args=args,
                max_epochs=5,
                run_mode="epoch",
                eval_interval=1,
                save_dir=str(log_dir),
            )
        return lrs, {k: v.detach().clone() for k, v in model.state_dict().items()}

    full_dir = tmp_path / "full"
    full_lrs, full_state = _run(full_dir)

    # TinyTask(32) -> train_size=19, batch_size=8 -> 3 steps/epoch, 5 epochs = 15 steps
    assert len(full_lrs) == 15
    # T_max="2epoch" resolves to 6 optimizer steps
    expected_floor = base_lr / math.sqrt(10.0)
    # Warmup step 0 starts at base_lr * 0.2
    assert full_lrs[0] == pytest.approx(base_lr * 0.2)
    # After warmup (2 steps) + T_max (6 steps), LR clamps at u=1.0
    assert full_lrs[-1] == pytest.approx(expected_floor)
    assert full_lrs[-2] == pytest.approx(expected_floor)
    assert full_lrs[-3] == pytest.approx(expected_floor)

    # Cold-start resume from the 0-indexed epoch 1 checkpoint (6 completed steps, mid-decay)
    ckp_candidates = sorted(p for p in full_dir.glob("*epoch1*.pt") if "best" not in p.name)
    assert ckp_candidates, f"Expected epoch 1 checkpoint in {list(full_dir.iterdir())}"
    resumed_dir = tmp_path / "resumed"
    resumed_lrs, resumed_state = _run(resumed_dir, ckp_file=ckp_candidates[0])

    assert len(resumed_lrs) == 9
    assert resumed_lrs == pytest.approx(full_lrs[6:], rel=0.0, abs=1e-12)
    for key in full_state:
        torch.testing.assert_close(resumed_state[key], full_state[key], rtol=0.0, atol=1e-6)


def test_train_runner_standard_expr_valid_end_clamps_past_t_max(base_args, tmp_path):
    import math

    from conftest import TinyModel, TinyTask
    from torch.utils.data import DataLoader

    from qqtools.plugins.qpipeline.runner.runner import train_runner

    base_lr = 1.0e-2
    torch.manual_seed(123)
    model = TinyModel()
    task = TinyTask(num_samples=32, num_features=6)
    task.train_loader = DataLoader(task.train_loader.dataset, batch_size=8, shuffle=False)
    loss_fn = torch.nn.MSELoss()
    args = base_args.copy()
    log_dir = tmp_path / "valid_end_expr"
    args.log_dir = str(log_dir)
    args.runner = qt.qDict(
        {
            "run_mode": "epoch",
            "max_epochs": 5,
            "eval_interval": 1,
            "early_stop": {"enabled": False},
        }
    )
    args.optim = qt.qDict(
        {
            "optimizer": "sgd",
            "optimizer_params": qt.qDict({"lr": base_lr}),
            "scheduler": "expr",
            "scheduler_params": qt.qDict({"expr": "exp(-2 * u)", "T_max": 2, "step_on": "valid_end"}),
            "warmup_params": qt.qDict({"warmup_steps": 0, "warmup_factor": 0.1}),
        }
    )

    lrs: list[float] = []
    orig_step = torch.optim.SGD.step

    def _recording_step(self, *s_args, **s_kwargs):
        result = orig_step(self, *s_args, **s_kwargs)
        lrs.append(float(self.param_groups[0]["lr"]))
        return result

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.optim.SGD, "step", _recording_step)
        train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            args=args,
            max_epochs=5,
            run_mode="epoch",
            eval_interval=1,
            save_dir=str(log_dir),
        )

    # 3 optimizer steps per epoch for 5 epochs
    assert len(lrs) == 15
    for epoch in range(5):
        u = min(epoch, 2) / 2.0
        expected_lr = base_lr * math.exp(-2.0 * u)
        epoch_lrs = lrs[epoch * 3 : (epoch + 1) * 3]
        assert epoch_lrs == pytest.approx([expected_lr] * 3, rel=0.0, abs=1e-12)


def test_prepare_scheduler_applies_warmup_params(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=2.0e-4)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "step",
            "scheduler_params": qt.qDict({"step_size": 100, "gamma": 0.1}),
            "warmup_params": qt.qDict({"warmup_steps": 500, "warmup_factor": 0.2}),
        }
    )

    scheduler = prepare_scheduler(args, optimizer)

    assert scheduler.warmup_steps == 500
    assert scheduler.warmup_factor == pytest.approx(0.2)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(4.0e-5)


def test_prepare_scheduler_converts_warmup_epochs_to_steps(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=2.0e-4)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "step",
            "scheduler_params": qt.qDict({"step_size": 100, "gamma": 0.1}),
            "warmup_params": qt.qDict({"warmup_epochs": 2, "warmup_factor": 0.2}),
        }
    )

    scheduler = prepare_scheduler(args, optimizer, batches_per_epoch=10)

    assert scheduler.warmup_steps == 20
    assert scheduler.warmup_factor == pytest.approx(0.2)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(4.0e-5)


def test_prepare_scheduler_warmup_epochs_requires_batches_per_epoch(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=2.0e-4)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "step",
            "scheduler_params": qt.qDict({"step_size": 100, "gamma": 0.1}),
            "warmup_params": qt.qDict({"warmup_epochs": 2, "warmup_factor": 0.2}),
        }
    )

    with pytest.raises(ValueError, match="batches_per_epoch must be > 0"):
        prepare_scheduler(args, optimizer)


def test_prepare_scheduler_non_plateau_defaults_step_on_optimizer_step(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "step",
            "scheduler_params": qt.qDict({"step_size": 1, "gamma": 0.1}),
            "warmup_params": qt.qDict(),
        }
    )

    scheduler = prepare_scheduler(args, optimizer)

    assert scheduler.step_on == "optimizer_step"


def test_prepare_scheduler_plateau_defaults_step_on_valid_end(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "plateau",
            "scheduler_params": qt.qDict({"factor": 0.1, "patience": 1}),
            "warmup_params": qt.qDict(),
        }
    )

    scheduler = prepare_scheduler(args, optimizer)

    assert scheduler.step_on == "valid_end"


def test_prepare_scheduler_plateau_rejects_non_valid_end_step_on(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "plateau",
            "scheduler_params": qt.qDict({"factor": 0.1, "patience": 1, "step_on": "optimizer_step"}),
            "warmup_params": qt.qDict(),
        }
    )

    with pytest.raises(ValueError, match="scheduler_params.step_on must be 'valid_end'"):
        prepare_scheduler(args, optimizer)


def test_prepare_scheduler_non_plateau_rejects_invalid_step_on(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "step",
            "scheduler_params": qt.qDict({"step_size": 1, "gamma": 0.1, "step_on": "epoch_end"}),
            "warmup_params": qt.qDict(),
        }
    )

    with pytest.raises(ValueError, match="scheduler_params.step_on must be one of"):
        prepare_scheduler(args, optimizer)


def test_prepare_scheduler_does_not_pass_step_on_to_scheduler_getter(base_args, tiny_model, monkeypatch):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "step",
            "scheduler_params": qt.qDict({"step_size": 1, "gamma": 0.1, "step_on": "valid_end"}),
            "warmup_params": qt.qDict(),
        }
    )
    captured = {}

    def _fake_getter(scheduler_params, passed_optimizer):
        captured["scheduler_params"] = dict(scheduler_params)
        captured["optimizer"] = passed_optimizer
        return torch.optim.lr_scheduler.StepLR(passed_optimizer, step_size=1, gamma=0.1)

    monkeypatch.setitem(
        __import__("qqtools.plugins.qpipeline.entry_utils.scheduler", fromlist=["SCHEDULER_GETTERS"]).SCHEDULER_GETTERS,
        "step",
        _fake_getter,
    )

    scheduler = prepare_scheduler(args, optimizer)

    assert scheduler.step_on == "valid_end"
    assert captured["optimizer"] is optimizer
    assert "step_on" not in captured["scheduler_params"]
