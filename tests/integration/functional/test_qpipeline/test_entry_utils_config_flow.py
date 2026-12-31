import argparse

import pytest
import torch

import qqtools as qt
from qqtools.plugins.qpipeline.cmd_args import apply_dotted_overrides, merge_basic_args, prepare_cmd_args
from qqtools.plugins.qpipeline.entry_utils.loss import (
    ComboLoss,
    DDPMeanReducedLoss,
    FocalLoss,
    RMSELoss,
    bind_training_loss,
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


def test_prepare_cmd_args_rejects_duplicate_phase_key(monkeypatch, tmp_path):
    import yaml

    config_path = tmp_path / "dup_phase.yaml"
    config_path.write_text(
        "log_dir: ./logs\noptim:\n  phases:\n    stage1:\n      lr: 0.01\n    stage1:\n      lr: 0.001\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["prog", "-c", str(config_path)])

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        prepare_cmd_args()

    message = str(exc_info.value)
    assert "'stage1'" in message
    assert "first defined at line 4, column 5" in message
    assert "line 6, column 5" in message


def test_prepare_cmd_args_rejects_duplicate_key_in_base_file(monkeypatch, tmp_path):
    import yaml

    base_path = tmp_path / "base.yaml"
    base_path.write_text("optim:\n  lr: 0.01\n  lr: 0.001\n", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("$BASE: ./base.yaml\nlog_dir: ./logs\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["prog", "-c", str(config_path)])

    with pytest.raises(yaml.constructor.ConstructorError) as exc_info:
        prepare_cmd_args()

    message = str(exc_info.value)
    assert "'lr'" in message
    assert str(base_path) in message
    assert "first defined at line 2, column 3" in message
    assert "line 3, column 3" in message


def test_prepare_cmd_args_allows_base_override_and_dotted_cli_override(monkeypatch, tmp_path):
    base_path = tmp_path / "base.yaml"
    base_path.write_text("runner:\n  max_epochs: 10\ntask:\n  val_split: val_id\n", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("$BASE: ./base.yaml\nlog_dir: ./logs\nrunner:\n  max_epochs: 5\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "-c", str(config_path), "--task.val_split", "val_ood"],
    )

    args = prepare_cmd_args()

    assert args.runner.max_epochs == 5
    assert args.task.val_split == "val_ood"


def test_prepare_cmd_args_allows_chained_anchor_merges(monkeypatch, tmp_path):
    config_path = tmp_path / "chained_merge.yaml"
    config_path.write_text(
        "log_dir: ./logs\na: &a {scheduler: constant, steps: 1}\nb: &b {<<: *a, steps: 2}\nc: {<<: *b, steps: 3}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["prog", "-c", str(config_path)])

    args = prepare_cmd_args()

    assert [args.a.steps, args.b.steps, args.c.steps] == [1, 2, 3]
    assert args.c.scheduler == "constant"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "42\n",
        "false\n",
        "- [seed, 1]\n- [seed, 2]\n",
    ],
)
def test_prepare_cmd_args_rejects_non_mapping_root_yaml(monkeypatch, tmp_path, content):
    config_path = tmp_path / "bad_root.yaml"
    config_path.write_text(content, encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["prog", "-c", str(config_path)])

    with pytest.raises(ValueError, match="Expected a YAML mapping at root"):
        prepare_cmd_args()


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
    with pytest.warns(FutureWarning, match="1.6.0"):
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

    with pytest.warns(FutureWarning, match="1.6.0"), pytest.raises(ValueError, match="optim.loss_params is required"):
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

    child_loss = CaptureLoss()
    with pytest.warns(FutureWarning, match="1.6.0"):
        combo = ComboLoss({"energy": child_loss}, {"energy": 1.0})

    with pytest.warns(FutureWarning, match="ComboLoss.*1.6.0"):
        combo({"energy": torch.tensor([1.0])}, {"energy": torch.tensor([0.0])}, natoms=torch.tensor([3]))

    assert child_loss.kwargs == {"natoms": torch.tensor([3])}


def test_comboloss_rejects_empty_loss_fns():
    with pytest.warns(FutureWarning, match="1.6.0"), pytest.raises(AssertionError, match="loss_fns must not be empty"):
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


def test_train_runner_warmup_epochs_matches_epoch_suffix_and_descriptor(base_args, tmp_path):
    from unittest.mock import patch

    from conftest import TinyModel, TinyTask
    from torch.utils.data import DataLoader, TensorDataset

    from qqtools.plugins.qpipeline.runner.runner import train_runner

    def _make_five_batch_task():
        task = TinyTask(num_samples=20, num_features=6)
        ds = TensorDataset(torch.randn(10, 6), torch.randn(10, 1))
        task.train_loader = DataLoader(ds, batch_size=2, shuffle=False)
        assert len(task.train_loader) == 5
        return task

    def _run_with_warmup(run_dir, warmup_params):
        torch.manual_seed(42)
        model = TinyModel()
        task = _make_five_batch_task()
        loss_fn = torch.nn.MSELoss()
        args = base_args.copy()
        args.log_dir = str(run_dir)
        args.runner = qt.qDict(
            {
                "run_mode": "epoch",
                "max_epochs": 3,
                "eval_interval": 10,
                "early_stop": {"enabled": False},
            }
        )
        args.optim = qt.qDict(
            {
                "optimizer": "sgd",
                "optimizer_params": qt.qDict({"lr": 0.1}),
                "scheduler": "cosine",
                "scheduler_params": qt.qDict({"T_max": 20}),
                "warmup_params": qt.qDict(warmup_params),
            }
        )
        lrs: list[float] = []
        orig_step = torch.optim.SGD.step

        def _recording_step(self, *s_args, **s_kwargs):
            result = orig_step(self, *s_args, **s_kwargs)
            lrs.append(float(self.param_groups[0]["lr"]))
            return result

        captured_descriptors = []
        orig_verify = __import__(
            "qqtools.plugins.qpipeline.runner.runner", fromlist=["verify_ddp_startup_agreement"]
        ).verify_ddp_startup_agreement

        def _capture_verify(descriptor, *v_args, **v_kwargs):
            captured_descriptors.append(descriptor)
            return orig_verify(descriptor, *v_args, **v_kwargs)

        with (
            pytest.MonkeyPatch.context() as mp,
            patch(
                "qqtools.plugins.qpipeline.runner.runner.verify_ddp_startup_agreement",
                side_effect=_capture_verify,
            ),
        ):
            mp.setattr(torch.optim.SGD, "step", _recording_step)
            train_runner(
                model=model,
                task=task,
                loss_fn=loss_fn,
                args=args,
                max_epochs=3,
                run_mode="epoch",
                eval_interval=10,
                accum_grad=2,
                save_dir=str(run_dir),
            )
        return lrs, captured_descriptors[0]

    # len(train_loader)=5, accum_grad=2 -> steps_per_epoch=3, warmup_epochs=2 -> 6 updates
    lrs_epochs, desc_epochs = _run_with_warmup(tmp_path / "epochs", {"warmup_epochs": 2, "warmup_factor": 0.1})
    lrs_suffix, desc_suffix = _run_with_warmup(tmp_path / "suffix", {"warmup_steps": "2epoch", "warmup_factor": 0.1})

    assert len(lrs_epochs) == 9
    assert lrs_epochs == pytest.approx(lrs_suffix, rel=0.0, abs=1e-12)
    assert desc_epochs[9] == 5
    assert desc_epochs[-2] == 6
    assert isinstance(desc_epochs[-1], dict)
    assert desc_suffix[9] == 5
    assert desc_suffix[-2] is None
    assert isinstance(desc_suffix[-1], dict)

    # Explicit epoch-suffix warmup_steps overrides warmup_epochs
    lrs_override, desc_override = _run_with_warmup(
        tmp_path / "override", {"warmup_steps": "1epoch", "warmup_epochs": 2, "warmup_factor": 0.1}
    )
    assert desc_override[-2] is None
    assert lrs_override[3] == pytest.approx(0.1)  # 1 epoch = 3 steps -> reaches base lr by step 3

    # Malformed warmup_steps string reports invalid syntax (not missing train_loader)
    bad_syntax_args = base_args.copy()
    bad_syntax_args.log_dir = str(tmp_path / "bad_syntax")
    bad_syntax_args.runner = qt.qDict(
        {"run_mode": "epoch", "max_epochs": 1, "eval_interval": 1, "early_stop": {"enabled": False}}
    )
    bad_syntax_args.optim = qt.qDict(
        {
            "optimizer": "sgd",
            "optimizer_params": qt.qDict({"lr": 0.1}),
            "scheduler": "cosine",
            "scheduler_params": qt.qDict({"T_max": 10}),
            "warmup_params": qt.qDict({"warmup_steps": "2Epoch", "warmup_factor": 0.1}),
        }
    )
    with pytest.raises(ValueError, match="Invalid warmup_params.warmup_steps"):
        train_runner(
            model=TinyModel(),
            task=_make_five_batch_task(),
            loss_fn=torch.nn.MSELoss(),
            args=bad_syntax_args,
            max_epochs=1,
            run_mode="epoch",
            save_dir=str(tmp_path / "bad_syntax"),
        )

    # Non-string scheduler names (e.g. False, 1) fail with ValueError instead of selecting disabled scheduling
    for bad_sched in (False, 1):
        bad_sched_args = base_args.copy()
        bad_sched_args.log_dir = str(tmp_path / f"bad_sched_{bad_sched}")
        bad_sched_args.runner = qt.qDict(
            {"run_mode": "step", "max_steps": 1, "eval_interval": 10, "early_stop": {"enabled": False}}
        )
        bad_sched_args.optim = qt.qDict(
            {"optimizer": "sgd", "optimizer_params": qt.qDict({"lr": 0.1}), "scheduler": bad_sched}
        )
        with pytest.raises(ValueError, match="Unsupported scheduler"):
            train_runner(
                model=TinyModel(),
                task=_make_five_batch_task(),
                loss_fn=torch.nn.MSELoss(),
                args=bad_sched_args,
                max_steps=1,
                run_mode="step",
                save_dir=str(tmp_path / f"bad_sched_{bad_sched}"),
            )

    # Missing len(train_loader) fails clearly for warmup_epochs and unresolved string warmup_steps
    class _NoLenLoader:
        def __iter__(self):
            return iter([])

    no_len_task = _make_five_batch_task()
    no_len_task.train_loader = _NoLenLoader()
    for bad_wp in ({"warmup_epochs": 2, "warmup_factor": 0.1}, {"warmup_steps": "2epoch", "warmup_factor": 0.1}):
        args = base_args.copy()
        args.log_dir = str(tmp_path / "nolen")
        args.runner = qt.qDict(
            {"run_mode": "epoch", "max_epochs": 1, "eval_interval": 1, "early_stop": {"enabled": False}}
        )
        args.optim = qt.qDict(
            {
                "optimizer": "sgd",
                "optimizer_params": qt.qDict({"lr": 0.1}),
                "scheduler": "cosine",
                "scheduler_params": qt.qDict({"T_max": 10}),
                "warmup_params": qt.qDict(bad_wp),
            }
        )
        with pytest.raises(ValueError, match="train_loader"):
            train_runner(
                model=TinyModel(),
                task=no_len_task,
                loss_fn=torch.nn.MSELoss(),
                args=args,
                max_epochs=1,
                run_mode="epoch",
                save_dir=str(tmp_path / "nolen"),
            )


def test_train_runner_validates_injected_scheduler_optimizer_identity(base_args, tmp_path):
    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.entry_utils.scheduler import NullOptimizer, build_null_scheduler, qWarmupScheduler
    from qqtools.plugins.qpipeline.runner.runner import train_runner

    def _base_runner_args(run_dir):
        args = base_args.copy()
        args.log_dir = str(run_dir)
        args.runner = qt.qDict(
            {"run_mode": "step", "max_steps": 1, "eval_interval": 10, "early_stop": {"enabled": False}}
        )
        args.optim = qt.qDict({"optimizer": "sgd", "optimizer_params": qt.qDict({"lr": 0.01}), "scheduler": None})
        return args

    model_a = TinyModel()
    model_b = TinyModel()
    opt_a = torch.optim.SGD(model_a.parameters(), lr=0.01)
    opt_b = torch.optim.SGD(model_b.parameters(), lr=0.01)
    task = TinyTask(num_samples=16, num_features=6)
    loss_fn = torch.nn.MSELoss()

    # 1. Plain scheduler bound to different optimizer -> ValueError
    with pytest.raises(ValueError, match="bound to the provided optimizer"):
        train_runner(
            model=model_a,
            task=task,
            loss_fn=loss_fn,
            optimizer=opt_a,
            scheduler=torch.optim.lr_scheduler.StepLR(opt_b, step_size=1),
            args=_base_runner_args(tmp_path / "mismatch_plain"),
            max_steps=1,
            run_mode="step",
            save_dir=str(tmp_path / "mismatch_plain"),
        )

    # 2. Wrapped qWarmupScheduler whose main_scheduler is bound to a different optimizer -> ValueError
    bad_wrapped = qWarmupScheduler(opt_a, 0, 1.0, main_scheduler=torch.optim.lr_scheduler.StepLR(opt_b, step_size=1))
    with pytest.raises(ValueError, match="main_scheduler must be bound to the provided optimizer"):
        train_runner(
            model=model_a,
            task=task,
            loss_fn=loss_fn,
            optimizer=opt_a,
            scheduler=bad_wrapped,
            args=_base_runner_args(tmp_path / "mismatch_wrapped"),
            max_steps=1,
            run_mode="step",
            save_dir=str(tmp_path / "mismatch_wrapped"),
        )

    # 2b. Rebound warmup_scheduler or nested wrapper in composite -> ValueError
    bad_warmup = qWarmupScheduler(opt_a, 2, 0.5, main_scheduler=torch.optim.lr_scheduler.StepLR(opt_a, step_size=1))
    bad_warmup.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(opt_b, start_factor=0.5, total_iters=2)
    with pytest.raises(ValueError, match="warmup_scheduler must be bound to the provided optimizer"):
        train_runner(
            model=model_a,
            task=task,
            loss_fn=loss_fn,
            optimizer=opt_a,
            scheduler=bad_warmup,
            args=_base_runner_args(tmp_path / "mismatch_warmup"),
            max_steps=1,
            run_mode="step",
            save_dir=str(tmp_path / "mismatch_warmup"),
        )

    # 3. NullOptimizer wrapper holding a real main_scheduler must NOT be silently dropped
    with pytest.warns(FutureWarning, match=r"1\.6\.0"):
        null_opt = NullOptimizer()
    bad_null_wrap = qWarmupScheduler(
        null_opt, 0, 1.0, main_scheduler=torch.optim.lr_scheduler.StepLR(opt_a, step_size=1)
    )
    with pytest.raises(ValueError, match="bound to the provided optimizer"):
        train_runner(
            model=model_a,
            task=task,
            loss_fn=loss_fn,
            optimizer=opt_a,
            scheduler=bad_null_wrap,
            args=_base_runner_args(tmp_path / "mismatch_null"),
            max_steps=1,
            run_mode="step",
            save_dir=str(tmp_path / "mismatch_null"),
        )

    # 4. Legacy disabled build_null_scheduler() normalizes cleanly onto opt_a during 1.5.x
    with pytest.warns(FutureWarning, match=r"1\.6\.0") as rec:
        legacy_null = build_null_scheduler()
    assert len(rec) == 1
    result = train_runner(
        model=model_a,
        task=task,
        loss_fn=loss_fn,
        optimizer=opt_a,
        scheduler=legacy_null,
        args=_base_runner_args(tmp_path / "legacy_null_ok"),
        max_steps=1,
        run_mode="step",
        save_dir=str(tmp_path / "legacy_null_ok"),
    )
    assert result["final_step"] == 1


def test_validation_scheduler_non_plateau_steps_without_metric_while_plateau_skips(base_args, tmp_path):
    from conftest import TinyModel, TinyTask
    from torch.utils.data import DataLoader

    from qqtools.plugins.qpipeline.runner.runner import train_runner

    def _run_without_val(run_dir, scheduler_name, scheduler_params):
        torch.manual_seed(7)
        model = TinyModel()
        task = TinyTask(num_samples=16, num_features=6)
        task.train_loader = DataLoader(task.train_loader.dataset, batch_size=8, shuffle=False)
        task.val_loader = None
        task.test_loader = None
        args = base_args.copy()
        args.log_dir = str(run_dir)
        args.runner = qt.qDict(
            {
                "run_mode": "epoch",
                "max_epochs": 3,
                "eval_interval": 1,
                "early_stop": {"enabled": False},
            }
        )
        args.optim = qt.qDict(
            {
                "optimizer": "sgd",
                "optimizer_params": qt.qDict({"lr": 0.1}),
                "scheduler": scheduler_name,
                "scheduler_params": qt.qDict(scheduler_params),
                "warmup_params": qt.qDict({"warmup_steps": 0, "warmup_factor": 0.1}),
            }
        )
        lrs: list[float] = []
        orig_step = torch.optim.SGD.step

        def _rec(self, *s_args, **s_kwargs):
            res = orig_step(self, *s_args, **s_kwargs)
            lrs.append(float(self.param_groups[0]["lr"]))
            return res

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch.optim.SGD, "step", _rec)
            train_runner(
                model=model,
                task=task,
                loss_fn=torch.nn.MSELoss(),
                args=args,
                max_epochs=3,
                run_mode="epoch",
                eval_interval=1,
                save_dir=str(run_dir),
            )
        return lrs

    # Non-plateau step_on="valid_end" steps every epoch even when val_loader/target metric is absent
    step_lrs = _run_without_val(
        tmp_path / "non_plateau", "step", {"step_size": 1, "gamma": 0.5, "step_on": "valid_end"}
    )
    assert step_lrs[0] == pytest.approx(0.1)
    assert step_lrs[-1] == pytest.approx(0.025)

    # Plateau skips cleanly when target metric is absent
    plateau_lrs = _run_without_val(
        tmp_path / "plateau", "plateau", {"factor": 0.5, "patience": 0, "step_on": "valid_end"}
    )
    assert all(lr == pytest.approx(0.1) for lr in plateau_lrs)
    assert "Plateau scheduler skipped" in (tmp_path / "plateau" / "debug.log").read_text()


def test_running_agent_post_warmup_resume_does_not_wipe_avg_bank():
    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.entry_utils.scheduler import get_cosine_annealing_lr, qWarmupScheduler
    from qqtools.plugins.qpipeline.runner.agent import RunningAgent
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode

    model = TinyModel()
    task = TinyTask(num_samples=16, num_features=6)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = qWarmupScheduler(
        opt, warmup_steps=2, warmup_factor=0.5, main_scheduler=get_cosine_annealing_lr({"T_max": 10}, opt)
    )

    # Advance 1 step (mid-warmup) -> resume should keep guard armed
    opt.step()
    sched.step_after_optimizer_update()
    mid_state = sched.state_dict()

    opt_mid = torch.optim.SGD(model.parameters(), lr=0.01)
    sched_mid = qWarmupScheduler(
        opt_mid, warmup_steps=2, warmup_factor=0.5, main_scheduler=get_cosine_annealing_lr({"T_max": 10}, opt_mid)
    )
    sched_mid.load_state_dict(mid_state)
    agent_mid = RunningAgent(
        model=model,
        task=task,
        loss_fn=torch.nn.MSELoss(),
        optimizer=opt_mid,
        scheduler=sched_mid,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=10, eval_interval=100),
        device=torch.device("cpu"),
    )
    assert agent_mid._should_reset_avg_after_warmup is True
    agent_mid.train_avg_bank.add("loss", 2.0, 1.0)
    opt_mid.step()
    sched_mid.step_after_optimizer_update()
    agent_mid._reset_avg_after_warmup()
    assert agent_mid._should_reset_avg_after_warmup is False
    assert not agent_mid.train_avg_bank.avgMeters

    # Complete warmup -> post-warmup resume must NOT re-arm the reset guard
    done_state = sched_mid.state_dict()
    opt_done = torch.optim.SGD(model.parameters(), lr=0.01)
    sched_done = qWarmupScheduler(
        opt_done, warmup_steps=2, warmup_factor=0.5, main_scheduler=get_cosine_annealing_lr({"T_max": 10}, opt_done)
    )
    sched_done.load_state_dict(done_state)
    agent_done = RunningAgent(
        model=model,
        task=task,
        loss_fn=torch.nn.MSELoss(),
        optimizer=opt_done,
        scheduler=sched_done,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=10, eval_interval=100),
        device=torch.device("cpu"),
    )
    assert agent_done._should_reset_avg_after_warmup is False
    agent_done.train_avg_bank.add("loss", 1.25, 1.0)
    assert agent_done.train_avg_bank.avgMeters


def test_checkpoint_manager_load_preflight_prevents_mutation_on_corrupt_scheduler(tmp_path):
    from pathlib import Path

    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.entry_utils.scheduler import get_cosine_annealing_lr, get_expr_lr, qWarmupScheduler
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

    for kind in ("cosine", "expr"):
        save_dir = tmp_path / kind
        mgr = CheckpointManager(str(save_dir))
        model_src = TinyModel()
        task = TinyTask(num_samples=16, num_features=6)
        opt_src = torch.optim.SGD(model_src.parameters(), lr=0.05)
        main_src = (
            get_cosine_annealing_lr({"T_max": 10}, opt_src)
            if kind == "cosine"
            else get_expr_lr({"expr": "1 - 0.5 * u", "T_max": 10}, opt_src)
        )
        sched_src = qWarmupScheduler(opt_src, warmup_steps=2, warmup_factor=0.5, main_scheduler=main_src)
        opt_src.step()
        sched_src.step_after_optimizer_update()
        ckp_path = Path(mgr.save(RunningState(epoch=1, global_step=1), model_src, task, opt_src, sched_src))
        good_payload = torch.load(ckp_path, map_location="cpu")

        corruptions = [
            {k: v for k, v in good_payload.items() if k != "scheduler_state_dict"},
            {
                **good_payload,
                "scheduler_state_dict": {k: v for k, v in good_payload["scheduler_state_dict"].items() if k != "main"},
            },
            {
                **good_payload,
                "scheduler_state_dict": {
                    k: v for k, v in good_payload["scheduler_state_dict"].items() if k != "warmup"
                },
            },
            {**good_payload, "scheduler_state_dict": {**good_payload["scheduler_state_dict"], "step_on": "bad"}},
            {
                **good_payload,
                "scheduler_state_dict": {
                    **good_payload["scheduler_state_dict"],
                    "main": {**good_payload["scheduler_state_dict"]["main"], "optimizer": None},
                },
            },
        ]
        if kind == "expr":
            corruptions.append(
                {
                    **good_payload,
                    "scheduler_state_dict": {
                        **good_payload["scheduler_state_dict"],
                        "main": {**good_payload["scheduler_state_dict"]["main"], "T_max": 0},
                    },
                }
            )

        for idx, bad_payload in enumerate(corruptions):
            bad_path = save_dir / f"corrupt_{idx}.pt"
            torch.save(bad_payload, bad_path)

            model_dst = TinyModel()
            opt_dst = torch.optim.SGD(model_dst.parameters(), lr=0.02)
            main_dst = (
                get_cosine_annealing_lr({"T_max": 10}, opt_dst)
                if kind == "cosine"
                else get_expr_lr({"expr": "1 - 0.5 * u", "T_max": 10}, opt_dst)
            )
            sched_dst = qWarmupScheduler(opt_dst, warmup_steps=2, warmup_factor=0.5, main_scheduler=main_dst)

            before_weights = {k: v.detach().clone() for k, v in model_dst.state_dict().items()}
            before_opt = {k: v for k, v in opt_dst.state_dict().items()}
            before_sched = sched_dst.state_dict()

            with pytest.raises(ValueError):
                mgr.load(str(bad_path), torch.device("cpu"), model_dst, task, opt_dst, sched_dst, state=RunningState())

            for k, v in before_weights.items():
                assert torch.equal(model_dst.state_dict()[k], v)
            assert opt_dst.state_dict() == before_opt
            assert sched_dst.state_dict() == before_sched

    # Nested composite scheduler (ChainedScheduler) child optimizer overwrite fails before model/optimizer mutation
    comp_dir = tmp_path / "chained_preflight"
    comp_mgr = CheckpointManager(str(comp_dir))
    m_src = TinyModel()
    task = TinyTask(num_samples=16, num_features=6)
    o_src = torch.optim.SGD(m_src.parameters(), lr=0.05)
    c_src = torch.optim.lr_scheduler.ChainedScheduler(
        [torch.optim.lr_scheduler.StepLR(o_src, step_size=1, gamma=0.5)], optimizer=o_src
    )
    w_src = qWarmupScheduler(o_src, warmup_steps=0, warmup_factor=1.0, main_scheduler=c_src)
    p_comp = Path(comp_mgr.save(RunningState(epoch=1, global_step=1), m_src, task, o_src, w_src))
    payload_comp = torch.load(p_comp, map_location="cpu")
    payload_comp["scheduler_state_dict"]["main"]["_schedulers"][0]["optimizer"] = None
    bad_comp = comp_dir / "bad_chained.pt"
    torch.save(payload_comp, bad_comp)

    for mode in ("resume", "fork"):
        m_dst = TinyModel()
        o_dst = torch.optim.SGD(m_dst.parameters(), lr=0.02)
        c_dst = torch.optim.lr_scheduler.ChainedScheduler(
            [torch.optim.lr_scheduler.StepLR(o_dst, step_size=1, gamma=0.5)], optimizer=o_dst
        )
        w_dst = qWarmupScheduler(o_dst, warmup_steps=0, warmup_factor=1.0, main_scheduler=c_dst)
        before_w = {k: v.detach().clone() for k, v in m_dst.state_dict().items()}
        before_o = {k: v for k, v in o_dst.state_dict().items()}
        fork_mgr = CheckpointManager(str(tmp_path / f"chained_dst_{mode}"))
        with pytest.raises(ValueError, match="optimizer"):
            fork_mgr.load(
                str(bad_comp), torch.device("cpu"), m_dst, task, o_dst, w_dst, state=RunningState(), resume_mode=mode
            )
        for k, v in before_w.items():
            assert torch.equal(m_dst.state_dict()[k], v)
        assert o_dst.state_dict() == before_o
        assert c_dst._schedulers[0].optimizer is o_dst

    # Fork checkpoint missing 'state' must fail before mutating destination model or optimizer
    no_state_payload = {k: v for k, v in torch.load(p_comp, map_location="cpu").items() if k != "state"}
    no_state_path = comp_dir / "fork_missing_state.pt"
    torch.save(no_state_payload, no_state_path)
    m_fk = TinyModel()
    o_fk = torch.optim.SGD(m_fk.parameters(), lr=0.25)
    c_fk = torch.optim.lr_scheduler.ChainedScheduler(
        [torch.optim.lr_scheduler.StepLR(o_fk, step_size=1, gamma=0.5)], optimizer=o_fk
    )
    w_fk = qWarmupScheduler(o_fk, warmup_steps=0, warmup_factor=1.0, main_scheduler=c_fk)
    before_fk_w = {k: v.detach().clone() for k, v in m_fk.state_dict().items()}
    before_fk_o = {k: v for k, v in o_fk.state_dict().items()}
    with pytest.raises(ValueError, match="Fork requires checkpoint state"):
        CheckpointManager(str(tmp_path / "fork_no_state_dst")).load(
            str(no_state_path), torch.device("cpu"), m_fk, task, o_fk, w_fk, state=RunningState(), resume_mode="fork"
        )
    for k, v in before_fk_w.items():
        assert torch.equal(m_fk.state_dict()[k], v)
    assert o_fk.state_dict() == before_fk_o


def test_cross_version_v154_standard_scheduler_interop(tmp_path):
    import json
    import os
    import subprocess
    import sys
    import tarfile
    from io import BytesIO
    from pathlib import Path

    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.entry_utils.scheduler import (
        get_cosine_annealing_lr,
        get_expr_lr,
        get_lambda_lr,
        get_multi_step_lr,
        get_reduce_lr_on_plateau,
        get_step_lr,
        qSafeExprLR,
        qWarmupScheduler,
    )
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

    repo_root = Path(__file__).resolve().parents[4]
    check = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--verify", "v1.5.4"], capture_output=True)
    assert check.returncode == 0, "Expected git tag v1.5.4 for live L0 compatibility test"
    archive = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "v1.5.4", "src/qqtools"],
        capture_output=True,
        check=True,
    )
    v154_dir = tmp_path / "v154"
    v154_dir.mkdir()
    with tarfile.open(fileobj=BytesIO(archive.stdout)) as tar:
        tar.extractall(v154_dir, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    v154_src = v154_dir / "src"

    def _run_v154(code: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(v154_src)
        blocked = {str(repo_root.resolve()), str((repo_root / "src").resolve())}
        bootstrap = (
            f"import sys\nfrom pathlib import Path\n"
            f"_blocked = {blocked!r}\n"
            f"sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) not in _blocked]\n"
            f"import qqtools\nassert qqtools.__version__ == '1.5.4', qqtools.__version__\n"
        )
        return subprocess.run(
            [sys.executable, "-c", bootstrap + code],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    # (a) Real v1.5.4 writes standard checkpoints and records continuation LRs
    v154_out = tmp_path / "v154_ckps"
    v154_out.mkdir()
    write_code = f"""
import json, torch
from torch import nn
from qqtools.torch.nn import DoNothing
from qqtools.plugins.qpipeline.entry_utils.scheduler import (
    get_cosine_annealing_lr, get_step_lr, get_multi_step_lr, get_reduce_lr_on_plateau, get_lambda_lr, qWarmupScheduler
)
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

class _DummyTask:
    def has_implemented(self, name): return False

out_dir = {str(v154_out)!r}
expected = {{}}

def _save_and_continue(name, build_fn, pre_steps, post_steps, is_plateau=False):
    torch.manual_seed(10)
    m = nn.Linear(4, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    sched = build_fn(opt)
    for i in range(pre_steps):
        opt.step()
        if is_plateau and sched.current_step >= sched.warmup_steps:
            sched.step_main(metrics=1.0)
        else:
            sched.step_after_optimizer_update()
    mgr = CheckpointManager(out_dir + "/" + name)
    p = mgr.save(RunningState(epoch=1, global_step=pre_steps), m, _DummyTask(), opt, sched)
    cont = []
    for _ in range(post_steps):
        opt.step()
        if is_plateau and sched.current_step >= sched.warmup_steps:
            sched.step_main(metrics=1.0)
        else:
            sched.step_after_optimizer_update()
        cont.append(float(opt.param_groups[0]["lr"]))
    expected[name] = {{"path": p, "cont": cont}}

_save_and_continue("cosine_mid", lambda o: qWarmupScheduler(o, 2, 0.5, get_cosine_annealing_lr({{"T_max": 6, "eta_min": 0.0}}, o)), 1, 4)
_save_and_continue("cosine_done", lambda o: qWarmupScheduler(o, 2, 0.5, get_cosine_annealing_lr({{"T_max": 6, "eta_min": 0.0}}, o)), 3, 3)
_save_and_continue("step", lambda o: qWarmupScheduler(o, 1, 0.5, get_step_lr({{"step_size": 2, "gamma": 0.5}}, o)), 2, 3)
_save_and_continue("multi_step", lambda o: qWarmupScheduler(o, 0, 1.0, get_multi_step_lr({{"milestones": [2, 4], "gamma": 0.5}}, o)), 1, 4)
_save_and_continue("plateau", lambda o: qWarmupScheduler(o, 0, 1.0, torch.optim.lr_scheduler.ReduceLROnPlateau(o, factor=0.5, patience=1, threshold=5e-3)), 1, 3, is_plateau=True)
_save_and_continue("lambda", lambda o: qWarmupScheduler(o, 0, 1.0, get_lambda_lr({{"lr_lambda": lambda e: 0.8 ** e}}, o)), 2, 3)
_save_and_continue("disabled", lambda o: qWarmupScheduler(o, 0, 1.0, DoNothing()), 2, 2)

# Special v1.5.4 case: resume active warmup into warmup_steps=0 and re-save -> warmup=None, current_step=1
m_sp = nn.Linear(4, 1)
o_sp = torch.optim.SGD(m_sp.parameters(), lr=0.1)
s_sp = qWarmupScheduler(o_sp, 0, 1.0, get_cosine_annealing_lr({{"T_max": 6, "eta_min": 0.0}}, o_sp))
raw = torch.load(expected["cosine_mid"]["path"], map_location="cpu")
s_sp.load_state_dict(raw["scheduler_state_dict"])
mgr_sp = CheckpointManager(out_dir + "/v154_warmup_none_step1")
p_sp = mgr_sp.save(RunningState(epoch=1, global_step=1), m_sp, _DummyTask(), o_sp, s_sp)
expected["v154_warmup_none_step1"] = {{"path": p_sp, "cont": []}}

print("RESULT=" + json.dumps(expected))
"""
    proc_w = _run_v154(write_code)
    assert proc_w.returncode == 0, proc_w.stderr
    v154_data = json.loads(
        next(line.split("=", 1)[1] for line in proc_w.stdout.splitlines() if line.startswith("RESULT="))
    )

    # (b) Patched 1.5.5 restores every v1.5.4 checkpoint (resume + fork) and matches continuation trajectories
    builders_155 = {
        "cosine_mid": lambda o: qWarmupScheduler(o, 2, 0.5, get_cosine_annealing_lr({"T_max": 6, "eta_min": 0.0}, o)),
        "cosine_done": lambda o: qWarmupScheduler(o, 2, 0.5, get_cosine_annealing_lr({"T_max": 6, "eta_min": 0.0}, o)),
        "step": lambda o: qWarmupScheduler(o, 1, 0.5, get_step_lr({"step_size": 2, "gamma": 0.5}, o)),
        "multi_step": lambda o: qWarmupScheduler(o, 0, 1.0, get_multi_step_lr({"milestones": [2, 4], "gamma": 0.5}, o)),
        "plateau": lambda o: qWarmupScheduler(
            o, 0, 1.0, get_reduce_lr_on_plateau({"factor": 0.5, "patience": 1, "threshold": 1e-4}, o)
        ),
        "lambda": lambda o: qWarmupScheduler(
            o, 0, 1.0, torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lambda e: 0.8**e)
        ),
        "disabled": lambda o: qWarmupScheduler(o, 0, 1.0, None),
    }

    task = TinyTask(num_samples=16, num_features=6)
    head_out = tmp_path / "head_ckps"
    head_out.mkdir()
    head_saved = {}

    for name, build_fn in builders_155.items():
        for mode in ("resume", "fork"):
            m = torch.nn.Linear(4, 1)
            opt = torch.optim.SGD(m.parameters(), lr=0.1)
            sched = build_fn(opt)
            mgr = CheckpointManager(str(head_out / f"{name}_{mode}"))
            mgr.load(
                v154_data[name]["path"],
                torch.device("cpu"),
                m,
                task,
                opt,
                sched,
                state=RunningState(),
                resume_mode=mode,
            )
            if name == "plateau":
                assert sched.main_scheduler.threshold == pytest.approx(5e-3)
            if mode == "resume":
                p_head = mgr.save(RunningState(epoch=1, global_step=1), m, task, opt, sched)
            cont = []
            for _ in range(len(v154_data[name]["cont"])):
                opt.step()
                if sched.is_plateau and not sched.warming_up:
                    sched.step_main(metrics=1.0)
                else:
                    sched.step_after_optimizer_update()
                cont.append(float(opt.param_groups[0]["lr"]))
            assert cont == pytest.approx(v154_data[name]["cont"], rel=0.0, abs=1e-12), (name, mode)
            if mode == "resume":
                head_saved[name] = {"path": p_head, "cont": cont}

    # Verify v1.5.4 warmup=None, current_step=1 lossless restore
    m_sp = torch.nn.Linear(4, 1)
    o_sp = torch.optim.SGD(m_sp.parameters(), lr=0.1)
    s_sp = qWarmupScheduler(o_sp, 0, 1.0, get_cosine_annealing_lr({"T_max": 6}, o_sp))
    CheckpointManager(str(head_out / "sp")).load(
        v154_data["v154_warmup_none_step1"]["path"], torch.device("cpu"), m_sp, task, o_sp, s_sp, state=RunningState()
    )
    assert s_sp.current_step == 1
    assert s_sp.warmup_scheduler is None
    assert s_sp.warming_up is False

    # Verify legacy 4-key pre-step_on checkpoint loads cleanly
    raw_cos = torch.load(v154_data["cosine_done"]["path"], map_location="cpu")
    raw_cos["scheduler_state_dict"].pop("step_on", None)
    p_4key = tmp_path / "legacy_4key.pt"
    torch.save(raw_cos, p_4key)
    m4 = torch.nn.Linear(4, 1)
    o4 = torch.optim.SGD(m4.parameters(), lr=0.1)
    s4 = qWarmupScheduler(o4, 2, 0.5, get_cosine_annealing_lr({"T_max": 6}, o4))
    CheckpointManager(str(head_out / "4key")).load(
        str(p_4key), torch.device("cpu"), m4, task, o4, s4, state=RunningState()
    )
    assert s4.step_on == "optimizer_step"
    assert s4.current_step == 2

    # (c) Real v1.5.4 loads patched 1.5.5 checkpoints back cleanly and matches continuation LRs
    read_back_code = f"""
import json, torch
from torch import nn
from qqtools.torch.nn import DoNothing
from qqtools.plugins.qpipeline.entry_utils.scheduler import (
    get_cosine_annealing_lr, get_step_lr, get_multi_step_lr, get_reduce_lr_on_plateau, get_lambda_lr, qWarmupScheduler
)
from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

class _DummyTask:
    def has_implemented(self, name): return False

saved = {json.dumps(head_saved)}
builders = {{
    "cosine_mid": lambda o: qWarmupScheduler(o, 2, 0.5, get_cosine_annealing_lr({{"T_max": 6, "eta_min": 0.0}}, o)),
    "cosine_done": lambda o: qWarmupScheduler(o, 2, 0.5, get_cosine_annealing_lr({{"T_max": 6, "eta_min": 0.0}}, o)),
    "step": lambda o: qWarmupScheduler(o, 1, 0.5, get_step_lr({{"step_size": 2, "gamma": 0.5}}, o)),
    "multi_step": lambda o: qWarmupScheduler(o, 0, 1.0, get_multi_step_lr({{"milestones": [2, 4], "gamma": 0.5}}, o)),
    "plateau": lambda o: qWarmupScheduler(o, 0, 1.0, get_reduce_lr_on_plateau({{"factor": 0.5, "patience": 1}}, o)),
    "lambda": lambda o: qWarmupScheduler(o, 0, 1.0, get_lambda_lr({{"lr_lambda": lambda e: 0.8 ** e}}, o)),
    "disabled": lambda o: qWarmupScheduler(o, 0, 1.0, DoNothing()),
}}
for name, info in saved.items():
    m = nn.Linear(4, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    sched = builders[name](opt)
    mgr = CheckpointManager({str(tmp_path / "v154_reload")!r} + "/" + name)
    mgr.load(info["path"], torch.device("cpu"), m, _DummyTask(), opt, sched, state=RunningState())
    cont = []
    for _ in range(len(info["cont"])):
        opt.step()
        if sched.is_plateau and sched.current_step >= sched.warmup_steps:
            sched.step_main(metrics=1.0)
        else:
            sched.step_after_optimizer_update()
        cont.append(float(opt.param_groups[0]["lr"]))
    for a, b in zip(cont, info["cont"]):
        assert abs(a - b) <= 1e-12, (name, cont, info["cont"])
print("OK")
"""
    proc_r = _run_v154(read_back_code)
    assert proc_r.returncode == 0, proc_r.stderr
    assert "OK" in proc_r.stdout

    # (d) qSafeExprLR standalone and wrapped (optimizer_step & valid_end) round-trip via CheckpointManager
    for step_on in ("optimizer_step", "valid_end"):
        m_e = TinyModel()
        o_e = torch.optim.SGD(m_e.parameters(), lr=0.1)
        s_e = qWarmupScheduler(o_e, 1, 0.5, get_expr_lr({"expr": "1 - 0.5 * u", "T_max": 4}, o_e), step_on=step_on)
        o_e.step()
        s_e.step_after_optimizer_update()
        mgr_e = CheckpointManager(str(head_out / f"expr_{step_on}"))
        p_e = mgr_e.save(RunningState(epoch=1, global_step=1), m_e, task, o_e, s_e)

        m_e2 = TinyModel()
        o_e2 = torch.optim.SGD(m_e2.parameters(), lr=0.1)
        s_e2 = qWarmupScheduler(o_e2, 1, 0.5, get_expr_lr({"expr": "1 - 0.5 * u", "T_max": 4}, o_e2), step_on=step_on)
        mgr_e.load(p_e, torch.device("cpu"), m_e2, task, o_e2, s_e2, state=RunningState())
        assert s_e2.state_dict() == s_e.state_dict()
        assert s_e2.get_last_lr() == pytest.approx(s_e.get_last_lr())

    # Standalone qSafeExprLR round-trip
    m_st = TinyModel()
    o_st = torch.optim.SGD(m_st.parameters(), lr=0.1)
    s_st = qSafeExprLR(o_st, expr="1 - 0.5 * u", T_max=4)
    o_st.step()
    s_st.step()
    mgr_st = CheckpointManager(str(head_out / "expr_standalone"))
    p_st = mgr_st.save(RunningState(epoch=1, global_step=1), m_st, task, o_st, s_st)
    m_st2 = TinyModel()
    o_st2 = torch.optim.SGD(m_st2.parameters(), lr=0.1)
    s_st2 = qSafeExprLR(o_st2, expr="1.0", T_max=10)
    mgr_st.load(p_st, torch.device("cpu"), m_st2, task, o_st2, s_st2, state=RunningState())
    assert s_st2.state_dict() == s_st.state_dict()


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize(
    "name",
    ["mse", "l1", "mae", "l2mae", "huber", "smooth_l1", "bce", "ce", "cross_entropy", "focal", "focal_loss"],
)
def test_bound_training_means_match_native_values_and_gradients(name, distributed):
    original = parse_loss_name(name, dpp=distributed)
    bound = bind_training_loss(original, distributed=distributed)
    native = parse_loss_name(name)
    x = torch.linspace(0.1, 0.9, 24).reshape(2, 3, 4).requires_grad_()
    targets = [torch.zeros_like(x)]
    if name in ("ce", "cross_entropy", "focal", "focal_loss"):
        targets = [torch.tensor([[0, 2, -100, 1], [1, 2, 0, -100]]), x.detach().softmax(1)]
    for target in targets:
        actual = bound(x, target)
        expected = native(x, target)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])
        empty = bound(x[:0], target[:0])
        assert empty.item() == 0
        torch.testing.assert_close(torch.autograd.grad(empty, x)[0], torch.zeros_like(x))
    if distributed:
        assert original.loss_fn.reduction == "sum"
        assert not original.local_mean
    else:
        assert original.reduction == "mean"


def test_training_mean_broadcast_precision_and_nonfinite_predictions():
    mse = bind_training_loss(parse_loss_name("mse", dpp=True), distributed=True)
    x = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    with pytest.warns(UserWarning, match="target size"):
        assert mse(x, torch.zeros(2, 3)).item() == pytest.approx(14 / 3)
    with pytest.warns(UserWarning, match="target size"):
        empty = mse(x, torch.zeros(0, 3))
    assert empty.item() == 0
    torch.testing.assert_close(torch.autograd.grad(empty, x)[0], torch.zeros_like(x))
    with pytest.warns(UserWarning, match="target size"), pytest.raises(RuntimeError):
        mse(x, torch.zeros(0, 4))
    assert mse(x * float("nan"), x).isnan()
    for dtype in (torch.float16, torch.bfloat16):
        pred = torch.full((4096,), 256.0, dtype=dtype, requires_grad=True)
        loss = mse(pred, torch.zeros_like(pred))
        assert loss.item() == 65536
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.full_like(pred, 0.125))


def test_configured_children_and_all_ignored_targets_are_safe():
    ce = torch.nn.CrossEntropyLoss(ignore_index=9, label_smoothing=0.1, reduction="sum")
    focal = FocalLoss(alpha=0.3, gamma=3, reduction="sum")
    with pytest.warns(FutureWarning, match="1.6.0"):
        original = ComboLoss({"ce": DDPMeanReducedLoss(ce), "f": DDPMeanReducedLoss(focal)}, {"ce": 2, "f": 3})
    bound = bind_training_loss({"nested": original}, distributed=True)["nested"]
    x = torch.tensor([[0.2, 0.8], [0.9, 0.1]], requires_grad=True)
    y = torch.tensor([1, 0])
    ignored = bound.loss_fns["ce"](x, torch.full_like(y, 9))
    assert ignored.item() == 0
    torch.testing.assert_close(torch.autograd.grad(ignored, x)[0], torch.zeros_like(x))
    torch.testing.assert_close(bound({"ce": x, "f": x}, {"ce": y, "f": y}), ce(x, y) + 1.5 * focal(x, y))
    assert ce.reduction == focal.reduction == "sum"
    assert original.loss_fns["ce"].loss_fn is ce
    with pytest.raises(NotImplementedError, match="rmse"):
        bind_training_loss(RMSELoss(), distributed=True)
    rmse = bind_training_loss(RMSELoss(), distributed=False)
    torch.testing.assert_close(torch.autograd.grad(rmse(x[:0], x[:0]), x)[0], torch.zeros_like(x))


def test_direct_wrapper_migration_and_denominator_precedence():
    class CustomLoss(torch.nn.Module):
        def forward(self, input, target, weights):
            return ((input - target) * weights).sum()

    x = torch.ones(2, 3)
    y = torch.zeros_like(x)
    direct = DDPMeanReducedLoss(CustomLoss(), local_mean=True)
    with pytest.warns(FutureWarning, match="natoms.*1.6.0"):
        assert direct(x, y, x * 2, 4).item() == 3
    with pytest.raises(ValueError, match="local mean.*count"):
        bind_training_loss({"x": direct}, distributed=True)
    summed = DDPMeanReducedLoss(torch.nn.MSELoss(reduction="sum"), reduction="sum")
    assert bind_training_loss(summed, distributed=True) is summed
    legacy = parse_loss_name("mse", dpp=True)
    local = bind_training_loss(legacy, distributed=True)
    assert local(x, y).item() == 1
    with pytest.warns(FutureWarning, match="batch_size"):
        assert local(x, y, batch_size=3).item() == 2


def test_training_binding_preserves_custom_combo_and_rejects_unknown_ddp_semantics():
    class ScaledCombo(ComboLoss):
        def forward(self, input_dict, target_dict):
            return 2 * super().forward(input_dict, target_dict)

    class ScaledDDP(DDPMeanReducedLoss):
        def forward(self, input, target):
            return 2 * super().forward(input, target)

    child = torch.nn.MSELoss()
    with pytest.warns(FutureWarning, match="1.6.0"):
        original = ScaledCombo({"a": child}, {"a": 3})
    bound = bind_training_loss(original, distributed=False)
    x = torch.ones(2, 3, requires_grad=True)
    assert bound({"a": x}, {"a": torch.zeros_like(x)}).item() == 6
    assert bound({"a": x[:0]}, {"a": x[:0]}).item() == 0
    assert original.loss_fns["a"] is child
    with pytest.raises(ValueError, match="local mean.*count"):
        bind_training_loss(ScaledDDP(torch.nn.MSELoss(reduction="sum")), distributed=True)


def test_local_focal_binding_preserves_keyword_arguments():
    original = parse_loss_name("focal")
    bound = bind_training_loss(original, distributed=False)
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    y = torch.tensor([0])
    torch.testing.assert_close(bound(inputs=x, targets=y), original(inputs=x, targets=y))
    empty = bound(inputs=x[:0], targets=y[:0])
    assert empty.item() == 0
    torch.testing.assert_close(torch.autograd.grad(empty, x)[0], torch.zeros_like(x))


@pytest.mark.parametrize("distributed", [False, True])
def test_bound_parameterized_huber_smooth_l1_and_fractional_focal(distributed):
    x = torch.tensor([[[0.5, -0.5, 1.5], [0.1, 0.2, 0.3]]], dtype=torch.float32, requires_grad=True)
    y = torch.zeros_like(x)

    huber_orig = parse_loss_name("huber", dpp=distributed, loss_params={"delta": 0.2})
    smooth_orig = parse_loss_name("smooth_l1", dpp=distributed, loss_params={"beta": 0.25})
    huber_bound = bind_training_loss(huber_orig, distributed=distributed)
    smooth_bound = bind_training_loss(smooth_orig, distributed=distributed)

    huber_ref = torch.nn.HuberLoss(delta=0.2)
    smooth_ref = torch.nn.SmoothL1Loss(beta=0.25)

    for bound, ref in ((huber_bound, huber_ref), (smooth_bound, smooth_ref)):
        actual = bound(x, y)
        expected = ref(x, y)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])
        empty = bound(x[:0], y[:0])
        assert empty.item() == 0
        torch.testing.assert_close(torch.autograd.grad(empty, x)[0], torch.zeros_like(x))
        for dtype in (torch.float16, torch.bfloat16):
            pred = x.detach().to(dtype).requires_grad_(True)
            loss = bound(pred, torch.zeros_like(pred))
            assert loss.dtype == torch.float32
            assert torch.isfinite(torch.autograd.grad(loss, pred)[0]).all()

    # Bound fractional focal with saturated logits remains finite.
    focal_orig = parse_loss_name("focal", dpp=distributed, loss_params={"alpha": 0.25, "gamma": 0.5})
    focal_bound = bind_training_loss(focal_orig, distributed=distributed)
    logits = torch.tensor([[100.0, -100.0], [1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([0, 0], dtype=torch.long)
    focal_loss = focal_bound(logits, targets)
    focal_grad = torch.autograd.grad(focal_loss, logits)[0]
    assert torch.isfinite(focal_loss)
    assert torch.isfinite(focal_grad).all()


def test_base_yaml_inheritance_requires_null_to_clear_inherited_loss_params(tmp_path):
    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text(
        "optim:\n  loss: focal\n  loss_params:\n    alpha: 0.25\n    gamma: 0.5\n",
        encoding="utf-8",
    )
    cleared_yaml = tmp_path / "cleared.yaml"
    cleared_yaml.write_text(
        "$BASE: ./base.yaml\noptim:\n  loss: mse\n  loss_params: null\n",
        encoding="utf-8",
    )
    inherited_yaml = tmp_path / "inherited.yaml"
    inherited_yaml.write_text(
        "$BASE: ./base.yaml\noptim:\n  loss: mse\n",
        encoding="utf-8",
    )

    cleared_args = qt.qDict(qt.load_yaml(str(cleared_yaml)))
    cleared_args.distributed = False
    assert isinstance(prepare_loss(cleared_args), torch.nn.MSELoss)

    inherited_args = qt.qDict(qt.load_yaml(str(inherited_yaml)))
    inherited_args.distributed = False
    with pytest.raises(ValueError, match="Unsupported parameter"):
        prepare_loss(inherited_args)
