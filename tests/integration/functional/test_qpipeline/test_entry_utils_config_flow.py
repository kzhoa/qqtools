import argparse

import pytest
import torch

import qqtools as qt
from qqtools.plugins.qpipeline.cmd_args import apply_dotted_overrides, merge_basic_args, prepare_cmd_args
from qqtools.plugins.qpipeline.entry_utils.loss import (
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


@pytest.mark.parametrize("step_on", ["optimizer_step", "valid_end"])
def test_train_runner_programmatic_lambda_scheduler(base_args, tmp_path, step_on):
    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.runner.runner import train_runner

    torch.manual_seed(123)
    model = TinyModel()
    task = TinyTask(num_samples=32, num_features=6)
    loss_fn = torch.nn.MSELoss()
    args = base_args.copy()
    args.log_dir = str(tmp_path / f"prog_{step_on}")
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
            "scheduler": None,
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
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0e-2)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 0.5**step)
        train_runner(
            model=model,
            task=task,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            scheduler_step_on=step_on,
            args=args,
            max_epochs=4,
            run_mode="epoch",
            eval_interval=1,
            save_dir=str(tmp_path / f"prog_{step_on}"),
        )

    if step_on == "optimizer_step":
        expected_lrs = [1.0e-2 * (0.5**i) for i in range(12)]
    else:
        expected_lrs = [*(1.0e-2,) * 3, *(5.0e-3,) * 3, *(2.5e-3,) * 3, *(1.25e-3,) * 3]
    assert lrs == pytest.approx(expected_lrs)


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
            "scheduler_params": qt.qDict({"expr": "exp(-2 * u)", "T_max": 6}),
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

    # 3 optimizer steps per epoch for 5 epochs; u clamps to 1.0 after step 6
    assert len(lrs) == 15
    for step in range(15):
        u = min(step, 6) / 6.0
        assert lrs[step] == pytest.approx(base_lr * math.exp(-2.0 * u), rel=0.0, abs=1e-12)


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

    scheduler = prepare_scheduler(args, optimizer, total_steps=1000)

    assert scheduler.plan.phases[0].name == "warmup"
    assert scheduler.plan.phases[0].end_step == 500
    assert scheduler.plan.phases[1].curve == "step"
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

    scheduler = prepare_scheduler(args, optimizer, batches_per_epoch=10, total_steps=200)

    assert scheduler.plan.phases[0].name == "warmup"
    assert scheduler.plan.phases[0].end_step == 20
    assert scheduler.plan.phases[1].curve == "step"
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

    with pytest.raises(ValueError, match="steps_per_epoch"):
        prepare_scheduler(args, optimizer, total_steps=200)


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

    with pytest.raises(ValueError, match="requires step_on='valid_end'"):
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

    with pytest.raises(ValueError, match="Invalid step_on='epoch_end'"):
        prepare_scheduler(args, optimizer)


def test_prepare_scheduler_non_plateau_rejects_valid_end_step_on(base_args, tiny_model):
    optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1.0e-3)
    args = base_args.copy()
    args.optim = qt.qDict(
        {
            "scheduler": "step",
            "scheduler_params": qt.qDict({"step_size": 1, "gamma": 0.1, "step_on": "valid_end"}),
            "warmup_params": qt.qDict(),
        }
    )

    with pytest.raises(ValueError, match="steps strictly on 'optimizer_step'"):
        prepare_scheduler(args, optimizer)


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
                "scheduler_params": qt.qDict({"T_max": 3}),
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
    assert desc_epochs[0] == desc_suffix[0]
    assert desc_epochs[0][0] == "plan"
    assert desc_epochs[0][4] == 6
    assert desc_epochs[8] == 5
    assert isinstance(desc_epochs[-1], dict)
    assert desc_suffix[8] == 5
    assert isinstance(desc_suffix[-1], dict)

    # Explicit epoch-suffix warmup_steps overrides warmup_epochs
    lrs_override, desc_override = _run_with_warmup(
        tmp_path / "override", {"warmup_steps": "1epoch", "warmup_epochs": 2, "warmup_factor": 0.1}
    )
    assert desc_override[0][4] == 3
    assert desc_override[-2] is False
    assert lrs_override[3] == pytest.approx(0.1)  # 1 epoch = 3 steps -> reaches base lr by step 3

    # Malformed warmup_steps string reports invalid syntax (not budget overflow)
    bad_syntax_args = base_args.copy()
    bad_syntax_args.log_dir = str(tmp_path / "bad_syntax")
    bad_syntax_args.runner = qt.qDict(
        {"run_mode": "step", "max_steps": 100, "eval_interval": 10, "early_stop": {"enabled": False}}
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
    with pytest.raises(ValueError, match="must be a positive whole step count"):
        train_runner(
            model=TinyModel(),
            task=_make_five_batch_task(),
            loss_fn=torch.nn.MSELoss(),
            args=bad_syntax_args,
            max_steps=100,
            run_mode="step",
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

    # Injected non-plateau scheduler_step_on="valid_end" steps every epoch even when val_loader/metric is absent
    torch.manual_seed(7)
    np_model = TinyModel()
    np_task = TinyTask(num_samples=16, num_features=6)
    np_task.train_loader = DataLoader(np_task.train_loader.dataset, batch_size=8, shuffle=False)
    np_task.val_loader = None
    np_task.test_loader = None
    np_args = base_args.copy()
    np_args.log_dir = str(tmp_path / "non_plateau")
    np_args.runner = qt.qDict(
        {"run_mode": "epoch", "max_epochs": 3, "eval_interval": 1, "early_stop": {"enabled": False}}
    )
    np_args.optim = qt.qDict({"optimizer": "sgd", "optimizer_params": qt.qDict({"lr": 0.1}), "scheduler": None})
    step_lrs: list[float] = []
    orig_step = torch.optim.SGD.step

    def _rec_np(self, *s_args, **s_kwargs):
        res = orig_step(self, *s_args, **s_kwargs)
        step_lrs.append(float(self.param_groups[0]["lr"]))
        return res

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.optim.SGD, "step", _rec_np)
        np_opt = torch.optim.SGD(np_model.parameters(), lr=0.1)
        np_sched = torch.optim.lr_scheduler.StepLR(np_opt, step_size=1, gamma=0.5)
        train_runner(
            model=np_model,
            task=np_task,
            loss_fn=torch.nn.MSELoss(),
            optimizer=np_opt,
            scheduler=np_sched,
            scheduler_step_on="valid_end",
            args=np_args,
            max_epochs=3,
            run_mode="epoch",
            eval_interval=1,
            save_dir=str(tmp_path / "non_plateau"),
        )
    assert step_lrs[0] == pytest.approx(0.1)
    assert step_lrs[-1] == pytest.approx(0.025)

    # Plateau skips cleanly when target metric is absent
    plateau_lrs = _run_without_val(
        tmp_path / "plateau", "plateau", {"factor": 0.5, "patience": 0, "step_on": "valid_end"}
    )
    assert all(lr == pytest.approx(0.1) for lr in plateau_lrs)
    assert "scheduler skipped" in (tmp_path / "plateau" / "debug.log").read_text()


def test_running_agent_post_warmup_resume_does_not_wipe_avg_bank():
    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.entry_utils.optim_plan import OptimController, ParamGroupLayout, compile_optim_plan
    from qqtools.plugins.qpipeline.runner.agent import RunningAgent
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunConfig, RunMode, RunningState

    model = TinyModel()
    task = TinyTask(num_samples=16, num_features=6)
    plan = compile_optim_plan(
        {
            "optimizer": "sgd",
            "optimizer_params": {"lr": 0.01},
            "scheduler": "cosine",
            "scheduler_params": {"T_max": 8},
            "warmup_params": {"warmup_steps": 2, "warmup_factor": 0.5},
        },
        total_steps=10,
    )
    groups = ParamGroupLayout.from_model(model)
    ctrl = OptimController.from_fresh(plan, groups)

    # Advance 1 step (mid-warmup) -> resume should keep guard armed
    ctrl.step()
    ctrl.after_update(1)
    mid_opt_state = ctrl.optimizer.state_dict()
    mid_plan_state = ctrl.plan_state_dict()

    ctrl_mid = OptimController.from_checkpoint(
        plan, groups, optimizer_state=mid_opt_state, plan_state=mid_plan_state, global_step=1
    )
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import PlanRuntime

    agent_mid = RunningAgent(
        model=model,
        task=task,
        loss_fn=torch.nn.MSELoss(),
        optim_runtime=PlanRuntime(ctrl_mid),
        state=RunningState(global_step=1),
        warmup_reset_step=2,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=10, eval_interval=100),
        device=torch.device("cpu"),
    )
    assert agent_mid._should_reset_avg_after_warmup is True
    agent_mid.train_avg_bank.add("loss", 2.0, 1.0)
    ctrl_mid.step()
    ctrl_mid.after_update(2)
    agent_mid.state.global_step = 2
    agent_mid._reset_avg_after_warmup()
    assert agent_mid._should_reset_avg_after_warmup is False
    assert not agent_mid.train_avg_bank.avgMeters

    # Complete warmup -> post-warmup resume must NOT re-arm the reset guard
    done_opt_state = ctrl_mid.optimizer.state_dict()
    done_plan_state = ctrl_mid.plan_state_dict()
    ctrl_done = OptimController.from_checkpoint(
        plan, groups, optimizer_state=done_opt_state, plan_state=done_plan_state, global_step=2
    )
    agent_done = RunningAgent(
        model=model,
        task=task,
        loss_fn=torch.nn.MSELoss(),
        optim_runtime=PlanRuntime(ctrl_done),
        state=RunningState(global_step=2),
        warmup_reset_step=2,
        config=RunConfig(run_mode=RunMode.STEP, max_steps=10, eval_interval=100),
        device=torch.device("cpu"),
    )
    assert agent_done._should_reset_avg_after_warmup is False
    agent_done.train_avg_bank.add("loss", 1.25, 1.0)
    assert agent_done.train_avg_bank.avgMeters


def test_checkpoint_manager_load_preflight_prevents_mutation_on_corrupt_scheduler(tmp_path):
    from pathlib import Path

    from conftest import TinyModel, TinyTask

    from qqtools.plugins.qpipeline.entry_utils.scheduler import PlateauPolicy, PlateauSpec
    from qqtools.plugins.qpipeline.runner.runner_utils.ckp_manager import CheckpointManager
    from qqtools.plugins.qpipeline.runner.runner_utils.types import RunningState

    task = TinyTask(num_samples=16, num_features=6)

    # 1. Framework-owned PlateauPolicy corrupt state fails before model/optimizer/scheduler mutation.
    plat_dir = tmp_path / "plateau"
    plat_mgr = CheckpointManager(str(plat_dir))
    m_plat = TinyModel()
    o_plat = torch.optim.SGD(m_plat.parameters(), lr=0.05)
    spec = PlateauSpec(base_lr=0.05, mode="min", factor=0.5, patience=1, target="val_loss")
    s_plat = PlateauPolicy(o_plat, spec)
    o_plat.step()
    s_plat.step(1.0)
    plat_ckp = Path(plat_mgr.save(RunningState(epoch=1, global_step=1), m_plat, task, o_plat, s_plat))
    good_plat = torch.load(plat_ckp, map_location="cpu")

    plat_corruptions = [
        {k: v for k, v in good_plat.items() if k != "scheduler_state_dict"},
        {**good_plat, "scheduler_state_dict": "bad"},
        {**good_plat, "scheduler_state_dict": {**good_plat["scheduler_state_dict"], "bad_epochs": -1}},
        {**good_plat, "scheduler_state_dict": {**good_plat["scheduler_state_dict"], "lr": "bad"}},
    ]
    for idx, bad_payload in enumerate(plat_corruptions):
        bad_path = plat_dir / f"corrupt_{idx}.pt"
        torch.save(bad_payload, bad_path)
        m_dst = TinyModel()
        o_dst = torch.optim.SGD(m_dst.parameters(), lr=0.05)
        s_dst = PlateauPolicy(o_dst, spec)
        before_w = {k: v.detach().clone() for k, v in m_dst.state_dict().items()}
        before_o = {k: v for k, v in o_dst.state_dict().items()}
        before_s = s_dst.state_dict()
        with pytest.raises(ValueError):
            plat_mgr.load(str(bad_path), torch.device("cpu"), m_dst, task, o_dst, s_dst, state=RunningState())
        for k, v in before_w.items():
            assert torch.equal(m_dst.state_dict()[k], v)
        assert o_dst.state_dict() == before_o
        assert s_dst.state_dict() == before_s

    # 2. Opaque injected scheduler rejects non-mapping state and 'optimizer' key before mutating model/optimizer.
    comp_dir = tmp_path / "opaque_preflight"
    comp_mgr = CheckpointManager(str(comp_dir))
    m_src = TinyModel()
    o_src = torch.optim.SGD(m_src.parameters(), lr=0.05)
    c_src = torch.optim.lr_scheduler.StepLR(o_src, step_size=1, gamma=0.5)
    p_comp = Path(comp_mgr.save(RunningState(epoch=1, global_step=1), m_src, task, o_src, c_src))
    payload_comp = torch.load(p_comp, map_location="cpu")

    opaque_corruptions = [
        {**payload_comp, "scheduler_state_dict": "bad"},
        {**payload_comp, "scheduler_state_dict": {**payload_comp["scheduler_state_dict"], "optimizer": None}},
    ]
    for mode in ("resume", "fork"):
        for idx, bad_payload in enumerate(opaque_corruptions):
            bad_comp = comp_dir / f"bad_opaque_{mode}_{idx}.pt"
            torch.save(bad_payload, bad_comp)
            m_dst = TinyModel()
            o_dst = torch.optim.SGD(m_dst.parameters(), lr=0.02)
            c_dst = torch.optim.lr_scheduler.StepLR(o_dst, step_size=1, gamma=0.5)
            before_w = {k: v.detach().clone() for k, v in m_dst.state_dict().items()}
            before_o = {k: v for k, v in o_dst.state_dict().items()}
            fork_mgr = CheckpointManager(str(tmp_path / f"opaque_dst_{mode}_{idx}"))
            with pytest.raises(ValueError):
                fork_mgr.load(
                    str(bad_comp),
                    torch.device("cpu"),
                    m_dst,
                    task,
                    o_dst,
                    c_dst,
                    state=RunningState(),
                    resume_mode=mode,
                )
            for k, v in before_w.items():
                assert torch.equal(m_dst.state_dict()[k], v)
            assert o_dst.state_dict() == before_o
            assert c_dst.optimizer is o_dst

    # 3. Fork checkpoint missing 'state' must fail before mutating destination model or optimizer
    no_state_payload = {k: v for k, v in torch.load(p_comp, map_location="cpu").items() if k != "state"}
    no_state_path = comp_dir / "fork_missing_state.pt"
    torch.save(no_state_payload, no_state_path)
    m_fk = TinyModel()
    o_fk = torch.optim.SGD(m_fk.parameters(), lr=0.25)
    c_fk = torch.optim.lr_scheduler.StepLR(o_fk, step_size=1, gamma=0.5)
    before_fk_w = {k: v.detach().clone() for k, v in m_fk.state_dict().items()}
    before_fk_o = {k: v for k, v in o_fk.state_dict().items()}
    with pytest.raises(ValueError, match="is missing mapping 'state'"):
        CheckpointManager(str(tmp_path / "fork_no_state_dst")).load(
            str(no_state_path), torch.device("cpu"), m_fk, task, o_fk, c_fk, state=RunningState(), resume_mode="fork"
        )
    for k, v in before_fk_w.items():
        assert torch.equal(m_fk.state_dict()[k], v)
    assert o_fk.state_dict() == before_fk_o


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
    original = {"ce": DDPMeanReducedLoss(ce), "f": DDPMeanReducedLoss(focal)}
    bound = bind_training_loss({"nested": original}, distributed=True)["nested"]
    x = torch.tensor([[0.2, 0.8], [0.9, 0.1]], requires_grad=True)
    y = torch.tensor([1, 0])
    ignored = bound["ce"](x, torch.full_like(y, 9))
    assert ignored.item() == 0
    torch.testing.assert_close(torch.autograd.grad(ignored, x)[0], torch.zeros_like(x))
    torch.testing.assert_close(2 * bound["ce"](x, y) + 3 * bound["f"](x, y), ce(x, y) + 1.5 * focal(x, y))
    assert ce.reduction == focal.reduction == "sum"
    assert original["ce"].loss_fn is ce
    with pytest.raises(NotImplementedError, match="rmse"):
        bind_training_loss(RMSELoss(), distributed=True)
    rmse = bind_training_loss(RMSELoss(), distributed=False)
    torch.testing.assert_close(torch.autograd.grad(rmse(x[:0], x[:0]), x)[0], torch.zeros_like(x))


def test_direct_wrapper_binding_and_unknown_ddp_semantics():
    class CustomLoss(torch.nn.Module):
        def forward(self, input, target):
            return (input - target).sum()

    class ScaledDDP(DDPMeanReducedLoss):
        def forward(self, input, target):
            return 2 * super().forward(input, target)

    x = torch.ones(2, 3)
    y = torch.zeros_like(x)
    direct = DDPMeanReducedLoss(CustomLoss(), local_mean=True)
    with pytest.raises(ValueError, match="local mean.*count"):
        bind_training_loss({"x": direct}, distributed=True)
    summed = DDPMeanReducedLoss(torch.nn.MSELoss(reduction="sum"), reduction="sum")
    assert bind_training_loss(summed, distributed=True) is summed
    legacy = parse_loss_name("mse", dpp=True)
    local = bind_training_loss(legacy, distributed=True)
    assert local(x, y).item() == 1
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
