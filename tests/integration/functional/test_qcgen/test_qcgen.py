"""
Test suite for qcgen CLI command
Tests the qConfigGen interactive configuration generator
"""

import json
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import yaml


def _load_runner_schema():
    schema_path = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas/definitions/runner.json"
    with open(schema_path, "r") as f:
        return json.load(f)


def _load_optim_schema():
    schema_path = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas/definitions/optim.json"
    with open(schema_path, "r") as f:
        return json.load(f)


def _load_qconfig_schema():
    schema_path = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas/qConfigSchema.json"
    with open(schema_path, "r") as f:
        return json.load(f)


def test_qcgen_import():
    """Test that qcgen CLI module can be imported"""
    from qqtools.cli import qcgen

    assert qcgen is not None
    assert hasattr(qcgen, "main")


def test_qcgen_main_callable():
    """Test that qcgen.main is callable"""
    from qqtools.cli.qcgen import main

    assert callable(main)


@pytest.mark.parametrize(
    ("prompt_values", "expected_auto_offload"),
    [(["yes", "", ""], False), (["yes", "", "no"], False), (["yes", "", "yes"], True)],
)
def test_prompt_ema_params_configures_auto_offload(prompt_values, expected_auto_offload):
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_ema_params

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        params = prompt_ema_params()

    assert params["ema"] is True
    assert params["auto_offload"] is expected_auto_offload


def test_optim_schema_supports_auto_offload_default():
    schema = _load_optim_schema()
    auto_offload_schema = schema["properties"]["ema_params"]["properties"]["auto_offload"]

    assert auto_offload_schema["type"] == "boolean"
    assert auto_offload_schema["default"] is False


def test_qcgen_full_workflow():
    """Test qcgen complete workflow with mocked prompts and UI functions"""
    from qqtools.plugins.qConfigGen.main import main

    with (
        mock.patch("prompt_toolkit.prompt", return_value="test_value"),
        mock.patch("qqtools.plugins.qConfigGen.main.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.main.pretty.install"),
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_global_params") as mock_global,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_task_params") as mock_task,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_loss_params") as mock_loss,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_optimizer_params") as mock_optim,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_lr_scheduler_params") as mock_scheduler,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_ema_params") as mock_ema,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_model_params") as mock_model,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_runner_params") as mock_runner,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_save_location") as mock_save,
    ):
        # Mock return values for configuration steps
        mock_global.return_value = {"seed": 42, "log_dir": "./tmp/logs", "print_freq": 100}
        mock_task.return_value = {"dataset": "imagenet", "dataloader": {"batch_size": 32}}
        mock_loss.return_value = {"loss": "cross_entropy"}
        mock_optim.return_value = {"optimizer": "adamw", "lr": 0.001}
        mock_scheduler.return_value = {"scheduler": "cosine"}
        mock_ema.return_value = {"ema": True, "ema_decay": 0.99, "auto_offload": True}
        mock_model.return_value = {"model_type": "resnet50"}
        mock_runner.return_value = {"run_mode": "epoch", "max_epochs": 100}

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_save.return_value = (tmpdir, "config.yaml")

            # Execute main workflow
            main()

            # Verify the config file was created
            config_file = Path(tmpdir) / "config.yaml"
            assert config_file.exists(), f"Config file not created at {config_file}"

            # Verify it's valid YAML and has expected structure
            with open(config_file, "r") as f:
                config = yaml.safe_load(f)

            assert config is not None
            assert isinstance(config, dict)
            assert "seed" in config
            assert config["seed"] == 42
            assert "log_dir" in config
            assert "task" in config
            assert "optim" in config
            assert "runner" in config
            assert config["optim"]["ema_params"]["auto_offload"] is True


def test_qcgen_yaml_output_format():
    """Test that generated YAML has proper formatting with gaps"""
    from qqtools.plugins.qConfigGen.main import dump_yaml_with_gaps

    test_config = {
        "seed": 42,
        "log_dir": "./tmp/logs",
        "task": {"dataset": "imagenet", "dataloader": {"batch_size": 32}},
        "optim": {"loss": "cross_entropy", "optimizer": "adamw"},
        "model": {"model_type": "resnet50"},
        "runner": {"run_mode": "epoch", "max_epochs": 100},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        output_file = Path(tmpdir) / "test_output.yaml"

        dump_yaml_with_gaps(test_config, str(output_file), gap_lines=1)

        assert output_file.exists()

        # Verify file content
        with open(output_file, "r") as f:
            content = f.read()

        # Should have blank lines between sections
        # The format outputs \n\n (2 newlines) between sections
        assert "\n\n" in content, "Should have blank lines between sections"

        # Verify it loads correctly
        loaded_config = yaml.safe_load(content)
        assert loaded_config["seed"] == 42
        assert loaded_config["task"]["dataset"] == "imagenet"
        assert loaded_config["optim"]["optimizer"] == "adamw"


def test_qcgen_cli_entry_point():
    """Test that qcgen is properly registered as CLI entry point"""
    from qqtools.cli.qcgen import main

    # Mock the entire main workflow to avoid interactive prompts
    with (
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_global_params") as mock_global,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_task_params") as mock_task,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_loss_params") as mock_loss,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_optimizer_params") as mock_optim,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_lr_scheduler_params") as mock_scheduler,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_ema_params") as mock_ema,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_model_params") as mock_model,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_runner_params") as mock_runner,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_save_location") as mock_save,
        mock.patch("qqtools.plugins.qConfigGen.main.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.main.pretty.install"),
    ):
        # Set return values for all mocks
        mock_global.return_value = {"seed": 42, "log_dir": "./tmp"}
        mock_task.return_value = {"dataset": "test"}
        mock_loss.return_value = {"loss": "mse"}
        mock_optim.return_value = {"optimizer": "adam"}
        mock_scheduler.return_value = {"scheduler": "cosine"}
        mock_ema.return_value = {}
        mock_model.return_value = {}
        mock_runner.return_value = {"run_mode": "epoch", "max_epochs": 1}

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_save.return_value = (tmpdir, "config.yaml")

            # Should not raise any exceptions
            main()

            # Verify config was created
            config_file = Path(tmpdir) / "config.yaml"
            assert config_file.exists()


def test_runner_schema_supports_accum_grad():
    schema = _load_runner_schema()

    accum_grad_schema = schema["properties"]["accum_grad"]

    assert accum_grad_schema["type"] == ["integer", "null"]
    assert accum_grad_schema["minimum"] == 1
    assert accum_grad_schema["default"] is None


def test_runner_schema_supports_ddp_eval_dedup_default():
    schema = _load_runner_schema()

    dedup_schema = schema["properties"]["ddp_eval_dedup"]

    assert dedup_schema == {
        "type": "boolean",
        "default": True,
        "description": "Remove DDP sampler-padding occurrences from eval/infer aggregation.",
    }


def test_qconfig_schema_rejects_legacy_task_eval_surface():
    schema = _load_qconfig_schema()
    task_properties = schema["properties"]["task"]["properties"]

    assert "eval" not in task_properties
    assert "node_aligned_output_keys" in task_properties
    assert schema["properties"]["task"]["not"] == {"required": ["eval"]}


def test_runner_schema_requires_mode_specific_boundaries():
    schema = _load_runner_schema()
    branches = {branch["properties"]["run_mode"]["const"]: branch for branch in schema["oneOf"]}

    epoch_branch = branches["epoch"]
    step_branch = branches["step"]

    assert "max_epochs" in epoch_branch["required"]
    assert "max_steps" not in epoch_branch["required"]
    assert "max_steps" not in step_branch["required"]
    assert "anyOf" in step_branch
    assert step_branch["properties"]["max_steps"]["type"] == "integer"
    assert step_branch["properties"]["max_steps"]["minimum"] == 1
    assert step_branch["properties"]["max_epochs"]["type"] == "integer"
    assert {"required": ["max_steps"]} in step_branch["anyOf"]
    assert {"required": ["max_epochs"]} in step_branch["anyOf"]


def test_runner_schema_describes_step_mode_max_steps_inference():
    schema = _load_runner_schema()

    assert "inferred from max_epochs" in schema["properties"]["max_steps"]["description"]


def test_runner_schema_describes_step_mode_secondary_epoch_boundary():
    schema = _load_runner_schema()

    assert "secondary stopping boundary" in schema["properties"]["max_epochs"]["description"]


def test_runner_schema_save_interval_description_matches_runtime_semantics():
    schema = _load_runner_schema()
    save_interval_desc = schema["properties"]["save_interval"]["description"]

    assert "eval_interval" in save_interval_desc
    assert "run_mode" in save_interval_desc


def test_runner_schema_supports_regular_latest_only():
    schema = _load_runner_schema()
    checkpoint_schema = schema["properties"]["checkpoint"]["properties"]["regular_latest_only"]

    assert checkpoint_schema["type"] == "boolean"
    assert checkpoint_schema["default"] is True


def test_qcgen_main_nests_regular_latest_only_under_checkpoint():
    from qqtools.plugins.qConfigGen.main import main

    with (
        mock.patch("qqtools.plugins.qConfigGen.main.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.main.pretty.install"),
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_global_params") as mock_global,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_task_params") as mock_task,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_loss_params") as mock_loss,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_optimizer_params") as mock_optim,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_lr_scheduler_params") as mock_scheduler,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_ema_params") as mock_ema,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_model_params") as mock_model,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_runner_params") as mock_runner,
        mock.patch("qqtools.plugins.qConfigGen.main.prompt_save_location") as mock_save,
    ):
        mock_global.return_value = {"seed": 42, "log_dir": "./tmp/logs"}
        mock_task.return_value = {"dataset": "imagenet", "dataloader": {"batch_size": 32}}
        mock_loss.return_value = {"loss": "cross_entropy"}
        mock_optim.return_value = {"optimizer": "adamw", "lr": 0.001}
        mock_scheduler.return_value = {}
        mock_ema.return_value = {}
        mock_model.return_value = {}
        mock_runner.return_value = {
            "run_mode": "epoch",
            "max_epochs": 100,
            "regular_latest_only": True,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_save.return_value = (tmpdir, "config.yaml")

            main()

            config_file = Path(tmpdir) / "config.yaml"
            with open(config_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)

        assert config["runner"]["checkpoint"]["regular_latest_only"] is True
        assert "regular_latest_only" not in config["runner"]


def test_prompt_runner_params_can_disable_regular_latest_only():
    from qqtools.plugins.qConfigGen.pts.runnerPt import prompt_runner_params

    prompt_values = [
        "",
        "",
        "",
        "",
        "",
        "",
        "n",
        "",
        "",
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop", return_value={}),
    ):
        params = prompt_runner_params()

    assert params["regular_latest_only"] is False


def test_prompt_runner_params_accepts_step_mode_secondary_max_epochs():
    from qqtools.plugins.qConfigGen.pts.runnerPt import prompt_runner_params

    prompt_values = [
        "step",
        "500",
        "7",
        "",
        "",
        "",
        "",
        "y",
        "",
        "",
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop", return_value={}),
    ):
        params = prompt_runner_params()

    assert params["run_mode"] == "step"
    assert params["max_steps"] == 500
    assert params["max_epochs"] == 7


def test_prompt_runner_params_allows_inferred_step_mode_max_steps():
    from qqtools.plugins.qConfigGen.pts.runnerPt import RUN_MODE_DEFAULTS, prompt_runner_params

    prompt_values = [
        "step",
        "",
        "7",
        "",
        "",
        "",
        "",
        "y",
        "",
        "",
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop", return_value={}),
    ):
        params = prompt_runner_params()

    assert params["run_mode"] == "step"
    assert "max_steps" not in params
    assert params["max_epochs"] == 7
    assert RUN_MODE_DEFAULTS["step"]["max_steps"] != params.get("max_steps")


def test_prompt_loss_params_accepts_rmse():
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_loss_params

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=["rmse"]),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        params = prompt_loss_params()

    assert params == {"loss": "rmse"}


def test_prompt_loss_params_no_longer_offers_deprecated_comboloss():
    from qqtools.plugins.qConfigGen.pts.optimizerPt import LOSS_FUNCTIONS, prompt_loss_params

    assert "comboloss" not in LOSS_FUNCTIONS

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=["comboloss", "rmse"]),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        params = prompt_loss_params()

    assert params == {"loss": "rmse"}


def test_prompt_loss_params_emits_explicit_defaults_and_retries_invalid_values():
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_loss_params

    # Single parameterized loss: accepts default explicitly
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=["huber", ""]),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        assert prompt_loss_params() == {"loss": "huber", "loss_params": {"delta": 1.0}}

    # Single focal: retries invalid alpha/gamma and emits explicit params
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.optimizerPt.prompt",
            side_effect=["focal", "0", "0.25", "-1", ""],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        assert prompt_loss_params() == {"loss": "focal", "loss_params": {"alpha": 0.25, "gamma": 2.0}}

    # Single CE: emits explicit default label_smoothing
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=["ce", ""]),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        assert prompt_loss_params() == {"loss": "ce", "loss_params": {"label_smoothing": 0.0}}


def test_prompt_loss_params_single_parameterized_yaml_roundtrip(tmp_path):
    import torch.nn as nn

    import qqtools as qt
    from qqtools.plugins.qConfigGen.main import dump_yaml_with_gaps
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_loss_params
    from qqtools.plugins.qpipeline.entry_utils.loss import prepare_loss

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=["huber", "0", "0.2"]),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        loss_cfg = prompt_loss_params()

    assert loss_cfg == {"loss": "huber", "loss_params": {"delta": 0.2}}

    yaml_path = tmp_path / "config.yaml"
    dump_yaml_with_gaps({"optim": {**loss_cfg, "optimizer": "adamw", "optimizer_params": {"lr": 1e-3}}}, str(yaml_path))
    loaded = qt.qDict(qt.load_yaml(str(yaml_path)))
    loaded.distributed = False
    built = prepare_loss(loaded)
    assert isinstance(built, nn.HuberLoss)
    assert built.delta == pytest.approx(0.2)


def test_optim_json_loss_schema_structure_and_draft7_validation():
    import re

    from qqtools.plugins.qpipeline._loss_catalog import COMPOSITE_ALIASES, LEAF_LOSS_NAMES

    optim_schema = _load_optim_schema()

    # Preserve top-level scheduler/phases exclusion rule
    assert "not" in optim_schema and "allOf" in optim_schema["not"]
    # Unconditional structural assertions for compact conditional loss schema
    defs = optim_schema["definitions"]
    assert defs["loss_param_object"]["propertyNames"] == {"not": {"enum": ["reduction", "size_average", "reduce"]}}
    assert defs["dict_loss_head"]["oneOf"][1]["additionalProperties"] is False
    assert "weight" not in defs["dict_loss_head"]["oneOf"][1]["properties"]
    assert "Deprecated" in defs["combo_loss_head"]["description"]
    assert len(defs["combo_loss_head"]["oneOf"]) == 2

    loss_prop = optim_schema["properties"]["loss"]
    assert loss_prop["oneOf"][0] == {"type": "string", "minLength": 1, "pattern": r"\S"}
    assert loss_prop["oneOf"][1] == {
        "type": "object",
        "minProperties": 1,
        "additionalProperties": {"$ref": "#/definitions/dict_loss_head"},
    }

    all_of = optim_schema["allOf"]
    assert len(all_of) == 7
    combo_cond, dict_cond = all_of[:2]
    combo_pattern = combo_cond["if"]["properties"]["loss"]["pattern"]
    assert combo_pattern == defs["loss_name_leaf"]["not"]["pattern"]
    for alias in COMPOSITE_ALIASES:
        assert re.search(combo_pattern, alias) is not None
        assert re.search(combo_pattern, alias.upper()) is not None
    for leaf in LEAF_LOSS_NAMES:
        assert re.search(combo_pattern, leaf) is None
        assert re.search(combo_pattern, leaf.upper()) is None

    assert combo_cond["if"] == {
        "properties": {"loss": {"type": "string", "pattern": combo_pattern}},
        "required": ["loss"],
    }
    assert combo_cond["then"]["required"] == ["loss_params"]
    assert combo_cond["then"]["properties"]["loss_params"] == {
        "type": "object",
        "minProperties": 1,
        "additionalProperties": {"$ref": "#/definitions/combo_loss_head"},
    }
    assert combo_cond["else"]["properties"]["loss_params"] == {"$ref": "#/definitions/loss_param_object"}

    assert dict_cond["if"] == {"properties": {"loss": {"type": "object"}}, "required": ["loss"]}
    assert dict_cond["then"]["properties"]["loss_params"] == {"type": ["object", "null"], "maxProperties": 0}

    try:
        import jsonschema
    except ImportError:
        return

    validator = jsonschema.Draft7Validator(optim_schema)
    base_opt = {"optimizer": "adamw", "optimizer_params": {"lr": 1e-3}}
    valid_payloads = [
        {**base_opt, "loss": "mse"},
        {**base_opt, "loss": "mse", "loss_params": None},
        {**base_opt, "loss": "mse", "loss_params": {}},
        {**base_opt, "loss": "huber", "loss_params": {"delta": 0.2}},
        {**base_opt, "loss": "smooth_l1", "loss_params": {"beta": 0.0}},
        {**base_opt, "loss": "ce", "loss_params": {"label_smoothing": 0.1}},
        {**base_opt, "loss": "focal", "loss_params": {"alpha": 0.25, "gamma": 0.0}},
        {
            **base_opt,
            "loss": "ComboLoss",
            "loss_params": {
                "energy": ["mse", 1.0],
                "dipole": "mae",
                "penalty": ["l1", -0.5],
                "reduction": ["mse", 0.5],
            },
        },
        {
            **base_opt,
            "loss": {"energy": "mse", "force": {"name": "smooth_l1", "params": {"beta": 0.25}}},
            "loss_params": None,
        },
        {**base_opt, "loss": {"energy": "mse"}, "loss_params": {}},
    ]
    invalid_payloads = [
        {**base_opt, "loss": None},
        {**base_opt, "loss": ""},
        {**base_opt, "loss": {}},
        {**base_opt, "loss": "mse", "loss_params": {"delta": 1}},
        {**base_opt, "loss": "MSE", "loss_params": {"delta": 1}},
        {**base_opt, "loss": "huber", "loss_params": {"delta": 0}},
        {**base_opt, "loss": "huber", "loss_params": {"delta": -1}},
        {**base_opt, "loss": "huber", "loss_params": {"beta": 1.0}},
        {**base_opt, "loss": "smooth_l1", "loss_params": {"beta": -0.1}},
        {**base_opt, "loss": "ce", "loss_params": {"label_smoothing": 2}},
        {**base_opt, "loss": "cross_entropy", "loss_params": {"label_smoothing": -0.1}},
        {**base_opt, "loss": "focal", "loss_params": {"alpha": 0}},
        {**base_opt, "loss": "focal_loss", "loss_params": {"gamma": -0.5}},
        {**base_opt, "loss": "mse", "loss_params": {"reduction": "sum"}},
        {**base_opt, "loss": "mse", "loss_params": {"reduction": 1}},
        {**base_opt, "loss": "comboloss"},
        {**base_opt, "loss": "ComboLoss", "loss_params": {}},
        {**base_opt, "loss": "comboloss", "loss_params": {"energy": ["mse", 1.0, 2.0]}},
        {**base_opt, "loss": "comboloss", "loss_params": {"energy": ["comboloss", 1.0]}},
        {**base_opt, "loss": "comboloss", "loss_params": {"force": {"name": "huber", "weight": 0.5}}},
        {**base_opt, "loss": {"energy": "comboloss"}},
        {**base_opt, "loss": {"force": {"name": "smooth_l1", "weight": 0.5}}},
        {**base_opt, "loss": {"energy": {"name": "mse", "params": {"delta": 1}}}},
        {**base_opt, "loss": {"energy": {"name": "huber", "params": {"delta": 0}}}},
        {**base_opt, "loss": {"cls": {"name": "ce", "params": {"label_smoothing": 2}}}},
        {**base_opt, "loss": {"cls": {"name": "FOCAL_LOSS", "params": {"alpha": 0}}}},
        {**base_opt, "loss": {"energy": "mse"}, "loss_params": {"delta": 0.1}},
    ]
    for payload in valid_payloads:
        assert validator.is_valid(payload), (payload, list(validator.iter_errors(payload)))
    for payload in invalid_payloads:
        assert not validator.is_valid(payload), payload


def test_optim_json_builtin_loss_schema_matches_runtime_catalog():
    import re

    from qqtools.plugins.qpipeline._loss_catalog import (
        CANONICAL_LOSS_PARAMS,
        LEAF_LOSS_ALIASES,
        RESERVED_LOSS_PARAM_KEYS,
    )

    optim_schema = _load_optim_schema()
    defs = optim_schema["definitions"]
    single_rules = optim_schema["allOf"][2:]
    head_rules = defs["dict_loss_head"]["oneOf"][1]["allOf"]
    assert len(single_rules) == len(head_rules) == 5

    domain_schema = {
        "positive": {"type": "number", "exclusiveMinimum": 0},
        "nonnegative": {"type": "number", "minimum": 0},
        "unit_interval": {"type": "number", "minimum": 0, "maximum": 1},
    }

    def _resolve_param_schema(rules: list[dict], field: str, loss_name: str) -> dict:
        matched = []
        for rule in rules:
            pattern = rule["if"]["properties"][field]["pattern"]
            if re.search(pattern, loss_name) is not None:
                ref = rule["then"]["properties"]["loss_params" if field == "loss" else "params"]["$ref"]
                matched.append(defs[ref.rsplit("/", 1)[-1]])
        assert len(matched) == 1, (field, loss_name, matched)
        return matched[0]

    for canonical, specs in CANONICAL_LOSS_PARAMS.items():
        expected_schema = (
            {"type": ["object", "null"], "maxProperties": 0, "additionalProperties": False}
            if not specs
            else {
                "type": ["object", "null"],
                "additionalProperties": False,
                "properties": {spec.name: domain_schema[spec.domain] for spec in specs},
            }
        )
        for alias in LEAF_LOSS_ALIASES[canonical]:
            for variant in (alias, alias.upper()):
                assert _resolve_param_schema(single_rules, "loss", variant) == expected_schema
                assert _resolve_param_schema(head_rules, "name", variant) == expected_schema

    try:
        import jsonschema
    except ImportError:
        return

    import qqtools as qt
    from qqtools.plugins.qpipeline.entry_utils.loss import prepare_loss

    validator = jsonschema.Draft7Validator(optim_schema)
    base_opt = {"optimizer": "adamw", "optimizer_params": {"lr": 1e-3}}
    domain_samples = {
        "positive": ([1e-6, 0.5, 2.0], [0, 0.0, -1.0, True]),
        "nonnegative": ([0, 0.0, 0.5, 2.0], [-1e-6, -1.0, True]),
        "unit_interval": ([0, 0.0, 0.25, 1, 1.0], [-0.01, 1.01, 2, True]),
    }

    def _runtime_accepts(optim_payload: dict) -> bool:
        args = qt.qDict({"optim": optim_payload, "distributed": False})
        try:
            prepare_loss(args)
        except (TypeError, ValueError):
            return False
        return True

    for canonical, specs in CANONICAL_LOSS_PARAMS.items():
        for alias in LEAF_LOSS_ALIASES[canonical]:
            for variant in (alias, alias.upper()):
                candidate_params: list[dict | None] = [None, {}, {"unknown_param": 1.0}]
                for reserved in sorted(RESERVED_LOSS_PARAM_KEYS):
                    candidate_params.append({reserved: 1.0})
                for spec in specs:
                    valid_vals, invalid_vals = domain_samples[spec.domain]
                    for val in (*valid_vals, *invalid_vals):
                        candidate_params.append({spec.name: val})

                for params in candidate_params:
                    single_payload = {**base_opt, "loss": variant, "loss_params": params}
                    assert validator.is_valid(single_payload) is _runtime_accepts(single_payload), single_payload

                    dict_payload = {**base_opt, "loss": {"head": {"name": variant, "params": params}}}
                    assert validator.is_valid(dict_payload) is _runtime_accepts(dict_payload), dict_payload


def test_qcgen_and_loss_catalog_import_remains_torch_free():
    import subprocess
    import sys

    code = (
        "import sys, qqtools.cli.qcgen, qqtools.plugins.qpipeline._loss_catalog; "
        "assert 'torch' not in sys.modules, 'torch must not be imported by qcgen or _loss_catalog'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_prompt_lr_scheduler_params_defaults_non_plateau_step_on():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params

    prompt_values = [
        "yes",
        "step",
        "",
        "",
        "",
        "no",
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        result = prompt_lr_scheduler_params()

    assert result["scheduler"] == "step"
    assert result["scheduler_params"]["step_size"] == 30
    assert result["scheduler_params"]["gamma"] == 0.1
    assert result["scheduler_params"]["step_on"] == "optimizer_step"


def test_prompt_lr_scheduler_params_plateau_forces_valid_end():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params

    prompt_values = [
        "yes",
        "plateau",
        "",
        "",
        "",
        "",
        "",
        "no",
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        result = prompt_lr_scheduler_params()

    assert result["scheduler"] == "plateau"
    assert result["scheduler_params"]["mode"] == "min"
    assert result["scheduler_params"]["step_on"] == "valid_end"


def test_runner_resume_mode_schema():
    mode = _load_runner_schema()["properties"]["resume_mode"]
    assert mode["type"] == "string"
    assert mode["enum"] == ["resume", "fork"]
    assert mode["default"] == "resume"


def test_early_stop_enabled_schema():
    definitions = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas/definitions"
    schema = json.loads((definitions / "earlystopper.json").read_text())
    assert schema["properties"]["enabled"] == {"type": "boolean", "default": True}
    assert "required" not in schema
    assert schema["if"] == {"properties": {"enabled": {"const": False}}, "required": ["enabled"]}
    assert schema["then"] == {}
    assert schema["else"]["required"] == ["target", "patience"]


def test_lr_scheduler_pt_removes_lambda():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import (
        LR_SCHEDULER_DEFAULTS,
        LR_SCHEDULER_PARAMS,
        SCHEDULER_DESCRIPTIONS,
        prompt_lr_scheduler_params,
    )

    assert "lambda" not in LR_SCHEDULER_PARAMS
    assert "lambda" not in LR_SCHEDULER_DEFAULTS
    assert "lambda" not in SCHEDULER_DESCRIPTIONS

    prompt_values = [
        "yes",
        "lambda",
        "step",
        "",
        "",
        "",
        "no",
    ]
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text") as mock_print,
    ):
        result = prompt_lr_scheduler_params()

    assert result["scheduler"] == "step"
    printed = " ".join(" ".join(str(a) for a in call.args) for call in mock_print.call_args_list)
    assert "'lambda' is not supported" in printed


def test_scheduler_json_marks_lambda_deprecated():
    definitions = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas/definitions"
    schema = json.loads((definitions / "scheduler.json").read_text())
    lambda_branch = next(branch for branch in schema["oneOf"] if "lr_lambda" in branch.get("properties", {}))

    assert "deprecated" in lambda_branch["description"].lower()
    assert "1.6.0" in lambda_branch["description"]
    lr_lambda_desc = lambda_branch["properties"]["lr_lambda"]["description"]
    assert "deprecated" in lr_lambda_desc.lower()
    assert "1.6.0" in lr_lambda_desc
    assert "eval()" in lr_lambda_desc


def test_lr_scheduler_pt_supports_expr():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import (
        LR_SCHEDULER_DEFAULTS,
        LR_SCHEDULER_PARAMS,
        SCHEDULER_DESCRIPTIONS,
        parse_scheduler_input,
        prompt_lr_scheduler_params,
    )

    assert LR_SCHEDULER_PARAMS["expr"] == ["expr", "T_max"]
    assert LR_SCHEDULER_DEFAULTS["expr"] == {"expr": "1 / sqrt(1 + 9 * u)", "T_max": 100}
    assert "Safe AST" in SCHEDULER_DESCRIPTIONS["expr"]
    assert parse_scheduler_input("1 - sqrt(u)", "1 / sqrt(1 + 9 * u)") == "1 - sqrt(u)"

    # Default values
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "expr", "", "", "", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        result = prompt_lr_scheduler_params()

    assert result == {
        "scheduler": "expr",
        "scheduler_params": {
            "expr": "1 / sqrt(1 + 9 * u)",
            "T_max": 100,
            "step_on": "optimizer_step",
        },
    }

    # Custom expression and T_max
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "expr", "1 - sqrt(u)", "25", "valid_end", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        custom = prompt_lr_scheduler_params()

    assert custom == {
        "scheduler": "expr",
        "scheduler_params": {
            "expr": "1 - sqrt(u)",
            "T_max": 25,
            "step_on": "valid_end",
        },
    }


def _validate_draft7_subset(value, schema: dict) -> bool:
    """Single deterministic Draft-07 subset evaluator used when optional jsonschema is absent."""
    import math
    import re

    expected_type = schema.get("type")
    if isinstance(expected_type, list):
        if not any(_validate_draft7_subset(value, {**schema, "type": t}) for t in expected_type):
            return False
        expected_type = None
    if expected_type == "null" and value is not None:
        return False
    if expected_type == "object" and not isinstance(value, dict):
        return False
    if expected_type == "integer":
        is_int = type(value) is int or (isinstance(value, float) and math.isfinite(value) and value.is_integer())
        if not is_int:
            return False
    elif expected_type == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
        return False
    elif expected_type == "string" and not isinstance(value, str):
        return False
    elif expected_type == "array" and not isinstance(value, list):
        return False
    elif expected_type == "boolean" and not isinstance(value, bool):
        return False

    if "const" in schema and value != schema["const"]:
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    is_num = not isinstance(value, bool) and isinstance(value, (int, float))
    if "minimum" in schema and (not is_num or value < schema["minimum"]):
        return False
    if "exclusiveMinimum" in schema and (not is_num or value <= schema["exclusiveMinimum"]):
        return False
    if "maximum" in schema and (not is_num or value > schema["maximum"]):
        return False
    if "exclusiveMaximum" in schema and (not is_num or value >= schema["exclusiveMaximum"]):
        return False
    if "minLength" in schema and (not isinstance(value, str) or len(value) < schema["minLength"]):
        return False
    if "maxLength" in schema and (not isinstance(value, str) or len(value) > schema["maxLength"]):
        return False
    if "pattern" in schema and (not isinstance(value, str) or re.search(schema["pattern"], value) is None):
        return False
    if "minItems" in schema and (not isinstance(value, list) or len(value) < schema["minItems"]):
        return False
    if "items" in schema and isinstance(value, list):
        if not all(_validate_draft7_subset(item, schema["items"]) for item in value):
            return False
    if isinstance(value, dict):
        if any(key not in value for key in schema.get("required", ())):
            return False
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False and set(value) - set(props):
            return False
        for k, v in value.items():
            if k in props and not _validate_draft7_subset(v, props[k]):
                return False
    if "oneOf" in schema and sum(_validate_draft7_subset(value, sub) for sub in schema["oneOf"]) != 1:
        return False
    if "anyOf" in schema and not any(_validate_draft7_subset(value, sub) for sub in schema["anyOf"]):
        return False
    if "if" in schema and _validate_draft7_subset(value, schema["if"]):
        if "then" in schema and not _validate_draft7_subset(value, schema["then"]):
            return False
    return True


def test_scheduler_json_supports_safe_expr_lr():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params

    definitions = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas/definitions"
    schema = json.loads((definitions / "scheduler.json").read_text())
    expr_branch = next(branch for branch in schema["oneOf"] if "expr" in branch.get("properties", {}))

    assert expr_branch["required"] == ["expr", "T_max"]
    assert expr_branch["additionalProperties"] is False
    assert expr_branch["description"] == "qSafeExprLR scheduler parameters"
    assert expr_branch["properties"]["expr"]["type"] == "string"
    assert expr_branch["properties"]["expr"]["minLength"] == 1
    assert expr_branch["properties"]["expr"]["maxLength"] == 128
    assert expr_branch["properties"]["expr"]["pattern"] == r"\S"
    assert expr_branch["properties"]["expr"]["default"] == "1 / sqrt(1 + 9 * u)"
    assert expr_branch["properties"]["step_on"] == {
        "type": "string",
        "enum": ["optimizer_step", "valid_end"],
        "default": "optimizer_step",
    }
    assert expr_branch["properties"]["T_max"]["oneOf"][0] == {"type": "integer", "minimum": 1, "default": 100}

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "expr", "", "", "", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        default_payload = prompt_lr_scheduler_params()["scheduler_params"]

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "expr", "1 - sqrt(u)", "25", "valid_end", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        valid_end_payload = prompt_lr_scheduler_params()["scheduler_params"]

    valid_payloads = [
        default_payload,
        valid_end_payload,
        {"expr": "1 - sqrt(u)", "T_max": "2epoch"},
        {"expr": "1 - sqrt(u)", "T_max": "0.5epoch", "step_on": "optimizer_step"},
    ]
    invalid_payloads = [
        {"expr": "1 - sqrt(u)", "T_max": "2epoch", "step_on": "valid_end"},
        {"expr": "1 - sqrt(u)", "T_max": "0.5EPOCH", "step_on": "optimizer_step"},
        {"expr": "1 - sqrt(u)", "T_max": "0epoch"},
        {"expr": "1 - sqrt(u)", "T_max": 0},
        {"expr": "   ", "T_max": 10},
        {"expr": "1 - sqrt(u)", "T_max": 10, "step_on": "batch_end"},
        {"expr": "1 - sqrt(u)", "T_max": 10, "extra": 1},
    ]

    for payload in valid_payloads:
        assert _validate_draft7_subset(payload, expr_branch) is True, payload
    for payload in invalid_payloads:
        assert _validate_draft7_subset(payload, expr_branch) is False, payload

    try:
        import jsonschema
    except ImportError:
        return

    validator = jsonschema.Draft7Validator(expr_branch)
    for payload in valid_payloads:
        assert validator.is_valid(payload), (payload, list(validator.iter_errors(payload)))
    for payload in invalid_payloads:
        assert not validator.is_valid(payload), payload


def test_scheduler_and_warmup_schemas_align_with_runtime_defaults():
    definitions = Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas/definitions"
    sched_schema = json.loads((definitions / "scheduler.json").read_text())
    warmup_schema = json.loads((definitions / "warmup.json").read_text())

    # Plateau schema default min_lr aligns with runtime 0
    plateau_branch = next(b for b in sched_schema["oneOf"] if "patience" in b.get("properties", {}))
    assert plateau_branch["properties"]["min_lr"]["default"] == 0

    # Valid scheduler payloads: omitted gamma, explicit step_on
    valid_scheds = [
        {"step_size": 30},
        {"step_size": 30, "step_on": "optimizer_step"},
        {"step_size": 30, "gamma": 0.5, "step_on": "valid_end"},
        {"milestones": [10, 20]},
        {"milestones": [10, 20], "step_on": "valid_end"},
        {"T_max": 100, "step_on": "optimizer_step"},
        {"mode": "min", "factor": 0.1, "patience": 5, "step_on": "valid_end"},
        {"lr_lambda": "lambda e: 0.9 ** e", "step_on": "optimizer_step"},
    ]
    for payload in valid_scheds:
        assert _validate_draft7_subset(payload, sched_schema) is True, payload

    invalid_scheds = [
        {"mode": "min", "factor": 0.1, "patience": 5, "step_on": "optimizer_step"},
        {"step_size": 30, "step_on": "batch_end"},
    ]
    for payload in invalid_scheds:
        assert _validate_draft7_subset(payload, sched_schema) is False, payload

    # Warmup schema: epoch-suffix warmup_steps and conditional active warmup_factor > 0
    valid_warmups = [
        {},
        {"warmup_steps": 0, "warmup_factor": 0.0},
        {"warmup_steps": 0, "warmup_epochs": 0, "warmup_factor": 0.0},
        {"warmup_steps": 10, "warmup_factor": 0.1},
        {"warmup_steps": "2epoch", "warmup_factor": 0.1},
        {"warmup_steps": "0.5epoch", "warmup_factor": 1.0},
        {"warmup_epochs": 2, "warmup_factor": 0.2},
        {"warmup_epochs": 1.0, "warmup_factor": 0.2},
        {"warmup_steps": 0, "warmup_epochs": 2, "warmup_factor": 0.2},
        {"warmup_steps": 5},
    ]
    for payload in valid_warmups:
        assert _validate_draft7_subset(payload, warmup_schema) is True, payload

    invalid_warmups = [
        {"warmup_steps": 10, "warmup_factor": 0.0},
        {"warmup_steps": "2epoch", "warmup_factor": 0.0},
        {"warmup_epochs": 2, "warmup_factor": 0.0},
        {"warmup_steps": 0, "warmup_epochs": 2, "warmup_factor": 0.0},
        {"warmup_steps": "0epoch", "warmup_factor": 0.1},
        {"warmup_steps": "2EPOCH", "warmup_factor": 0.1},
        {"warmup_steps": 0, "warmup_factor": -0.1},
        {"warmup_steps": 0, "warmup_factor": 1.1},
    ]
    for payload in invalid_warmups:
        assert _validate_draft7_subset(payload, warmup_schema) is False, payload

    try:
        import jsonschema
    except ImportError:
        return

    sched_validator = jsonschema.Draft7Validator(sched_schema)
    warmup_validator = jsonschema.Draft7Validator(warmup_schema)
    for payload in valid_scheds:
        assert sched_validator.is_valid(payload), (payload, list(sched_validator.iter_errors(payload)))
    for payload in invalid_scheds:
        assert not sched_validator.is_valid(payload), payload
    for payload in valid_warmups:
        assert warmup_validator.is_valid(payload), (payload, list(warmup_validator.iter_errors(payload)))
    for payload in invalid_warmups:
        assert not warmup_validator.is_valid(payload), payload


def test_lr_scheduler_pt_validates_warmup_factor_bounds():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params

    # Active warmup rejects 0, negative, >1, nan, inf and accepts 0.2
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=[
                "yes",
                "step",
                "",
                "",
                "",
                "yes",
                "5",
                "0",
                "-0.1",
                "1.5",
                "nan",
                "inf",
                "0.2",
            ],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text") as mock_print,
    ):
        res = prompt_lr_scheduler_params()

    assert res["warmup_params"] == {"warmup_steps": 5, "warmup_factor": 0.2}
    printed = " ".join(" ".join(str(a) for a in call.args) for call in mock_print.call_args_list)
    assert "(0, 1]" in printed

    # Inactive warmup allows 0.0
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "step", "", "", "", "yes", "0", "0", "0.0"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        res_inactive = prompt_lr_scheduler_params()

    assert res_inactive["warmup_params"] == {"warmup_steps": 0, "warmup_epochs": 0, "warmup_factor": 0.0}


def test_optim_schema_validates_ema_params_strictly():
    from qqtools.plugins.qpipeline.entry_utils.qema import ACCUM_DTYPE_NAME_TO_TORCH

    ema_schema = _load_optim_schema()["properties"]["ema_params"]
    assert ema_schema["additionalProperties"] is False
    assert ema_schema["properties"]["ema_decay"]["exclusiveMinimum"] == 0
    assert ema_schema["properties"]["ema_decay"]["exclusiveMaximum"] == 1
    assert ema_schema["properties"]["ema_decay"]["default"] == 0.99
    assert "minimum" not in ema_schema["properties"]["ema_decay"]
    assert "maximum" not in ema_schema["properties"]["ema_decay"]

    accum_schema = ema_schema["properties"]["accum_dtype"]
    assert accum_schema["type"] == ["string", "null"]
    assert accum_schema["default"] is None
    assert set(accum_schema["enum"]) == set(ACCUM_DTYPE_NAME_TO_TORCH) | {None}

    device_schema = ema_schema["properties"]["device"]
    assert device_schema["type"] == "string"
    assert device_schema["default"] == "cpu"
    assert device_schema["enum"] == ["cpu", "model"]

    valid_payloads = [
        {},
        {"ema": True},
        {"ema": True, "ema_decay": 0.99, "accum_dtype": None},
        {"ema": True, "ema_decay": 0.999, "accum_dtype": "float32"},
        {"ema": True, "ema_decay": 1e-6, "accum_dtype": "float64", "auto_offload": False},
        {"device": "cpu"},
        {"device": "model"},
        {"auto_offload": True},
        {"ema": True, "device": "cpu", "auto_offload": True},
        {"ema": True, "device": "model", "auto_offload": False},
        {"ema": False, "device": "model"},
    ]
    invalid_payloads = [
        {"ema": True, "ema_decay": 0},
        {"ema": True, "ema_decay": 1},
        {"ema": True, "ema_decay": 0.99, "accum_dtype": "fp64"},
        {"ema": True, "ema_decay": 0.99, "accum_dtype": "double"},
        {"ema": True, "ema_decay": 0.99, "accum_dtype": "float16"},
        {"ema": True, "ema_decay": 0.99, "accum_dtype": True},
        {"ema": True, "ema_decay": 0.99, "decay": 0.99},
        {"device": None},
        {"device": True},
        {"device": "cuda"},
        {"device": "cuda:0"},
        {"device": "gpu"},
        {"device": "model", "auto_offload": True},
        {"ema": False, "device": "model", "auto_offload": True},
    ]

    for payload in valid_payloads:
        assert _validate_draft7_subset(payload, ema_schema) is True, payload
    for payload in invalid_payloads:
        assert _validate_draft7_subset(payload, ema_schema) is False, payload

    try:
        import jsonschema
    except ImportError:
        return

    validator = jsonschema.Draft7Validator(ema_schema)
    for payload in valid_payloads:
        assert validator.is_valid(payload), (payload, list(validator.iter_errors(payload)))
    for payload in invalid_payloads:
        assert not validator.is_valid(payload), payload


def test_prompt_ema_params_validates_open_interval_decay():
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_ema_params

    prompt_values = ["yes", "0", "1", "nan", "inf", "0.999", ""]
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=prompt_values) as mock_prompt,
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text") as mock_print,
    ):
        params = prompt_ema_params()

    assert params == {"ema": True, "ema_decay": 0.999, "auto_offload": False}
    assert mock_prompt.call_count == len(prompt_values)
    printed = " ".join(" ".join(str(a) for a in call.args) for call in mock_print.call_args_list)
    assert "(0, 1)" in printed
