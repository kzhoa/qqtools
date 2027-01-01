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


def _schemas_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "src/qqtools/plugins/qConfigGen/schemas"


def _load_runner_schema():
    with open(_schemas_dir() / "definitions/runner.json", "r") as f:
        return json.load(f)


def _load_optim_schema():
    with open(_schemas_dir() / "definitions/optim.json", "r") as f:
        return json.load(f)


def _load_qconfig_schema():
    with open(_schemas_dir() / "qConfigSchema.json", "r") as f:
        return json.load(f)


def _build_full_qconfig_validator():
    """Return a Draft-07 validator with local file-URI registry (or None if jsonschema/referencing absent)."""
    try:
        import jsonschema
        from referencing import Registry, Resource
        from referencing.jsonschema import DRAFT7
    except ImportError:
        return None

    schema_dir = _schemas_dir().resolve()
    resources = []
    for path in [schema_dir / "qConfigSchema.json", *(schema_dir / "definitions").glob("*.json")]:
        doc = json.loads(path.read_text(encoding="utf-8"))
        uri = path.as_uri()
        if path.name == "qConfigSchema.json":
            doc = {**doc, "$id": uri}
        resources.append((uri, Resource.from_contents(doc, default_specification=DRAFT7)))
    registry = Registry().with_resources(resources)
    root_doc = json.loads((schema_dir / "qConfigSchema.json").read_text(encoding="utf-8"))
    root_doc["$id"] = (schema_dir / "qConfigSchema.json").as_uri()
    return jsonschema.Draft7Validator(root_doc, registry=registry)


def _load_yaml_no_duplicate_keys(text: str):
    """Parse YAML strictly rejecting duplicate mapping keys at every nesting level."""

    class _StrictKeyLoader(yaml.SafeLoader):
        pass

    def _construct_mapping(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(f"Duplicate YAML mapping key detected: {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _StrictKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
    return yaml.load(text, Loader=_StrictKeyLoader)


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
    [
        (["yes", "", "", "", ""], False),
        (["yes", "", "cpu", "none", "no"], False),
        (["yes", "", "cpu", "none", "yes"], True),
    ],
)
def test_prompt_ema_params_configures_auto_offload(prompt_values, expected_auto_offload):
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_ema_params

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        params = prompt_ema_params()

    assert params["ema"] is True
    assert params["device"] == "cpu"
    assert params["accum_dtype"] is None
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
    assert step_branch["properties"]["max_steps"]["type"] == ["integer", "null"]
    assert step_branch["properties"]["max_steps"]["minimum"] == 1
    assert step_branch["properties"]["max_epochs"]["type"] == ["integer", "null"]
    assert {
        "required": ["max_steps"],
        "properties": {"max_steps": {"type": "integer", "minimum": 1}},
    } in step_branch["anyOf"]
    assert {
        "required": ["max_epochs"],
        "properties": {"max_epochs": {"type": "integer", "minimum": 1}},
    } in step_branch["anyOf"]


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
        "",  # run_mode (epoch)
        "",  # max_epochs
        "",  # eval_interval
        "",  # clip_grad
        "",  # accum_grad
        "",  # save_interval
        "",  # completion.eval
        "",  # completion.save
        "n",  # regular_latest_only
        "",  # customize checkpoint metric (no)
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop",
            return_value={"enabled": True, "target": "ema_val_metric", "mode": "max", "min_delta": 0.01, "patience": 5},
        ),
    ):
        params = prompt_runner_params()

    assert params["checkpoint"] == {
        "target": "ema_val_metric",
        "mode": "max",
        "min_delta": 0.01,
        "regular_latest_only": False,
    }


def test_prompt_runner_params_accepts_step_mode_secondary_max_epochs():
    from qqtools.plugins.qConfigGen.pts.runnerPt import prompt_runner_params

    prompt_values = [
        "step",  # run_mode
        "500",  # max_steps
        "7",  # max_epochs
        "",  # eval_interval
        "",  # clip_grad
        "",  # accum_grad
        "",  # save_interval
        "",  # completion.eval
        "",  # completion.save
        "y",  # regular_latest_only
        "",  # customize checkpoint metric (no)
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop", return_value={"enabled": False}),
    ):
        params = prompt_runner_params()

    assert params["run_mode"] == "step"
    assert params["max_steps"] == 500
    assert params["max_epochs"] == 7
    assert params["early_stop"] == {"enabled": False}
    assert "checkpoint" not in params


def test_prompt_runner_params_allows_inferred_step_mode_max_steps():
    from qqtools.plugins.qConfigGen.pts.runnerPt import RUN_MODE_DEFAULTS, prompt_runner_params

    prompt_values = [
        "step",  # run_mode
        "",  # max_steps
        "7",  # max_epochs
        "",  # eval_interval
        "",  # clip_grad
        "",  # accum_grad
        "",  # save_interval
        "",  # completion.eval
        "",  # completion.save
        "y",  # regular_latest_only
        "",  # customize checkpoint metric (no)
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop", return_value={"enabled": False}),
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


def test_prompt_loss_params_retries_unknown_loss():
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_loss_params

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=["unknown_loss", "rmse"]),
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

    from qqtools.plugins.qpipeline._loss_catalog import LEAF_LOSS_NAMES

    optim_schema = _load_optim_schema()

    # Preserve top-level scheduler/phases exclusion rule
    assert "not" in optim_schema and "allOf" in optim_schema["not"]
    # Unconditional structural assertions for compact conditional loss schema
    defs = optim_schema["definitions"]
    assert defs["loss_param_object"]["propertyNames"] == {"not": {"enum": ["reduction", "size_average", "reduce"]}}
    assert defs["dict_loss_head"]["oneOf"][1]["additionalProperties"] is False
    assert "weight" not in defs["dict_loss_head"]["oneOf"][1]["properties"]

    loss_prop = optim_schema["properties"]["loss"]
    assert loss_prop["oneOf"][0] == {"$ref": "#/definitions/loss_name_leaf"}
    assert loss_prop["oneOf"][1] == {
        "type": "object",
        "minProperties": 1,
        "additionalProperties": {"$ref": "#/definitions/dict_loss_head"},
    }

    all_of = optim_schema["allOf"]
    dict_cond = next(
        rule for rule in all_of if rule.get("if", {}).get("properties", {}).get("loss") == {"type": "object"}
    )
    leaf_pattern = defs["loss_name_leaf"]["pattern"]
    for leaf in LEAF_LOSS_NAMES:
        assert re.search(leaf_pattern, leaf) is not None
        assert re.search(leaf_pattern, leaf.upper()) is not None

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
        {**base_opt, "loss": {"force": {"name": "smooth_l1", "weight": 0.5}}},
        {**base_opt, "loss": {"energy": {"name": "mse", "params": {"delta": 1}}}},
        {**base_opt, "loss": {"energy": {"name": "huber", "params": {"delta": 0}}}},
        {**base_opt, "loss": {"cls": {"name": "ce", "params": {"label_smoothing": 2}}}},
        {**base_opt, "loss": {"cls": {"name": "FOCAL_LOSS", "params": {"alpha": 0}}}},
        {**base_opt, "loss": "msse"},
        {**base_opt, "loss": {"energy": "msse"}},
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
    single_rules = [
        rule
        for rule in optim_schema["allOf"]
        if isinstance(rule.get("if", {}).get("properties", {}).get("loss"), dict)
        and "pattern" in rule["if"]["properties"]["loss"]
    ]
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
        "",  # step_size
        "",  # gamma
        "no",  # warmup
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
        "",  # mode
        "",  # factor
        "",  # patience
        "",  # threshold
        "",  # threshold_mode
        "",  # cooldown
        "",  # min_lr
        "",  # eps
        "",  # target
        "no",  # warmup
    ]

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        result = prompt_lr_scheduler_params()

    assert result["scheduler"] == "plateau"
    assert result["scheduler_params"]["mode"] == "min"
    assert result["scheduler_params"]["threshold_mode"] == "rel"
    assert result["scheduler_params"]["cooldown"] == 0
    assert result["scheduler_params"]["eps"] == 1.0e-8
    assert result["scheduler_params"]["target"] == "val_metric"
    assert result["scheduler_params"]["step_on"] == "valid_end"


def test_runner_resume_mode_schema():
    mode = _load_runner_schema()["properties"]["resume_mode"]
    assert mode["type"] == "string"
    assert mode["enum"] == ["resume", "fork"]
    assert mode["default"] == "resume"


def test_early_stop_enabled_schema():
    definitions = _schemas_dir() / "definitions"
    schema = json.loads((definitions / "earlystopper.json").read_text())
    assert schema["properties"]["enabled"] == {"type": "boolean", "default": True}
    assert "required" not in schema
    assert schema["if"] == {"properties": {"enabled": {"const": False}}, "required": ["enabled"]}
    assert schema["then"] == {}
    assert schema["else"]["required"] == ["patience"]


def test_lr_scheduler_pt_retries_unknown_scheduler():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params

    prompt_values = [
        "yes",
        "unknown_sched",
        "step",
        "",  # step_size
        "",  # gamma
        "no",  # warmup
    ]
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=prompt_values),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text") as mock_print,
    ):
        result = prompt_lr_scheduler_params()

    assert result["scheduler"] == "step"
    printed = " ".join(" ".join(str(a) for a in call.args) for call in mock_print.call_args_list)
    assert "'unknown_sched' is not supported" in printed


def test_lr_scheduler_pt_supports_expr_and_declarative_curves():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import (
        LR_SCHEDULER_DEFAULTS,
        LR_SCHEDULER_PARAMS,
        SCHEDULER_DESCRIPTIONS,
        parse_scheduler_input,
        prompt_lr_scheduler_params,
    )

    assert LR_SCHEDULER_PARAMS["expr"] == ["expr", "T_max"]
    assert LR_SCHEDULER_DEFAULTS["expr"] == {"expr": "1 / sqrt(1 + 9 * u)"}
    assert "T_max" not in LR_SCHEDULER_DEFAULTS["cosine"]
    assert "Safe AST" in SCHEDULER_DESCRIPTIONS["expr"]
    for curve in ("constant", "linear", "one_minus_sqrt"):
        assert curve in LR_SCHEDULER_PARAMS
        assert curve in LR_SCHEDULER_DEFAULTS
        assert curve in SCHEDULER_DESCRIPTIONS
    assert parse_scheduler_input("1 - sqrt(u)", "1 / sqrt(1 + 9 * u)") == "1 - sqrt(u)"

    # Default values: T_max is omitted (defaults to remaining budget R), step_on is fixed to optimizer_step
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "expr", "", "", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        result = prompt_lr_scheduler_params()

    assert result == {
        "scheduler": "expr",
        "scheduler_params": {
            "expr": "1 / sqrt(1 + 9 * u)",
            "step_on": "optimizer_step",
        },
    }

    # Cosine omits T_max when blank
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "cosine", "", "", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        cos_res = prompt_lr_scheduler_params()

    assert cos_res == {
        "scheduler": "cosine",
        "scheduler_params": {
            "step_on": "optimizer_step",
            "eta_min": 0.0,
        },
    }

    # Constant, linear (end_factor skips eta_min), and one_minus_sqrt
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "constant", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        assert prompt_lr_scheduler_params() == {
            "scheduler": "constant",
            "scheduler_params": {"step_on": "optimizer_step"},
        }

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "linear", "0.1", "1.0", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        assert prompt_lr_scheduler_params() == {
            "scheduler": "linear",
            "scheduler_params": {"step_on": "optimizer_step", "start_factor": 0.1, "end_factor": 1.0},
        }

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "one_minus_sqrt", "0.0", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        assert prompt_lr_scheduler_params() == {
            "scheduler": "one_minus_sqrt",
            "scheduler_params": {"step_on": "optimizer_step", "eta_min": 0.0},
        }

    # Custom expression and explicit T_max (no step_on prompt)
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "expr", "1 - sqrt(u)", "25", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        custom = prompt_lr_scheduler_params()

    assert custom == {
        "scheduler": "expr",
        "scheduler_params": {
            "expr": "1 - sqrt(u)",
            "T_max": 25,
            "step_on": "optimizer_step",
        },
    }


def _validate_draft7_subset(value, schema: dict, *, root: dict | None = None) -> bool:
    """Single deterministic Draft-07 subset evaluator used when optional jsonschema is absent."""
    import math
    import re

    root = schema if root is None else root
    if "$ref" in schema:
        ref = schema["$ref"]
        if ref.startswith("#/definitions/"):
            target_name = ref.split("/", 2)[-1]
            return _validate_draft7_subset(value, root["definitions"][target_name], root=root)
        raise ValueError(f"Unsupported $ref in subset validator: {ref}")

    expected_type = schema.get("type")
    if isinstance(expected_type, list):
        if not any(_validate_draft7_subset(value, {**schema, "type": t}, root=root) for t in expected_type):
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
    if value is not None:
        if "minimum" in schema and (not is_num or value < schema["minimum"]):
            return False
        if "exclusiveMinimum" in schema and (not is_num or value <= schema["exclusiveMinimum"]):
            return False
        if "maximum" in schema and (not is_num or value > schema["maximum"]):
            return False
        if "exclusiveMaximum" in schema and (not is_num or value >= schema["exclusiveMaximum"]):
            return False
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            return False
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return False
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            return False
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return False
        if "items" in schema:
            if not all(_validate_draft7_subset(item, schema["items"], root=root) for item in value):
                return False
    if isinstance(value, dict):
        if any(key not in value for key in schema.get("required", ())):
            return False
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False and set(value) - set(props):
            return False
        for k, v in value.items():
            if k in props and not _validate_draft7_subset(v, props[k], root=root):
                return False
    if "oneOf" in schema and sum(_validate_draft7_subset(value, sub, root=root) for sub in schema["oneOf"]) != 1:
        return False
    if "anyOf" in schema and not any(_validate_draft7_subset(value, sub, root=root) for sub in schema["anyOf"]):
        return False
    if "if" in schema and _validate_draft7_subset(value, schema["if"], root=root):
        if "then" in schema and not _validate_draft7_subset(value, schema["then"], root=root):
            return False
    return True


def test_scheduler_json_supports_safe_expr_lr():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params

    definitions = _schemas_dir() / "definitions"
    schema = json.loads((definitions / "scheduler.json").read_text())
    expr_branch = schema["definitions"]["expr"]

    assert expr_branch["required"] == ["expr"]
    assert expr_branch["additionalProperties"] is False
    assert expr_branch["description"] == "Expression LR scheduler parameters"
    assert expr_branch["properties"]["expr"]["type"] == "string"
    assert expr_branch["properties"]["expr"]["minLength"] == 1
    assert expr_branch["properties"]["expr"]["maxLength"] == 128
    assert expr_branch["properties"]["expr"]["pattern"] == r"\S"
    assert expr_branch["properties"]["expr"]["default"] == "1 / sqrt(1 + 9 * u)"
    assert expr_branch["properties"]["step_on"] == {"$ref": "#/definitions/step_on_non_plateau"}
    assert "if" not in expr_branch
    assert {"type": "null"} in expr_branch["properties"]["T_max"]["oneOf"]
    assert {"type": "integer", "minimum": 1} in expr_branch["properties"]["T_max"]["oneOf"]

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["yes", "expr", "", "", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        default_payload = prompt_lr_scheduler_params()["scheduler_params"]

    valid_payloads = [
        default_payload,
        {"expr": "1 - sqrt(u)"},
        {"expr": "1 - sqrt(u)", "T_max": None},
        {"expr": "1 - sqrt(u)", "T_max": 25},
        {"expr": "1 - sqrt(u)", "T_max": "2epoch"},
        {"expr": "1 - sqrt(u)", "T_max": "0.5epoch", "step_on": "optimizer_step"},
    ]
    invalid_payloads = [
        {"expr": "1 - sqrt(u)", "T_max": "01epoch", "step_on": None},
        {"expr": "1 - sqrt(u)", "step_on": "valid_end"},
        {"expr": "1 - sqrt(u)", "T_max": 25, "step_on": "valid_end"},
        {"expr": "1 - sqrt(u)", "T_max": "2epoch", "step_on": "valid_end"},
        {"expr": "1 - sqrt(u)", "T_max": "0.5EPOCH", "step_on": "optimizer_step"},
        {"expr": "1 - sqrt(u)", "T_max": "0epoch"},
        {"expr": "1 - sqrt(u)", "T_max": 0},
        {"expr": "   ", "T_max": 10},
        {"expr": "1 - sqrt(u)", "T_max": 10, "step_on": "batch_end"},
        {"expr": "1 - sqrt(u)", "T_max": 10, "extra": 1},
    ]

    for payload in valid_payloads:
        assert _validate_draft7_subset(payload, expr_branch, root=schema) is True, payload
    for payload in invalid_payloads:
        assert _validate_draft7_subset(payload, expr_branch, root=schema) is False, payload

    try:
        import jsonschema
    except ImportError:
        return

    expr_root = {**expr_branch, "definitions": schema["definitions"]}
    validator = jsonschema.Draft7Validator(expr_root)
    for payload in valid_payloads:
        assert validator.is_valid(payload), (payload, list(validator.iter_errors(payload)))
    for payload in invalid_payloads:
        assert not validator.is_valid(payload), payload


def test_scheduler_and_warmup_schemas_align_with_runtime_defaults():
    definitions = _schemas_dir() / "definitions"
    sched_schema = json.loads((definitions / "scheduler.json").read_text())
    warmup_schema = json.loads((definitions / "warmup.json").read_text())

    # Plateau schema aligns with PlateauSpec
    plateau_branch = sched_schema["definitions"]["plateau"]
    assert plateau_branch["properties"]["min_lr"]["default"] == 0
    assert plateau_branch["properties"]["factor"]["exclusiveMinimum"] == 0
    assert plateau_branch["properties"]["factor"]["exclusiveMaximum"] == 1
    assert plateau_branch["properties"]["patience"]["minimum"] == 0
    assert plateau_branch["properties"]["threshold_mode"]["enum"] == ["rel", "abs"]
    assert plateau_branch["properties"]["cooldown"]["minimum"] == 0
    assert plateau_branch["properties"]["eps"]["minimum"] == 0

    # Declarative definitions exist and forbid step_on: valid_end
    for name in ("constant", "linear", "one_minus_sqrt", "step", "multi_step", "cosine", "expr"):
        branch = sched_schema["definitions"][name]
        assert "if" not in branch
    assert sched_schema["definitions"]["step_on_non_plateau"]["enum"] == ["optimizer_step", None]
    assert "required" not in sched_schema["definitions"]["cosine"]
    assert "required" not in sched_schema["definitions"]["constant"]
    assert "required" not in sched_schema["definitions"]["linear"]
    assert "required" not in sched_schema["definitions"]["one_minus_sqrt"]

    # Valid scheduler payloads: omitted gamma, explicit/null step_on, epoch-suffixes, empty plateau/cosine/constant
    valid_scheds = [
        {},
        {"step_size": 30},
        {"step_size": "2epoch"},
        {"step_size": 30, "step_on": "optimizer_step"},
        {"step_size": 30, "gamma": 0.5, "step_on": None},
        {"milestones": [10, 20]},
        {"milestones": [10, "2epoch"], "step_on": "optimizer_step"},
        {"T_max": None, "eta_min": 0.0},
        {"T_max": 100, "step_on": "optimizer_step"},
        {"T_max": "5epoch", "step_on": None},
        {"start_factor": 0.1, "end_factor": 1.0},
        {"start_factor": 1.0, "eta_min": 0.0},
        {"eta_min": 0.0, "step_on": "optimizer_step"},
        {
            "mode": "min",
            "factor": 0.1,
            "patience": 0,
            "threshold_mode": "abs",
            "cooldown": 2,
            "eps": 1e-8,
            "target": "val_metric",
            "step_on": "valid_end",
        },
    ]
    for payload in valid_scheds:
        assert _validate_draft7_subset(payload, sched_schema) is True, payload

    invalid_scheds = [
        {"mode": "min", "factor": 0.1, "patience": 5, "step_on": "optimizer_step"},
        {"mode": "min", "factor": 1.0, "patience": 5},
        {"mode": "min", "factor": 0.0, "patience": 5},
        {"target": "val_loss"},
        {"step_size": "2epoch", "step_on": "valid_end"},
        {"step_size": 30, "step_on": "valid_end"},
        {"T_max": "5epoch", "step_on": "valid_end"},
        {"milestones": [10, "2epoch"], "step_on": "valid_end"},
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
    # Draft-07 linear mutual exclusion check
    linear_validator = jsonschema.Draft7Validator(
        {**sched_schema["definitions"]["linear"], "definitions": sched_schema["definitions"]}
    )
    assert not linear_validator.is_valid({"start_factor": 1.0, "end_factor": 0.1, "eta_min": 0.0})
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
                "",  # step_size
                "",  # gamma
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
            side_effect=["yes", "step", "", "", "yes", "0", "0", "0.0"],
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

    prompt_values = ["yes", "0", "1", "nan", "inf", "0.999", "", "", ""]
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=prompt_values) as mock_prompt,
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text") as mock_print,
    ):
        params = prompt_ema_params()

    assert params == {
        "ema": True,
        "ema_decay": 0.999,
        "device": "cpu",
        "accum_dtype": None,
        "auto_offload": False,
    }
    assert mock_prompt.call_count == len(prompt_values)
    printed = " ".join(" ".join(str(a) for a in call.args) for call in mock_print.call_args_list)
    assert "(0, 1)" in printed


def test_score_target_enum_matches_runtime_across_schemas_and_validators():
    from qqtools.plugins.qConfigGen.pts._validators import SCORE_TARGET_CHOICES
    from qqtools.plugins.qpipeline.runner.runner_utils.evaluation import ScoreTarget

    expected = [target.value for target in ScoreTarget]
    assert list(SCORE_TARGET_CHOICES) == expected

    earlystop_schema = json.loads((_schemas_dir() / "definitions/earlystopper.json").read_text())
    runner_schema = _load_runner_schema()
    scheduler_schema = json.loads((_schemas_dir() / "definitions/scheduler.json").read_text())

    assert earlystop_schema["properties"]["target"]["type"] == "string"
    assert earlystop_schema["properties"]["target"]["enum"] == expected
    assert runner_schema["properties"]["checkpoint"]["properties"]["target"]["enum"] == expected
    assert scheduler_schema["definitions"]["plateau"]["properties"]["target"]["enum"] == [*expected, None]


def test_qconfig_schema_structural_invariants():
    root_schema = _load_qconfig_schema()
    assert set(root_schema["required"]) == {"seed", "log_dir", "task", "optim", "runner"}
    assert root_schema["properties"]["print_freq"]["minimum"] == 1
    assert root_schema["properties"]["render_type"]["enum"] == ["auto", "plain", "tqdm", "rich"]
    assert "use_warmup" not in _load_optim_schema()["properties"]


def test_full_qconfig_schema_draft7_matrix():
    validator = _build_full_qconfig_validator()
    assert validator is not None, "jsonschema and referencing are required for Draft-07 schema validation"

    base = {
        "seed": 42,
        "log_dir": "./logs/exp",
        "print_freq": 10,
        "render_type": "auto",
        "task": {"dataset": "qm9", "dataloader": {"batch_size": 32}},
        "optim": {"loss": "mse", "optimizer": "adamw", "optimizer_params": {"lr": 1e-3}},
        "runner": {"run_mode": "epoch", "max_epochs": 10, "early_stop": {"patience": 5}},
    }

    valid_docs = [
        base,
        {**base, "ckp_file": None, "init_file": None, "model": None},
        {
            **base,
            "task": {"dataset": "qm9", "target": "homo", "dataloader": {"batch_size": 32, "eval_batch_size": None}},
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": None,
                "scheduler_params": None,
                "warmup_params": None,
                "ema_params": None,
            },
        },
        {**base, "optim": {**base["optim"], "scheduler": None, "scheduler_params": {"step_on": "optimizer_step"}}},
        {**base, "optim": {**base["optim"], "scheduler": "", "scheduler_params": {"step_on": "optimizer_step"}}},
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": None,
                "scheduler_params": {"step_on": "optimizer_step"},
                "phases": {"hold": {"scheduler": "constant"}},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": None,
                "phases": {
                    "a": {"scheduler": "constant", "optimizer_params": None, "scheduler_params": None},
                    "b": {"scheduler": "linear", "scheduler_params": None},
                    "c": {"scheduler": "cosine", "scheduler_params": None},
                    "d": {"scheduler": "one_minus_sqrt", "scheduler_params": None},
                },
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "optimizer": "sgd",
                "optimizer_params": {"lr": 1e-2, "momentum": 0.9},
                "phases": {"a": {"scheduler": "constant", "optimizer_params": {"nesterov": True}}},
            },
        },
        {**base, "optim": {**base["optim"], "scheduler": "constant"}},
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": "linear",
                "scheduler_params": {"start_factor": 0.1, "end_factor": 1.0},
            },
        },
        {**base, "optim": {**base["optim"], "scheduler": "one_minus_sqrt", "scheduler_params": {"eta_min": 0.0}}},
        {**base, "optim": {**base["optim"], "scheduler": "cosine"}},
        {**base, "optim": {**base["optim"], "scheduler": "cosine", "scheduler_params": None}},
        {**base, "optim": {**base["optim"], "scheduler": "step"}},
        {**base, "optim": {**base["optim"], "scheduler": "step", "scheduler_params": {}}},
        {**base, "optim": {**base["optim"], "scheduler": "step", "scheduler_params": {"step_size": "2epoch"}}},
        {
            **base,
            "optim": {**base["optim"], "scheduler": "cosine", "scheduler_params": {"T_max": "5epoch", "step_on": None}},
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": "multi_step",
                "scheduler_params": {"milestones": [10, "1epoch", "2.5epoch"]},
            },
        },
        {**base, "optim": {**base["optim"], "optimizer": "rmsprop", "phases": {"hold": {"scheduler": "constant"}}}},
        {**base, "optim": {**base["optim"], "optimizer": "rmsprop", "scheduler": "warmup(10) -> cosine(10)"}},
        {
            **base,
            "optim": {
                **base["optim"],
                "phases": {
                    "s1": {"scheduler": "step", "scheduler_params": {"step_size": 10, "gamma": 0.5}},
                    "s2": {"scheduler": "multi_step", "scheduler_params": {"milestones": [10, "1epoch"], "gamma": 0.2}},
                    "s3": {
                        "scheduler": "constant",
                        "optimizer": "rmsprop",
                        "optimizer_params": {"lr": 1e-3, "alpha": 0.99, "centered": True},
                    },
                },
            },
        },
        {**base, "optim": {**base["optim"], "scheduler": "plateau"}},
        {**base, "optim": {**base["optim"], "scheduler": "plateau", "scheduler_params": None}},
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": "plateau",
                "scheduler_params": {"target": "ema_val_metric", "factor": 0.5},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "optimizer": "sgd",
                "optimizer_params": {"lr": 1e-2, "momentum": 0.9, "dampening": 0.0, "nesterov": True},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "optimizer": "rmsprop",
                "optimizer_params": {"lr": 1e-3, "alpha": 0.99, "momentum": 0.0},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": None,
                "phases": {"hold": {"scheduler": "constant", "optimizer_params": None, "scheduler_params": None}},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "ema_params": {"ema": True, "device": "model", "accum_dtype": "float64", "auto_offload": False},
                "phases": {"hold": {"scheduler": "constant", "ema_decay": 0.995}},
            },
        },
        {
            **base,
            "optim": {**base["optim"], "loss": {"loss1": "mae", "loss2": {"name": "huber", "params": {"delta": 0.1}}}},
        },
        {
            **base,
            "runner": {
                "run_mode": "step",
                "max_steps": None,
                "max_epochs": 10,
                "eval_interval": "0.5epoch",
                "save_interval": "1epoch",
                "early_stop": {"enabled": False},
                "checkpoint": None,
            },
        },
        {
            **base,
            "runner": {
                "run_mode": "step",
                "max_steps": 500,
                "max_epochs": None,
                "early_stop": {"enabled": True, "patience": 3},
            },
        },
        {**base, "ckp_file": "./parent/ckp.pt", "runner": {**base["runner"], "resume_mode": "fork"}},
    ]

    invalid_docs = [
        {k: v for k, v in base.items() if k != "task"},
        {**base, "task": {"dataloader": {"batch_size": 32}}},
        {**base, "task": {"dataset": "", "dataloader": {"batch_size": 32}}},
        {**base, "print_freq": 0},
        {**base, "render_type": "fancy"},
        {**base, "ckp_file": ""},
        {**base, "runner": {**base["runner"], "resume_mode": "fork"}},
        {**base, "ckp_file": None, "runner": {**base["runner"], "resume_mode": "fork"}},
        {**base, "optim": {**base["optim"], "use_warmup": True}},
        {**base, "optim": {**base["optim"], "loss": "msse"}},
        {**base, "optim": {**base["optim"], "loss": {"loss1": "msse"}}},
        {**base, "optim": {**base["optim"], "scheduler": "multi_step", "scheduler_params": None}},
        {**base, "optim": {**base["optim"], "scheduler": "expr", "scheduler_params": {"T_max": 100}}},
        {**base, "optim": {**base["optim"], "scheduler": "plateau", "scheduler_params": {"step_size": 10}}},
        {**base, "optim": {**base["optim"], "scheduler": "plateau", "scheduler_params": {"factor": 1.0}}},
        {**base, "optim": {**base["optim"], "scheduler": "plateau", "scheduler_params": {"target": "val_loss"}}},
        {**base, "optim": {**base["optim"], "optimizer": "adamw", "optimizer_params": {"lr": 1e-3, "momentum": 0.9}}},
        {
            **base,
            "optim": {**base["optim"], "optimizer": "sgd", "optimizer_params": {"lr": 1e-2, "betas": [0.9, 0.999]}},
        },
        {
            **base,
            "optim": {**base["optim"], "optimizer": "rmsprop", "optimizer_params": {"lr": 1e-3, "nesterov": True}},
        },
        {
            **base,
            "optim": {**base["optim"], "scheduler": "cosine", "scheduler_params": {"step_on": "valid_end"}},
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": "step",
                "scheduler_params": {"step_size": 10, "step_on": "valid_end"},
            },
        },
        {
            **base,
            "optim": {**base["optim"], "scheduler": "linear", "scheduler_params": {"end_factor": 0.1, "eta_min": 0.0}},
        },
        {
            **base,
            "optim": {**base["optim"], "phases": {"s1": {"scheduler": "multi_step", "scheduler_params": {}}}},
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "phases": {"s1": {"scheduler": "step", "scheduler_params": {"step_size": 10, "gamma": 0}}},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "phases": {
                    "s1": {"scheduler": "constant", "optimizer": "rmsprop", "optimizer_params": {"betas": [0.9, 0.999]}}
                },
            },
        },
        {**base, "optim": {**base["optim"], "phases": {"hold": {"scheduler": "constant", "ema_decay": 0.99}}}},
        {
            **base,
            "optim": {
                **base["optim"],
                "ema_params": {"ema": False},
                "phases": {"hold": {"scheduler": "constant", "ema_decay": 0.99}},
            },
        },
        {**base, "optim": {**base["optim"], "ema_params": {"ema": True, "device": "model", "auto_offload": True}}},
        {**base, "seed": 4294967296},
        {**base, "optim": {**base["optim"], "scheduler": None, "scheduler_params": {"target": "val_loss"}}},
        {
            **base,
            "optim": {
                **base["optim"],
                "phases": {"a": {"scheduler": "constant", "optimizer": "adam", "optimizer_params": {"momentum": 0.9}}},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "phases": {
                    "a": {"scheduler": "constant", "optimizer": "sgd", "optimizer_params": {"betas": [0.9, 0.999]}}
                },
            },
        },
        {**base, "optim": {**base["optim"], "optimizer": "sgd", "optimizer_params": {"lr": 1e-2, "nesterov": True}}},
        {
            **base,
            "optim": {
                **base["optim"],
                "optimizer": "sgd",
                "optimizer_params": {"lr": 1e-2, "momentum": 0.0, "nesterov": True},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "optimizer": "sgd",
                "optimizer_params": {"lr": 1e-2, "momentum": 0.9, "dampening": 0.1, "nesterov": True},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "optimizer": "sgd",
                "optimizer_params": {"lr": 1e-2, "momentum": 0.9},
                "phases": {"a": {"scheduler": "constant", "optimizer_params": {"momentum": 0.0, "nesterov": True}}},
            },
        },
        {
            **base,
            "optim": {
                **base["optim"],
                "optimizer": "sgd",
                "optimizer_params": {"lr": 1e-2, "momentum": 0.9},
                "phases": {"a": {"scheduler": "constant", "optimizer_params": {"dampening": 0.1, "nesterov": True}}},
            },
        },
        {**base, "optim": {**base["optim"], "phases": {"a": {"scheduler": "expr", "scheduler_params": None}}}},
        {
            **base,
            "optim": {
                **base["optim"],
                "phases": {"a": {"scheduler": "linear", "scheduler_params": {"end_factor": 0.1, "eta_min": 0.0}}},
            },
        },
        {**base, "runner": {**base["runner"], "early_stop": {"target": None, "patience": 5}}},
        {**base, "runner": {**base["runner"], "early_stop": {"target": "val_loss", "patience": 5}}},
        {**base, "runner": {**base["runner"], "checkpoint": {"target": "val_auc"}}},
        {**base, "runner": {**base["runner"], "eval_interval": "0.5epoch"}},
        {**base, "runner": {**base["runner"], "save_interval": "1epoch"}},
        {
            **base,
            "runner": {"run_mode": "step", "max_steps": None, "max_epochs": None, "early_stop": {"enabled": False}},
        },
    ]

    for doc in valid_docs:
        assert validator.is_valid(doc), (doc, list(validator.iter_errors(doc)))
    for doc in invalid_docs:
        assert not validator.is_valid(doc), doc


def test_prompt_early_stop_emits_explicit_disabled_and_validates_score_targets():
    from qqtools.plugins.qConfigGen.pts.earlystopPt import prompt_early_stop

    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.earlystopPt.prompt", side_effect=["no"]),
        mock.patch("qqtools.plugins.qConfigGen.pts.earlystopPt.print_formatted_text"),
    ):
        assert prompt_early_stop() == {"enabled": False}

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.earlystopPt.prompt",
            side_effect=[
                "yes",
                "val_loss",
                "ema_val_metric",
                "max",
                "0",
                "8",
                "-1",
                "0.01",
                "nan",
                "0.1",
                "0.05",
                "0.9",
            ],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.earlystopPt.print_formatted_text"),
    ):
        enabled = prompt_early_stop()

    assert enabled == {
        "enabled": True,
        "target": "ema_val_metric",
        "mode": "max",
        "patience": 8,
        "min_delta": 0.01,
        "lower_bound": 0.1,
        "upper_bound": 0.9,
    }


def test_prompt_ema_device_model_disables_auto_offload_and_supports_accum_dtype():
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_ema_params

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.optimizerPt.prompt",
            side_effect=["yes", "0.995", "gpu", "model", "fp64", "float64"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        params = prompt_ema_params()

    assert params == {
        "ema": True,
        "ema_decay": 0.995,
        "device": "model",
        "accum_dtype": "float64",
        "auto_offload": False,
    }


def test_prompt_optimizer_validates_betas_and_sgd_nesterov_rules():
    from qqtools.plugins.qConfigGen.pts.optimizerPt import prompt_optimizer_params

    # AdamW rejects 3-element betas and beta >= 1, accepts valid list[float] and explicit 'y' bool
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.optimizerPt.prompt",
            side_effect=["adamw", "nan", "1e-3", "-1", "0", "0.9, 1.0", "0.9, 0.98, 0.99", "0.9, 0.98", "", "y"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        adamw = prompt_optimizer_params()

    assert adamw == {
        "optimizer": "adamw",
        "optimizer_params": {
            "lr": 1e-3,
            "weight_decay": 0.0,
            "betas": [0.9, 0.98],
            "eps": 1e-8,
            "amsgrad": True,
        },
    }

    # SGD rejects nesterov=True when dampening > 0, accepts False
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.optimizerPt.prompt",
            side_effect=["sgd", "0.01", "0.9", "0.1", "0.0", "yes", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text"),
    ):
        sgd = prompt_optimizer_params()

    assert sgd == {
        "optimizer": "sgd",
        "optimizer_params": {
            "lr": 0.01,
            "momentum": 0.9,
            "dampening": 0.1,
            "weight_decay": 0.0,
            "nesterov": False,
        },
    }


def test_prompt_lr_scheduler_multistep_ints_epoch_suffix_and_phased_rmsprop_allowed():
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params
    from qqtools.plugins.qConfigGen.templates import TEMPLATE_OPTIM_PHASES

    # Multi-step milestones parse as ints and epoch-suffix strings (never floats), and warmup accepts epoch suffix
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=[
                "standard",
                "multi_step",
                "30, 2epoch, 90",
                "0.2",
                "yes",
                "0.1epoch",
                "0",
                "0.05",
            ],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        ms = prompt_lr_scheduler_params()

    assert ms == {
        "scheduler": "multi_step",
        "scheduler_params": {
            "step_on": "optimizer_step",
            "milestones": [30, "2epoch", 90],
            "gamma": 0.2,
        },
        "warmup_params": {
            "warmup_steps": "0.1epoch",
            "warmup_factor": 0.05,
        },
    }
    assert type(ms["scheduler_params"]["milestones"][0]) is int

    # Phased mode now supports rmsprop as well as adamw
    templates_rmsprop: list[str] = []
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=["phased"]),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        assert prompt_lr_scheduler_params(optimizer="rmsprop", templates_out=templates_rmsprop) == {}
    assert templates_rmsprop == [TEMPLATE_OPTIM_PHASES]

    templates_adamw: list[str] = []
    with (
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=["phased"]),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text"),
    ):
        assert prompt_lr_scheduler_params(optimizer="adamw", templates_out=templates_adamw) == {}
    assert templates_adamw == [TEMPLATE_OPTIM_PHASES]


def test_prompt_runner_fork_validation_and_epoch_suffix_intervals(tmp_path):
    from qqtools.plugins.qConfigGen.pts.runnerPt import prompt_runner_params

    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    ckp = parent_dir / "ckp.pt"
    ckp.write_text("stub", encoding="utf-8")
    child_dir = tmp_path / "child"

    # Same log_dir rejects fork, falls back to resume
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.runnerPt.prompt",
            side_effect=[
                "fork",  # rejected: same dir
                "resume",
                "epoch",
                "10",
                "0.5epoch",  # rejected in epoch mode
                "2",
                "0.01",  # rejected: clip_grad < 0.1
                "1.0",
                "",  # accum_grad
                "",  # save_interval
                "",  # completion.eval
                "",  # completion.save
                "y",  # regular_latest_only
                "n",  # customize checkpoint
            ],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop", return_value={"enabled": False}),
    ):
        resumed = prompt_runner_params(ckp_file=str(ckp), log_dir=str(parent_dir))

    assert "resume_mode" not in resumed
    assert resumed["eval_interval"] == 2
    assert resumed["clip_grad"] == 1.0

    # Distinct child dir accepts fork and step-mode epoch-suffix intervals
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.runnerPt.prompt",
            side_effect=[
                "fork",
                "step",
                "1000",
                "",  # max_epochs
                "0.5epoch",  # eval_interval
                "",  # clip_grad
                "2",  # accum_grad
                "1epoch",  # save_interval
                "y",  # completion.eval
                "y",  # completion.save
                "y",  # regular_latest_only
                "y",  # customize checkpoint
                "ema_val_metric",
                "min",
                "0.001",
            ],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text"),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt_early_stop", return_value={"enabled": False}),
    ):
        forked = prompt_runner_params(ckp_file=str(ckp), log_dir=str(child_dir))

    assert forked["resume_mode"] == "fork"
    assert forked["eval_interval"] == "0.5epoch"
    assert forked["save_interval"] == "1epoch"
    assert forked["checkpoint"] == {
        "target": "ema_val_metric",
        "mode": "min",
        "min_delta": 0.001,
        "regular_latest_only": True,
    }


def test_prompt_global_and_task_validation_and_clean_defaults(tmp_path):
    from qqtools.plugins.qConfigGen.pts.globalPt import prompt_global_params
    from qqtools.plugins.qConfigGen.pts.taskPt import prompt_task_params

    ckp = tmp_path / "model.pt"
    ckp.write_text("stub", encoding="utf-8")

    # Negative seed, overflow uint32 seed, coercible log_dir, and zero print_freq rejected; init_file skipped when ckp_file is set
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.globalPt.prompt",
            side_effect=["-1", "4294967296", "7", "2025e2", "none", "", "0", "20", str(ckp), "rich"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.globalPt.print_formatted_text"),
    ):
        global_cfg = prompt_global_params()

    assert global_cfg == {
        "seed": 7,
        "log_dir": "./logs/experiment",
        "print_freq": 20,
        "ckp_file": str(ckp),
        "render_type": "rich",
    }
    assert "init_file" not in global_cfg

    # Dataset rejects 'none' and scientific notation; target rejects '1e-3'
    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.taskPt.prompt",
            side_effect=["none", "1e-3", "", "1e-3", "energy", "", "", "", ""],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.taskPt.print_formatted_text"),
    ):
        task_cfg = prompt_task_params()

    assert task_cfg == {
        "dataset": "custom",
        "target": "energy",
        "dataloader": {"batch_size": 32, "num_workers": 4, "pin_memory": True},
    }
    assert "node_aligned_output_keys" not in task_cfg


def test_dump_yaml_with_gaps_comments_and_edge_cases(tmp_path):
    from qqtools.plugins.qConfigGen.main import dump_yaml_with_gaps
    from qqtools.plugins.qConfigGen.templates import (
        HEADER_BASE_COMMENT,
        TASK_NODE_ALIGNED_COMMENT,
        TEMPLATE_OPTIM_MULTI_HEAD_LOSS,
        TEMPLATE_OPTIM_PHASES,
        build_section_comments,
    )

    cfg = {
        "seed": 42,
        "log_dir": "./logs",
        "task": {"dataset": "qm9", "dataloader": {"batch_size": 16}},
        "optim": {"loss": {"loss1": "mae", "loss2": "mse"}, "optimizer": "adamw", "optimizer_params": {"lr": 1e-3}},
        "runner": {"run_mode": "epoch", "max_epochs": 10, "early_stop": {"enabled": False}},
    }
    out = tmp_path / "out.yaml"
    section_comments = build_section_comments([TEMPLATE_OPTIM_PHASES, TEMPLATE_OPTIM_MULTI_HEAD_LOSS])
    dump_yaml_with_gaps(
        cfg,
        str(out),
        order=["seed", "log_dir", "runner", "task", "optim"],
        gap_lines=0,
        header_comment=HEADER_BASE_COMMENT,
        section_comments=section_comments,
    )

    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Optional config inheritance:")
    assert "# $BASE: ./base.yaml\n" in text
    assert TASK_NODE_ALIGNED_COMMENT in text
    assert "--- Multi-Head Loss Guidance ---" in text
    assert "--- Phased Optimization Standard Examples" in text
    assert text.endswith("\n") and not text.endswith("\n\n")
    # Custom order puts runner before task before optim
    assert text.index("runner:") < text.index("task:") < text.index("optim:")
    parsed = _load_yaml_no_duplicate_keys(text)
    assert parsed == cfg

    # Partial or empty order preserves unspecified sections and deduplicates repeated keys
    partial_out = tmp_path / "partial_order.yaml"
    dump_yaml_with_gaps(cfg, str(partial_out), order=["seed", "seed", "log_dir"], gap_lines=1)
    assert _load_yaml_no_duplicate_keys(partial_out.read_text(encoding="utf-8")) == cfg

    empty_out = tmp_path / "empty_order.yaml"
    dump_yaml_with_gaps(cfg, str(empty_out), order=[], gap_lines=1)
    assert _load_yaml_no_duplicate_keys(empty_out.read_text(encoding="utf-8")) == cfg

    # Nonstandard section comment is preserved with default order=None as well as explicit order
    nonstandard_out = tmp_path / "nonstandard_comment.yaml"
    dump_yaml_with_gaps(cfg, str(nonstandard_out), order=None, section_comments={"seed": "# custom seed note"})
    nonstandard_text = nonstandard_out.read_text(encoding="utf-8")
    assert "# custom seed note" in nonstandard_text
    assert _load_yaml_no_duplicate_keys(nonstandard_text) == cfg


def test_prompt_lr_scheduler_expr_rejects_bare_numeric_and_roundtrips_with_load_yaml(tmp_path):
    import torch

    import qqtools as qt
    from qqtools.plugins.qConfigGen.main import dump_yaml_with_gaps
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import prompt_lr_scheduler_params
    from qqtools.plugins.qpipeline.entry_utils.scheduler import prepare_scheduler

    with (
        mock.patch(
            "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
            side_effect=["standard", "expr", "1e-3", "none", "(1e-3)", "20", "no"],
        ),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text") as mock_print,
    ):
        sched_cfg = prompt_lr_scheduler_params()

    assert sched_cfg["scheduler_params"]["expr"] == "(1e-3)"
    printed = " ".join(" ".join(str(a) for a in call.args) for call in mock_print.call_args_list)
    assert "(1e-3)" in printed

    yaml_path = tmp_path / "expr_const.yaml"
    dump_yaml_with_gaps(
        {"optim": {**sched_cfg, "loss": "mse", "optimizer": "adamw", "optimizer_params": {"lr": 1e-3}}},
        str(yaml_path),
    )
    loaded = qt.qDict(qt.load_yaml(str(yaml_path)))
    assert isinstance(loaded.optim.scheduler_params.expr, str)
    param = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([param], lr=1e-3)
    built = prepare_scheduler(loaded, opt, total_steps=20)
    assert built.plan.phases[0].curve == "expr"
    assert built.get_last_lr() == pytest.approx([1e-6])


def _uncomment_template_option(yaml_text: str, start_marker: str, end_marker: str | None) -> str:
    """Strip exactly one '# ' prefix from YAML lines inside a named template option block."""
    lines = yaml_text.splitlines()
    out: list[str] = []
    in_block = False
    for line in lines:
        if start_marker in line:
            in_block = True
            out.append(line)
            continue
        if in_block and end_marker is not None and end_marker in line:
            in_block = False
            out.append(line)
            continue
        if in_block:
            stripped = line.lstrip()
            # Preserve prose/double-comment lines ('  #', '  # ...' prose, '  ## ...')
            if stripped == "#" or stripped.startswith("##") or stripped.startswith("# Omit "):
                out.append(line)
                continue
            if line.startswith("  # "):
                out.append("  " + line[4:])
                continue
            in_block = False
        out.append(line)
    return "\n".join(out) + "\n"


def _run_wizard_with_inputs(inputs: list[str], output_path: Path) -> int:
    """Run qConfigGen.main end-to-end, mocking only interactive prompt/UI calls."""
    from contextlib import ExitStack

    from qqtools.plugins.qConfigGen.main import main

    input_iter = iter(inputs)

    def _consume_prompt(*_args, **_kwargs):
        return next(input_iter)

    prompt_targets = (
        "qqtools.plugins.qConfigGen.pts.globalPt.prompt",
        "qqtools.plugins.qConfigGen.pts.taskPt.prompt",
        "qqtools.plugins.qConfigGen.pts.optimizerPt.prompt",
        "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt",
        "qqtools.plugins.qConfigGen.pts.modelPt.prompt",
        "qqtools.plugins.qConfigGen.pts.runnerPt.prompt",
        "qqtools.plugins.qConfigGen.pts.earlystopPt.prompt",
    )
    print_targets = (
        "qqtools.plugins.qConfigGen.main.print_formatted_text",
        "qqtools.plugins.qConfigGen.pts.globalPt.print_formatted_text",
        "qqtools.plugins.qConfigGen.pts.taskPt.print_formatted_text",
        "qqtools.plugins.qConfigGen.pts.optimizerPt.print_formatted_text",
        "qqtools.plugins.qConfigGen.pts.lrSchedulerPt.print_formatted_text",
        "qqtools.plugins.qConfigGen.pts.modelPt.print_formatted_text",
        "qqtools.plugins.qConfigGen.pts.runnerPt.print_formatted_text",
        "qqtools.plugins.qConfigGen.pts.earlystopPt.print_formatted_text",
    )

    with ExitStack() as stack:
        for target in prompt_targets:
            stack.enter_context(mock.patch(target, side_effect=_consume_prompt))
        for target in print_targets:
            stack.enter_context(mock.patch(target))
        stack.enter_context(mock.patch("qqtools.plugins.qConfigGen.main.pretty.install"))
        return main(["-o", str(output_path)])


def test_end_to_end_wizard_default_and_templates_roundtrip(tmp_path):
    """Unmocked end-to-end wizard test validating raw YAML, load_yaml(), uncommented templates, schema, and runtime."""
    import torch.nn as nn

    import qqtools as qt
    from qqtools.plugins.qpipeline.entry_utils.loss import prepare_loss
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import compile_optim_plan

    validator = _build_full_qconfig_validator()

    # Case 1: Full default interactive walkthrough
    default_out = tmp_path / "default.yaml"
    default_inputs = [
        "",  # seed
        "",  # log_dir
        "",  # print_freq
        "",  # ckp_file
        "",  # init_file
        "",  # render_type
        "",  # task.dataset (defaults to 'custom')
        "",  # task.target
        "",  # batch_size
        "",  # eval_batch_size
        "",  # num_workers
        "",  # pin_memory
        "",  # loss (mse)
        "",  # optimizer (adamw)
        "",  # lr
        "",  # weight_decay
        "",  # betas
        "",  # eps
        "",  # amsgrad
        "",  # schedule mode (standard)
        "",  # scheduler (cosine)
        "",  # T_max (blank -> omit, defaults to remaining budget)
        "",  # eta_min
        "",  # warmup? (yes)
        "",  # warmup_steps (0)
        "",  # warmup_epochs (0)
        "",  # warmup_factor
        "",  # ema? (no)
        "",  # add model param? (no)
        "",  # run_mode (epoch)
        "",  # max_epochs
        "",  # eval_interval
        "",  # clip_grad
        "",  # accum_grad
        "",  # save_interval
        "",  # completion.eval
        "",  # completion.save
        "",  # early_stop? (yes)
        "",  # early_stop.target (val_metric)
        "",  # early_stop.mode
        "",  # early_stop.patience
        "",  # early_stop.min_delta
        "",  # early_stop.lower_bound
        "",  # early_stop.upper_bound
        "",  # regular_latest_only (y)
        "",  # customize checkpoint? (n)
    ]
    assert _run_wizard_with_inputs(default_inputs, default_out) == 0

    default_text = default_out.read_text(encoding="utf-8")
    assert "# $BASE: ./base.yaml" in default_text
    assert '# node_aligned_output_keys: ["force"]  # DDP graph eval/infer only' in default_text
    default_cfg = _load_yaml_no_duplicate_keys(default_text)
    loaded_default = qt.load_yaml(str(default_out))
    assert loaded_default == default_cfg
    assert default_cfg["runner"]["early_stop"]["target"] == "val_metric"
    assert "checkpoint" not in default_cfg["runner"]
    assert "node_aligned_output_keys" not in default_cfg["task"]
    if validator is not None:
        assert validator.is_valid(default_cfg), list(validator.iter_errors(default_cfg))

    # Case 2: Multi-head loss + Phased optimization template with small lr=1e-7 + EMA disabled + early_stop disabled
    phased_out = tmp_path / "phased_multihead.yaml"
    phased_inputs = [
        "42",  # seed
        "./logs/phased",  # log_dir
        "10",  # print_freq
        "",  # ckp_file
        "",  # init_file
        "plain",  # render_type
        "qm9",  # task.dataset
        "",  # task.target
        "32",  # batch_size
        "",  # eval_batch_size
        "0",  # num_workers
        "no",  # pin_memory
        "multi_head",  # loss
        "adamw",  # optimizer
        "1e-7",  # small lr (must still work with template eta_min=0.0!)
        "0.0",  # weight_decay
        "",  # betas
        "",  # eps
        "",  # amsgrad
        "phased",  # schedule mode
        "no",  # ema
        "no",  # model
        "step",  # run_mode
        "601",  # max_steps (exact minimum for 100 + remainder + 500)
        "",  # max_epochs
        "100",  # eval_interval
        "",  # clip_grad
        "",  # accum_grad
        "",  # save_interval
        "no",  # completion.eval
        "no",  # completion.save
        "no",  # early_stop -> {enabled: false}
        "yes",  # regular_latest_only
        "no",  # customize checkpoint
    ]
    assert _run_wizard_with_inputs(phased_inputs, phased_out) == 0

    raw_text = phased_out.read_text(encoding="utf-8")
    raw_cfg = _load_yaml_no_duplicate_keys(raw_text)
    assert raw_cfg["optim"]["loss"] == {"loss1": "mae", "loss2": "mse"}
    assert "scheduler" not in raw_cfg["optim"]
    assert raw_cfg["runner"]["early_stop"] == {"enabled": False}
    if validator is not None:
        assert validator.is_valid(raw_cfg), list(validator.iter_errors(raw_cfg))

    # Runtime multi-head prepare_loss() check (both default 2-head and parameterized head replacement)
    built_losses = prepare_loss(qt.qDict({**raw_cfg, "distributed": False}))
    assert isinstance(built_losses["loss1"], nn.L1Loss)
    assert isinstance(built_losses["loss2"], nn.MSELoss)

    param_head_cfg = {
        **raw_cfg,
        "optim": {**raw_cfg["optim"], "loss": {"loss1": "mae", "loss2": {"name": "huber", "params": {"delta": 0.1}}}},
    }
    if validator is not None:
        assert validator.is_valid(param_head_cfg), list(validator.iter_errors(param_head_cfg))
    built_param_losses = prepare_loss(qt.qDict({**param_head_cfg, "distributed": False}))
    assert isinstance(built_param_losses["loss2"], nn.HuberLoss)
    assert built_param_losses["loss2"].delta == pytest.approx(0.1)

    # Anti-rot uncomment Option A (WSD Arrow DSL)
    opt_a_text = _uncomment_template_option(raw_text, "Option A -", "Option B -")
    opt_a_cfg = _load_yaml_no_duplicate_keys(opt_a_text)
    assert "->" in opt_a_cfg["optim"]["scheduler"]
    if validator is not None:
        assert validator.is_valid(opt_a_cfg), list(validator.iter_errors(opt_a_cfg))
    plan_a = compile_optim_plan(opt_a_cfg["optim"], total_steps=601)
    assert plan_a.budget == 601

    # Anti-rot uncomment Option B (complete WSD optim.phases; double-commented ## lines stay commented)
    opt_b_text = _uncomment_template_option(raw_text, "Option B -", "Option C -")
    opt_b_cfg = _load_yaml_no_duplicate_keys(opt_b_text)
    assert list(opt_b_cfg["optim"]["phases"].keys()) == ["warmup", "stable", "cooldown"]
    assert "ema_decay" not in opt_b_cfg["optim"]["phases"]["stable"]
    if validator is not None:
        assert validator.is_valid(opt_b_cfg), list(validator.iter_errors(opt_b_cfg))
    plan_b = compile_optim_plan(opt_b_cfg["optim"], total_steps=601)
    assert plan_b.budget == 601
    assert plan_a.plan_digest == plan_b.plan_digest

    # Anti-rot uncomment Option C (multi-stage optimizer-switching stage-local arrow DSL)
    opt_c_text = _uncomment_template_option(raw_text, "Option C -", None)
    opt_c_cfg = _load_yaml_no_duplicate_keys(opt_c_text)
    assert list(opt_c_cfg["optim"]["phases"].keys()) == ["stage1", "stage2"]
    assert "->" in opt_c_cfg["optim"]["phases"]["stage1"]["scheduler"]
    assert "->" in opt_c_cfg["optim"]["phases"]["stage2"]["scheduler"]
    if validator is not None:
        assert validator.is_valid(opt_c_cfg), list(validator.iter_errors(opt_c_cfg))
    plan_c = compile_optim_plan(opt_c_cfg["optim"], total_steps=151)
    assert plan_c.budget == 151
    assert plan_c.action_at(100) == "switch:adamw->sgd"
    with pytest.raises(ValueError, match="wildcard requires at least one update"):
        compile_optim_plan(opt_c_cfg["optim"], total_steps=150)


def test_qconfig_schema_and_runtime_parity():
    """Paired Draft-07 schema and runtime parity checks for optim/scheduler configs."""
    validator = _build_full_qconfig_validator()
    assert validator is not None, "jsonschema and referencing are required for schema parity tests"
    import qqtools as qt
    from qqtools.plugins.qConfigGen.pts.lrSchedulerPt import LR_SCHEDULER_DEFAULTS, parse_scheduler_input
    from qqtools.plugins.qConfigGen.pts.optimizerPt import OPTIMIZER_PARAMS, parse_optimizer_input
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import compile_optim_plan
    from qqtools.plugins.qpipeline.entry_utils.scheduler import PlateauSpec
    from qqtools.plugins.qpipeline.runner.runner_utils.optim_runtime import OptimSession

    base = {
        "seed": 42,
        "log_dir": "./logs/exp",
        "task": {"dataset": "qm9", "dataloader": {"batch_size": 32}},
        "optim": {"loss": "mae", "optimizer": "adamw", "optimizer_params": {"lr": 1e-3}},
        "runner": {"run_mode": "step", "max_steps": 100, "early_stop": {"enabled": False}},
    }

    # 1. Root rmsprop allows centered: true
    rmsprop_doc = {
        **base,
        "optim": {**base["optim"], "optimizer": "rmsprop", "optimizer_params": {"lr": 1e-3, "centered": True}},
    }
    assert validator.is_valid(rmsprop_doc), list(validator.iter_errors(rmsprop_doc))
    assert compile_optim_plan(rmsprop_doc["optim"], total_steps=100).budget == 100

    # Non-rmsprop root rejects centered
    for opt_name in ("adamw", "adam", "sgd", "hybrid_muon"):
        bad_opt = {
            **base,
            "optim": {**base["optim"], "optimizer": opt_name, "optimizer_params": {"lr": 1e-3, "centered": True}},
        }
        assert not validator.is_valid(bad_opt), bad_opt
        with pytest.raises(ValueError):
            compile_optim_plan(bad_opt["optim"], total_steps=100)

    # 2. Explicit sgd phase forbids centered and alpha
    for bad_key, bad_val in (("centered", True), ("alpha", 0.9)):
        bad_sgd_phase = {
            **base,
            "optim": {
                **base["optim"],
                "phases": {
                    "s1": {
                        "optimizer": "sgd",
                        "optimizer_params": {"lr": 1e-2, bad_key: bad_val},
                        "scheduler": "constant",
                    }
                },
            },
        }
        assert not validator.is_valid(bad_sgd_phase), bad_sgd_phase
        with pytest.raises(ValueError):
            compile_optim_plan(bad_sgd_phase["optim"], total_steps=100)

    # 3. Root step allows omitted/null/empty scheduler_params (default step_size=30)
    for sp_variant in (
        {"scheduler": "step"},
        {"scheduler": "step", "scheduler_params": None},
        {"scheduler": "step", "scheduler_params": {}},
    ):
        step_doc = {**base, "optim": {**base["optim"], **sp_variant}}
        assert validator.is_valid(step_doc), list(validator.iter_errors(step_doc))
        plan = compile_optim_plan(step_doc["optim"], total_steps=100)
        assert plan.budget == 100
        assert plan.phases[0].step_size == 30

    # 4. Reject step_on: "valid_end" when scheduler is null, "", or omitted
    for sched_variant in (
        {"scheduler": None, "scheduler_params": {"step_on": "valid_end"}},
        {"scheduler": "", "scheduler_params": {"step_on": "valid_end"}},
        {"scheduler_params": {"step_on": "valid_end"}},
    ):
        bad_step_on = {**base, "optim": {**base["optim"], **sched_variant}}
        assert not validator.is_valid(bad_step_on), bad_step_on
        with pytest.raises(ValueError):
            compile_optim_plan(bad_step_on["optim"], total_steps=100)

    # 5. Reject scheduler: "plateau" combined with optim.phases
    bad_plateau_phases = {
        **base,
        "optim": {**base["optim"], "scheduler": "plateau", "phases": {"hold": {"scheduler": "constant"}}},
    }
    assert not validator.is_valid(bad_plateau_phases), bad_plateau_phases
    session = OptimSession(args=qt.qDict(bad_plateau_phases))
    with pytest.raises(ValueError, match="plateau"):
        session._classify()

    # RMSprop alpha >= 1.0 rejected by both Draft-07 schema and runtime compiler.
    for bad_alpha in (1.0, 1.1):
        bad_rmsprop = {
            **base,
            "optim": {**base["optim"], "optimizer": "rmsprop", "optimizer_params": {"lr": 1e-3, "alpha": bad_alpha}},
        }
        assert not validator.is_valid(bad_rmsprop), bad_rmsprop
        with pytest.raises(ValueError, match="alpha"):
            compile_optim_plan(bad_rmsprop["optim"], total_steps=100)

    # 6. Tighten epoch_suffix regex (reject leading zeros and surrounding whitespace)
    for bad_epoch in ("01epoch", " 2epoch", "2epoch ", "00.5epoch"):
        bad_ep_doc = {
            **base,
            "optim": {**base["optim"], "scheduler": "step", "scheduler_params": {"step_size": bad_epoch}},
        }
        assert not validator.is_valid(bad_ep_doc), bad_epoch
        with pytest.raises(ValueError):
            compile_optim_plan(bad_ep_doc["optim"], total_steps=100, steps_per_epoch=10)
    good_ep_doc = {
        **base,
        "optim": {**base["optim"], "scheduler": "step", "scheduler_params": {"step_size": "2.5epoch"}},
    }
    assert validator.is_valid(good_ep_doc), list(validator.iter_errors(good_ep_doc))
    assert compile_optim_plan(good_ep_doc["optim"], total_steps=100, steps_per_epoch=10).budget == 100

    # 7. Plateau patience >= 0 parity across schema, PlateauSpec, and lrSchedulerPt
    plateau_zero = {**base, "optim": {**base["optim"], "scheduler": "plateau", "scheduler_params": {"patience": 0}}}
    assert validator.is_valid(plateau_zero), list(validator.iter_errors(plateau_zero))
    assert PlateauSpec(patience=0).patience == 0
    assert parse_scheduler_input("0", 10, param_name="patience") == 0
    with pytest.raises(ValueError):
        parse_scheduler_input("-1", 10, param_name="patience")

    # 8. step_literal ("1k") parity for step_size / T_max / milestones
    step_k_doc = {**base, "optim": {**base["optim"], "scheduler": "step", "scheduler_params": {"step_size": "1k"}}}
    assert validator.is_valid(step_k_doc), list(validator.iter_errors(step_k_doc))
    assert compile_optim_plan(step_k_doc["optim"], total_steps=2000).phases[0].step_size == 1000
    cos_k_doc = {**base, "optim": {**base["optim"], "scheduler": "cosine", "scheduler_params": {"T_max": "1k"}}}
    assert validator.is_valid(cos_k_doc), list(validator.iter_errors(cos_k_doc))
    ms_k_doc = {
        **base,
        "optim": {**base["optim"], "scheduler": "multi_step", "scheduler_params": {"milestones": ["1k", "2k"]}},
    }
    assert validator.is_valid(ms_k_doc), list(validator.iter_errors(ms_k_doc))
    assert compile_optim_plan(ms_k_doc["optim"], total_steps=3000).phases[0].milestones == (1000, 2000)

    # 9. Case-sensitive lowercase epoch_suffix in scheduler.json rejects "2Epoch" / "2EPOCH"
    for bad_case_epoch in ("2Epoch", "2EPOCH"):
        bad_case_doc = {
            **base,
            "optim": {**base["optim"], "scheduler": "step", "scheduler_params": {"step_size": bad_case_epoch}},
        }
        assert not validator.is_valid(bad_case_doc), bad_case_epoch

    # 10. rmsprop wizard exposes eps and centered; root schema enforces lr > 0 and eps > 0
    assert "eps" in OPTIMIZER_PARAMS["rmsprop"]
    assert "centered" in OPTIMIZER_PARAMS["rmsprop"]
    assert parse_optimizer_input("true", False, param_name="centered", optimizer_name="rmsprop") is True
    assert parse_optimizer_input("1e-7", 1e-8, param_name="eps", optimizer_name="rmsprop") == 1e-7
    for bad_rmsprop in ({"lr": 0}, {"lr": 1e-3, "eps": 0}):
        bad_doc = {**base, "optim": {**base["optim"], "optimizer": "rmsprop", "optimizer_params": bad_rmsprop}}
        assert not validator.is_valid(bad_doc), bad_rmsprop
    bad_phase_eps = {
        **base,
        "optim": {
            **base["optim"],
            "optimizer": "rmsprop",
            "phases": {
                "hold": {
                    "scheduler": "constant",
                    "optimizer": "rmsprop",
                    "optimizer_params": {"lr": 1e-3, "eps": 0},
                }
            },
        },
    }
    assert not validator.is_valid(bad_phase_eps)
    with pytest.raises(ValueError, match="eps must be > 0"):
        compile_optim_plan(bad_phase_eps["optim"], total_steps=10)

    # 11. plateau wizard exposes threshold_mode, cooldown, eps
    assert parse_scheduler_input("abs", "rel", param_name="threshold_mode") == "abs"
    assert parse_scheduler_input("2", 0, param_name="cooldown") == 2
    assert parse_scheduler_input("1e-7", 1e-8, param_name="eps") == 1e-7
    with pytest.raises(ValueError):
        parse_scheduler_input("invalid", "rel", param_name="threshold_mode")
    with pytest.raises(ValueError):
        parse_scheduler_input("-1", 0, param_name="cooldown")
    with pytest.raises(ValueError):
        parse_scheduler_input("-1e-8", 1e-8, param_name="eps")

    # 12. Default eta_min=0.0 compiles cleanly with small base lr=1e-7
    assert LR_SCHEDULER_DEFAULTS["global"]["eta_min"] == 0.0
    for sched_name in ("cosine", "one_minus_sqrt"):
        small_lr_doc = {
            **base,
            "optim": {
                **base["optim"],
                "optimizer_params": {"lr": 1e-7},
                "scheduler": sched_name,
                "scheduler_params": {"eta_min": LR_SCHEDULER_DEFAULTS["global"]["eta_min"]},
            },
        }
        assert validator.is_valid(small_lr_doc), list(validator.iter_errors(small_lr_doc))
        assert compile_optim_plan(small_lr_doc["optim"], total_steps=100).budget == 100


def test_qcgen_schema_wizard_runtime_parity():
    """Schema/wizard/runtime parity: phase centered/alpha, null-scheduler params, and strict epoch suffix."""
    from qqtools.plugins.qConfigGen.pts._validators import parse_step_value
    from qqtools.plugins.qpipeline.entry_utils.optim_plan import compile_optim_plan

    validator = _build_full_qconfig_validator()
    assert validator is not None, "jsonschema and referencing are required for schema parity tests"

    base = {
        "seed": 42,
        "log_dir": "./logs/exp",
        "task": {"dataset": "qm9", "dataloader": {"batch_size": 32}},
        "optim": {"loss": "mae", "optimizer": "adamw", "optimizer_params": {"lr": 1e-3}},
        "runner": {"run_mode": "step", "max_steps": 100, "early_stop": {"enabled": False}},
    }
    assert validator.is_valid(base), list(validator.iter_errors(base))

    # 1. Explicit adam/adamw/hybrid_muon phases forbid centered and alpha
    for opt_name in ("adam", "adamw", "hybrid_muon"):
        for bad_key, bad_val in (("centered", True), ("alpha", 0.9)):
            bad_phase = {
                **base,
                "optim": {
                    **base["optim"],
                    "phases": {
                        "s1": {
                            "optimizer": opt_name,
                            "optimizer_params": {"lr": 1e-3, bad_key: bad_val},
                            "scheduler": "constant",
                        }
                    },
                },
            }
            assert not validator.is_valid(bad_phase), (opt_name, bad_key)
            with pytest.raises(ValueError):
                compile_optim_plan(bad_phase["optim"], total_steps=100)

    # 2. Null, empty, or omitted root scheduler forbids scheduler_params other than step_on
    for sched_variant in (
        {"scheduler": None, "scheduler_params": {"T_max": 10}},
        {"scheduler": "", "scheduler_params": {"T_max": 10}},
        {"scheduler_params": {"T_max": 10}},
    ):
        bad_sched_params = {**base, "optim": {**base["optim"], **sched_variant}}
        assert not validator.is_valid(bad_sched_params), sched_variant
        with pytest.raises(ValueError):
            compile_optim_plan(bad_sched_params["optim"], total_steps=100)

    # Null/omitted scheduler still permits empty or step_on-only scheduler_params
    ok_sched_params = {
        **base,
        "optim": {**base["optim"], "scheduler": None, "scheduler_params": {"step_on": "optimizer_step"}},
    }
    assert validator.is_valid(ok_sched_params), list(validator.iter_errors(ok_sched_params))
    assert compile_optim_plan(ok_sched_params["optim"], total_steps=100).budget == 100

    # 3. Strict epoch-suffix parity across parse_step_value, scheduler.json, and warmup.json
    for bad_epoch in ("01epoch", " 2epoch", "2epoch ", "00.5epoch"):
        with pytest.raises(ValueError):
            parse_step_value(bad_epoch, can_use_epoch_suffix=True)
        bad_sched_doc = {
            **base,
            "optim": {**base["optim"], "scheduler": "step", "scheduler_params": {"step_size": bad_epoch}},
        }
        assert not validator.is_valid(bad_sched_doc), bad_epoch
        bad_warmup_doc = {
            **base,
            "optim": {
                **base["optim"],
                "scheduler": "cosine",
                "warmup_params": {"warmup_steps": bad_epoch, "warmup_factor": 0.1},
            },
        }
        assert not validator.is_valid(bad_warmup_doc), bad_epoch

    assert parse_step_value("2.5epoch", can_use_epoch_suffix=True) == "2.5epoch"
    good_warmup_doc = {
        **base,
        "optim": {
            **base["optim"],
            "scheduler": "cosine",
            "warmup_params": {"warmup_steps": "0.5epoch", "warmup_factor": 0.1},
        },
    }
    assert validator.is_valid(good_warmup_doc), list(validator.iter_errors(good_warmup_doc))


def test_qcgen_schedule_free_adamw_wizard_skips_scheduler_warmup_ema_and_stays_torch_free(tmp_path: Path):
    import subprocess
    import sys

    from qqtools.plugins.qConfigGen import main as qcgen_main

    out_yaml = tmp_path / "sf_config.yaml"
    responses = iter(
        [
            "42",  # seed
            str(tmp_path / "logs"),  # log_dir
            "",  # print_freq
            "",  # ckp_file
            "",  # init_file
            "",  # render_type
            "toy_ds",  # dataset
            "",  # target
            "32",  # batch_size
            "",  # eval_batch_size
            "",  # num_workers
            "",  # pin_memory
            "mse",  # loss
            "schedule_free_adamw",  # optimizer
            "0.0025",  # lr
            "0.0",  # weight_decay
            "0.9, 0.999",  # betas
            "1e-8",  # eps
            "100",  # warmup_steps
            "0.0",  # r
            "2.0",  # weight_lr_power
            # Scheduler, warmup, and EMA prompts MUST be skipped!
            "no",  # model params?
            "step",  # run_mode
            "1000",  # max_steps
            "",  # secondary max_epochs
            "100",  # eval_interval
            "100",  # save_interval
            "",  # accum_grad
            "",  # clip_grad
            "no",  # early stop?
            "no",  # completion eval
            "no",  # completion save
            "yes",  # regular_latest_only
            "no",  # customize best-checkpoint metric?
        ]
    )

    def _fake_prompt(*_args, **_kwargs):
        return next(responses)

    with (
        mock.patch("qqtools.plugins.qConfigGen.main.prompt", side_effect=_fake_prompt),
        mock.patch("qqtools.plugins.qConfigGen.pts.globalPt.prompt", side_effect=_fake_prompt),
        mock.patch("qqtools.plugins.qConfigGen.pts.taskPt.prompt", side_effect=_fake_prompt),
        mock.patch("qqtools.plugins.qConfigGen.pts.optimizerPt.prompt", side_effect=_fake_prompt),
        mock.patch("qqtools.plugins.qConfigGen.pts.lrSchedulerPt.prompt", side_effect=_fake_prompt),
        mock.patch("qqtools.plugins.qConfigGen.pts.modelPt.prompt", side_effect=_fake_prompt),
        mock.patch("qqtools.plugins.qConfigGen.pts.runnerPt.prompt", side_effect=_fake_prompt),
        mock.patch("qqtools.plugins.qConfigGen.pts.earlystopPt.prompt", side_effect=_fake_prompt),
    ):
        rc = qcgen_main.main(["-o", str(out_yaml)])
    assert rc == 0
    dumped = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert dumped["optim"]["optimizer"] == "schedule_free_adamw"
    assert dumped["optim"]["scheduler"] is None
    assert dumped["optim"]["ema_params"] == {"ema": False}
    assert dumped["optim"]["optimizer_params"]["warmup_steps"] == 100

    validator = _build_full_qconfig_validator()
    if validator is not None:
        validator.validate(dumped)

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, qqtools.plugins.qConfigGen.main; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
