from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.commands.configuration import reset_config, set_config, show_config
from qqtools.plugins.qexp.config_types import RootConfig


def _cfg(tmp_path: Path) -> RootConfig:
    root = tmp_path / ".qexp"
    (root / "locks").mkdir(parents=True)
    return RootConfig(root, tmp_path, "gpu-1", tmp_path / "runtime")


def test_config_show_exposes_provenance_scope_and_application_timing(tmp_path: Path) -> None:
    result = show_config("progress", cfg=_cfg(tmp_path), runtime=object())

    assert result["scope"] == "project"
    assert result["source"] == "default"
    assert result["applies_to"] == "new_launches"
    assert result["effective_values"] == result["values"]

    human = render(CliOutput(OutputKind.CONFIG, result), "human")
    assert "Section: progress" in human
    assert "Scope: project" in human
    assert "Source: default" in human
    assert "Applies to: new_launches" in human
    assert json.loads(render(CliOutput(OutputKind.CONFIG, result), "json")) == result


def test_config_mutation_distinguishes_changed_from_no_change(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)

    changed = set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": 60})
    unchanged = set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": 60})
    reset = reset_config("progress", cfg=cfg, runtime=object())
    reset_again = reset_config("progress", cfg=cfg, runtime=object())

    assert changed["outcome"] == "updated"
    assert changed["changed_fields"] == ["interval_seconds"]
    assert unchanged["outcome"] == "no_change"
    assert unchanged["changed_fields"] == []
    assert reset["outcome"] == "updated"
    assert reset_again["outcome"] == "no_change"
    assert reset_again["effective_values"]["source"] == "default"


def test_config_no_op_detection_never_bypasses_type_validation(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": 45})

    with pytest.raises(ValueError, match="int or float"):
        set_config("progress", cfg=cfg, runtime=object(), values={"interval_seconds": True})
    with pytest.raises(ValueError, match="integer"):
        set_config("lease", cfg=cfg, runtime=object(), values={"ttl_seconds": 120.0})
