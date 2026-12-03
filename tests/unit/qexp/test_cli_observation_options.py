"""Observation option validation before project discovery."""

from __future__ import annotations

import pytest

from qqtools.plugins.qexp.cli.entrypoint import main


@pytest.mark.parametrize(
    "args", [["ps", "--limit", "2"], ["ps", "--interval", "1"], ["logs", "-f", "--interval", ".1"]]
)
def test_invalid_observation_options_fail_before_discovery(args, capsys):
    assert main(args) == 2
    expected_option = "--interval" if "--interval" in args else "--limit"
    assert expected_option in capsys.readouterr().err
