from __future__ import annotations

import pytest

from qqtools.plugins.qexp.cli.errors import CliOperationalError, CliUsageError, UserFacingError, classify_cli_error


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            CliUsageError("bad value"),
            UserFacingError(code="invalid_argument", message="bad value", exit_code=2),
        ),
        (
            CliOperationalError("runtime unavailable", code="runtime_unavailable", next_action="qexp agent status"),
            UserFacingError(
                code="runtime_unavailable",
                message="runtime unavailable",
                exit_code=1,
                next_action="qexp agent status",
            ),
        ),
    ],
)
def test_named_cli_errors_have_one_format_independent_classification(
    error: Exception, expected: UserFacingError
) -> None:
    assert classify_cli_error(error) == expected


@pytest.mark.parametrize("error", [ValueError("bad"), RuntimeError("bad"), OSError("bad")])
def test_bare_legacy_exceptions_are_not_downgraded(error: Exception) -> None:
    assert classify_cli_error(error) is None


def test_nested_parse_modes_restore_root_and_child_error_contracts():
    from qqtools.plugins.qexp.cli.parser import _JsonParseError, _SubmissionParseError, build_parser, parse_error_mode

    parser = build_parser()
    with parse_error_mode(["agent", "--format=json"]):
        with parse_error_mode(["submit", "--format=json"]), pytest.raises(_SubmissionParseError):
            parser.parse_args(["--unknown-option"])
        with parse_error_mode(["agent"]), pytest.raises(SystemExit) as human:
            parser.parse_args(["agent", "no-such-command"])
        assert human.value.code == 2
        with pytest.raises(_JsonParseError):
            parser.parse_args(["agent", "no-such-command"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--unknown-option"])
