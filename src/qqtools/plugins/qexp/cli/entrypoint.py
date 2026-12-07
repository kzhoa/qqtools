"""Public qexp console entry point."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["use"], ["use", "--show"]):
        from ..saved_context import describe_context, load_context

        context = load_context()
        print(describe_context(context["shared_root"] if context else None))
        return 0

    from .parser import _JsonParseError, _SubmissionParseError, build_fast_parser, parse_error_mode

    parser = build_fast_parser(args)
    if not args:
        parser.print_help()
        return 0
    try:
        with parse_error_mode(args):
            parsed = parser.parse_args(args)
    except (_SubmissionParseError, _JsonParseError) as exc:
        from .dispatch import report_parse_error

        return report_parse_error(args, exc)

    from .dispatch import dispatch_command

    return dispatch_command(parsed, args)
