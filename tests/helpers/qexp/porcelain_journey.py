"""Invoke a scenario's public commands with controlled terminal streams."""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from unittest.mock import patch

from qqtools.plugins.qexp.cli.entrypoint import main


class _Terminal(io.StringIO):
    def __init__(self, text: str, tty: bool):
        super().__init__(text)
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


class _ForbiddenInput(_Terminal):
    def read(self, *args):
        raise AssertionError("qexp read stdin during a non-interactive invocation")

    readline = read
    readlines = read
    __next__ = read


@dataclass(frozen=True)
class Result:
    code: int
    out: str
    err: str


class Journey:
    def __init__(self, *allowed: str):
        self.allowed = frozenset(allowed)

    def __call__(
        self, command: str, *args: str, globals: tuple[str, ...] = (), tty: bool = False, answers: str = ""
    ) -> Result:
        assert command in self.allowed, f"{command!r} outside journey allowlist {sorted(self.allowed)}"
        argv = [*globals, command, *args]
        options = argv[: argv.index("--")] if "--" in argv else argv
        forbidden = not tty or "--no-input" in options or "--json" in options
        stdin = _ForbiddenInput("", tty) if forbidden else _Terminal(answers, tty)
        stdout, stderr = _Terminal("", tty), _Terminal("", tty)
        with patch.object(sys, "stdin", stdin), redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                code = main(argv)
            except SystemExit as exc:
                code = int(exc.code or 0)
        return Result(code, stdout.getvalue(), stderr.getvalue())
