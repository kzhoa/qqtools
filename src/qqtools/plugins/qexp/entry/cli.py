"""Ultra-lightweight CLI process entrypoint for ``qexp``.

Inspects preprocessed ``argv`` before importing ``dispatch.py`` or any heavy
subsystem so ``--help`` / ``-h`` / ``--help-all`` / ``help options``,
``completion``, ``__complete``, and ``use`` stay free of ``project``,
``machine``, ``agent``, ``execution``, ``projections``, and ``rich``.
"""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import stat
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, TextIO

from ..app.cli.parser import (
    _cli_arguments,
    _is_root_short_bool_cluster,
    build_fast_parser,
    build_parser,
    preprocess_argv,
)

_MACHINE_RUNTIME_ROOT_ENV: Final[str] = "QEXP_MACHINE_RUNTIME_ROOT"
_DEFAULT_MACHINE_RUNTIME_ROOT: Final[str] = "~/.qqtools/qexp-machine"
_SAVED_CONTEXT_MAX_BYTES: Final[int] = 4_096
_SAVED_CONTEXT_KEYS: Final[frozenset[str]] = frozenset({"schema_version", "shared_root", "project_id", "updated_at"})
_PROJECT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]{1,128}\Z", re.ASCII)
_COMMON_VALUE_OPTIONS: Final[frozenset[str]] = frozenset(
    {"--project", "-p", "--expect-machine", "--runtime-root", "--machine-runtime-root", "--format"}
)
_COMMON_BOOL_OPTIONS: Final[frozenset[str]] = frozenset({"--no-input", "-y", "--yes", "--json"})


def _find_top_command(argv: Sequence[str]) -> str | None:
    index = 0
    while index < len(argv):
        tok = argv[index]
        if tok == "--" or not tok.startswith("-"):
            return None if tok == "--" else tok
        opt, has_eq, _ = tok.partition("=")
        if opt in {"-h", "--help", "--help-all"}:
            return opt
        if (opt in _COMMON_BOOL_OPTIONS or _is_root_short_bool_cluster(opt)) and not has_eq:
            index += 1
            continue
        if opt.startswith("-p") and opt != "-p":
            index += 1
            continue
        if opt in _COMMON_VALUE_OPTIONS:
            index += 1 if has_eq else 2
            continue
        return None
    return None


def _expand_and_join(raw: str | Path, *, cwd: Path, env: Mapping[str, str]) -> str:
    text = os.fspath(raw)
    if text == "~" or text.startswith("~/"):
        home = env.get("HOME")
        if home:
            text = home if text == "~" else posixpath.join(home, text[2:])
        else:
            text = os.path.expanduser(text)
    elif text.startswith("~"):
        text = os.path.expanduser(text)
    return text if posixpath.isabs(text) else posixpath.join(os.fspath(cwd), text)


def _lexical_abs(raw: str | Path, *, cwd: Path, env: Mapping[str, str]) -> Path:
    joined = _expand_and_join(raw, cwd=cwd, env=env)
    norm = posixpath.normpath(joined)
    if norm.startswith("//") and not norm.startswith("///"):
        norm = norm[1:]
    return Path(norm)


def _norm_use_project_path(raw: str, *, cwd: Path, env: Mapping[str, str]) -> str:
    joined = _expand_and_join(raw, cwd=cwd, env=env)
    norm = posixpath.normpath(joined).rstrip("/") or "/"
    if norm.startswith("//") and not norm.startswith("///"):
        norm = norm[1:]
    if norm.endswith("/.qexp"):
        norm = norm[:-6] or "/"
    return norm


class _FastOperationalError(Exception):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _check_no_symlink_components(path: str | Path) -> None:
    raw = os.fspath(path)
    joined = raw if posixpath.isabs(raw) else posixpath.join(os.getcwd(), raw)
    current = Path("/")
    exists = True
    for part in joined.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            raise _FastOperationalError(
                f"Parent traversal '..' rejected in project path: {raw!r}.",
                code="invalid_project_path",
            )
        current = current / part
        if not exists:
            continue
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            exists = False
            continue
        if stat.S_ISLNK(st.st_mode):
            raise _FastOperationalError(
                f"Symlink component rejected in project path: {current}",
                code="invalid_project_path",
            )
        if not stat.S_ISDIR(st.st_mode):
            raise _FastOperationalError(
                f"Project path component is not a directory: {current}",
                code="invalid_project_path",
            )


def _resolve_fast_runtime_root(
    args: argparse.Namespace,
    *,
    runtime_root: Path | None,
    cwd: Path,
    env: Mapping[str, str],
) -> Path:
    raw_mrr = getattr(args, "machine_runtime_root", None)
    raw_rr = getattr(args, "runtime_root", None)
    raw_explicit = raw_mrr if raw_mrr is not None else raw_rr
    if raw_explicit is not None and not os.fspath(raw_explicit).strip():
        raise ValueError("Explicit --runtime-root value cannot be empty.")
    env_raw = env.get(_MACHINE_RUNTIME_ROOT_ENV)
    env_rt = env_raw if isinstance(env_raw, str) and env_raw.strip() else None
    raw = raw_explicit if raw_explicit is not None else (runtime_root or env_rt or _DEFAULT_MACHINE_RUNTIME_ROOT)
    return _lexical_abs(raw, cwd=cwd, env=env)


def _wants_json_flag(argv: Sequence[str]) -> bool:
    prefix = _cli_arguments(argv)
    for idx, tok in enumerate(prefix):
        if tok in {"--json", "--format=json"}:
            return True
        if tok == "--format" and idx + 1 < len(prefix) and prefix[idx + 1] == "json":
            return True
    return False


def _emit_fast_error(
    message: str,
    *,
    code: str,
    exit_code: int,
    wants_json: bool,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    if wants_json:
        from ..storage.codec import StrictJsonCodec

        envelope = {
            "ok": False,
            "error": {
                "code": code,
                "message": message,
                "exit_code": exit_code,
                "reason": None,
                "cause": None,
                "remediation": [],
                "details": {},
            },
        }
        encoded = StrictJsonCodec(max_depth=16).encode_pretty_bytes(envelope, record_type="cli_error").decode("utf-8")
        stdout.write(encoded if encoded.endswith("\n") else encoded + "\n")
        stdout.flush()
    else:
        stderr.write(f"Error: {message}\n")
        stderr.flush()
    return exit_code


def _handle_fast_help(argv: Sequence[str], *, stdout: TextIO, stderr: TextIO) -> int:
    top = _find_top_command(argv)
    is_root_help = (not argv) or argv == ["--help-all"] or (len(argv) == 1 and argv[0] in {"-h", "--help"})
    parser = build_fast_parser() if is_root_help and top in {None, "-h", "--help", "--help-all"} else build_parser()
    if argv == ["--help-all"]:
        stdout.write(parser.format_help(include_expert=True))
        stdout.flush()
        return 0
    if not argv or (len(argv) == 1 and argv[0] in {"-h", "--help"}):
        stdout.write(parser.format_help())
        stdout.flush()
        return 0
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout, stderr
    try:
        parser.parse_args(list(argv))
    except SystemExit as exc:
        return exc.code if type(exc.code) is int else 2
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return 0


def _handle_fast_completion(argv: Sequence[str], *, stdout: TextIO, stderr: TextIO) -> int:
    from ..app.cli.completion import render_completion_script

    parser = build_parser(command="completion")
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout, stderr
    try:
        args = parser.parse_args(list(argv))
    except SystemExit as exc:
        return exc.code if type(exc.code) is int else 2
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    stdout.write(render_completion_script(args.shell, prog=parser.prog))
    stdout.flush()
    return 0


def _handle_fast_complete(argv: Sequence[str], *, stdout: TextIO, stderr: TextIO) -> int:
    from ..app.cli.completion import complete_tokens
    from ..app.cli.parser import _JsonParseError, parse_error_mode

    fast = build_fast_parser()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout, stderr
    try:
        with parse_error_mode(argv):
            args = fast.parse_args(list(argv))
    except _JsonParseError as exc:
        return _emit_fast_error(
            str(exc),
            code="usage_error",
            exit_code=2,
            wants_json=True,
            stdout=stdout,
            stderr=stderr,
        )
    except SystemExit as exc:
        return exc.code if type(exc.code) is int else 2
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    cword = None if args.cword < 0 else args.cword
    candidates = complete_tokens(args.words, cword=cword, parser=build_parser())
    if candidates:
        stdout.write("\n".join(candidates) + "\n")
        stdout.flush()
    return 0


def _emit_fast_use(
    payload: dict[str, object],
    human_text: str,
    *,
    output_format: str,
    stdout: TextIO,
) -> int:
    if output_format == "json":
        from ..storage.codec import StrictJsonCodec

        encoded = StrictJsonCodec(max_depth=16).encode_pretty_bytes(payload, record_type="cli_output").decode("utf-8")
        stdout.write(encoded if encoded.endswith("\n") else encoded + "\n")
    else:
        stdout.write(human_text if human_text.endswith("\n") else human_text + "\n")
    stdout.flush()
    return 0


def _handle_fast_use(
    argv: Sequence[str],
    *,
    runtime_root: Path | None,
    stdout: TextIO,
    stderr: TextIO,
    cwd: Path,
    env: Mapping[str, str],
) -> int:
    from ..app.cli.parser import _JsonParseError, parse_error_mode
    from ..app.formatting import encode_display_text
    from ..storage import (
        DurableStore,
        InvalidFileTypeError,
        RecordSizeError,
        StrictJsonError,
        SymlinkRejectedError,
        require_mapping_exact_keys,
        require_strict_int,
        require_strict_str,
    )

    fast = build_fast_parser()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout, stderr
    try:
        with parse_error_mode(argv):
            args = fast.parse_args(list(argv))
    except _JsonParseError as exc:
        return _emit_fast_error(
            str(exc),
            code="usage_error",
            exit_code=2,
            wants_json=True,
            stdout=stdout,
            stderr=stderr,
        )
    except SystemExit as exc:
        return exc.code if type(exc.code) is int else 2
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    output_format = getattr(args, "format", "human")
    use_path = getattr(args, "use_path", None)
    proj_opt = getattr(args, "project", None)
    if args.show and args.clear:
        return _emit_fast_error(
            "--show and --clear cannot be combined.",
            code="usage_error",
            exit_code=2,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )
    if use_path is not None and not use_path.strip():
        return _emit_fast_error(
            "Project path must be non-empty without NUL bytes.",
            code="usage_error",
            exit_code=2,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )
    if proj_opt is not None and not proj_opt.strip():
        return _emit_fast_error(
            "Explicit --project value cannot be empty.",
            code="usage_error",
            exit_code=2,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )
    if use_path is not None and proj_opt is not None:
        if _norm_use_project_path(use_path, cwd=cwd, env=env) != _norm_use_project_path(proj_opt, cwd=cwd, env=env):
            return _emit_fast_error(
                "conflicting project paths passed to qexp use.",
                code="usage_error",
                exit_code=2,
                wants_json=output_format == "json",
                stdout=stdout,
                stderr=stderr,
            )

    target_arg = proj_opt if proj_opt is not None else use_path
    if args.clear and target_arg is not None:
        return _emit_fast_error(
            "--clear cannot be combined with a project path.",
            code="conflicting_flags",
            exit_code=2,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )
    if args.show and target_arg is not None:
        return _emit_fast_error(
            "--show cannot be combined with a project path.",
            code="conflicting_flags",
            exit_code=2,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )

    try:
        rt_root = _resolve_fast_runtime_root(args, runtime_root=runtime_root, cwd=cwd, env=env)
    except ValueError as exc:
        return _emit_fast_error(
            str(exc),
            code="invalid_runtime_root",
            exit_code=2,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )
    ctx_path = rt_root / "cli" / "saved-context.json"
    store = DurableStore()

    try:
        if args.clear:
            cleared = False
            try:
                st = os.lstat(ctx_path)
            except FileNotFoundError:
                st = None
            if st is not None:
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    raise _FastOperationalError(
                        f"Saved context path is not a regular file: {ctx_path}",
                        code="corrupt_saved_context",
                    )
                cleared = store.unlink_if_same_inode(ctx_path, st.st_dev, st.st_ino)
            payload: dict[str, object] = {
                "action": "clear",
                "shared_root": None,
                "project_id": None,
                "updated_at": None,
                "cleared": cleared,
                "path": str(ctx_path),
            }
            text = "Cleared saved project context." if cleared else "No saved project context to clear."
            return _emit_fast_use(payload, text, output_format=output_format, stdout=stdout)

        if target_arg is not None and not args.show:
            if "\x00" in target_arg or not target_arg.strip():
                raise ValueError("Project path must be non-empty without NUL bytes.")
            raw_joined = _expand_and_join(target_arg, cwd=cwd, env=env)
            raw_clean = raw_joined.rstrip("/") or "/"
            raw_control = raw_clean if posixpath.basename(raw_clean) == ".qexp" else f"{raw_clean}/.qexp"
            _check_no_symlink_components(raw_control)
            abs_target = _lexical_abs(target_arg, cwd=cwd, env=env)
            shared_root = abs_target if abs_target.name == ".qexp" else abs_target / ".qexp"
            updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            record: dict[str, object] = {
                "schema_version": 1,
                "shared_root": str(shared_root),
                "project_id": None,
                "updated_at": updated_at,
            }
            store.ensure_directory(ctx_path.parent, mode=0o700, private=True)
            store.atomic_replace_json(ctx_path, record, max_bytes=_SAVED_CONTEXT_MAX_BYTES, mode=0o600, private=True)
            payload = {
                "action": "set",
                "shared_root": str(shared_root),
                "project_id": None,
                "updated_at": updated_at,
                "cleared": False,
                "path": str(ctx_path),
            }
            text = f"Saved project context: {encode_display_text(str(shared_root.parent))}"
            return _emit_fast_use(payload, text, output_format=output_format, stdout=stdout)

        try:
            raw = store.read_json_limited(ctx_path, max_bytes=_SAVED_CONTEXT_MAX_BYTES, record_type="saved_context")
        except FileNotFoundError:
            payload = {
                "action": "show",
                "shared_root": None,
                "project_id": None,
                "updated_at": None,
                "cleared": False,
                "path": str(ctx_path),
            }
            return _emit_fast_use(payload, "No saved project context.", output_format=output_format, stdout=stdout)
        data = require_mapping_exact_keys(raw, _SAVED_CONTEXT_KEYS, record_type="saved_context")
        require_strict_int(data["schema_version"], field_name="schema_version", min_value=1, max_value=1)
        saved_root = require_strict_str(data["shared_root"], field_name="shared_root")
        if not saved_root.strip():
            raise _FastOperationalError("Saved context shared_root must be non-empty.", code="corrupt_saved_context")
        saved_pid = (
            None if data["project_id"] is None else require_strict_str(data["project_id"], field_name="project_id")
        )
        if saved_pid is not None and (saved_pid in {".", ".."} or _PROJECT_ID_RE.fullmatch(saved_pid) is None):
            raise _FastOperationalError(
                f"Saved context project_id is malformed: {saved_pid!r}.",
                code="corrupt_saved_context",
            )
        saved_at = (
            None if data["updated_at"] is None else require_strict_str(data["updated_at"], field_name="updated_at")
        )
        payload = {
            "action": "show",
            "shared_root": saved_root,
            "project_id": saved_pid,
            "updated_at": saved_at,
            "cleared": False,
            "path": str(ctx_path),
        }
        display = (saved_root[:-6] or "/") if saved_root.endswith("/.qexp") else saved_root
        return _emit_fast_use(
            payload,
            f"Saved project context: {encode_display_text(display)}",
            output_format=output_format,
            stdout=stdout,
        )
    except _FastOperationalError as exc:
        return _emit_fast_error(
            encode_display_text(str(exc)),
            code=exc.code,
            exit_code=1,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )
    except StrictJsonError as exc:
        return _emit_fast_error(
            encode_display_text(str(exc)),
            code="corrupt_saved_context",
            exit_code=1,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )
    except (ValueError, OSError, SymlinkRejectedError, InvalidFileTypeError, RecordSizeError) as exc:
        is_usage = isinstance(exc, ValueError)
        return _emit_fast_error(
            encode_display_text(str(exc)),
            code="usage_error" if is_usage else "operational_error",
            exit_code=2 if is_usage else 1,
            wants_json=output_format == "json",
            stdout=stdout,
            stderr=stderr,
        )


def _run_agent_foreground(argv: Sequence[str]) -> int:
    from . import agent as entry_agent

    return int(entry_agent.main(list(argv)))


def main(
    argv: Sequence[str] | None = None,
    *,
    runtime_root: Path | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Run the ``qexp`` CLI with ultra-fast stdlib-only short circuits."""
    raw = list(sys.argv[1:] if argv is None else argv)
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    env_map: Mapping[str, str] = os.environ if env is None else env
    cur_cwd = Path(os.getcwd()) if cwd is None else cwd

    if not raw:
        return _handle_fast_help(raw, stdout=out_stream, stderr=err_stream)

    wants_json = _wants_json_flag(raw)
    try:
        normalized = preprocess_argv(raw)
    except ValueError as exc:
        if wants_json and _find_top_command(raw) in {"run", "clone"}:
            from ..app.cli.dispatch import dispatch_cli

            return dispatch_cli(
                raw,
                runtime_root=runtime_root,
                stdin=in_stream,
                stdout=out_stream,
                stderr=err_stream,
                cwd=cur_cwd,
                env=env_map,
                agent_run_handler=_run_agent_foreground,
            )
        return _emit_fast_error(
            str(exc),
            code="usage_error",
            exit_code=2,
            wants_json=wants_json,
            stdout=out_stream,
            stderr=err_stream,
        )

    top = _find_top_command(normalized)
    before_dd = normalized[: normalized.index("--")] if "--" in normalized else normalized
    if (
        normalized == ["--help-all"]
        or top in {"-h", "--help", "--help-all"}
        or (top != "__complete" and any(tok in {"-h", "--help"} for tok in before_dd))
    ):
        return _handle_fast_help(normalized, stdout=out_stream, stderr=err_stream)
    if top == "__complete":
        return _handle_fast_complete(normalized, stdout=out_stream, stderr=err_stream)
    if top == "completion":
        return _handle_fast_completion(normalized, stdout=out_stream, stderr=err_stream)
    if top == "use":
        return _handle_fast_use(
            normalized,
            runtime_root=runtime_root,
            stdout=out_stream,
            stderr=err_stream,
            cwd=cur_cwd,
            env=env_map,
        )

    from ..app.cli.dispatch import dispatch_cli

    return dispatch_cli(
        raw,
        runtime_root=runtime_root,
        stdin=in_stream,
        stdout=out_stream,
        stderr=err_stream,
        cwd=cur_cwd,
        env=env_map,
        agent_run_handler=_run_agent_foreground,
    )


__all__ = ("main",)


if __name__ == "__main__":
    raise SystemExit(main())
