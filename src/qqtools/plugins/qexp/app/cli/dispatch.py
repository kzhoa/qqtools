"""Top-level CLI dispatcher, read-only guard enforcement, and output boundary."""

from __future__ import annotations

import argparse
import io
import os
import posixpath
import shlex
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Final, Literal, TextIO

from ...kernel import MachineName, PrincipalKind, ReasonRef, VerifiedActor
from ...kernel.errors import FailClosedError, QexpError
from ...machine import DEFAULT_MACHINE_RUNTIME_ROOT, MACHINE_RUNTIME_ROOT_ENV, MachineConfigStore, MachinePaths
from ...storage import StorageError, read_only_guard
from ...storage.codec import StrictJsonCodec
from ..commands.context import (
    _expand_home,
    cli_project_path,
    machine_not_initialized_error,
    resolve_project,
    saved_context_path,
)
from ..commands.models import CommandError, OperationalError, ProjectResolution, RemediationStep, UsageError
from ..formatting import encode_display_text
from ..queries.facade import QueryFacade
from .activity import ActivityIndicator
from .io_ux import (
    format_human_error,
    format_json_error,
    is_output_tty,
    map_exception_to_exit_code,
    stream_prefers_unicode,
)
from .output import CliOutput, OutputKind, RenderContext, render
from .output.registry import format_project_source_suffix
from .parser import (
    _cli_arguments,
    _JsonParseError,
    _root_command_index,
    _SubmissionParseError,
    build_parser,
    parse_error_mode,
    selector_kind,
)
from .spec import CommandSpec, OutputMode, get_command_spec

HandlerFn = Callable[[argparse.Namespace, "CliRuntimeContext"], "CliOutput | int"]

_JSON_CODEC: Final[StrictJsonCodec] = StrictJsonCodec(max_depth=64)
MACHINE_ENV: Final[str] = "QEXP_MACHINE"
_MACHINE_ASSERTION_EXEMPT_HANDLERS: Final[frozenset[str]] = frozenset(
    {"init", "project_init", "project_register", "use", "completion", "__complete"}
)
_IMPLICIT_PROJECT_SOURCES: Final[frozenset[str]] = frozenset(
    {"environment", "saved", "sole_registered", "cwd_ancestor", "manifest_ancestor"}
)
_READ_ONLY_HANDLERS: Final[frozenset[str]] = frozenset(
    {
        "porcelain_ps",
        "porcelain_queue",
        "porcelain_history",
        "porcelain_show",
        "porcelain_why",
        "porcelain_logs",
        "porcelain_wait",
        "porcelain_status",
        "status",
        "project_list",
        "config_show",
        "task_list",
        "task_dependencies_show",
        "group_list",
        "group_show",
        "group_worker_list",
        "machine_list",
        "machine_show",
        "porcelain_notify_show",
        "agent_status",
        "agent_diagnostics_active",
        "agent_diagnostics_history",
        "agent_reservations",
        "agent_config_show",
        "agent_config_idle_job_show",
        "admin_check",
        "project_binding",
        "admin_ready_inspect",
        "admin_operation_show",
        "task_attempts",
        "task_log_read",
        "admin_upgrade_status",
    }
)
_OBSERVATION_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "coverage_unverified",
        "observation_unavailable",
        "search_incomplete",
        "index_unavailable",
        "index_not_ready",
    }
)


@dataclass(frozen=True, slots=True)
class CliRuntimeContext:
    """Immutable per-invocation CLI execution environment passed to all handlers."""

    runtime_root: Path | None
    expected_machine: str | None
    project_arg: str | None
    output_format: Literal["human", "json"]
    details: bool
    quiet: bool
    yes: bool
    no_input: bool
    color: bool
    unicode: bool
    terminal_width: int
    is_tty: bool
    stdin: TextIO
    stdout: TextIO
    stderr: TextIO
    cwd: Path
    env: Mapping[str, str]
    activity: ActivityIndicator | None = None
    agent_run_handler: Callable[[Sequence[str]], int] | None = None
    project_notice_emitted: bool = False
    submission_mode: Literal["command", "file"] | None = None


def _lexical_abs(raw: str | Path, *, cwd: Path, env: Mapping[str, str]) -> Path:
    text = _expand_home(os.fspath(raw), env)
    joined = text if posixpath.isabs(text) else posixpath.join(os.fspath(cwd), text)
    norm = posixpath.normpath(joined)
    if norm.startswith("//") and not norm.startswith("///"):
        norm = norm[1:]
    return Path(norm)


def _detect_terminal_width(env: Mapping[str, str] | None = None) -> int:
    if env is not None:
        raw_cols = env.get("COLUMNS", "").strip()
        if 0 < len(raw_cols) <= 6 and raw_cols.isascii() and raw_cols.isdigit():
            try:
                return max(40, int(raw_cols, 10))
            except ValueError:
                pass
    try:
        return max(40, int(shutil.get_terminal_size(fallback=(120, 24)).columns))
    except (OSError, ValueError):
        return 120


def _want_json_from_argv(argv: Sequence[str]) -> bool:
    prefix = _cli_arguments(argv)
    for idx, tok in enumerate(prefix):
        if tok in {"--json", "--format=json"}:
            return True
        if tok == "--format" and idx + 1 < len(prefix) and prefix[idx + 1] == "json":
            return True
    return False


def resolve_runtime_root(ctx: CliRuntimeContext) -> Path:
    """Resolve the lexical absolute machine runtime root for this invocation."""
    env_raw = ctx.env.get(MACHINE_RUNTIME_ROOT_ENV)
    env_rt = env_raw if isinstance(env_raw, str) and env_raw.strip() else None
    raw = ctx.runtime_root or env_rt or DEFAULT_MACHINE_RUNTIME_ROOT
    return _lexical_abs(raw, cwd=ctx.cwd, env=ctx.env)


def resolve_machine_paths(ctx: CliRuntimeContext) -> MachinePaths:
    """Resolve validated ``MachinePaths`` for this invocation without creating files."""
    return MachinePaths.resolve(resolve_runtime_root(ctx), env=ctx.env)


def runtime_root_cli_flag(ctx: CliRuntimeContext, *, rt_root: Path | None = None) -> str:
    """Return shell-quoted ``--runtime-root <path> `` when non-default or explicit, else empty string."""
    env_map: Mapping[str, str] = getattr(ctx, "env", None) or os.environ
    cwd = getattr(ctx, "cwd", None) or Path(os.getcwd())
    rt = rt_root if rt_root is not None else resolve_runtime_root(ctx)
    default_rt = _lexical_abs(DEFAULT_MACHINE_RUNTIME_ROOT, cwd=cwd, env=env_map)
    if getattr(ctx, "runtime_root", None) is not None or rt != default_rt:
        return f"--runtime-root {shlex.quote(os.fspath(rt))} "
    return ""


def _detect_submission_mode(argv: Sequence[str]) -> Literal["command", "file"] | None:
    """Best-effort detection of ``run``/``clone`` submission mode using parser prefix helpers."""
    prefix = _cli_arguments(argv)
    root_idx = _root_command_index(prefix)
    cmd = prefix[root_idx] if root_idx < len(prefix) else None
    if cmd == "clone":
        return "command"
    if cmd == "run":
        opts = prefix[root_idx + 1 :]
        has_file = any(
            tok in {"-f", "--file"} or tok.startswith("--file=") or (tok.startswith("-f") and tok != "-f")
            for tok in opts
        )
        return "file" if has_file else "command"
    return None


def local_machine_name(ctx: CliRuntimeContext, *, default: str = "local") -> str:
    """Read local machine name from config read-only, falling back to ``default``."""
    if ctx.submission_mode is not None:
        paths = resolve_machine_paths(ctx)
        cfg = MachineConfigStore(paths).load_readonly()
        if cfg is None:
            raise machine_not_initialized_error(runtime_root=resolve_runtime_root(ctx))
        return cfg.machine_name.value
    try:
        paths = resolve_machine_paths(ctx)
        cfg = MachineConfigStore(paths).load_readonly()
        if cfg is not None:
            return cfg.machine_name.value
    except (QexpError, StorageError, OSError):
        pass
    return default


def local_actor(ctx: CliRuntimeContext, *, machine_name: str | None = None) -> VerifiedActor:
    """Build a ``PrincipalKind.CLI`` actor scoped to the local machine name."""
    name = machine_name or local_machine_name(ctx)
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName(name))


def _norm_project_selector_path(
    raw: str,
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    target = cli_project_path(raw, invocation_cwd=Path.cwd() if cwd is None else Path(cwd), env=env, allow_parent=True)
    return str(target.parent if target.name == ".qexp" else target)


def select_project_or_path(
    positional: str | None,
    flag_project: str | None,
    *,
    default: str | None = None,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    paths_only: bool = False,
) -> str | None:
    """Resolve one explicit positional or ``-p``/``--project`` selector, rejecting blanks and conflicts."""
    if positional is not None and not os.fspath(positional).strip():
        raise UsageError("Explicit project path cannot be empty.", code="invalid_project_arg")
    if flag_project is not None and not os.fspath(flag_project).strip():
        raise UsageError("Explicit --project value cannot be empty.", code="invalid_project_arg")
    if positional is not None and flag_project is not None:
        pos_str = os.fspath(positional)
        flag_str = os.fspath(flag_project)
        if paths_only:
            same = _norm_project_selector_path(pos_str, cwd=cwd, env=env) == _norm_project_selector_path(
                flag_str, cwd=cwd, env=env
            )
        else:
            pos_kind = selector_kind(pos_str)
            flag_kind = selector_kind(flag_str)
            if pos_kind != flag_kind:
                raise UsageError(
                    f"Conflicting project selectors: positional {positional!r} != --project {flag_project!r}.",
                    code="conflicting_project_selector",
                )
            same = (
                _norm_project_selector_path(pos_str, cwd=cwd, env=env)
                == _norm_project_selector_path(flag_str, cwd=cwd, env=env)
                if pos_kind == "path"
                else pos_str == flag_str
            )
        if not same:
            raise UsageError(
                f"Conflicting project selectors: positional {positional!r} != --project {flag_project!r}.",
                code="conflicting_project_selector",
            )
        return positional
    if positional is not None:
        return positional
    if flag_project is not None:
        return flag_project
    return default


def resolve_project_ctx(
    ctx: CliRuntimeContext,
    *,
    explicit_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    require_explicit: bool = False,
    require_local_binding: bool | None = None,
) -> ProjectResolution:
    """Resolve one Format-7 project, enforcing explicit ``--project`` when required."""
    candidate = explicit_path if explicit_path is not None else ctx.project_arg
    if require_explicit and candidate is None:
        raise UsageError(
            "This command requires an explicit --project PATH.",
            code="project_required",
            remediation=(RemediationStep("Pass --project PATH explicitly"),),
        )
    if candidate is not None and not os.fspath(candidate).strip():
        raise UsageError("Explicit --project value cannot be empty.", code="invalid_project_arg")
    is_submission = ctx.submission_mode is not None
    enforce_binding = is_submission if require_local_binding is None else require_local_binding
    return resolve_project(
        project_arg=candidate,
        manifest_path=manifest_path,
        runtime_root=resolve_runtime_root(ctx),
        env=ctx.env,
        invocation_cwd=ctx.cwd,
        allow_project_id=not is_submission,
        require_local_binding=enforce_binding,
        for_submission=is_submission,
    )


def make_query_facade(
    ctx: CliRuntimeContext,
    *,
    shared_root: Path | None = None,
    process_wide: bool = True,
) -> QueryFacade:
    """Construct a ``QueryFacade`` bound to this invocation's runtime root."""
    return QueryFacade(
        resolve_runtime_root(ctx),
        shared_root=shared_root,
        process_wide_guard=process_wide,
    )


def _probe_local_agent_context(ctx: CliRuntimeContext) -> tuple[bool | None, str | None]:
    """Read-only probe of local agent running state and machine name for human summary/queue views."""
    try:
        paths = resolve_machine_paths(ctx)
        cfg = MachineConfigStore(paths).load_readonly()
        m_name = None if cfg is None else cfg.machine_name.value
        from ...machine.identity import MachineIdentity
        from ...machine.lifecycle import AgentLifecycleStore
        from ...storage import os_env

        lc = AgentLifecycleStore(paths).read_lifecycle_readonly()
        if lc is None:
            return (False, m_name)
        if lc.state in ("STARTING", "EXITING"):
            return (None, m_name)
        if lc.state != "ACTIVE":
            return (False, m_name)
        owner = lc.owner
        if owner is None:
            return (False, m_name)
        ident = MachineIdentity(paths).load_readonly()
        expected_host = None if ident is None else ident.host_id.value
        status = os_env.observe_exact_process(
            owner.pid,
            owner.start_ticks,
            expected_boot_id=owner.boot_id.value,
            expected_host_id=expected_host,
        )
        if status.state == "alive":
            return (True, m_name)
        if status.state == "unknown":
            return (None, m_name)
        return (False, m_name)
    except Exception:
        return (None, None)


def make_render_context(
    ctx: CliRuntimeContext,
    *,
    project_context_implicit: bool = False,
    current_command: str = "",
    project_path: str | None = None,
    project_source: str | None = None,
    local_agent_running: bool | None = None,
    local_machine_name: str | None = None,
) -> RenderContext:
    """Construct a ``RenderContext`` mirroring ``ctx``."""
    kwargs: dict[str, Any] = {
        "format": ctx.output_format,
        "details": ctx.details,
        "color": ctx.color,
        "unicode": ctx.unicode,
        "terminal_width": ctx.terminal_width,
        "is_tty": ctx.is_tty,
        "cwd": ctx.cwd,
        "project_context_implicit": project_context_implicit,
        "current_command": current_command,
        "quiet": ctx.quiet,
    }
    rc_fields = {f.name for f in fields(RenderContext)}
    if "project_path" in rc_fields:
        kwargs["project_path"] = project_path
    if "project_source" in rc_fields:
        kwargs["project_source"] = project_source
    if "local_agent_running" in rc_fields:
        kwargs["local_agent_running"] = local_agent_running
    if "saved_context_path" in rc_fields:
        kwargs["saved_context_path"] = str(saved_context_path(resolve_runtime_root(ctx)))
    if "local_machine_name" in rc_fields:
        kwargs["local_machine_name"] = local_machine_name
    return RenderContext(**kwargs)


def is_pure_read_only(spec: CommandSpec, args: argparse.Namespace) -> bool:
    """Return True iff the parsed command invocation must run under process-wide read-only guard."""
    handler = spec.handler
    if handler in _READ_ONLY_HANDLERS:
        return True
    if handler == "porcelain_gpus":
        return getattr(args, "spec", None) is None
    if handler == "porcelain_cpus":
        return getattr(args, "capacity", None) is None
    if handler == "porcelain_doctor":
        return not bool(getattr(args, "fix", False))
    if handler == "agent_name":
        return getattr(args, "set_to", None) is None
    if handler == "agent_diagnostics_repair":
        return bool(getattr(args, "dry_run", False))
    if handler == "project_machine_retire":
        return bool(getattr(args, "plan", False))
    if handler == "admin_clean":
        return bool(getattr(args, "dry_run", False))
    if handler in {
        "task_gather",
        "task_ungather",
        "task_move",
        "task_pause",
        "task_resume",
        "task_expedite",
        "task_placement_set",
    }:
        return bool(getattr(args, "dry_run", False))
    return False


def _resolve_expected_machine(ctx: CliRuntimeContext, *, honor_env: bool) -> tuple[str | None, str]:
    """Resolve effective machine identity assertion from ``--expect-machine`` and ``QEXP_MACHINE``."""
    flag_expected = ctx.expected_machine
    env_expected = ctx.env.get(MACHINE_ENV) if honor_env else None
    if env_expected is not None and not env_expected.strip():
        raise UsageError(
            f"{MACHINE_ENV} must be a non-empty machine name.",
            code="invalid_machine_assertion",
            details={"env_var": MACHINE_ENV, "value": env_expected},
            remediation=(RemediationStep(f"Unset {MACHINE_ENV} or set it to a valid machine name"),),
        )
    if flag_expected is not None and env_expected is not None and flag_expected != env_expected:
        raise UsageError(
            f"Conflicting machine assertions: --expect-machine {flag_expected!r} != {MACHINE_ENV} {env_expected!r}.",
            code="conflicting_machine_assertion",
            details={"expect_machine": flag_expected, "env_machine": env_expected},
            remediation=(RemediationStep("Pass matching values or unset QEXP_MACHINE", "unset QEXP_MACHINE"),),
        )
    if flag_expected is not None:
        return flag_expected, "--expect-machine"
    if env_expected is not None:
        return env_expected, MACHINE_ENV
    return None, "--expect-machine"


def assert_expected_machine(ctx: CliRuntimeContext, *, honor_env: bool = True) -> None:
    """Fail closed with ``machine_mismatch`` if ``--expect-machine`` or ``QEXP_MACHINE`` disagrees."""
    expected, source_label = _resolve_expected_machine(ctx, honor_env=honor_env)
    if expected is None:
        return
    with read_only_guard("expect_machine", process_wide=False):
        rt_root = resolve_runtime_root(ctx)
        actual: str | None = None
        try:
            paths = MachinePaths.resolve(rt_root, env=ctx.env)
            cfg = MachineConfigStore(paths).load_readonly()
            if cfg is not None:
                actual = cfg.machine_name.value
        except (QexpError, StorageError, OSError) as exc:
            rt_flag = runtime_root_cli_flag(ctx)
            raise OperationalError(
                f"Cannot verify {source_label} {expected!r}: local machine identity is unreadable.",
                code="machine_mismatch",
                reason=ReasonRef("machine", "name_mismatch"),
                details={"expected_machine": expected, "actual_machine": None, "cause": str(exc)},
                remediation=(
                    RemediationStep(
                        "Initialize or inspect local machine identity",
                        f"qexp {rt_flag}admin check --identity",
                    ),
                ),
            ) from exc
        if actual != expected:
            rt_flag = runtime_root_cli_flag(ctx)
            label = actual if actual is not None else "<uninitialized>"
            raise OperationalError(
                f"Local machine name {label!r} does not match {source_label} {expected!r}.",
                code="machine_mismatch",
                reason=ReasonRef("machine", "name_mismatch"),
                details={"expected_machine": expected, "actual_machine": actual},
                remediation=(RemediationStep("Inspect local machine identity", f"qexp {rt_flag}agent name"),),
            )


def format_project_line(
    header: str,
    source: str | None,
    *,
    cwd: Path | None = None,
    saved_context_path: str | Path | None = None,
) -> str:
    shown = encode_display_text(header)
    suffix = format_project_source_suffix(source, project_root=header, cwd=cwd, saved_context_path=saved_context_path)
    return f"Project: {shown} ({suffix})" if suffix else f"Project: {shown}"


_format_project_line = format_project_line


def write_advisory_stderr(stream: TextIO, text: str) -> None:
    """Write an advisory stderr notice, discarding dirty sys.stderr buffered bytes on BrokenPipeError."""
    if not text:
        return
    payload = text if text.endswith("\n") else text + "\n"
    try:
        stream.write(payload)
        stream.flush()
    except BrokenPipeError:
        if stream is sys.stderr and isinstance(stream, io.TextIOWrapper):
            buf = getattr(stream, "buffer", None)
            raw = buf if isinstance(buf, io.FileIO) else getattr(buf, "raw", None)
            if isinstance(raw, io.FileIO):
                try:
                    fd = raw.fileno()
                    sys.stderr = io.TextIOWrapper(
                        io.FileIO(fd, "wb", closefd=False),
                        encoding=stream.encoding or "utf-8",
                        errors=stream.errors or "backslashreplace",
                    )
                except (OSError, ValueError):
                    pass


def _build_handler_registry() -> Mapping[str, HandlerFn]:
    from . import handlers_everyday, handlers_mgmt_admin

    merged: dict[str, HandlerFn] = {}
    for source in (handlers_everyday.HANDLERS, handlers_mgmt_admin.HANDLERS):
        for name, fn in source.items():
            if name in merged:
                raise RuntimeError(f"Duplicate CLI handler registration: {name!r}")
            merged[name] = fn
    return merged


HANDLER_REGISTRY: Mapping[str, HandlerFn] = _build_handler_registry()


def _write_line(stream: TextIO, text: str) -> None:
    if not text:
        return
    stream.write(text if text.endswith("\n") else text + "\n")
    stream.flush()


_INLINE_PROJECT_HEADER_KINDS: frozenset[OutputKind] = frozenset(
    {OutputKind.SUMMARY, OutputKind.QUEUE, OutputKind.HISTORY}
)


def _emit_output(
    output: CliOutput,
    spec: CommandSpec,
    ctx: CliRuntimeContext,
    args: argparse.Namespace,
    *,
    emitted_committed: list[CliOutput] | None = None,
) -> int:
    if output.kind.value not in spec.output_kinds:
        raise RuntimeError(
            f"Handler {spec.handler!r} emitted disallowed OutputKind {output.kind.value!r} "
            f"(expected one of {sorted(spec.output_kinds)})"
        )
    implicit = bool(output.project_source in _IMPLICIT_PROJECT_SOURCES)
    has_inline_header = ctx.output_format == "human" and not ctx.quiet and output.kind in _INLINE_PROJECT_HEADER_KINDS

    local_agent_running: bool | None = None
    local_machine_name: str | None = None
    if ctx.output_format == "human" and not ctx.quiet and output.kind in {OutputKind.SUMMARY, OutputKind.QUEUE}:
        local_agent_running, local_machine_name = _probe_local_agent_context(ctx)

    render_ctx = make_render_context(
        ctx,
        project_context_implicit=implicit,
        current_command=str(getattr(args, "command", spec.handler)),
        project_path=output.project_header,
        project_source=output.project_source,
        local_agent_running=local_agent_running,
        local_machine_name=local_machine_name,
    )
    try:
        rendered = render(output, render_ctx)
    except Exception as exc:
        if (
            ctx.output_format == "json"
            and output.kind is OutputKind.SUBMISSION
            and getattr(output.payload, "outcome", None) == "committed"
        ):
            res = output.payload
            proj = getattr(res, "project", None)
            op_id = getattr(res, "operation_id", None)
            grp = getattr(res, "group_name", None)
            grp_src = getattr(res, "group_source", None)
            receipt: dict[str, Any] = {
                "schema_version": 1,
                "mode": getattr(res, "mode", None) or ctx.submission_mode or "command",
                "outcome": "committed",
                "project": None
                if proj is None
                else {"path": str(proj.project_root), "source": getattr(proj, "source", output.project_source)},
                "group": {"name": grp, "source": grp_src, "disposition": None},
                "operation": None if op_id is None else {"id": op_id, "state": "committed"},
                "idempotency_key": getattr(res, "idempotency_key", None),
                "task_ids": list(getattr(res, "task_ids", ()) or ()),
                "preview": None,
                "error": {
                    "code": "render_error",
                    "message": str(exc) or type(exc).__name__,
                    "exit_code": 1,
                    "reason": None,
                    "cause": str(exc) or type(exc).__name__,
                    "remediation": [],
                    "details": {},
                },
            }
            encoded = _JSON_CODEC.encode_pretty_bytes(receipt, record_type="submission_error").decode("utf-8")
            _write_line(ctx.stdout, encoded)
            if emitted_committed is not None:
                emitted_committed.append(output)
            return 1
        raise

    is_summary_human = ctx.output_format == "human" and not ctx.quiet and output.kind is OutputKind.SUMMARY
    saved_ctx_path = saved_context_path(resolve_runtime_root(ctx))
    if is_summary_human and output.project_header and not rendered.startswith("Project:"):
        header_line = format_project_line(
            output.project_header, output.project_source, cwd=ctx.cwd, saved_context_path=saved_ctx_path
        )
        rendered = f"{header_line}\n{rendered}" if rendered else header_line

    if rendered:
        _write_line(ctx.stdout, rendered)
        if (
            emitted_committed is not None
            and output.kind is OutputKind.SUBMISSION
            and getattr(output.payload, "outcome", None) == "committed"
        ):
            emitted_committed.append(output)

    exit_code = int(output.exit_code)
    interrupted = False
    for err_line in output.stderr_lines:
        try:
            write_advisory_stderr(ctx.stderr, err_line)
        except (OSError, ValueError):
            pass
        except KeyboardInterrupt:
            interrupted = True
            break

    if (
        not interrupted
        and output.project_header
        and not has_inline_header
        and implicit
        and not ctx.project_notice_emitted
    ):
        try:
            write_advisory_stderr(
                ctx.stderr,
                format_project_line(
                    output.project_header, output.project_source, cwd=ctx.cwd, saved_context_path=saved_ctx_path
                ),
            )
            object.__setattr__(ctx, "project_notice_emitted", True)
        except (OSError, ValueError):
            pass
        except KeyboardInterrupt:
            interrupted = True

    return 130 if interrupted else exit_code


def _effective_error_exit_code(exc: BaseException) -> int:
    if isinstance(exc, KeyboardInterrupt) or isinstance(getattr(exc, "__cause__", None), KeyboardInterrupt):
        return 130
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in _OBSERVATION_ERROR_CODES:
        return 6
    return map_exception_to_exit_code(exc)


def _emit_error(exc: BaseException, ctx: CliRuntimeContext) -> int:
    exit_code = _effective_error_exit_code(exc)
    if ctx.output_format == "json":
        base_payload = format_json_error(exc)
        err_obj = base_payload["error"]
        err_obj["exit_code"] = exit_code
        details = getattr(exc, "details", None)
        if ctx.submission_mode is not None:
            code = err_obj.get("code")
            if code == "commit_unknown":
                outcome = "unknown"
            elif code == "submission_pending":
                outcome = "pending"
            else:
                outcome = "rejected"
            sub_ctx = details.get("submission_context") if isinstance(details, Mapping) else None
            sub_map = sub_ctx if isinstance(sub_ctx, Mapping) else {}
            op_obj = sub_map.get("operation")
            if not isinstance(op_obj, Mapping):
                raw_op_id = details.get("operation_id") if isinstance(details, Mapping) else None
                op_obj = None if raw_op_id is None else {"id": raw_op_id, "state": None}
            idem_key = sub_map.get("idempotency_key")
            if idem_key is None and isinstance(details, Mapping):
                idem_key = details.get("idempotency_key")
            group_obj = sub_map.get("group")
            payload: dict[str, Any] = {
                "schema_version": 1,
                "mode": ctx.submission_mode,
                "outcome": outcome,
                "project": sub_map.get("project"),
                "group": {
                    "name": group_obj.get("name"),
                    "source": group_obj.get("source"),
                    "disposition": None,
                }
                if isinstance(group_obj, Mapping)
                else {"name": None, "source": None, "disposition": None},
                "operation": None if op_obj is None else dict(op_obj),
                "idempotency_key": idem_key,
                "task_ids": [],
                "preview": None,
                "error": err_obj,
            }
            encoded = _JSON_CODEC.encode_pretty_bytes(payload, record_type="submission_error").decode("utf-8")
        else:
            if (
                exit_code == 6
                and isinstance(details, Mapping)
                and bool(details.get("empty_items_on_observation_error"))
            ):
                base_payload["items"] = []
            encoded = _JSON_CODEC.encode_pretty_bytes(base_payload, record_type="cli_error").decode("utf-8")
        _write_line(ctx.stdout, encoded)
    else:
        _write_line(ctx.stderr, format_human_error(exc, details=ctx.details, color=bool(ctx.color and ctx.is_tty)))
    return exit_code


def _build_runtime_context(
    args: argparse.Namespace,
    *,
    runtime_root: Path | None,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    cwd: Path,
    env: Mapping[str, str],
    agent_run_handler: Callable[[Sequence[str]], int] | None,
    command_handler: str | None = None,
) -> CliRuntimeContext:
    raw_mrr = getattr(args, "machine_runtime_root", None)
    raw_rr = getattr(args, "runtime_root", None)
    raw_rt = raw_mrr if raw_mrr is not None else raw_rr
    if raw_rt is not None and not os.fspath(raw_rt).strip():
        raise UsageError("Explicit --runtime-root value cannot be empty.", code="invalid_runtime_root")
    raw_project = getattr(args, "project", None)
    if raw_project is not None and not os.fspath(raw_project).strip():
        raise UsageError("Explicit --project value cannot be empty.", code="invalid_project_arg")
    resolved_rt = _lexical_abs(raw_rt, cwd=cwd, env=env) if raw_rt is not None else runtime_root
    output_format: Literal["human", "json"] = "json" if getattr(args, "format", "human") == "json" else "human"
    out_tty = is_output_tty(stdout)
    term = env.get("TERM", "")
    color = out_tty and not bool(env.get("NO_COLOR")) and term != "dumb"
    sub_mode: Literal["command", "file"] | None = None
    if command_handler == "porcelain_run":
        sub_mode = "file" if getattr(args, "manifest_file", None) else "command"
    elif command_handler == "porcelain_clone":
        sub_mode = "command"
    return CliRuntimeContext(
        runtime_root=resolved_rt,
        expected_machine=getattr(args, "expect_machine", None),
        project_arg=getattr(args, "project", None),
        output_format=output_format,
        details=bool(getattr(args, "details", False)),
        quiet=bool(getattr(args, "quiet", False)),
        yes=bool(getattr(args, "yes", False)),
        no_input=bool(getattr(args, "no_input", False)),
        color=color,
        unicode=stream_prefers_unicode(stdout, env),
        terminal_width=_detect_terminal_width(env),
        is_tty=out_tty,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        cwd=cwd,
        env=env,
        agent_run_handler=agent_run_handler,
        submission_mode=sub_mode,
    )


def dispatch_cli(
    argv: Sequence[str],
    *,
    runtime_root: Path | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    agent_run_handler: Callable[[Sequence[str]], int] | None = None,
) -> int:
    """Parse ``argv``, enforce read-only/machine guards, execute handler, and format output."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    env_map: Mapping[str, str] = os.environ if env is None else env
    cur_cwd = Path(os.getcwd()) if cwd is None else cwd
    raw_argv = list(argv)

    fallback_ctx = CliRuntimeContext(
        runtime_root=runtime_root,
        expected_machine=None,
        project_arg=None,
        output_format="json" if _want_json_from_argv(raw_argv) else "human",
        details=False,
        quiet=False,
        yes=False,
        no_input=False,
        color=False,
        unicode=stream_prefers_unicode(out_stream, env_map),
        terminal_width=_detect_terminal_width(env),
        is_tty=is_output_tty(out_stream),
        stdin=in_stream,
        stdout=out_stream,
        stderr=err_stream,
        cwd=cur_cwd,
        env=env_map,
        agent_run_handler=agent_run_handler,
        submission_mode=_detect_submission_mode(raw_argv),
    )

    parser = build_parser()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out_stream, err_stream
    try:
        with parse_error_mode(raw_argv):
            args = parser.parse_args(raw_argv)
    except (_SubmissionParseError, _JsonParseError) as exc:
        return _emit_error(UsageError(str(exc), code="usage_error"), replace(fallback_ctx, output_format="json"))
    except SystemExit as exc:
        return map_exception_to_exit_code(exc)
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    spec = get_command_spec(args)
    if spec is None:
        return _emit_error(UsageError("No command selected."), fallback_ctx)
    handler = HANDLER_REGISTRY.get(spec.handler)
    if handler is None:
        return _emit_error(
            OperationalError(f"Handler {spec.handler!r} is not registered.", code="missing_handler"), fallback_ctx
        )

    try:
        ctx = _build_runtime_context(
            args,
            runtime_root=runtime_root,
            stdin=in_stream,
            stdout=out_stream,
            stderr=err_stream,
            cwd=cur_cwd,
            env=env_map,
            agent_run_handler=agent_run_handler,
            command_handler=spec.handler,
        )
    except CommandError as exc:
        return _emit_error(exc, fallback_ctx)
    is_watch = bool(getattr(args, "watch", False))
    allow_activity = (
        ctx.output_format == "human"
        and not ctx.quiet
        and not is_watch
        and OutputMode.FINITE in spec.modes
        and spec.handler not in {"porcelain_logs", "completion", "__complete", "agent_run"}
    )
    indicator = (
        ActivityIndicator(
            output_format=ctx.output_format,
            quiet=ctx.quiet,
            stdout=ctx.stdout,
            stderr=ctx.stderr,
            env=ctx.env,
            ascii_mode=not ctx.unicode,
            color=ctx.color,
        )
        if allow_activity
        else None
    )
    active_ctx = ctx if indicator is None else replace(ctx, activity=indicator)

    guard_ctx = read_only_guard("query_facade", process_wide=True) if is_pure_read_only(spec, args) else nullcontext()
    emitted_committed: list[CliOutput] = []
    try:
        assert_expected_machine(active_ctx, honor_env=spec.handler not in _MACHINE_ASSERTION_EXEMPT_HANDLERS)
        act_mgr = indicator if indicator is not None else nullcontext()
        with act_mgr, guard_ctx:
            result = handler(args, active_ctx)
            if indicator is not None:
                indicator.stop()
            if isinstance(result, int):
                return result
            return _emit_output(result, spec, active_ctx, args, emitted_committed=emitted_committed)
    except BrokenPipeError:
        return int(emitted_committed[0].exit_code) if emitted_committed else 0
    except KeyboardInterrupt as exc:
        if emitted_committed:
            return 130
        return _emit_error(exc, active_ctx)
    except SystemExit as exc:
        return map_exception_to_exit_code(exc)
    except (CommandError, QexpError, FailClosedError, StorageError, argparse.ArgumentError) as exc:
        if emitted_committed:
            return int(emitted_committed[0].exit_code)
        return _emit_error(exc, active_ctx)
    except Exception as exc:
        if emitted_committed:
            return int(emitted_committed[0].exit_code)
        return _emit_error(exc, active_ctx)


__all__ = (
    "HANDLER_REGISTRY",
    "CliRuntimeContext",
    "HandlerFn",
    "assert_expected_machine",
    "dispatch_cli",
    "format_project_line",
    "is_pure_read_only",
    "local_actor",
    "local_machine_name",
    "make_query_facade",
    "make_render_context",
    "resolve_machine_paths",
    "resolve_project_ctx",
    "resolve_runtime_root",
    "runtime_root_cli_flag",
    "select_project_or_path",
    "write_advisory_stderr",
)
