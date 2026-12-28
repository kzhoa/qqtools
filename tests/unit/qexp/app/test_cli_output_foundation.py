"""Pure unit tests for ``qexp_v2.app.cli.output`` foundation (zero ``subprocess``)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from qqtools.plugins.qexp.app.cli.output import (
    OUTPUT_CONTRACTS,
    CliOutput,
    OutputContract,
    OutputKind,
    RenderContext,
    format_reason_ref,
    register_renderer,
    render,
    serialize_json,
)
from qqtools.plugins.qexp.app.cli.output import registry as output_registry
from qqtools.plugins.qexp.app.cli.output.components import (
    BOLD,
    CYAN,
    DIM,
    GREEN,
    RED,
    RESET,
    YELLOW,
    CardItem,
    CardList,
    ContextLine,
    Cue,
    Hero,
    Legend,
    ProgressBar,
    Section,
    StyleContext,
    Table,
    TableColumn,
    char_width,
    display_width,
    format_display_path,
    format_display_paths,
    format_placeholder,
    format_progress_percent,
    list_anchor,
    rail_indent,
    render_card_list,
    render_context_line,
    render_cue,
    render_hero,
    render_kv_details,
    render_legend,
    render_progress_bar,
    render_table,
    spinner_glyph,
    status_led,
    strip_ansi,
    truncate_middle_text,
)
from qqtools.plugins.qexp.app.cli.output.hints import HintSpec, build_next_hints, format_command_hint, render_next_hints
from qqtools.plugins.qexp.kernel.algebra import ProofVerdict
from qqtools.plugins.qexp.kernel.errors import ReasonRef
from qqtools.plugins.qexp.projections.coverage.vector import CoverageEnvelope, CoverageState
from qqtools.plugins.qexp.storage.codec import decode_strict_json
from qqtools.plugins.qexp.storage.errors import StrictJsonError

_EXPECTED_OUTPUT_KINDS: tuple[tuple[str, str, str], ...] = (
    ("TASK_LIST", "task-list", "views_task"),
    ("TASK_PAGE", "task-page", "views_task"),
    ("TASK_SHOW", "task-show", "views_task"),
    ("TASK_WATCH", "task-watch", "views_task"),
    ("TASK_RECOVER_PRELAUNCH", "task-recover-prelaunch", "views_task"),
    ("DEPENDENCIES", "dependencies", "views_task"),
    ("TASK_QUEUE_CONTROL", "task-queue-control", "views_task"),
    ("GROUP_LIST", "group-list", "views_queue"),
    ("GROUP_SHOW", "group-show", "views_queue"),
    ("GROUP_STATE_CHANGE", "group-state-change", "views_queue"),
    ("GROUP_RETRY", "group-retry", "views_queue"),
    ("GROUP_CANCEL", "group-cancel", "views_queue"),
    ("GROUP_WORKER_CHANGE", "group-worker-change", "views_queue"),
    ("GROUP_MACHINES", "group-machines", "views_queue"),
    ("GROUP_PROGRESS_POLICY", "group-progress-policy", "views_queue"),
    ("MACHINES", "machines", "views_health"),
    ("AGENT_OPERATION", "agent-operation", "views_health"),
    ("AGENT_STATUS", "agent-status", "views_health"),
    ("AGENT_CONFIG", "agent-config", "views_health"),
    ("AGENT_READINESS", "agent-readiness", "views_health"),
    ("IDLE_JOB", "idle-job", "views_health"),
    ("SCHEDULER_DIAGNOSTICS", "scheduler-diagnostics", "views_health"),
    ("MACHINE_INIT", "machine-init", "views_lifecycle"),
    ("PROJECT_OPERATION", "project-operation", "views_lifecycle"),
    ("PROJECT_REGISTER", "project-register", "views_lifecycle"),
    ("PROJECT_LIST", "project-list", "views_lifecycle"),
    ("CPU_LANE", "cpu-lane", "views_health"),
    ("GPU_POLICY", "gpu-policy", "views_health"),
    ("UPGRADE_REGISTRY_STATUS", "upgrade-registry-status", "views_admin"),
    ("UPGRADE_ADVANCE", "upgrade-advance", "views_admin"),
    ("UPGRADE_PROJECT", "upgrade-project", "views_admin"),
    ("UPGRADE_REPAIR", "upgrade-repair", "views_admin"),
    ("SUBMISSION", "submission", "views_task"),
    ("CONTEXT", "context", "views_lifecycle"),
    ("DOCTOR_VERIFY", "doctor-verify", "views_admin"),
    ("DOCTOR_REPAIR", "doctor-repair", "views_admin"),
    ("MACHINE_IDENTITY_DIAGNOSIS", "machine-identity-diagnosis", "views_health"),
    ("CLEAN", "clean", "views_admin"),
    ("CONFIG", "config", "views_lifecycle"),
    ("TASK_WAIT", "task-wait", "views_task"),
    ("STATUS", "status", "views_health"),
    ("MACHINE_SHOW", "machine-show", "views_health"),
    ("OPERATION", "operation", "views_admin"),
    ("TASK_ATTEMPTS", "task-attempts", "views_admin"),
    ("TASK_ATTEMPT_SHOW", "task-attempt-show", "views_admin"),
    ("TASK_LOG_READ", "task-log-read", "views_admin"),
    ("AGENT_RESERVATIONS", "agent-reservations", "views_health"),
    ("READY_INSPECT", "ready-inspect", "views_admin"),
    ("PROJECT_BINDING", "project-binding", "views_admin"),
    ("PROJECT_UP", "project-up", "views_lifecycle"),
    ("PROJECT_DOWN", "project-down", "views_lifecycle"),
    ("MACHINE_STATUS", "machine-status", "views_health"),
    ("MACHINE_DOCTOR", "machine-doctor", "views_health"),
    ("PROJECT_DOCTOR", "project-doctor", "views_health"),
    ("SUMMARY", "summary", "views_task"),
    ("HISTORY", "history", "views_task"),
    ("TASK_WHY", "task-why", "views_task"),
    ("BATCH_MUTATION", "batch-mutation", "views_task"),
    ("MULTI_WAIT", "multi-wait", "views_task"),
    ("QUEUE", "queue", "views_queue"),
    ("MOUNT_QUALIFICATION", "mount-qualification", "views_admin"),
)


class _SampleEnum(Enum):
    ALPHA = "alpha"


@dataclass(frozen=True, slots=True)
class _SamplePayload:
    task_id: str
    root: Path
    mode: _SampleEnum
    reason: ReasonRef
    coverage: CoverageEnvelope
    meta: MappingProxyType[str, object]
    tags: tuple[str, ...]
    flags: frozenset[str]


def test_output_kind_exact_61_contract_table() -> None:
    assert len(_EXPECTED_OUTPUT_KINDS) == 61
    assert len(OutputKind) == 61
    assert len(OUTPUT_CONTRACTS) == 61

    actual = [(member.name, member.value, OUTPUT_CONTRACTS[member].view_module) for member in OutputKind]
    assert actual == list(_EXPECTED_OUTPUT_KINDS)

    for member in OutputKind:
        contract = OUTPUT_CONTRACTS[member]
        assert isinstance(contract, OutputContract)
        assert contract.renderer_name == f"render_{member.value.replace('-', '_')}"


def test_registry_has_no_bare_json_or_rich_or_legacy_imports() -> None:
    output_dir = (
        Path(__file__).absolute().parents[4] / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli" / "output"
    )
    for py_file in sorted(output_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "json", f"{py_file.name}: bare json import forbidden"
                    assert alias.name != "rich" and not alias.name.startswith("rich.")
                    assert alias.name != "fcntl"
                    assert not alias.name.startswith("qqtools.plugins.qexp.")
                    assert not alias.name.startswith("qqtools.plugins.qexp")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                assert node.module != "json", f"{py_file.name}: bare json import forbidden"
                assert node.module != "rich" and not node.module.startswith("rich.")
                assert node.module != "fcntl"
                assert not node.module.startswith("qqtools.plugins.qexp.")
                assert not node.module.startswith("qqtools.plugins.qexp")
            elif isinstance(node, ast.Attribute) and node.attr == "resolve":
                raise AssertionError(f"{py_file.name}:{node.lineno}: Path.resolve() forbidden")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "qqtools.plugins.qexp" not in node.value, (
                    f"{py_file.name}:{node.lineno}: hardcoded package path forbidden"
                )


def test_serialize_json_and_details_byte_identical() -> None:
    cov = CoverageEnvelope(
        state=CoverageState.PARTIAL,
        verdict=ProofVerdict.INCOMPLETE,
        reason=ReasonRef("projections", "pending_writes"),
        omitted_count=2,
    )
    payload = _SamplePayload(
        task_id="lf-stab-01-mix-c-s233",
        root=Path("/shared/proj"),
        mode=_SampleEnum.ALPHA,
        reason=ReasonRef("machine", "gpu_occupied"),
        coverage=cov,
        meta=MappingProxyType({"count": 0, "ok": True}),
        tags=("a", "b"),
        flags=frozenset({"z", "a"}),
    )
    out = CliOutput(kind=OutputKind.TASK_SHOW, payload=payload, quiet_lines=("lf-stab-01-mix-c-s233",))
    ctx_brief = RenderContext(format="json", details=False)
    ctx_details = RenderContext(format="json", details=True)

    rendered_brief = render(out, ctx_brief)
    rendered_details = render(out, ctx_details)
    assert rendered_brief == rendered_details
    assert rendered_brief == serialize_json(payload)

    parsed = decode_strict_json(rendered_brief.encode("utf-8"), max_bytes=65536)
    assert parsed["task_id"] == "lf-stab-01-mix-c-s233"
    assert parsed["root"] == "/shared/proj"
    assert parsed["mode"] == "alpha"
    assert parsed["reason"] == {"namespace": "machine", "code": "gpu_occupied"}
    assert parsed["coverage"]["state"] == "partial"
    assert parsed["coverage"]["verdict"] == "incomplete"
    assert parsed["coverage"]["reason"] == {"namespace": "projections", "code": "pending_writes"}
    assert parsed["meta"] == {"count": 0, "ok": True}
    assert parsed["tags"] == ["a", "b"]
    assert parsed["flags"] == ["a", "z"]

    compact = serialize_json(payload, indent=None)
    assert "\n" not in compact
    assert decode_strict_json(compact.encode("utf-8"), max_bytes=65536) == parsed

    with pytest.raises(StrictJsonError):
        serialize_json({"bad": float("nan")})


def test_render_quiet_custom_renderer_lazy_load_and_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    out = CliOutput(
        kind=OutputKind.CONTEXT,
        payload={"project": "/shared/proj"},
        quiet_lines=("/shared/proj",),
    )
    assert render(out, RenderContext(format="human", quiet=True)) == "/shared/proj"

    # Missing view module fails closed with LookupError (never dumps raw Tier-3 dicts).
    previous_custom = output_registry._CUSTOM_RENDERERS.pop(OutputKind.CONTEXT, None)
    previous_mod = output_registry._LOADED_VIEW_MODULES.pop("views_lifecycle", None)
    try:

        def _missing_view(module_name: str) -> object:
            raise LookupError(f"View module {module_name!r} is unavailable.")

        monkeypatch.setattr(output_registry, "_import_view_module", _missing_view)
        with pytest.raises(LookupError, match="views_lifecycle"):
            render(out, RenderContext(format="human", quiet=False))

        # Controlled substitute view module resolves lazily via RENDERERS mapping.
        fake_mod = SimpleNamespace(
            RENDERERS={OutputKind.CONTEXT: lambda p, ctx: f"lazy={p['project']}:d={ctx.details}"}
        )
        monkeypatch.setattr(output_registry, "_import_view_module", lambda _module_name: fake_mod)
        assert render(out, RenderContext(format="human", details=True)) == "lazy=/shared/proj:d=True"

        # Explicit registration overrides loaded view module deterministically.
        register_renderer(OutputKind.CONTEXT, lambda p, ctx: f"ctx={p['project']}:d={ctx.details}")
        assert render(out, RenderContext(format="human", details=False)) == "ctx=/shared/proj:d=False"
    finally:
        output_registry._CUSTOM_RENDERERS.pop(OutputKind.CONTEXT, None)
        if previous_custom is not None:
            output_registry._CUSTOM_RENDERERS[OutputKind.CONTEXT] = previous_custom
        output_registry._LOADED_VIEW_MODULES.pop("views_lifecycle", None)
        if previous_mod is not None:
            output_registry._LOADED_VIEW_MODULES["views_lifecycle"] = previous_mod


def test_format_reason_ref_all_namespaces_and_fallback() -> None:
    assert format_reason_ref(None) == "\u2014"
    samples = (
        ("storage", "missing_lock_file"),
        ("project", "unsupported_project_format"),
        ("projections", "pending_writes"),
        ("machine", "gpu_occupied"),
        ("execution", "process_absent"),
        ("agent", "progress_evidence_stale"),
        ("isolation", "oneshot_timeout"),
        ("query", "concurrent_transition"),
        ("activation", "activation_error"),
        ("notification", "delivery_failed"),
        ("cli", "ambiguous_target"),
        ("task", "already_terminal"),
        ("gather", "slot_occupied"),
    )
    for ns, code in samples:
        text = format_reason_ref(ReasonRef(ns, code))
        assert text and text != "\u2014"
        assert "_" not in text

    unknown = format_reason_ref(ReasonRef("machine", "custom_new_reason"))
    assert unknown == "Machine: custom new reason"


def test_style_context_led_rail_anchors_and_modes() -> None:
    tty_uni = StyleContext(color=True, unicode=True, width=120, is_tty=True)
    tty_ascii = StyleContext(color=True, unicode=False, width=120, is_tty=True)
    plain = StyleContext(color=False, unicode=True, width=120, is_tty=False)
    nocolor_tty = StyleContext(color=False, unicode=True, width=120, is_tty=True)

    assert status_led("running", tty_uni) == f"{GREEN}\u25cf{RESET} "
    assert status_led("starting", tty_uni) == f"{CYAN}\u25cf{RESET} "
    assert status_led("degraded", tty_uni) == f"{YELLOW}\u25cf{RESET} "
    assert status_led("blocked", tty_uni) == f"{RED}\u25cf{RESET} "
    assert status_led("stopped", tty_uni) == f"{DIM}\u25cb{RESET} "
    assert status_led("succeeded", tty_uni) == f"{GREEN}\u2713{RESET} "
    assert status_led("completed", tty_uni) == f"{GREEN}\u2713{RESET} "

    assert status_led("running", tty_ascii) == ""
    assert status_led("succeeded", tty_ascii) == f"{GREEN}[ok]{RESET} "
    assert status_led("running", plain) == ""
    assert status_led("succeeded", nocolor_tty) == ""

    assert rail_indent("context", tty_uni) == "  context"
    assert rail_indent("", tty_uni) == ""
    assert rail_indent("context", tty_ascii) == "context"
    assert rail_indent("context", plain) == "context"

    assert list_anchor(True, tty_uni) == f"  {GREEN}\u25cf{RESET} "
    assert list_anchor(False, tty_uni) == f"  {DIM}\u25cb{RESET} "
    assert list_anchor(True, tty_ascii) == "  * "
    assert list_anchor(False, plain) == "  - "

    assert spinner_glyph(0, tty_uni) == "\u280b"
    assert spinner_glyph(0, tty_ascii) == "|"

    styled = f"{BOLD}GPU{RESET} \u4e2d\u6587"
    assert strip_ansi(styled) == "GPU \u4e2d\u6587"
    assert display_width(styled) == 8
    assert display_width("e\u0301") == 1
    assert char_width("\u034f") == 0
    assert display_width("a\u034fb") == 2
    cgj_table = render_table(
        Table(columns=(TableColumn("Name"), TableColumn("Val")), rows=(("a\u034fb", "1"), ("xy", "2"))),
        plain,
    )
    table_lines = cgj_table.splitlines()
    assert display_width(table_lines[2][: table_lines[2].index("1")]) == display_width(
        table_lines[3][: table_lines[3].index("2")]
    )


def test_hero_cue_context_legend_section_and_placeholder() -> None:
    assert format_placeholder(None) == "\u2014"
    assert format_placeholder("") == "\u2014"
    assert format_placeholder(0) == "0"
    assert format_placeholder("0 free") == "0 free"
    assert format_placeholder("none") == "none"

    tty = StyleContext(color=True, unicode=True, width=80, is_tty=True)
    plain_ascii = StyleContext(color=False, unicode=False, width=40, is_tty=False)

    hero_text = render_hero(Hero(state="running", title="qexp agent v2.0", scalar="PID 4321", subtitle="healthy"), tty)
    lines = hero_text.splitlines()
    assert lines[0].startswith(f"{GREEN}\u25cf{RESET} ")
    assert lines[1].startswith("  ")

    cue_uni = render_cue(Cue(text="CLI is newer", command="qexp agent restart"), tty)
    assert f"{YELLOW}\u203a{RESET}" in cue_uni
    assert "qexp agent restart" in strip_ansi(cue_uni)
    assert YELLOW not in cue_uni.replace(f"{YELLOW}\u203a{RESET}", "")

    cue_wrapped = render_cue(
        Cue(text="Unsupervised active claim", command="qexp cancel full-task-id-0123456789"), plain_ascii
    )
    assert cue_wrapped.startswith("  -> ")
    assert "\n    qexp cancel full-task-id-0123456789" in cue_wrapped

    # Copyable cue command preserves shell-escaped backslashes verbatim (no double escaping).
    quoted_cmd = "qexp show --project '/tmp/a\\b'"
    cue_verbatim = render_cue(Cue(text="Inspect", command=quoted_cmd), tty)
    assert quoted_cmd in strip_ansi(cue_verbatim)

    ctx_line = render_context_line(ContextLine(items=("Machine g3", "GPUs 0 reserved", "Projects 2 enabled")), tty)
    assert "\u00b7" in strip_ansi(ctx_line)
    assert ctx_line.startswith("  ")

    legend_text = render_legend(Legend(items=(("1", "Agent active"),), title="Legend"), plain_ascii)
    assert "Legend" in legend_text and "1 Agent active" in legend_text

    sec_text = render_kv_details(Section(title="Details", fields=(("Free", 0), ("Unknown", None))), plain_ascii)
    assert "Free" in sec_text and "0" in sec_text
    assert "--" in sec_text
    assert "\u2014" not in sec_text
    sec_uni = render_kv_details(Section(title="Details", fields=(("Free", 0), ("Unknown", None))), tty)
    assert "\u2014" in sec_uni


def test_format_display_path_collision_safe_and_no_elide_guards() -> None:
    tty = StyleContext(color=True, unicode=True, width=80, is_tty=True)
    nocolor_tty = StyleContext(color=False, unicode=True, width=80, is_tty=True)
    non_tty = StyleContext(color=False, unicode=True, width=80, is_tty=False)
    long_path = "/mnt/cluster/team/experiments/2026/proj-alpha"

    elided = format_display_path(long_path, max_width=24, style=tty)
    assert "\u2026" in elided
    assert elided.startswith("/mnt/")
    assert elided.endswith("proj-alpha")
    assert display_width(elided) <= 24

    # Never truncates when allow_elide=False, uncolored TTY, style=None, or non-TTY.
    assert format_display_path(long_path, max_width=24, style=tty, allow_elide=False) == long_path
    assert format_display_path(long_path, max_width=24, style=nocolor_tty, allow_elide=True) == long_path
    assert format_display_path(long_path, max_width=24, style=None, allow_elide=True) == long_path
    assert format_display_path(long_path, max_width=24, style=non_tty, allow_elide=True) == long_path

    # Very narrow max_width preserves complete basename segment (no char slicing).
    very_narrow = format_display_path(long_path, max_width=8, style=tty)
    assert very_narrow.endswith("proj-alpha")

    # Single-segment long basename is never sliced.
    assert format_display_path("very-long-single-basename", max_width=8, style=tty) == "very-long-single-basename"

    # Control characters are escaped once (not double-escaped) in both single and list helpers.
    ctrl_path = "/mnt/a\nb"
    assert format_display_path(ctrl_path, max_width=None, style=tty) == "/mnt/a\\nb"
    assert format_display_paths([ctrl_path], max_width=None, style=tty) == ["/mnt/a\\nb"]
    assert format_display_paths(["/mnt/x/y/a\nb"], max_width=80, style=tty) == ["/mnt/x/y/a\\nb"]

    # Distinct paths that would collapse to the same elided string stay full and distinct.
    p1 = "/mnt/cluster/area-a/shared/same-leaf"
    p2 = "/mnt/cluster/area-b/shared/same-leaf"
    rendered = format_display_paths([p1, p2], max_width=20, style=tty)
    assert rendered == [p1, p2]

    # Duplicate identical paths may elide identically without expanding unnecessarily.
    dup = format_display_paths([long_path, long_path], max_width=24, style=tty)
    assert dup[0] == dup[1] and "\u2026" in dup[0]


def test_table_never_truncates_copyable_task_ids_at_80_cols() -> None:
    full_id = "exp-2026-12-22-very-long-copyable-task-id-mix-c-s233-seed42"
    table = Table(
        columns=(
            TableColumn("Task ID", copyable_id=True),
            TableColumn("State"),
            TableColumn("Notes", max_width=40),
        ),
        rows=((full_id, "running", "this is a long free-text description that may truncate cleanly"),),
    )
    style_80 = StyleContext(color=False, unicode=True, width=80, is_tty=True)
    rendered = render_table(table, style_80)
    assert full_id in rendered

    # Extremely narrow table degrades to CardList and preserves the full copyable ID.
    style_50 = StyleContext(color=False, unicode=True, width=50, is_tty=True)
    card_rendered = render_table(table, style_50)
    assert f"Task ID: {full_id}" in card_rendered

    empty_cards = render_card_list(CardList(items=(), empty_message="Nothing here."), style_80)
    assert empty_cards == "Nothing here."


def test_progress_bar_width_threshold_and_below_100_guard() -> None:
    assert format_progress_percent(999, 1000) == "<100%"
    assert format_progress_percent(1000, 1000) == "100%"
    assert format_progress_percent(0, 0) == "\u2014"

    wide = StyleContext(color=False, unicode=True, width=60, is_tty=True)
    narrow = StyleContext(color=False, unicode=True, width=59, is_tty=True)
    wide_ascii = StyleContext(color=False, unicode=False, width=80, is_tty=True)

    assert (
        render_progress_bar(2, 4, style=wide) == "[\u2588\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591\u2591]   2/4"
    )
    assert render_progress_bar(2, 4, style=narrow) == "2/4"
    narrow_color = StyleContext(color=True, unicode=True, width=59, is_tty=True)
    assert render_progress_bar(2, 4, style=narrow_color) == "2/4"
    assert render_progress_bar(999, 1000, style=wide).startswith(
        "[\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u258c]"
    )
    assert render_progress_bar(999, 1000, style=wide_ascii).startswith("[#########-] 999/1000"[:12])
    assert ProgressBar(2, 4).width == 10

    pct_bar = render_progress_bar(
        25100,
        48000,
        width=10,
        style=wide,
        label=format_progress_percent(25100, 48000),
        label_width=4,
        show_bar=True,
    )
    assert pct_bar == "[\u2588\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591\u2591]  52%"
    assert (
        render_progress_bar(
            25100,
            48000,
            style=wide,
            label=format_progress_percent(25100, 48000),
            show_bar=False,
        )
        == "52%"
    )
    assert (
        render_progress_bar(
            999,
            1000,
            width=8,
            style=wide,
            label=format_progress_percent(999, 1000),
            label_width=4,
            show_bar=True,
        )
        == "[\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u258c] <100%"
    )
    assert (
        render_progress_bar(
            1000,
            1000,
            width=8,
            style=wide,
            label=format_progress_percent(1000, 1000),
            label_width=4,
            show_bar=True,
        )
        == "[\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2588] 100%"
    )


def test_hints_quoting_project_omission_max2_and_equivalence_filter() -> None:
    task_id = "lf-stab-01-mix-c-s233-full-id"
    quoted = format_command_hint(
        "show",
        task_id,
        project_path="/shared/my project",
        omit_project=False,
    )
    assert quoted == f"qexp show {task_id} --project '/shared/my project'"

    omitted = format_command_hint("show", task_id, project_path="/shared/proj", omit_project=True)
    assert omitted == f"qexp show {task_id}"

    forced = format_command_hint(
        "admin check",
        project_path="/shared/proj",
        omit_project=True,
        require_explicit_project=True,
    )
    assert forced == "qexp admin check --project /shared/proj"

    # Max 2 hints and semantic equivalence filtering vs progressive drill-down.
    show_hints = build_next_hints(
        OutputKind.TASK_SHOW,
        {"task_id": task_id, "phase": "running"},
        current_command=f"qexp show {task_id}",
        project_path="/shared/proj",
        omit_project=True,
    )
    assert len(show_hints) == 2
    assert f"qexp logs {task_id} -f" in show_hints
    assert f"qexp show {task_id} --details" in show_hints

    # Equivalent logs invocation (-n 50 vs --tail 50) is filtered while -f stays allowed.
    why_hints = build_next_hints(
        OutputKind.TASK_WHY,
        {"task_id": task_id, "phase": "failed", "has_log": True},
        current_command=f"qexp logs -n 100 {task_id}",
        project_path="/shared/proj",
        omit_project=True,
    )
    assert len(why_hints) == 2
    assert all("--tail 100" not in cmd for cmd in why_hints)
    assert f"qexp retry {task_id}" in why_hints

    # Unsupervised active claim surfaces exact copyable cancel --supersede-attempt on WHY and BATCH_MUTATION.
    unsup_hints = build_next_hints(
        OutputKind.TASK_WHY,
        {
            "task_id": task_id,
            "phase": "running",
            "unsupervised_claim": True,
            "unsupervised_attempt_id": "att-0001-xyz",
        },
        project_path="/shared/proj",
        omit_project=True,
    )
    assert unsup_hints[0] == f"qexp cancel {task_id} --supersede-attempt att-0001-xyz"

    batch_unsup = build_next_hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": "cancel",
            "task_id": task_id,
            "skipped_count": 1,
            "unsupervised_active_claim": True,
            "unsupervised_attempt_id": "att-0002-abc",
        },
        project_path="/shared/proj",
        omit_project=True,
    )
    assert batch_unsup[0] == f"qexp cancel {task_id} --supersede-attempt att-0002-abc"

    # HISTORY continuation preserves --phase, --group, and --page-size alongside --cursor.
    hist_hints = build_next_hints(
        OutputKind.HISTORY,
        {
            "next_cursor": "cur-tok-123",
            "phase": "failed",
            "group": "sweep-a",
            "page_size": 25,
        },
        project_path="/shared/proj",
        omit_project=True,
    )
    assert hist_hints[0] == "qexp history --cursor cur-tok-123 --phase failed --group sweep-a --page-size 25"

    # Implicit project equivalence filters `/shared/proj` and `/shared/proj/.qexp/`.
    dup_details = build_next_hints(
        OutputKind.TASK_SHOW,
        {"task_id": task_id, "phase": "running"},
        current_command=f"qexp show {task_id} --details --project /shared/proj",
        project_path="/shared/proj",
        omit_project=True,
    )
    assert all("--details" not in cmd for cmd in dup_details)
    assert f"qexp logs {task_id} -f" in dup_details

    dup_qexp_slash = build_next_hints(
        OutputKind.TASK_SHOW,
        {"task_id": task_id, "phase": "running"},
        current_command=f"qexp show {task_id} --details --project /shared/proj/.qexp/",
        project_path="/shared/proj",
        omit_project=True,
    )
    assert all("--details" not in cmd for cmd in dup_qexp_slash)

    # render_next_hints enforces hard ceiling of at most 2 commands even if max_hints > 2.
    rendered_hints = render_next_hints(
        [HintSpec("qexp ps"), HintSpec("qexp queue"), HintSpec("qexp history")],
        style=StyleContext(color=False, unicode=True, is_tty=False),
        max_hints=5,
    )
    assert rendered_hints == ["Next: qexp ps", "Next: qexp queue"]


def test_truncate_middle_text_boundaries_graphemes_and_wide_ellipsis() -> None:
    # No-op when input fits.
    assert truncate_middle_text("short-name", 10) == "short-name"
    assert truncate_middle_text("short-name", 20) == "short-name"

    # Non-positive limit returns empty string.
    assert truncate_middle_text("abcdef", 0) == ""
    assert truncate_middle_text("abcdef", -3) == ""
    assert truncate_middle_text("\u0301", 0) == ""

    # Exact integer split preserves ~1/3 head and ~2/3 tail.
    sample = "ZF-ARCH-01-W1B-mu-M_Q-600ep-L1-s233"
    elided_22 = truncate_middle_text(sample, 22)
    assert elided_22 == "ZF-ARCH\u2026-600ep-L1-s233"
    assert display_width(elided_22) == 22

    # ASCII multi-character ellipsis and limit <= display_width(ellipsis).
    elided_ascii = truncate_middle_text(sample, 22, ellipsis="...")
    assert elided_ascii.startswith("ZF-ARC...") and elided_ascii.endswith("600ep-L1-s233")
    assert display_width(elided_ascii) <= 22
    assert truncate_middle_text("abcdef", 2, ellipsis="...") == ".."
    assert truncate_middle_text("abcdef", 3, ellipsis="...") == "..."
    assert truncate_middle_text("abcdef", 1) == "\u2026"
    assert truncate_middle_text("abcdef", 2) == "\u2026f"

    # Wide CJK / multi-codepoint ellipsis never exceeds limit.
    assert truncate_middle_text("abcdef", 1, ellipsis="中文") == ""
    assert truncate_middle_text("abcdef", 2, ellipsis="中文") == "中"
    assert truncate_middle_text("abcdef", 3, ellipsis="中文") == "中"
    assert truncate_middle_text("abcdef", 1, ellipsis="e\u0301x") == "e\u0301"

    # CJK double-width chars, combining marks, and ZWJ emoji clusters stay intact within limit.
    cjk = "实验名称前缀-模型参数-后缀结果"
    for lim in range(0, display_width(cjk) + 2):
        out = truncate_middle_text(cjk, lim)
        assert display_width(out) <= lim
    zwj = "prefix-\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466-suffix"
    for lim in range(0, display_width(zwj) + 2):
        out = truncate_middle_text(zwj, lim)
        assert display_width(out) <= lim
        # Never leaves a dangling ZWJ scalar at the start or end.
        assert not out.startswith("\u200d") and not out.endswith("\u200d")
