import builtins
from io import StringIO

from qqtools.plugins.qexp.commands import watch_renderer


def test_append_viewer_sanitizes_input_and_suppresses_unchanged_blocks(monkeypatch):
    monkeypatch.setattr(watch_renderer, "_terminal_size", lambda: (40, 8))
    output = StringIO()
    renderer = watch_renderer.WatchRenderer(output)
    renderer.render({"revision": 1}, "Stage: train\x1b[31m\nMessage: hello")
    first = output.getvalue()
    assert "Stage: train" in first
    assert "\x1b" not in first
    renderer.render({"revision": 1}, "Stage: train\x1b[31m\nMessage: hello")
    assert output.getvalue() == first
    renderer.render({"revision": 2}, "Stage: train\x1b[31m\nMessage: hello")
    assert output.getvalue() == first
    renderer.render({"revision": 2, "phase": "succeeded"}, "Stage: validation")
    assert output.getvalue().count("Stage:") == 2


def test_ansi_viewer_clears_owned_rows_after_resize(monkeypatch):
    sizes = iter(((20, 5), (12, 5)))
    monkeypatch.setattr(watch_renderer, "_terminal_size", lambda: next(sizes))
    output = StringIO()
    renderer = watch_renderer.WatchRenderer(output)
    renderer._backend = "ansi"
    renderer._cursor_up = "\x1b[A"
    renderer._clear_line = "\x1b[K"
    renderer.render({"revision": 1}, "First row\nSecond row\nThird row")
    first = output.getvalue()
    renderer.render({"revision": 2}, "New row")
    second = output.getvalue()[len(first) :]
    assert second.count("\x1b[A") == 2
    assert second.count("\x1b[K") == 3
    assert second.endswith("New row")


def test_rich_import_failure_uses_ansi_without_touching_payload(monkeypatch):
    monkeypatch.setattr(watch_renderer, "_cursor_capabilities", lambda _stdout: ("\x1b[A", "\x1b[K"))
    original_import = builtins.__import__

    def missing_rich(name, *args, **kwargs):
        if name.startswith("rich."):
            raise ImportError("Rich unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_rich)
    output, errors = StringIO(), StringIO()
    renderer = watch_renderer.WatchRenderer(output, errors)
    assert renderer._backend == "ansi"
    assert errors.getvalue().count("Rich renderer unavailable") == 1


def test_rich_runtime_failure_falls_back_to_append_and_reports_once(monkeypatch):
    monkeypatch.setattr(watch_renderer, "_terminal_size", lambda: (40, 8))
    output, errors = StringIO(), StringIO()
    renderer = watch_renderer.WatchRenderer(output, errors)
    renderer._backend = "rich"

    def fail(_lines):
        raise RuntimeError("render failed")

    monkeypatch.setattr(renderer, "_render_rich", fail)
    payload = {"phase": "running", "progress": {"reported_at": "before"}}
    renderer.render(payload, "Stage: train")
    assert renderer._backend == "append"
    assert "Stage: train" in output.getvalue()
    assert errors.getvalue().count("terminal renderer failed") == 1
    first = output.getvalue()
    renderer.render(payload, "Stage: train")
    assert output.getvalue() == first


def test_append_viewer_redraws_overall_only_changes(monkeypatch):
    monkeypatch.setattr(watch_renderer, "_terminal_size", lambda: (80, 12))
    output = StringIO()
    renderer = watch_renderer.WatchRenderer(output)
    first = {
        "phase": "running",
        "selected_progress_protocol_version": 3,
        "progress_scoped": {"progress": {"overall": {"current": 1}}},
    }
    renderer.render(first, "Overall: 1 step")
    second = {**first, "progress_scoped": {"progress": {"overall": {"current": 2}}}}
    renderer.render(second, "Overall: 2 step")
    assert "Overall: 1 step" in output.getvalue()
    assert "Overall: 2 step" in output.getvalue()
    before = output.getvalue()
    renderer.render(second, "Overall: 2 step")
    assert output.getvalue() == before


class _FakeTty(StringIO):
    def isatty(self) -> bool:
        return True


def test_ansi_tty_watch_renderer_sanitizes_before_semantic_coloring(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(watch_renderer, "_terminal_size", lambda: (80, 12))
    monkeypatch.setattr(watch_renderer, "_cursor_capabilities", lambda _stdout: ("\x1b[A", "\x1b[K"))
    output = _FakeTty()
    renderer = watch_renderer.WatchRenderer(output)
    renderer._backend = "ansi"
    renderer.render(
        {"revision": 1, "phase": "running"},
        "Task ID: task-1\nName: evil\x1b[31m_name\nState: running\nNext: qexp task logs task-1",
    )
    rendered = output.getvalue()
    assert "Name: evil [31m_name" in rendered
    assert "State: \x1b[36mrunning\x1b[0m" in rendered
    assert "\x1b[2mNext: qexp task logs task-1\x1b[0m" in rendered


def test_rich_tty_watch_renderer_renders_untrusted_markup_literally(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(watch_renderer, "_terminal_size", lambda: (80, 12))
    monkeypatch.setattr(watch_renderer, "_cursor_capabilities", lambda _stdout: ("\x1b[A", "\x1b[K"))
    output = _FakeTty()
    renderer = watch_renderer.WatchRenderer(output)
    if renderer._backend != "rich":
        return
    captured_rows = []

    class _DummyTable:
        def add_column(self, **_kwargs):
            pass

        def add_row(self, item):
            captured_rows.append(item)

    class _DummyLive:
        def start(self, **_kwargs):
            pass

        def update(self, _table, **_kwargs):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(renderer._rich_table, "grid", lambda **_kwargs: _DummyTable())
    renderer._rich_live = _DummyLive()
    renderer.render(
        {"revision": 1, "phase": "failed"},
        "Name: [red]evil[/red]\x1b[32m\nState: failed",
    )
    assert renderer._color_enabled is True
    assert captured_rows[0].plain == "Name: [red]evil[/red] [32m"
    assert captured_rows[1].plain == "State: failed"
    assert any(span.style == "red" for span in captured_rows[1].spans)


def test_watch_renderer_disables_color_when_no_color_set(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(watch_renderer, "_terminal_size", lambda: (80, 12))
    monkeypatch.setattr(watch_renderer, "_cursor_capabilities", lambda _stdout: ("\x1b[A", "\x1b[K"))
    output = _FakeTty()
    renderer = watch_renderer.WatchRenderer(output)
    assert renderer._color_enabled is False
    renderer._backend = "ansi"
    renderer.render({"revision": 1, "phase": "running"}, "State: running")
    assert "\x1b[36m" not in output.getvalue()
