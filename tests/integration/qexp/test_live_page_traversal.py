"""Live Task and history pages share progress rules but expose different row contracts."""

import base64
import json
from datetime import datetime

import pytest

from qqtools.plugins.qexp import submit, task_list_observation
from qqtools.plugins.qexp.runtime import tasks
from qqtools.plugins.qexp.runtime.dependencies import DependencyObservation
from qqtools.plugins.qexp.runtime.observation import api, projection
from qqtools.plugins.qexp.runtime.observation.local_cache import LocalObservationCache
from qqtools.plugins.qexp.runtime.observation.maintenance import request_rebuild
from qqtools.plugins.qexp.runtime.paths import task_path
from qqtools.plugins.qexp.runtime.project_format import project_id
from tests.helpers.qexp_discovery import isolated_group
from tests.integration.qexp.test_task_observation import change, finish_build, seed

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

FIRST, SECOND, THIRD = "task00000001", "task00000002", "task00000003"
STAMP = "2026-12-07T01:00:00Z"


@pytest.fixture(params=[api.list_tasks_page, api.list_history_page])
def page(request):
    return request.param


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    cfg = isolated_group(tmp_path, tail=0)
    monkeypatch.setattr(tasks, "utc_now", lambda: STAMP)
    submit(cfg, ["true"], task_id=FIRST, name="Selected", group="experiment", requested_gpus=0, requested_cpus=3)
    change(cfg, FIRST, "failed")
    return cfg


def trace_reads(monkeypatch):
    calls = []

    def record(owner, method, label):
        original = getattr(owner, method)

        def traced(*args, **kwargs):
            calls.append(label)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, method, traced)

    record(tasks, "load_task", "load")
    record(DependencyObservation, "gate", "gate")
    record(projection, "check_read", "check")
    record(task_list_observation, "enrich_task_rows", "location")
    record(task_list_observation, "read_attempt_summary_fields", "summary")
    record(task_list_observation, "load_task", "reread")
    return calls


@pytest.mark.parametrize("mode", ["default", "dependency", "empty", "resources", "location", "history"])
def test_row_contract_and_read_order(cfg, monkeypatch, mode):
    task = tasks.load_task(cfg, FIRST)
    expected = projection.build_task_view(task)
    trace = ["load", "check"]
    options = {}
    read = api.list_tasks_page
    if mode == "history":
        read = api.list_history_page
        expected.update(
            lane="cpu",
            requested_gpus=0,
            requested_cpus=3,
            phase_changed_at=STAMP,
            started_at=None,
            finished_at=None,
            exit_code=None,
        )
        trace.extend(["summary", "reread"])
    elif mode in ("default", "dependency"):
        if mode == "dependency":
            options["fields"] = ("dependency",)
        expected.update(depends_on_task_ids=[], dependency_state="ready", dependency_reasons=[])
        trace.insert(1, "gate")
    elif mode == "empty":
        options["fields"] = ()
    elif mode == "resources":
        options["fields"] = ("resources",)
        expected.update(lane="cpu", cpus=3)
    else:

        class FrozenTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromisoformat(STAMP).astimezone(tz)

        monkeypatch.setattr(task_list_observation, "datetime", FrozenTime)
        options["fields"] = ("location",)
        (expected,) = task_list_observation.enrich_task_rows(cfg, [task], [expected], options["fields"])
        trace.extend(["location", "reread"])

    calls = trace_reads(monkeypatch)
    result = read(cfg, phase="failed", group="experiment", **options)
    assert result["items"] == [expected]
    assert calls == trace


def test_sparse_tied_batch_resumes_after_skipped_truth_and_full_final(cfg, page, monkeypatch):
    seed(cfg, [SECOND, THIRD])
    change(cfg, SECOND, "succeeded")
    change(cfg, THIRD, "cancelled")
    task_path(cfg.shared_root, FIRST).unlink()
    load = tasks.load_task

    def stale(cfg, key):
        task = load(cfg, key)
        if key == SECOND:
            task.state["projection"] = "queued"
            if page is api.list_tasks_page:
                task.group_name = "other"
        if key == THIRD:
            task.state.pop("phase_changed_at")
        return task

    monkeypatch.setattr(tasks, "load_task", stale)
    calls = trace_reads(monkeypatch)
    history = page is api.list_history_page
    options = {"group": "experiment", "candidate_limit": 2, "page_size": 1}
    first = page(cfg, **options)
    assert first["items"] == []
    assert first["stop_reason"] == "budget_exhausted"
    assert calls == ["load", "load", "check"]
    token = dict(
        project=project_id(cfg.shared_root),
        generation=first["index_generation"],
        v=1,
        phase=None,
        group="experiment",
        order="phase_changed_at-desc-v1" if history else "task_id-asc-v1",
        last=projection._recency_key(SECOND, STAMP) if history else SECOND,
    )
    assert (
        first["next_cursor"]
        == base64.urlsafe_b64encode(json.dumps(token, sort_keys=True, separators=(",", ":")).encode()).decode()
    )
    calls.clear()
    last = page(cfg, cursor=first["next_cursor"], **options)
    assert [item["task_id"] for item in last["items"]] == [THIRD]
    assert last["stop_reason"] == "page_full"
    assert last["next_cursor"]
    if history:
        assert last["items"][0]["phase_changed_at"] == STAMP
        assert calls == ["load", "check", "summary", "reread"]
    else:
        assert calls == ["load", "gate", "check"]
    calls.clear()
    end = page(cfg, cursor=last["next_cursor"], **options)
    assert (end["items"], end["stop_reason"], end["next_cursor"]) == ([], "exhausted", None)
    assert calls == ["check"]


@pytest.mark.parametrize("kind", ["stalled", "duplicate", "invalid", "invalid_tail"])
def test_candidate_batch_validation(cfg, page, kind, monkeypatch):
    history = page is api.list_history_page
    keys = {"stalled": [], "duplicate": [SECOND, SECOND], "invalid": ["../bad"], "invalid_tail": [FIRST, SECOND]}[kind]
    if history:
        rows = [(key, "failed", "bad" if kind == "invalid_tail" and key == SECOND else STAMP) for key in keys]
        monkeypatch.setattr(LocalObservationCache, "query_recency_candidates", lambda *a, **kw: (rows, False))
    else:
        if kind == "invalid_tail":
            keys[-1] = "../bad"
        monkeypatch.setattr(LocalObservationCache, "query_candidates", lambda *a, **kw: (keys, False))

    calls = trace_reads(monkeypatch)
    if kind == "invalid_tail":
        if history:
            with pytest.raises(ValueError, match="isoformat"):
                page(cfg, page_size=1)
            assert calls == []
        else:
            assert page(cfg, page_size=1)["stop_reason"] == "page_full"
            assert calls == ["load", "gate", "check"]
        return
    index = "Task history index" if history else "Task index"
    message = {
        "stalled": f"{index} made no progress within its candidate budget.",
        "duplicate": f"{index} returned candidates out of order.",
        "invalid": "Task index returned an invalid Task ID.",
    }[kind]
    with pytest.raises(api.ObservationError) as error:
        page(cfg)
    assert (error.value.code, error.value.message) == ("index_unavailable", message)
    assert calls == (["load"] if kind == "duplicate" else [])


@pytest.mark.parametrize("kind", ["corrupt", "wrong_id", "view_missing"])
def test_only_missing_truth_is_skipped(cfg, page, monkeypatch, kind):
    if kind == "corrupt":
        task_path(cfg.shared_root, FIRST).write_text("{")
    elif kind == "wrong_id":
        task = tasks.load_task(cfg, FIRST)
        task.task_id = SECOND
        monkeypatch.setattr(tasks, "load_task", lambda *_: task)
    else:

        def missing_view(task):
            raise FileNotFoundError()

        monkeypatch.setattr(projection, "build_task_view", missing_view)
    calls = trace_reads(monkeypatch)
    with pytest.raises(api.ObservationError) as error:
        page(cfg)
    assert (error.value.code, error.value.message) == (
        "index_unavailable",
        f"Task truth for candidate {FIRST!r} is unreadable.",
    )
    assert calls == ["load"]


@pytest.mark.parametrize(
    ("action", "code", "message"),
    [
        ("submit", "index_unavailable", "Task observation index changed during the page read."),
        ("dirty", "index_unavailable", "Task observation index is unavailable."),
        ("rebuilt", "cursor_expired", "Task observation cursor generation has expired."),
    ],
)
def test_changed_evidence_rejects_before_enrichment(cfg, page, monkeypatch, action, code, message):
    load = tasks.load_task
    check = projection.check_read

    def during_load(cfg, key):
        with monkeypatch.context() as patch:
            patch.setattr(tasks, "load_task", load)
            submit(cfg, ["true"], task_id=SECOND)
        return load(cfg, key)

    def before_check(cfg, generation, revision):
        with monkeypatch.context() as patch:
            patch.setattr(tasks, "load_task", load)
            request_rebuild(cfg)
            if action == "rebuilt":
                finish_build(cfg)
        check(cfg, generation, revision)

    if action == "submit":
        monkeypatch.setattr(tasks, "load_task", during_load)
    else:
        monkeypatch.setattr(projection, "check_read", before_check)
    calls = trace_reads(monkeypatch)
    options = {"fields": ("location",)} if page is api.list_tasks_page else {}
    with pytest.raises(api.ObservationError) as error:
        page(cfg, phase="failed", group="experiment", **options)
    assert (error.value.code, error.value.exit_code, error.value.message) == (code, 1, message)
    assert calls == ["load", "check"]


def test_name_cursor_binds_skipped_task_before_gate(cfg, monkeypatch):
    load = tasks.load_task

    def renamed(cfg, key):
        task = load(cfg, key)
        task.name = "selected"
        return task

    monkeypatch.setattr(tasks, "load_task", renamed)
    submit(cfg, ["true"], task_id=SECOND, name="Selected", group="experiment")
    calls = trace_reads(monkeypatch)
    result = api.list_tasks_page(cfg, name="Selected", candidate_limit=1)
    assert result["items"] == []
    assert calls == ["load", "check"]
    token = dict(
        project=project_id(cfg.shared_root),
        generation=result["index_generation"],
        v=2,
        group=None,
        phase=None,
        name="Selected",
        order="task_id-asc-v1",
        last=FIRST,
    )
    assert (
        result["next_cursor"]
        == base64.urlsafe_b64encode(json.dumps(token, sort_keys=True, separators=(",", ":")).encode()).decode()
    )


def test_full_page_does_not_load_remaining_candidates(cfg, page, monkeypatch):
    seed(cfg, [SECOND])
    change(cfg, SECOND, "succeeded")
    calls = trace_reads(monkeypatch)
    result = page(cfg, page_size=1)
    assert [item["task_id"] for item in result["items"]] == [FIRST]
    assert result["stop_reason"] == "page_full"
    assert calls == (
        ["load", "gate", "check"] if page is api.list_tasks_page else ["load", "check", "summary", "reread"]
    )
