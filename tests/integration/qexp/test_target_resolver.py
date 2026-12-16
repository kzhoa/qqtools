from __future__ import annotations

import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, observer
from qqtools.plugins.qexp.cli import target_resolver
from qqtools.plugins.qexp.cli.errors import CliUsageError
from qqtools.plugins.qexp.commands import last_pointer, plumbing
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.observation.api import ObservationError
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.store import atomic_replace


def _cfg(tmp_path: Path) -> RootConfig:
    return RootConfig(tmp_path / ".qexp", tmp_path, "gpu-1", tmp_path / "runtime")


def _task(task_id: str, *, name: str | None = None) -> TaskRecord:
    return TaskRecord.new_ranked(
        task_id=task_id,
        machine="gpu-1",
        name=name,
        spec=TaskSpec(["true"], "/tmp", 1),
        queue_rank=1,
    )


def _write_task(cfg: RootConfig, task_id: str, *, name: str | None = None) -> Path:
    path = shared_paths(cfg.shared_root)["tasks"] / f"{task_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(path, _task(task_id, name=name).to_dict())
    return path


def _raise_index_not_ready(*_args: object, **_kwargs: object) -> object:
    raise ObservationError("index_not_ready", "Task observation index is not ready.")


def test_target_prefix_fallback_uses_bounded_inventory_and_preserves_incomplete_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path)
    candidate = _write_task(cfg, "candidate")
    calls: list[tuple[Path, int]] = []

    def bounded_json_files(directory: Path, limit: int) -> tuple[list[Path], bool]:
        calls.append((directory, limit))
        return [candidate], True

    monkeypatch.setattr(observer, "bounded_json_files", bounded_json_files)

    matches, complete = observer.fallback_task_ids(cfg, "candidate", prefix=True, limit=21)

    assert matches == ["candidate"]
    assert complete is False
    assert calls == [(shared_paths(cfg.shared_root)["tasks"], 200)]


def test_target_name_fallback_does_not_claim_unique_match_with_corrupt_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path)
    _write_task(cfg, "valid-task", name="chosen name")
    corrupt_path = shared_paths(cfg.shared_root)["tasks"] / "corrupt-task.json"
    corrupt_path.write_text("{not-json", encoding="utf-8")

    matches, complete, corrupt = observer.bounded_task_scan(cfg)
    assert corrupt

    assert [record.task_id for record in matches] == ["valid-task"]
    assert complete is False

    monkeypatch.setattr(target_resolver, "read_prefix_candidates", _raise_index_not_ready)
    monkeypatch.setattr(target_resolver.observer, "list_tasks_page", _raise_index_not_ready)
    with pytest.raises(CliUsageError, match="matched multiple Tasks"):
        target_resolver.resolve_target(cfg, cfg.runtime_root, "chosen name", mode="read")


def test_target_prefix_fallback_does_not_resolve_when_inventory_is_incomplete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path)
    candidate = _write_task(cfg, "alpha-task")
    monkeypatch.setattr(target_resolver, "read_prefix_candidates", _raise_index_not_ready)
    monkeypatch.setattr(target_resolver.observer, "list_tasks_page", _raise_index_not_ready)
    monkeypatch.setattr(observer, "bounded_json_files", lambda *_args: ([candidate], True))

    with pytest.raises(CliUsageError, match="ambiguous across full IDs"):
        target_resolver.resolve_target(cfg, cfg.runtime_root, "alpha", mode="read")


def test_plumbing_fallbacks_use_bounded_inventory_and_report_corruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "runtime")
    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
    _write_task(cfg, "valid-task", name="chosen name")
    (tasks_dir / "corrupt-task.json").write_text("{not-json", encoding="utf-8")

    calls: list[tuple[Path, int]] = []
    original = observer.bounded_json_files

    def bounded_json_files(directory: Path, limit: int) -> tuple[list[Path], bool]:
        calls.append((directory, limit))
        return original(directory, limit)

    monkeypatch.setattr(observer, "bounded_json_files", bounded_json_files)

    monkeypatch.setattr(plumbing, "read_prefix_candidates", _raise_index_not_ready)
    monkeypatch.setattr(observer, "list_tasks_page", _raise_index_not_ready)
    prefix_result, code = plumbing._resolve_target_selector(cfg, "valid")
    assert code == 2
    prefix_matches, prefix_complete = prefix_result["candidates"], prefix_result["complete"]
    name_result, code = plumbing._resolve_target_selector(cfg, "chosen name")
    assert code == 2
    matches, complete = name_result["candidates"], name_result["complete"]

    assert prefix_matches == ["valid-task"]
    assert prefix_complete is False
    assert matches == ["valid-task"]
    assert complete is False
    assert calls == [
        (tasks_dir, 200),
        (tasks_dir, 200),
    ]


def test_last_pointer_rejects_task_id_path_components(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    runtime_root = cfg.runtime_root
    project_id = "project-id"
    pointer = last_pointer.pointer_path(runtime_root, project_id)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps({"schema_version": 1, "project_id": project_id, "task_id": "../outside"}),
        encoding="utf-8",
    )

    with pytest.raises(last_pointer.TargetUnavailableError, match="invalid Task ID"):
        last_pointer.read_last_task_id(runtime_root, cfg, project_id=project_id)


def test_last_pointer_requires_regular_project_task(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    path = _write_task(cfg, "selected")
    elsewhere = path.rename(tmp_path / "elsewhere.json")
    path.symlink_to(elsewhere)
    assert last_pointer.record_last_task(cfg.runtime_root, "project-id", "selected") is None
    with pytest.raises(last_pointer.TargetUnavailableError):
        last_pointer.read_last_task_id(cfg.runtime_root, cfg, project_id="project-id")


def test_target_exact_name_and_substring_single_match_auto_resolve_with_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from io import StringIO

    cfg = _cfg(tmp_path)
    _write_task(cfg, "task-unique-1", name="alpha-run")
    monkeypatch.setattr(target_resolver, "read_prefix_candidates", _raise_index_not_ready)

    # 1. Exact-name bounded page (page_size=21) with next_cursor != None and 1 match auto-resolves.
    def exact_single_page(_cfg, *, name=None, page_size=50, **_kwargs):
        if name == "alpha-run":
            assert page_size == 21
            return {"items": [{"task_id": "task-unique-1", "name": "alpha-run"}], "next_cursor": "cur-1"}
        return {"items": [], "next_cursor": None}

    monkeypatch.setattr(target_resolver.observer, "list_tasks_page", exact_single_page)
    exact_err = StringIO()
    resolved_exact = target_resolver.resolve_target(
        cfg,
        cfg.runtime_root,
        "alpha-run",
        mode="read",
        allow_interactive=True,
        stderr=exact_err,
        prompt_fn=lambda _p: pytest.fail("single match must not open picker"),
    )
    assert resolved_exact == "task-unique-1"
    assert "(searched first 21 matching entries)" in exact_err.getvalue()

    # 2. Substring bounded page (page_size=50) with next_cursor != None and 1 match auto-resolves.
    def substr_single_page(_cfg, *, name=None, page_size=50, **_kwargs):
        if name is not None:
            return {"items": [], "next_cursor": None}
        assert page_size == 50
        return {
            "items": [
                {"task_id": "task-unique-1", "name": "alpha-run", "phase": "running"},
                {"task_id": "task-other-2", "name": "beta-run", "phase": "queued"},
            ],
            "next_cursor": "cur-2",
        }

    monkeypatch.setattr(target_resolver.observer, "list_tasks_page", substr_single_page)
    substr_err = StringIO()
    resolved_substr = target_resolver.resolve_target(
        cfg,
        cfg.runtime_root,
        "alpha",
        mode="read",
        allow_interactive=False,
        stderr=substr_err,
    )
    assert resolved_substr == "task-unique-1"
    assert "(searched 50 most recent)" in substr_err.getvalue()


def test_target_read_only_tries_exact_name_before_ambiguous_prefix_while_preserving_unique_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    cfg = _cfg(tmp_path)
    _write_task(cfg, "abc111111111", name="other")
    _write_task(cfg, "abc222222222", name="other-2")
    _write_task(cfg, "zzz999999999", name="abc")

    def prefix_scan(_cfg, prefix: str, *, max_candidates: int = 21):
        if prefix == "abc":
            return SimpleNamespace(keys=("abc111111111", "abc222222222"), exhausted=True)
        if prefix == "ab":
            return SimpleNamespace(keys=("abc111111111",), exhausted=True)
        return SimpleNamespace(keys=(), exhausted=True)

    monkeypatch.setattr(target_resolver, "read_prefix_candidates", prefix_scan)
    monkeypatch.setattr(
        target_resolver.observer,
        "list_tasks_page",
        lambda _cfg, *, name=None, **_kwargs: {
            "items": [{"task_id": "zzz999999999", "name": "abc"}] if name == "abc" else [],
            "next_cursor": None,
        },
    )

    # Read-only resolves exact unique name "abc" despite ambiguous prefix matches.
    assert target_resolver.resolve_target(cfg, cfg.runtime_root, "abc", mode="read") == "zzz999999999"
    # Mutating mode still rejects ambiguous prefix rather than crossing into name resolution.
    with pytest.raises(CliUsageError, match="ambiguous across full IDs"):
        target_resolver.resolve_target(cfg, cfg.runtime_root, "abc", mode="write")
    # Unique prefix retains precedence across both read and write modes.
    assert target_resolver.resolve_target(cfg, cfg.runtime_root, "ab", mode="read") == "abc111111111"
    assert target_resolver.resolve_target(cfg, cfg.runtime_root, "ab", mode="write") == "abc111111111"
