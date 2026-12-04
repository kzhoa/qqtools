import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.agent.project_io.scheduling import dependency_scan
from qqtools.plugins.qexp.runtime.dependencies import DependencyGate
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget


def test_slow_dependencies_resume_between_workers_without_blocking_other_candidates(tmp_path, monkeypatch):
    reads = []
    now = 0
    task = SimpleNamespace(
        task_id="large", depends_on_task_ids=list(map(str, range(88))), meta={"revision": 1}, ready_generation=1
    )
    independent = SimpleNamespace(depends_on_task_ids=[])

    def slow_edge(cfg, task, dep_id, is_v2):
        nonlocal now
        reads.append(dep_id)
        now += 60_000_000
        return DependencyGate("ready")

    monkeypatch.setattr(dependency_scan, "_dependency_edge", slow_edge)
    monkeypatch.setattr(dependency_scan, "is_task_dependencies_v2_root", lambda cfg: True)
    for index in range(88):
        budget = SliceBudget(clock_ns=lambda: now)
        scan = dependency_scan.DependencyScan(None, tmp_path, "binding", budget)
        assert scan(task).state == ("ready" if index == 87 else "pending")
        assert budget.records_used == 1
        assert scan(independent).is_ready
    assert reads == task.depends_on_task_ids
    with closing(sqlite3.connect(tmp_path / "cursors.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM cursors").fetchone() == (0,)


def test_changed_task_invalidates_prefix_and_negative_witness_is_fresh(tmp_path, monkeypatch):
    task = SimpleNamespace(
        task_id="large", depends_on_task_ids=list(map(str, range(10))), meta={"revision": 1}, ready_generation=1
    )
    reads = []
    states = {"0": "waiting"}

    def edge(cfg, task, dep_id, is_v2):
        reads.append(dep_id)
        return DependencyGate(states.get(dep_id, "ready"))

    monkeypatch.setattr(dependency_scan, "_dependency_edge", edge)
    monkeypatch.setattr(dependency_scan, "is_task_dependencies_v2_root", lambda cfg: True)

    def visit():
        return dependency_scan.DependencyScan(None, tmp_path, "binding", SliceBudget(clock_ns=lambda: 0))(task).state

    assert visit() == "pending"
    task.meta["revision"] += 1
    reads.clear()
    assert visit() == "pending"
    assert reads == task.depends_on_task_ids[:8]
    states.clear()
    assert visit() == "pending"
    assert reads[-1] == "0"
    assert visit() == "pending"
    assert visit() == "ready"


@pytest.mark.parametrize("parents", [["a"], ["a", "b"]])
def test_slow_schema_lookup_allows_one_admitted_edge_per_slice(tmp_path, monkeypatch, parents):
    now = 0
    reads = []
    task = SimpleNamespace(task_id="child", depends_on_task_ids=parents, meta={"revision": 1}, ready_generation=1)

    def slow_schema(cfg):
        nonlocal now
        now += 60_000_000
        return True

    def edge(cfg, task, dep_id, is_v2):
        reads.append(dep_id)
        return DependencyGate("ready")

    monkeypatch.setattr(dependency_scan, "is_task_dependencies_v2_root", slow_schema)
    monkeypatch.setattr(dependency_scan, "_dependency_edge", edge)
    for index in range(len(parents)):
        budget = SliceBudget(clock_ns=lambda: now)
        scan = dependency_scan.DependencyScan(None, tmp_path, "binding", budget)
        assert scan(task).state == ("ready" if index + 1 == len(parents) else "pending")
        assert reads == parents[: index + 1]
        assert budget.records_used == 1
        assert budget.operations_used == 3
        assert scan(task).state == "pending"
        assert now == (index + 1) * 60_000_000


def test_abandoned_cursors_expire_while_live_tasks_resume(tmp_path, monkeypatch):
    now = 0
    monkeypatch.setattr(dependency_scan.time, "time", lambda: now)
    monkeypatch.setattr(dependency_scan, "is_task_dependencies_v2_root", lambda cfg: True)
    reads = []

    def edge(cfg, task, dep_id, is_v2):
        reads.append(dep_id)
        return DependencyGate("ready")

    monkeypatch.setattr(dependency_scan, "_dependency_edge", edge)

    def visit(task_id):
        task = SimpleNamespace(
            task_id=task_id, depends_on_task_ids=list(range(18)), meta={"revision": 1}, ready_generation=1
        )
        return dependency_scan.DependencyScan(None, tmp_path, "binding", SliceBudget(clock_ns=lambda: 0))(task).state

    assert visit("abandoned") == "pending"
    now += dependency_scan._CURSOR_RETENTION_SECONDS // 2
    assert visit("live") == "pending"
    now += dependency_scan._CURSOR_RETENTION_SECONDS // 2 + 1
    assert visit("new") == "pending"
    with closing(sqlite3.connect(tmp_path / "cursors.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM cursors").fetchone() == (2,)
    reads.clear()
    assert visit("live") == "pending"
    assert reads == list(range(8, 16))
    reads.clear()
    assert visit("abandoned") == "pending"
    assert reads == list(range(8))
