"""Regression tests for Round-3B progress reader registration check (P1 N08)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import project as _project
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.app.progress import reader as _reader
from qqtools.plugins.qexp.project.layout import ProjectLayout

_TID = _k.TaskId("nt6prjsa14j5")
_AID = _k.AttemptId(task_id=_TID, attempt_number=1)
_FENCING = _k.FencingToken(1)
_GEN_CUR = _k.Incarnation("gen-1")
_GEN_OLD = _k.Incarnation("gen-0")
_MACHINE = _k.MachineName("node-a")
_TS = "2026-12-24T10:00:00Z"


def _write_valid_snapshot(layout: ProjectLayout) -> None:
    payload: dict[str, Any] = {
        "protocol_version": 3,
        "update_id": "upd-1",
        "activity": {"stage": "train", "current": 5, "total": 10, "unit": "epoch", "message": "ok"},
        "overall": {"current": 5, "total": 10, "unit": "epoch", "label": "epochs"},
        "metrics": {"loss": 0.25},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    snap: dict[str, Any] = {
        "protocol_version": 3,
        "schema_version": 3,
        "task_id": _TID.value,
        "attempt_id": _AID.value,
        "attempt_number": _AID.attempt_number,
        "fencing_token": _FENCING.value,
        "registration_generation": _GEN_CUR.value,
        "machine_name": _MACHINE.value,
        "producer_context_id": "ctx-1",
        "progress_seq": 1,
        "source_update_id": "upd-1",
        "payload_digest": _reader._CODEC.digest(payload),
        "reported_at": _TS,
        "advanced_at": _TS,
        "progress": payload,
    }
    path = _reader.progress_snapshot_path(layout, _TID, _AID)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snap), encoding="utf-8")


def _patch_reader(monkeypatch: pytest.MonkeyPatch, outcome: Any) -> list[str]:
    calls: list[str] = []

    class _FakeReader:
        def __init__(self, layout: ProjectLayout, storage: _s.DurableStore | None = None) -> None:
            pass

        def read_machine_registration(self, machine_name: _k.MachineName, *, ensure_durable: bool = False) -> Any:
            calls.append(machine_name.value)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    monkeypatch.setattr(_project, "ProjectTruthReader", _FakeReader)
    return calls


def _pulled_obs() -> dict[str, Any]:
    return {
        "status": "available",
        "observation_state": "available",
        "reason": None,
        "source": "pull",
        "protocol_version": 3,
        "task_id": _TID.value,
        "attempt_id": _AID.value,
    }


@pytest.mark.parametrize(
    "reg",
    [
        SimpleNamespace(status="eligible", registration_generation=_GEN_OLD),
        SimpleNamespace(status="retired", registration_generation=_GEN_CUR),
    ],
    ids=["gen_mismatch", "retired"],
)
def test_n08_confirmed_supersession_allows_pull_and_reports_superseded_without_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reg: Any,
) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    _write_valid_snapshot(layout)
    _patch_reader(monkeypatch, reg)

    pulled = _reader.observe_attempt_progress(
        layout,
        task_id=_TID,
        attempt_id=_AID,
        fencing_token=_FENCING,
        registration_generation=_GEN_CUR,
        machine_name=_MACHINE,
        task_phase="running",
        attempt_phase="running",
        enable_pull=True,
        pull_fn=_pulled_obs,
    )
    assert pulled["status"] == "available"
    assert pulled["source"] == "pull"

    no_pull = _reader.observe_attempt_progress(
        layout,
        task_id=_TID,
        attempt_id=_AID,
        fencing_token=_FENCING,
        registration_generation=_GEN_CUR,
        machine_name=_MACHINE,
        task_phase="running",
        attempt_phase="running",
        enable_pull=False,
    )
    assert no_pull["status"] == "unavailable"
    assert no_pull["observation_state"] == "no_report"
    assert no_pull["reason"] == "registration_superseded"


@pytest.mark.parametrize(
    "outcome",
    [
        None,
        OSError("disk error"),
        _s.StrictJsonError("syntax_error", "machine_registration"),
        _s.RecordSizeError("machine_registration", 1024, 512),
        _s.SymlinkRejectedError("symlink"),
        _s.InvalidFileTypeError("not a file"),
        _k.ValidationError("bad_reg", "invalid"),
        _k.FailClosedError("fail_closed", "closed"),
    ],
    ids=[
        "missing_none",
        "os_error",
        "strict_json",
        "record_size",
        "symlink",
        "invalid_type",
        "validation",
        "fail_closed",
    ],
)
def test_n08_unreadable_or_missing_registration_returns_unavailable_and_suppresses_pull(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: Any,
) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    _write_valid_snapshot(layout)
    _patch_reader(monkeypatch, outcome)
    pull_called = False

    def _pull() -> dict[str, Any]:
        nonlocal pull_called
        pull_called = True
        return _pulled_obs()

    obs = _reader.observe_attempt_progress(
        layout,
        task_id=_TID,
        attempt_id=_AID,
        fencing_token=_FENCING,
        registration_generation=_GEN_CUR,
        machine_name=_MACHINE,
        task_phase="running",
        attempt_phase="running",
        enable_pull=True,
        pull_fn=_pull,
    )
    assert obs["status"] == "unavailable"
    assert obs["observation_state"] == "unavailable"
    assert obs["reason"] == "registration_unreadable"
    assert pull_called is False


def test_n08_guard_error_still_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    _patch_reader(monkeypatch, _s.ReadOnlyViolationError("read only"))

    with pytest.raises(_s.ReadOnlyViolationError):
        _reader.observe_attempt_progress(
            layout,
            task_id=_TID,
            attempt_id=_AID,
            fencing_token=_FENCING,
            registration_generation=_GEN_CUR,
            machine_name=_MACHINE,
            task_phase="running",
            attempt_phase="running",
            enable_pull=True,
            pull_fn=_pulled_obs,
        )


def test_n08_valid_matching_registration_reads_push_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    _write_valid_snapshot(layout)
    calls = _patch_reader(monkeypatch, SimpleNamespace(status="eligible", registration_generation=_GEN_CUR))
    pull_called = False

    def _pull() -> dict[str, Any]:
        nonlocal pull_called
        pull_called = True
        return _pulled_obs()

    obs = _reader.observe_attempt_progress(
        layout,
        task_id=_TID,
        attempt_id=_AID,
        fencing_token=_FENCING,
        registration_generation=_GEN_CUR,
        machine_name=_MACHINE,
        task_phase="running",
        attempt_phase="running",
        enable_pull=True,
        pull_fn=_pull,
    )
    assert calls == [_MACHINE.value]
    assert obs["status"] == "available"
    assert obs["source"] == "push"
    assert obs["source_update_id"] == "upd-1"
    assert pull_called is False


def test_n08_terminal_task_skips_registration_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = ProjectLayout(tmp_path / ".qexp")
    _write_valid_snapshot(layout)
    calls = _patch_reader(monkeypatch, OSError("must not be called"))

    obs = _reader.observe_attempt_progress(
        layout,
        task_id=_TID,
        attempt_id=_AID,
        fencing_token=_FENCING,
        registration_generation=_GEN_CUR,
        machine_name=_MACHINE,
        task_phase="completed",
        attempt_phase="succeeded",
        enable_pull=True,
        pull_fn=_pulled_obs,
    )
    assert calls == []
    assert obs["status"] == "available"
    assert obs["source"] == "push"
