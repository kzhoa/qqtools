"""Unit tests for D08 selector resolution: ID-prefix vs exact-name proof and fail-closed write mode."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp.app.commands.context import resolve_target
from qqtools.plugins.qexp.app.commands.models import AmbiguousTargetError, OperationalError, UsageError
from qqtools.plugins.qexp.kernel import ProofVerdict, TaskId
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.projections.coverage import CoverageEnvelope, CoverageState, ProjectionReasonCode
from qqtools.plugins.qexp.projections.observation import ObservationRow, PrefixLookupResult, TaskPageResult

_TID_ID_MATCH = TaskId("abcd00000001")
_TID_ID_MATCH_2 = TaskId("abcd00000002")
_TID_NAME_COLLIDE = TaskId("zzzz00000003")
_TID_NAME_DUP = TaskId("zzzz00000004")

_VERIFIED = CoverageEnvelope(state=CoverageState.VERIFIED, verdict=ProofVerdict.VERIFIED)
_UNVERIFIED = CoverageEnvelope(
    state=CoverageState.UNVERIFIED,
    verdict=ProofVerdict.UNVERIFIED,
    reason=ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
)
_INCOMPLETE = CoverageEnvelope(
    state=CoverageState.INCOMPLETE,
    verdict=ProofVerdict.INCOMPLETE,
    reason=ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
)


def _row(task_id: TaskId, name: str, phase: str = "queued") -> ObservationRow:
    return ObservationRow(
        task_id=task_id.value,
        source_task_rev=1,
        tombstone_bit=0,
        submission_op_id=None,
        name=name,
        group_name=None,
        phase=phase,
        paused=False,
        phase_changed_at="2026-12-21T19:00:00Z",
        lane="gpu",
        requested_gpus=1,
        requested_cpus=None,
        queue_rank=1,
        claim_machine=None,
        current_attempt_id=None,
        created_at="2026-12-21T19:00:00Z",
    )


def _make_d08_store(
    rows: list[ObservationRow],
    *,
    id_coverage: CoverageEnvelope = _VERIFIED,
    name_coverage: CoverageEnvelope = _VERIFIED,
    list_coverage: CoverageEnvelope = _VERIFIED,
    has_more: bool = False,
) -> SimpleNamespace:
    def lookup_id_prefix(prefix: str, *, limit: int = 20) -> PrefixLookupResult:
        if id_coverage.state is not CoverageState.VERIFIED:
            return PrefixLookupResult(prefix, "unverified", (), None, False, id_coverage)
        matches = tuple(r for r in rows if r.task_id.startswith(prefix))
        if not matches:
            return PrefixLookupResult(prefix, "not_found", (), None, False, id_coverage)
        if len(matches) == 1:
            return PrefixLookupResult(prefix, "unique", matches, matches[0], False, id_coverage)
        return PrefixLookupResult(prefix, "ambiguous", matches[:limit], None, len(matches) > limit, id_coverage)

    def lookup_exact_name(name: str, *, limit: int = 20) -> PrefixLookupResult:
        if name_coverage.state is not CoverageState.VERIFIED:
            return PrefixLookupResult(name, "unverified", (), None, False, name_coverage)
        matches = tuple(r for r in rows if r.name == name)
        if not matches:
            return PrefixLookupResult(name, "not_found", (), None, False, name_coverage)
        if len(matches) == 1:
            return PrefixLookupResult(name, "unique", matches, matches[0], False, name_coverage)
        return PrefixLookupResult(name, "ambiguous", matches[:limit], None, len(matches) > limit, name_coverage)

    def list_tasks(*, page_size: int = 50) -> TaskPageResult:
        if list_coverage.state is not CoverageState.VERIFIED:
            return TaskPageResult((), None, False, None, 0, list_coverage)
        return TaskPageResult(tuple(rows[:page_size]), None, has_more, len(rows), len(rows), list_coverage)

    return SimpleNamespace(
        lookup_id_prefix=lookup_id_prefix,
        lookup_exact_name=lookup_exact_name,
        list_tasks=list_tasks,
    )


def test_unique_id_prefix_beats_exact_name_in_read_and_write() -> None:
    store = _make_d08_store(
        [
            _row(_TID_ID_MATCH, "other-task"),
            _row(_TID_NAME_COLLIDE, "abcd"),
        ]
    )
    for mode in ("read", "write"):
        res = resolve_target("abcd", query_store=store, mode=mode)
        assert res.kind == "unique_prefix"
        assert res.task_id == _TID_ID_MATCH


def test_ambiguous_id_prefix_fails_without_name_fallback_in_read_and_write() -> None:
    store = _make_d08_store(
        [
            _row(_TID_ID_MATCH, "other-1"),
            _row(_TID_ID_MATCH_2, "other-2"),
            _row(_TID_NAME_COLLIDE, "abcd"),
        ]
    )
    for mode in ("read", "write"):
        with pytest.raises(AmbiguousTargetError) as exc:
            resolve_target("abcd", query_store=store, mode=mode)
        assert {c.task_id for c in exc.value.candidates} == {_TID_ID_MATCH, _TID_ID_MATCH_2}


def test_read_mode_exact_name_fallback_and_write_mode_rejects_name() -> None:
    store = _make_d08_store(
        [
            _row(_TID_NAME_COLLIDE, "my-unique-job"),
            _row(_TID_ID_MATCH, "my-unique-job-2"),
        ]
    )
    read_res = resolve_target("my-unique-job", query_store=store, mode="read")
    assert read_res.kind == "exact_name"
    assert read_res.task_id == _TID_NAME_COLLIDE

    with pytest.raises(UsageError) as write_exc:
        resolve_target("my-unique-job", query_store=store, mode="write")
    assert write_exc.value.code == "invalid_mutation_target"


def test_ambiguous_exact_name_fails_in_read_mode() -> None:
    store = _make_d08_store(
        [
            _row(_TID_NAME_COLLIDE, "dup-name"),
            _row(_TID_NAME_DUP, "dup-name"),
        ]
    )
    with pytest.raises(AmbiguousTargetError) as exc:
        resolve_target("dup-name", query_store=store, mode="read")
    assert {c.task_id for c in exc.value.candidates} == {_TID_NAME_COLLIDE, _TID_NAME_DUP}


@pytest.mark.parametrize("bad_env", [_UNVERIFIED, _INCOMPLETE])
def test_partial_or_unverified_coverage_fails_closed(bad_env: CoverageEnvelope) -> None:
    rows = [_row(_TID_NAME_COLLIDE, "abcd"), _row(_TID_ID_MATCH, "other")]
    id_bad_store = _make_d08_store(rows, id_coverage=bad_env, name_coverage=_VERIFIED)
    for mode in ("read", "write"):
        with pytest.raises(OperationalError) as exc:
            resolve_target("abcd", query_store=id_bad_store, mode=mode)
        assert exc.value.code == "coverage_unverified"

    name_bad_store = _make_d08_store(rows, id_coverage=_VERIFIED, name_coverage=bad_env)
    with pytest.raises(OperationalError) as exc:
        resolve_target("unique-name", query_store=name_bad_store, mode="read")
    assert exc.value.code == "coverage_unverified"


def test_exact_task_id_succeeds_without_observation_projection(tmp_path: Path) -> None:
    shared_root = tmp_path / ".qexp"
    layout = ProjectLayout(shared_root)
    layout.task_dir(_TID_ID_MATCH).mkdir(parents=True)

    unverified_store = _make_d08_store([], id_coverage=_UNVERIFIED, name_coverage=_UNVERIFIED)
    for qstore in (None, unverified_store):
        for mode in ("read", "write"):
            res = resolve_target(_TID_ID_MATCH.value, shared_root=shared_root, query_store=qstore, mode=mode)
            assert res.kind == "exact_id"
            assert res.task_id == _TID_ID_MATCH


def test_missing_exact_task_id_fails_without_name_fallback(tmp_path: Path) -> None:
    shared_root = tmp_path / ".qexp"
    ProjectLayout(shared_root).tasks_dir.mkdir(parents=True)
    missing_tid = TaskId("dead00000099")
    # Unrelated task whose exact name equals the missing full TaskId.
    store = _make_d08_store([_row(_TID_NAME_COLLIDE, missing_tid.value)])

    for mode in ("read", "write"):
        with pytest.raises(OperationalError) as exc:
            resolve_target(missing_tid.value, shared_root=shared_root, query_store=store, mode=mode)
        assert exc.value.code == "task_not_found"

    plumbing_res = resolve_target(missing_tid.value, shared_root=shared_root, query_store=store, mode="plumbing")
    assert plumbing_res.kind == "exact_id"
    assert plumbing_res.task_id == missing_tid


@pytest.mark.parametrize("candidate_count", [0, 1])
def test_partial_coverage_fails_closed_even_with_zero_or_one_candidate(candidate_count: int) -> None:
    partial_env = CoverageEnvelope(
        state=CoverageState.PARTIAL,
        verdict=ProofVerdict.INCOMPLETE,
        reason=ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
    )
    row = _row(_TID_ID_MATCH, "other")

    def _id_lookup(prefix: str, *, limit: int = 20) -> PrefixLookupResult:
        if candidate_count == 0:
            return PrefixLookupResult(prefix, "not_found", (), None, False, partial_env)
        return PrefixLookupResult(prefix, "unique", (row,), row, False, partial_env)

    def _name_lookup(name: str, *, limit: int = 20) -> PrefixLookupResult:
        if candidate_count == 0:
            return PrefixLookupResult(name, "not_found", (), None, False, partial_env)
        return PrefixLookupResult(name, "unique", (row,), row, False, partial_env)

    store = SimpleNamespace(
        lookup_id_prefix=_id_lookup,
        lookup_exact_name=_name_lookup,
        list_tasks=lambda *, page_size=50: TaskPageResult((), None, False, None, 0, partial_env),
    )
    for mode in ("read", "write"):
        with pytest.raises(OperationalError) as exc:
            resolve_target("abcd", query_store=store, mode=mode)
        assert exc.value.code == "coverage_unverified"
        assert exc.value.details["coverage_state"] == CoverageState.PARTIAL.value
