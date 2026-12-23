"""Unit tests for Format-7 Observation layout, timestamp encoding, ObservationCursor, WorkBudget clock helpers, and CAS admission."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.projections.coverage import DeletionFloor
from qqtools.plugins.qexp.projections.observation.layout import (
    OBSERVATION_LAYOUT_VERSION,
    ActiveIndexRow,
    GroupMemberRow,
    HistoryIndexRow,
    ObservationRow,
    active_bucket_for_row,
    active_key,
    decode_floor_entry,
    decode_name_entry,
    encode_floor_entry,
    encode_inv_utc_us,
    encode_name_entry,
    encode_utc_us,
    group_key,
    history_key,
    name_key,
    normalize_utc_micros,
    prefix_interval_matches,
    primary_key,
)
from qqtools.plugins.qexp.projections.observation.query_store import (
    OBSERVATION_CURSOR_FORMAT,
    OBSERVATION_CURSOR_SCHEMA_VERSION,
    ObservationCursor,
)


def _tid(n: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(n.to_bytes(8, "big"))


def _dig(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def test_utc_microsecond_and_inverted_timestamp_encoding_pre1970_and_spellings() -> None:
    # Pre-1970, Unix epoch boundary, modern, and max UTC timestamps must strictly invert order.
    ordered_ts = (
        "0001-01-01T00:00:00Z",
        "0001-01-01T00:00:00.000001Z",
        "1969-12-31T23:59:59.999999Z",
        "1970-01-01T00:00:00Z",
        "2026-12-23T01:02:03.456789Z",
        "9999-12-31T23:59:59.999999+00:00",
    )
    us_vals = [encode_utc_us(ts) for ts in ordered_ts]
    inv_vals = [encode_inv_utc_us(ts) for ts in ordered_ts]
    assert us_vals == sorted(us_vals)
    assert len(set(us_vals)) == len(ordered_ts)
    assert all(len(s) == 18 and s.isdigit() for s in inv_vals)
    assert inv_vals == sorted(inv_vals, reverse=True)
    assert us_vals[0] == 0

    # Differing valid UTC spellings normalize identically and share exact sort keys.
    spellings = (
        "2026-12-23T12:34:56Z",
        "2026-12-23T12:34:56+00:00",
        "2026-12-23T12:34:56.000000Z",
        "2026-12-23T12:34:56.000000+00:00",
    )
    assert len({encode_utc_us(s) for s in spellings}) == 1
    assert len({encode_inv_utc_us(s) for s in spellings}) == 1
    assert {normalize_utc_micros(s) for s in spellings} == {"2026-12-23T12:34:56.000000Z"}

    # Task-ID ties in history_key order ascending by task_id for identical timestamp.
    t1, t2 = sorted((_tid(1), _tid(2)), key=lambda x: x.value)
    k1 = history_key("failed", "2026-12-23T12:00:00Z", t1.value)
    k2 = history_key("failed", "2026-12-23T12:00:00.000000+00:00", t2.value)
    assert k1 < k2
    assert k1[:3] == k2[:3]


def test_observation_cursor_round_trip_and_invalid_version_rejection() -> None:
    assert OBSERVATION_CURSOR_SCHEMA_VERSION == 1
    assert OBSERVATION_LAYOUT_VERSION == 1
    tid = _tid(7)
    inc = _dig("inc")
    flt = _dig("flt")

    c_tasks = ObservationCursor(
        kind="tasks",
        incarnation_digest=inc,
        filter_digest=flt,
        sort_key=(tid.value,),
        emitted_count=42,
    )
    tok = c_tasks.encode()
    assert ObservationCursor.decode(tok) == c_tasks

    c_hist = ObservationCursor(
        kind="history",
        incarnation_digest=inc,
        filter_digest=flt,
        sort_key=("1969-12-31T23:59:59.000000Z", tid.value),
        emitted_count=100,
    )
    assert ObservationCursor.decode(c_hist.encode()) == c_hist

    # Unsupported cursor schema versions (0, 99) and missing emitted_count must fail deterministically.
    for bad_payload in (
        {
            "schema_version": 0,
            "format": OBSERVATION_CURSOR_FORMAT,
            "kind": "tasks",
            "incarnation_digest": inc.value,
            "filter_digest": flt.value,
            "sort_key": [tid.value],
            "emitted_count": 0,
        },
        {
            "schema_version": 99,
            "format": OBSERVATION_CURSOR_FORMAT,
            "kind": "tasks",
            "incarnation_digest": inc.value,
            "filter_digest": flt.value,
            "sort_key": [tid.value],
            "emitted_count": 0,
        },
        {
            "schema_version": OBSERVATION_CURSOR_SCHEMA_VERSION,
            "format": OBSERVATION_CURSOR_FORMAT,
            "kind": "tasks",
            "incarnation_digest": inc.value,
            "filter_digest": flt.value,
            "sort_key": [tid.value],
        },
    ):
        bad_token = base64.urlsafe_b64encode(storage.canonical_json_bytes(bad_payload)).decode("ascii").rstrip("=")
        with pytest.raises(kernel.ValidationError):
            ObservationCursor.decode(bad_token)

    # Negative or non-int emitted_count must be rejected.
    with pytest.raises(kernel.ValidationError):
        ObservationCursor(
            kind="tasks", incarnation_digest=inc, filter_digest=flt, sort_key=(tid.value,), emitted_count=-1
        )


def test_prefix_interval_predicate_and_compact_row_models() -> None:
    # Exact prefix interval matching across same-view and cross-view bounds.
    assert prefix_interval_matches(("4", "alpha", "0"), ("4", "alpha-z", "9"), view_tag="4", prefix="alpha") is True
    assert prefix_interval_matches(("4", "aaa", "0"), ("4", "alpha", "9"), view_tag="4", prefix="alpha") is True
    assert prefix_interval_matches(("3", "running", "0"), ("4", "beta", "9"), view_tag="4", prefix="alpha") is True
    assert prefix_interval_matches(("4", "aaa", "0"), ("4", "alp", "9"), view_tag="4", prefix="alpha") is False
    assert prefix_interval_matches(("4", "alphb", "0"), ("4", "zzz", "9"), view_tag="4", prefix="alpha") is False
    assert prefix_interval_matches(("5", "000000000001"), ("5", "zzzzzzzzzzzz"), view_tag="4", prefix="alpha") is False

    # Compact row models round-trip cleanly and maintain view key ordering "0" < "1" < "2" < "3" < "4" < "5".
    tid = _tid(11).value
    row = ObservationRow(
        task_id=tid,
        source_task_rev=2,
        tombstone_bit=0,
        submission_op_id=None,
        name="run-alpha",
        group_name="grp-1",
        phase="queued",
        paused=True,
        phase_changed_at="2026-12-23T00:00:00Z",
        lane="gpu",
        requested_gpus=1,
        requested_cpus=None,
        queue_rank=5,
        claim_machine=None,
        current_attempt_id=None,
        created_at="2026-12-22T23:00:00Z",
    )
    g = GroupMemberRow.from_observation_dict(row.to_dict())
    assert GroupMemberRow.from_dict(g.to_dict()) == g
    a = ActiveIndexRow.from_observation_dict(row.to_dict())
    assert ActiveIndexRow.from_dict(a.to_dict()) == a
    assert a.active_bucket == active_bucket_for_row("queued", True) == "queued_paused"
    h = HistoryIndexRow(
        task_id=tid,
        phase="failed",
        paused=False,
        group_name="grp-1",
        name="run-alpha",
        lane="gpu",
        phase_changed_at="2026-12-23T00:00:00Z",
    )
    assert HistoryIndexRow.from_dict(h.to_dict()) == h
    assert decode_name_entry(encode_name_entry("run-alpha", tid)) == ("run-alpha", tid)
    fl = DeletionFloor(rev=(3,), tombstone_bit=1)
    assert decode_floor_entry(encode_floor_entry(tid, fl)) == (tid, fl)

    keys = (
        primary_key(tid),
        group_key("grp-1", tid),
        history_key("failed", "2026-12-23T00:00:00Z", tid),
        active_key("queued_paused", tid),
        name_key("run-alpha", tid),
        ("5", tid),
    )
    assert list(keys) == sorted(keys)


def test_work_budget_clock_helpers_are_pure_and_exact() -> None:
    now_ns = [1_000_000_000]
    policy = kernel.WorkBudgetPolicy(items_limit=10, operations_limit=10, bytes_limit=1024, soft_deadline_ms=250)
    budget = kernel.WorkBudget(policy, clock_ns=lambda: now_ns[0])

    assert budget.policy == policy
    assert budget.elapsed_ms() == 0
    assert budget.remaining_ms() == 250
    assert budget.deadline_exceeded() is False

    now_ns[0] += 100_000_000  # +100ms
    assert budget.elapsed_ms() == 100
    assert budget.remaining_ms() == 150
    assert budget.deadline_exceeded() is False
    # Calling helpers must NOT mutate exhaustion state.
    assert budget.snapshot().exhaustion_reason is None

    now_ns[0] += 150_000_000  # exact deadline_ns (+250ms)
    assert budget.elapsed_ms() == 250
    assert budget.remaining_ms() == 0
    assert budget.deadline_exceeded() is True

    now_ns[0] += 5_000_000  # +255ms
    assert budget.elapsed_ms() == 255
    assert budget.remaining_ms() == 0
    assert budget.deadline_exceeded() is True


def test_cas_cell_read_latest_budget_admission_scandir_batches_and_cleanup(tmp_path: Path) -> None:
    cell_dir = tmp_path / "cell"
    staging = storage.StagingArea(tmp_path / ".tmp", "unit", "cas-budget")
    cell = storage.VersionedCasCell(cell_dir, staging, max_bytes=16_384)
    res = cell.cas_publish(0, {"k": "v1"}, tx_id="tx-1", commit_nonce="n1", causal_chain_verifier=lambda *_: True)
    assert isinstance(res, storage.Won)

    # Plant 16 stray non-version files -> total 17 entries => 2 scandir batches (16 + short final 1)!
    for idx in range(16):
        (cell_dir / f"stray-{idx:02d}.tmp").write_bytes(b"stray")

    budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=10, operations_limit=10, bytes_limit=65_536, soft_deadline_ms=5_000),
        clock_ns=lambda: 0,
    )
    meta_batches = 0

    def _admit_attempt(max_bytes: int):
        r = budget.reserve(max_operations=1, max_bytes=max_bytes, allow_first_overrun=False)
        if r is None:
            return None
        return lambda actual: budget.commit(r, actual_operations=1, actual_bytes=actual)

    def _admit_meta_batch() -> bool:
        nonlocal meta_batches
        r = budget.reserve(max_operations=1, max_bytes=0, allow_first_overrun=False)
        if r is None:
            return False
        meta_batches += 1
        budget.commit(r, actual_operations=1, actual_bytes=0)
        return True

    out = cell.read_latest(admit_attempt=_admit_attempt, admit_meta_batch=_admit_meta_batch)
    assert isinstance(out, storage.CellReadPresent)
    assert meta_batches == 2  # 16 + short final batch of 1
    snap = budget.snapshot()
    assert snap.operations_reserved == 0 and snap.bytes_reserved == 0
    assert snap.operations_consumed == 3  # 1 attempt + 2 meta batches
    assert 0 < snap.bytes_consumed < 16_384

    # Budget exhausting on 2nd meta batch aborts cleanly with 0 leaked reservations and 0 bytes charged.
    tight = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=10, operations_limit=2, bytes_limit=65_536, soft_deadline_ms=5_000),
        clock_ns=lambda: 0,
    )

    def _tight_attempt(max_bytes: int):
        r = tight.reserve(max_operations=1, max_bytes=max_bytes, allow_first_overrun=False)
        if r is None:
            return None
        return lambda actual: tight.commit(r, actual_operations=1, actual_bytes=actual)

    def _tight_batch() -> bool:
        r = tight.reserve(max_operations=1, max_bytes=0, allow_first_overrun=False)
        if r is None:
            return False
        tight.commit(r, actual_operations=1, actual_bytes=0)
        return True

    exhausted = cell.read_latest(admit_attempt=_tight_attempt, admit_meta_batch=_tight_batch)
    assert isinstance(exhausted, storage.CellReadIndeterminate)
    assert exhausted.reason == "budget_exhausted"
    tsnap = tight.snapshot()
    assert tsnap.operations_reserved == 0 and tsnap.bytes_reserved == 0
    assert tsnap.operations_consumed == 2
    assert tsnap.bytes_consumed == 0

    # Stray files must NOT be unlinked by compact().
    comp = cell.compact(max_unlink=32, verify_head_durable=False)
    assert comp.swept_revs == ()
    assert len(list(cell_dir.glob("stray-*.tmp"))) == 16
