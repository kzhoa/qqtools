"""Unit tests for bounded ranked traversal, continuation convergence, and resumable witness verification."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.group_namespace import read_group
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MatchedBucket,
    RankedContinuation,
    WitnessVerificationContinuation,
    bounded_first_fit_scan,
    capture_ready_v3_witness,
    verify_ready_v3_witness_step,
)
from qqtools.plugins.qexp.runtime.ready_v3.traversal import _continuation_encoded_size, _trim_continuation_to_budget
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    return init_shared_root(project_root / ".qexp", machine, runtime_root=(tmp_path / "rt").resolve())


def _populate_many_group_buckets(
    cfg: RootConfig,
    *,
    num_groups: int,
    first_idx: int | None = None,
) -> dict[int, str]:
    order = list(range(num_groups))
    if first_idx is not None:
        order = [first_idx] + [i for i in order if i != first_idx]
    out: dict[int, str] = {}
    for idx in order:
        submitted = submit_specs(
            cfg,
            [{"command": ["echo", str(idx)], "requested_gpus": 1}],
            group_name=f"grp-{idx:03d}",
        )
        out[idx] = submitted[0].task_id
    return out


def test_dev06_trim_preserves_monotonic_discovery_and_converges_under_byte_budget(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    # 90 groups/buckets easily exceed 16 KiB when serialized in discovered_buckets.
    # Target candidate is in the last owner (idx=89) with lowest rank=1; others have ranks 100..188.
    task_ids = _populate_many_group_buckets(cfg, num_groups=90, first_idx=89)

    cont: RankedContinuation | None = None
    seen_discovery_owners: list[str] = []
    selected_task_id: str | None = None
    max_bytes = 4096

    for _ in range(40):
        budget = SliceBudget(
            policy=WorkBudgetPolicy(
                record_hard_limit=16,
                operation_hard_limit=24,
                soft_deadline_ms=5_000,
                initial_batch_size=4,
            )
        )
        res = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=1,
            evaluator=lambda _b, _e: "select",
            continuation=cont,
            budget=budget,
            max_continuation_bytes=max_bytes,
        )
        if res["status"] == "selected":
            selected_task_id = res["selected"][1].task_id
            break
        assert res["status"] == "budget_reached"
        raw_cont = res["continuation"]
        assert isinstance(raw_cont, RankedContinuation)
        assert _continuation_encoded_size(raw_cont) <= max_bytes
        if raw_cont.discovery_after_owner is not None:
            seen_discovery_owners.append(raw_cont.discovery_after_owner)
        # Round-trip through JSON + frozen MappingProxyType between slices.
        wire = json.loads(json.dumps(raw_cont.to_dict()))
        cont = RankedContinuation.from_dict(_freeze(wire))

    assert selected_task_id == task_ids[89]
    assert len(seen_discovery_owners) >= 2
    # Discovery cursor must be strictly non-decreasing (never reset back to None or owner 0).
    assert seen_discovery_owners == sorted(seen_discovery_owners)


def test_dev06_skipped_prefix_converges_across_truncated_passes(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    # 80 groups with ranks 1..80; only rank 75 is selectable, ranks 1..74 are skipped.
    task_ids = _populate_many_group_buckets(cfg, num_groups=80)

    cont: RankedContinuation | None = None
    selected_task_id: str | None = None
    seen_after_ranks: list[int] = []
    max_bytes = 3072

    for _ in range(80):
        budget = SliceBudget(
            policy=WorkBudgetPolicy(
                record_hard_limit=8,
                operation_hard_limit=20,
                soft_deadline_ms=5_000,
                initial_batch_size=4,
            )
        )
        res = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=1,
            evaluator=lambda _b, e: "select" if e.queue_rank == 75 else "skip",
            continuation=cont,
            budget=budget,
            max_continuation_bytes=max_bytes,
        )
        if res["status"] == "selected":
            selected_task_id = res["selected"][1].task_id
            break
        assert res["status"] == "budget_reached"
        raw_cont = res["continuation"]
        assert isinstance(raw_cont, RankedContinuation)
        assert _continuation_encoded_size(raw_cont) <= max_bytes
        if raw_cont.cursor_active:
            seen_after_ranks.append(raw_cont.after_rank)
        cont = RankedContinuation.from_dict(_freeze(json.loads(json.dumps(raw_cont.to_dict()))))

    assert selected_task_id == task_ids[74]
    assert seen_after_ranks == sorted(seen_after_ranks)
    assert any(r > 0 for r in seen_after_ranks)


def test_dev07_pre_and_post_witness_continuations_respect_max_continuation_bytes(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    _populate_many_group_buckets(cfg, num_groups=60)

    max_bytes = 4096
    cont: RankedContinuation | None = None
    saw_pre_or_post = False
    exhausted = False

    for _ in range(60):
        budget = SliceBudget(
            policy=WorkBudgetPolicy(
                record_hard_limit=8,
                operation_hard_limit=16,
                soft_deadline_ms=5_000,
                initial_batch_size=4,
            )
        )
        res = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=1,
            evaluator=lambda _b, _e: "skip",
            continuation=cont,
            budget=budget,
            max_continuation_bytes=max_bytes,
        )
        if res["status"] == "exhausted":
            exhausted = True
            break
        assert res["status"] == "budget_reached"
        raw_cont = res["continuation"]
        assert isinstance(raw_cont, RankedContinuation)
        assert _continuation_encoded_size(raw_cont) <= max_bytes
        if raw_cont.witness_phase in {"pre", "post"}:
            saw_pre_or_post = True
        cont = RankedContinuation.from_dict(_freeze(json.loads(json.dumps(raw_cont.to_dict()))))

    assert saw_pre_or_post is True
    assert exhausted is True


def test_dev08_first_operation_budget_exhaustion_returns_canonical_continuation(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    task_ids = _populate_many_group_buckets(cfg, num_groups=2)

    # Expired clock triggers _ScanBudgetExceeded on the very first _charge_operation(budget)
    # before read_ready_v3_owners() completes.
    clock_ns = [1_000_000_000]
    expired_budget = SliceBudget(
        policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=4, soft_deadline_ms=10),
        clock_ns=lambda: clock_ns[0],
    )
    clock_ns[0] += 50_000_000

    res1 = bounded_first_fit_scan(
        cfg,
        machine_name="g1",
        lane="gpu",
        max_width=1,
        evaluator=lambda _b, _e: "select",
        continuation=None,
        budget=expired_budget,
        max_continuation_bytes=16384,
    )
    assert res1["status"] == "budget_reached"
    cont1 = res1["continuation"]
    assert isinstance(cont1, RankedContinuation)
    wire1 = cont1.to_dict()
    assert wire1 != {}
    parsed1 = RankedContinuation.from_dict(_freeze(json.loads(json.dumps(wire1))))
    assert parsed1.cursor_active is False

    # Next slice with healthy budget succeeds cleanly from the canonical continuation.
    res2 = bounded_first_fit_scan(
        cfg,
        machine_name="g1",
        lane="gpu",
        max_width=1,
        evaluator=lambda _b, _e: "select",
        continuation=parsed1,
        budget=SliceBudget(),
        max_continuation_bytes=16384,
    )
    assert res2["status"] == "selected"
    assert res2["selected"][1].task_id == task_ids[0]


def test_dev10_resumable_witness_verification_and_slice_budget_properties(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    _populate_many_group_buckets(cfg, num_groups=30)
    witness = capture_ready_v3_witness(cfg)
    assert witness is not None

    # Verify SliceBudget introspection properties.
    b = SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=5, soft_deadline_ms=1000))
    assert b.remaining_operations == 5
    assert b.remaining_records == 4
    assert b.exhaustion_reason is None
    b.consume_operation(operations=5)
    assert b.remaining_operations == 0
    assert b.exhaustion_reason == "operations"

    # Multi-slice resumable witness verification succeeds across small budgets.
    wcont: WitnessVerificationContinuation | None = None
    verified = False
    slices = 0
    for _ in range(15):
        slices += 1
        step = verify_ready_v3_witness_step(
            cfg,
            witness,
            budget=SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=6)),
            continuation=wcont,
            max_continuation_bytes=16384,
        )
        if step["status"] == "verified":
            verified = True
            break
        assert step["status"] == "budget_reached"
        raw_wc = step["continuation"]
        assert isinstance(raw_wc, WitnessVerificationContinuation)
        wcont = WitnessVerificationContinuation.from_dict(_freeze(json.loads(json.dumps(raw_wc.to_dict()))))

    assert verified is True
    assert slices >= 2

    # Mutating a Group invalidates the witness as "stale" (distinct from "budget_reached").
    gdoc = read_group(cfg.shared_root, "grp-015")
    gdoc["group"]["dispatch_epoch"] = int(gdoc["group"].get("dispatch_epoch", 0)) + 1
    gdoc["meta"]["revision"] = int(gdoc["meta"].get("revision", 0)) + 1
    atomic_replace(shared_paths(cfg.shared_root)["groups"] / "grp-015.json", gdoc)
    stale_cont: WitnessVerificationContinuation | None = None
    stale_step: dict[str, object] | None = None
    for _ in range(20):
        stale_step = verify_ready_v3_witness_step(
            cfg,
            witness,
            budget=SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=64)),
            continuation=stale_cont,
            max_continuation_bytes=16384,
        )
        if stale_step["status"] != "budget_reached":
            break
        raw_sc = stale_step["continuation"]
        assert isinstance(raw_sc, WitnessVerificationContinuation)
        stale_cont = raw_sc
    assert stale_step is not None
    assert stale_step["status"] == "stale"


def test_trim_continuation_to_budget_preserves_discovery_cursor_when_truncated() -> None:
    buckets = tuple(
        MatchedBucket(
            owner_key=f"group.grp-{i:03d}",
            bucket_name="pool.gpu.1",
            bucket_key=f"group.grp-{i:03d}/pool.gpu.1",
            eligibility_key="pool",
            lane="gpu",
            width=1,
            revision=1,
            page_count=1,
            entry_count=1,
            group_name=f"grp-{i:03d}",
            page_bounds=((100 - i, f"task-{i:03d}", 100 - i, f"task-{i:03d}", 1),),
        )
        for i in range(50)
    )
    cont = RankedContinuation(
        index_revision=5,
        rebuild_generation=1,
        activation_epoch="ep-1",
        activation_sequence=1,
        after_rank=0,
        after_task_id="",
        groups_digest="deadbeef",
        discovery_after_owner="group.grp-049",
        discovery_done=False,
        discovered_buckets=buckets,
        cursor_active=False,
    )
    trimmed = _trim_continuation_to_budget(cont, max_bytes=2048)
    assert _continuation_encoded_size(trimmed) <= 2048
    assert trimmed.discovery_after_owner == "group.grp-049"
    assert len(trimmed.discovered_buckets) > 0
    # Earliest-rank bucket (i=49, rank=51) must be retained over later-rank buckets.
    assert trimmed.discovered_buckets[0].bucket_key == "group.grp-049/pool.gpu.1"


def test_f07_oversized_group_witness_converges_without_resetting_after_owner(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
    from qqtools.plugins.qexp.runtime.paths import group_path
    from qqtools.plugins.qexp.runtime.records import new_group, new_worker_member

    cfg = _make_project(tmp_path, machine="g1")
    init_shared_root(cfg.project_root / ".qexp", "g2", runtime_root=(tmp_path / "rt_g2").resolve())
    initialize_empty_group_service(cfg)
    group_names = [f"grp-{'x' * 52}-{i:03d}" for i in range(300)]
    for gname in group_names:
        gdoc = new_group(gname, "g1")
        gdoc["group"]["dispatch_state"] = "active"
        gdoc["group"]["worker_set"] = {
            "g1": new_worker_member(scheduling_role="primary"),
            "g2": new_worker_member(scheduling_role="primary"),
        }
        atomic_replace(group_path(cfg.shared_root, gname), gdoc)
        submit_specs(
            cfg,
            [
                {
                    "command": ["echo", "g2"],
                    "working_directory": str(tmp_path),
                    "requested_gpus": 1,
                    "machine": "g2",
                }
            ],
            group_name=gname,
        )

    expected_witness = capture_ready_v3_witness(cfg)
    assert expected_witness is not None

    cont: RankedContinuation | None = None
    seen_pre_owners: list[str] = []
    seen_post_owners: list[str] = []
    final_scan: dict[str, Any] | None = None
    for _ in range(250):
        scan = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=4,
            evaluator=lambda _bucket, _entry: "skip",
            continuation=cont,
            budget=SliceBudget(
                policy=WorkBudgetPolicy(record_hard_limit=8, operation_hard_limit=24, soft_deadline_ms=5000)
            ),
            max_continuation_bytes=16384,
        )
        if scan["status"] == "exhausted":
            final_scan = scan
            break
        assert scan["status"] == "budget_reached"
        cont = scan["continuation"]
        assert cont is not None
        encoded_size = len(json.dumps(cont.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8"))
        assert encoded_size <= 16384
        if cont.witness_phase == "pre" and cont.witness_after_owner is not None:
            if seen_pre_owners:
                assert cont.witness_after_owner >= seen_pre_owners[-1]
            seen_pre_owners.append(cont.witness_after_owner)
        elif cont.witness_phase == "post" and cont.witness_after_owner is not None:
            if seen_post_owners:
                assert cont.witness_after_owner >= seen_post_owners[-1]
            seen_post_owners.append(cont.witness_after_owner)

    assert final_scan is not None
    assert final_scan["witness"]["groups_digest"] == expected_witness["groups_digest"]
    assert len(seen_pre_owners) >= 2
    assert len(seen_post_owners) >= 2
