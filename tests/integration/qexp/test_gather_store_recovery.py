"""Integration tests for on-disk Gather store recovery, multi-process lock races, and ABA safety."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.runtime.gather import (
    GatherSlotRecord,
    allocate_gather_generation,
    list_gather_slots,
    new_gather_id,
    read_gather_slot,
    unlink_gather_slot_if_matches,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.locks import gather_slot_lock
from qqtools.plugins.qexp.runtime.paths import gather_slot_path
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _mp_allocate_and_write(shared_root_str: str, machine: str, worker_idx: int, results_queue: object) -> None:
    root = Path(shared_root_str)
    allocated: list[int] = []
    for i in range(5):
        with gather_slot_lock(root, machine):
            gen = allocate_gather_generation(root, machine)
            rec = GatherSlotRecord(
                schema_version=1,
                state="active",
                project_id="proj-mp",
                machine_name=machine,
                registration_generation="reg-1",
                task_id=f"task_w{worker_idx}_{i}",
                group_name=None,
                requested_gpus=4,
                gather_id=new_gather_id(),
                generation=gen,
                created_at="2026-12-14T06:00:00Z",
                created_by_machine=machine,
            )
            write_gather_slot(root, rec)
            read_back = read_gather_slot(root, machine)
            assert read_back is not None
            assert read_back.generation == gen
            allocated.append(gen)
    results_queue.put(allocated)  # type: ignore[attr-defined]


def test_gather_slot_arming_active_listing_and_corrupt_diagnostics(tmp_path: Path) -> None:
    cfg = init_shared_root(
        (tmp_path / "proj" / ".qexp").resolve(), "g1", runtime_root=(tmp_path / "machine" / "g1").resolve()
    )
    activate_ranked_queue(cfg)
    shared_root = cfg.shared_root

    with gather_slot_lock(shared_root, "g1"):
        gen1 = allocate_gather_generation(shared_root, "g1")
        assert gen1 == 1
        gid1 = new_gather_id()
        arming = GatherSlotRecord(
            schema_version=1,
            state="arming",
            project_id="proj-1",
            machine_name="g1",
            registration_generation="reg-1",
            task_id="task_a",
            group_name="grp_1",
            requested_gpus=4,
            gather_id=gid1,
            generation=gen1,
            created_at="2026-12-14T06:00:00Z",
            created_by_machine="g2",
        )
        write_gather_slot(shared_root, arming)
        assert read_gather_slot(shared_root, "g1") == arming

        active = GatherSlotRecord(
            schema_version=1,
            state="active",
            project_id="proj-1",
            machine_name="g1",
            registration_generation="reg-1",
            task_id="task_a",
            group_name="grp_1",
            requested_gpus=4,
            gather_id=gid1,
            generation=gen1,
            created_at="2026-12-14T06:00:00Z",
            created_by_machine="g2",
        )
        write_gather_slot(shared_root, active)

    # Write a corrupt sidecar for g2 to verify list_gather_slots skips *.gen.json and reports corrupt without crashing
    corrupt_path = gather_slot_path(shared_root, "g2")
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{not valid json", encoding="utf-8")

    listing = list_gather_slots(shared_root)
    assert len(listing.slots) == 1
    assert listing.slots[0] == active
    assert len(listing.corrupt) == 1
    assert listing.corrupt[0].machine_name == "g2"


def test_gather_slot_aba_delayed_cleanup_leaves_newer_generation_intact(tmp_path: Path) -> None:
    root = tmp_path / ".qexp"
    root.mkdir(parents=True, exist_ok=True)

    with gather_slot_lock(root, "g1"):
        gen_a = allocate_gather_generation(root, "g1")
        gid_a = new_gather_id()
        rec_a = GatherSlotRecord(
            schema_version=1,
            state="active",
            project_id="proj-1",
            machine_name="g1",
            registration_generation="reg-1",
            task_id="task_same",
            group_name=None,
            requested_gpus=4,
            gather_id=gid_a,
            generation=gen_a,
            created_at="2026-12-14T06:00:00Z",
            created_by_machine="g1",
        )
        write_gather_slot(root, rec_a)

        # Release A
        assert unlink_gather_slot_if_matches(root, "g1", gather_id=gid_a, generation=gen_a, task_id="task_same") is True
        assert read_gather_slot(root, "g1") is None

        # Arm B on the exact same (task_id, machine_name)
        gen_b = allocate_gather_generation(root, "g1")
        assert gen_b > gen_a
        gid_b = new_gather_id()
        assert gid_b != gid_a
        rec_b = GatherSlotRecord(
            schema_version=1,
            state="active",
            project_id="proj-1",
            machine_name="g1",
            registration_generation="reg-1",
            task_id="task_same",
            group_name=None,
            requested_gpus=4,
            gather_id=gid_b,
            generation=gen_b,
            created_at="2026-12-14T06:01:00Z",
            created_by_machine="g1",
        )
        write_gather_slot(root, rec_b)

        # Delayed cleanup for A must NOT unlink B
        assert (
            unlink_gather_slot_if_matches(root, "g1", gather_id=gid_a, generation=gen_a, task_id="task_same") is False
        )
        assert read_gather_slot(root, "g1") == rec_b


def test_gather_slot_lock_multiprocess_monotonic_generation(tmp_path: Path) -> None:
    root = tmp_path / ".qexp"
    root.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_mp_allocate_and_write, args=(str(root), "g1", idx, q)) for idx in range(3)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    all_gens: list[int] = []
    for _ in procs:
        all_gens.extend(q.get(timeout=5))
    assert sorted(all_gens) == list(range(1, 16))
