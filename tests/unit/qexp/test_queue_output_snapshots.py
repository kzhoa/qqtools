"""Responsive terminal snapshot and JSON invariance tests for `qexp queue`."""

from __future__ import annotations

import importlib
import importlib.abc
import json
import re
import sys

import pytest
from rich.cells import cell_len

from qqtools.plugins.qexp.cli.output import CliOutput, OutputKind, render
from qqtools.plugins.qexp.cli.output.queue import _can_use_approach_a, _cell_width, _suffix_elide_cells, _truncate_cells

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _sample_payload(*, shared_divergent: bool = False, wide_host: bool = False) -> dict[str, object]:
    g1_slots = [
        {
            "gpu_id": 0,
            "state": "reserved_this_project",
            "reservation_id": "res-l2",
            "task_id": "l2s233abcdef",
            "task_name": "L2/s233",
            "group_name": "overnight",
            "attempt_id": "l2s233abcdef-attempt-1",
        },
        {
            "gpu_id": 1,
            "state": "reserved_this_project",
            "reservation_id": "res-l2",
            "task_id": "l2s233abcdef",
            "task_name": "L2/s233",
            "group_name": "overnight",
            "attempt_id": "l2s233abcdef-attempt-1",
        },
        {
            "gpu_id": 2,
            "state": "unreserved",
            "reservation_id": None,
            "task_id": None,
            "task_name": None,
            "group_name": None,
            "attempt_id": None,
        },
        {
            "gpu_id": 3,
            "state": "unreserved",
            "reservation_id": None,
            "task_id": None,
            "task_name": None,
            "group_name": None,
            "attempt_id": None,
        },
    ]
    if wide_host:
        g1_slots.extend(
            [
                {
                    "gpu_id": i,
                    "state": "reserved_other_project" if i in {4, 5} else "unreserved",
                    "reservation_id": None,
                    "task_id": None,
                    "task_name": None,
                    "group_name": None,
                    "attempt_id": None,
                }
                for i in range(4, 8)
            ]
        )

    g1_waiting = [
        {
            "task_id": "wt70v0tg7w1c",
            "name": "compile",
            "group_name": "overnight",
            "lane": "gpu",
            "requested_gpus": 8 if wide_host else 4,
            "requested_cpus": 0,
            "queue_rank": 1,
            "paused": False,
            "placement": {"mode": "machines", "machines": ["g1"]},
            "admission_role": "primary",
            "shared": False,
            "eligible_machines": ["g1"],
            "selection_scope": "project",
            "fit": "needs_more_gpus",
            "admission": "unverified",
            "reason": "waiting_gpus",
            "blocked_by_task_id": None,
        },
        {
            "task_id": "ab12cd34ef56",
            "name": "probe",
            "group_name": "overnight",
            "lane": "gpu",
            "requested_gpus": 2,
            "requested_cpus": 0,
            "queue_rank": 2,
            "paused": False,
            "placement": {"mode": "machines", "machines": ["g1"]},
            "admission_role": "primary",
            "shared": False,
            "eligible_machines": ["g1"],
            "selection_scope": "project",
            "fit": "fits",
            "admission": "unverified",
            "reason": "first_observed_candidate",
            "blocked_by_task_id": None,
        },
        {
            "task_id": "sp45ab67cd89",
            "name": "sweep-01",
            "group_name": "overnight",
            "lane": "gpu",
            "requested_gpus": 2,
            "requested_cpus": 0,
            "queue_rank": 3,
            "paused": False,
            "placement": {"mode": "group", "machines": []},
            "admission_role": "primary",
            "shared": True,
            "eligible_machines": ["g1", "g2"],
            "selection_scope": "project",
            "fit": "fits",
            "admission": "unverified",
            "reason": "queued",
            "blocked_by_task_id": None,
        },
        {
            "task_id": "sp90ef12gh34",
            "name": "sweep-02",
            "group_name": "overnight",
            "lane": "gpu",
            "requested_gpus": 2,
            "requested_cpus": 0,
            "queue_rank": 4,
            "paused": False,
            "placement": {"mode": "group", "machines": []},
            "admission_role": "primary",
            "shared": True,
            "eligible_machines": ["g1", "g2"],
            "selection_scope": "project",
            "fit": "fits",
            "admission": "unverified",
            "reason": "queued",
            "blocked_by_task_id": None,
        },
    ]

    g2_shared = [
        {
            "task_id": "sp90ef12gh34" if shared_divergent else "sp45ab67cd89",
            "name": "sweep-02" if shared_divergent else "sweep-01",
            "group_name": "overnight",
            "lane": "gpu",
            "requested_gpus": 2,
            "requested_cpus": 0,
            "queue_rank": 4 if shared_divergent else 3,
            "paused": False,
            "placement": {"mode": "group", "machines": []},
            "admission_role": "primary",
            "shared": True,
            "eligible_machines": ["g1", "g2"],
            "selection_scope": "project",
            "fit": "fits",
            "admission": "unverified",
            "reason": "queued",
            "blocked_by_task_id": None,
        },
        {
            "task_id": "sp45ab67cd89" if shared_divergent else "sp90ef12gh34",
            "name": "sweep-01" if shared_divergent else "sweep-02",
            "group_name": "overnight",
            "lane": "gpu",
            "requested_gpus": 2,
            "requested_cpus": 0,
            "queue_rank": 3 if shared_divergent else 4,
            "paused": False,
            "placement": {"mode": "group", "machines": []},
            "admission_role": "primary",
            "shared": True,
            "eligible_machines": ["g1", "g2"],
            "selection_scope": "project",
            "fit": "fits",
            "admission": "unverified",
            "reason": "queued",
            "blocked_by_task_id": None,
        },
    ]

    return {
        "schema_version": 1,
        "scheduling_model": "ranked_queue_v1",
        "active_features": ["ranked-queue-v1"],
        "project": {"path": "/shared/research", "project_id": "proj1234567890ab", "source": "cwd"},
        "observed_at": "2026-12-13T01:45:00Z",
        "filters": {"worker": None, "group": None},
        "completeness": "complete",
        "observation_budget": {
            "file_reads_consumed": 18,
            "task_hydrations_consumed": 6,
            "bytes_consumed": 24576,
            "elapsed_ms": 14,
            "exhausted_reason": None,
            "has_more_machines": False,
        },
        "summary": {
            "machine_count": 2,
            "stale_machine_count": 0,
            "visible_gpus": 12 if wide_host else 8,
            "reserved_visible_gpus": 8 if wide_host else 6,
            "draining_gpus": 0,
            "unreserved_gpus": 4 if wide_host else 2,
            "unknown_gpus": 0,
            "queued_tasks": 5,
            "dependency_waiting_tasks": 1,
        },
        "machines": [
            {
                "machine_name": "g1",
                "is_local": True,
                "agent_state": "running",
                "freshness": "fresh",
                "resource_freshness": "fresh",
                "observed_at": "2026-12-13T01:44:57Z",
                "age_seconds": 3,
                "visible_gpu_ids": list(range(8 if wide_host else 4)),
                "reserved_gpu_ids": [0, 1, 4, 5] if wide_host else [0, 1],
                "unreserved_gpu_ids": [2, 3, 6, 7] if wide_host else [2, 3],
                "usable_unreserved_gpu_ids": [2, 3, 6, 7] if wide_host else [2, 3],
                "draining_gpu_ids": [],
                "gpu_slots": g1_slots,
                "external_vram": None,
                "cpu_lane": {"observable": True, "capacity_slots": 8, "reserved_slots": 2},
                "idle_job": {"observable": True, "state": "running", "training_admission_impact": "may_block"},
                "matched_buckets": [{"bucket_key": "group.overnight/pool.gpu.2", "revision": 1, "entry_count": 2}],
                "observed_candidates": {
                    "gpu": {
                        "task_id": "ab12cd34ef56",
                        "selection_scope": "project",
                        "fit": "fits",
                        "admission": "unverified",
                        "reason": "first_observed_candidate",
                    },
                    "cpu": None,
                },
                "waiting_candidates": g1_waiting,
                "external_blockers": [],
                "warnings": [],
            },
            {
                "machine_name": "g2",
                "is_local": False,
                "agent_state": "running",
                "freshness": "fresh",
                "resource_freshness": "fresh",
                "observed_at": "2026-12-13T01:44:58Z",
                "age_seconds": 2,
                "visible_gpu_ids": [0, 1, 2, 3],
                "reserved_gpu_ids": [0, 1, 2, 3],
                "unreserved_gpu_ids": [],
                "usable_unreserved_gpu_ids": [],
                "draining_gpu_ids": [],
                "gpu_slots": [
                    {
                        "gpu_id": 0,
                        "state": "reserved_this_project",
                        "reservation_id": "res-k",
                        "task_id": "k233abcdefgh",
                        "task_name": "K/s233",
                        "group_name": "overnight",
                        "attempt_id": "k233abcdefgh-attempt-1",
                    },
                    {
                        "gpu_id": 1,
                        "state": "reserved_this_project",
                        "reservation_id": "res-k",
                        "task_id": "k233abcdefgh",
                        "task_name": "K/s233",
                        "group_name": "overnight",
                        "attempt_id": "k233abcdefgh-attempt-1",
                    },
                    {
                        "gpu_id": 2,
                        "state": "reserved_this_project",
                        "reservation_id": "res-l3",
                        "task_id": "l3s233abcdef",
                        "task_name": "L3/s233",
                        "group_name": "overnight",
                        "attempt_id": "l3s233abcdef-attempt-1",
                    },
                    {
                        "gpu_id": 3,
                        "state": "reserved_this_project",
                        "reservation_id": "res-l3",
                        "task_id": "l3s233abcdef",
                        "task_name": "L3/s233",
                        "group_name": "overnight",
                        "attempt_id": "l3s233abcdef-attempt-1",
                    },
                ],
                "external_vram": None,
                "cpu_lane": {"observable": False, "capacity_slots": None, "reserved_slots": None},
                "idle_job": {"observable": False, "state": None, "training_admission_impact": None},
                "cursors": {},
                "observed_candidates": {
                    "gpu": {
                        "task_id": "attd29xsdgcr",
                        "selection_scope": "project",
                        "fit": "needs_more_gpus",
                        "admission": "unverified",
                        "reason": "hol_waiting_gpus",
                    },
                    "cpu": None,
                },
                "waiting_candidates": [
                    {
                        "task_id": "attd29xsdgcr",
                        "name": "L3/s234",
                        "group_name": "overnight",
                        "lane": "gpu",
                        "requested_gpus": 2,
                        "requested_cpus": 0,
                        "queue_scope": "home",
                        "admission_role": "primary",
                        "shared": False,
                        "wrapped": False,
                        "eligible_machines": ["g2"],
                        "selection_scope": "project",
                        "fit": "needs_more_gpus",
                        "admission": "unverified",
                        "reason": "hol_waiting_gpus",
                        "blocked_by_task_id": None,
                    },
                    *g2_shared,
                ],
                "external_blockers": [],
                "warnings": [],
            },
        ],
        "shared_pools": [
            {
                "eligible_machines": ["g1", "g2"],
                "admission_role": "primary",
                "tasks": [
                    {
                        "task_id": "sp45ab67cd89",
                        "name": "sweep-01",
                        "group_name": "overnight",
                        "requested_gpus": 2,
                        "requested_cpus": 0,
                    },
                    {
                        "task_id": "sp90ef12gh34",
                        "name": "sweep-02",
                        "group_name": "overnight",
                        "requested_gpus": 2,
                        "requested_cpus": 0,
                    },
                ],
            }
        ],
        "dependency_waiting": [
            {
                "task_id": "kp90xy12ab34",
                "name": "K-Probes",
                "group_name": "overnight",
                "requested_gpus": 2,
                "requested_cpus": 0,
                "unmet_dependency_ids": ["k233abcdefgh"],
            }
        ],
        "cpu_waiting": [
            {
                "task_id": "cpu012345678",
                "name": "prep",
                "group_name": "overnight",
                "requested_cpus": 2,
                "eligible_machines": ["g1"],
                "reason": "first_observed_candidate",
            }
        ],
        "next_actions": ["qexp why wt70v0tg7w1c"],
    }


def test_120col_4gpu_guarded_approach_a_and_no_free_wording() -> None:
    payload = _sample_payload(shared_divergent=False, wide_host=False)
    assert _can_use_approach_a(payload, details=False) is True
    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}), "human"
    )

    assert "free" not in rendered.lower()
    assert "QUEUE" in rendered
    assert "6/8 GPUs reserved" in rendered
    assert "wt70v0tg7w1c" in rendered
    assert "attd29xsdgcr" in rendered
    assert "Shared · g1, g2" in rendered
    assert "sp45ab67cd89" in rendered
    assert "sp90ef12gh34" in rendered
    assert "Waiting on dependencies" in rendered
    assert "kp90xy12ab34" in rendered
    assert "CPU" in rendered
    assert "2/8 slots reserved" in rendered
    assert "—" in rendered
    assert "idle-job: running (may block admission)" in rendered
    assert "Next:  qexp why wt70v0tg7w1c" in rendered


def test_divergent_shared_cursors_stay_on_approach_b_with_bidirectional_marker() -> None:
    payload = _sample_payload(shared_divergent=True)
    assert _can_use_approach_a(payload, details=False) is False
    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}), "human"
    )
    assert "Shared · g1, g2" not in rendered
    assert "↔" in rendered
    assert "sp45ab67cd89" in rendered
    assert "sp90ef12gh34" in rendered


def test_120col_8gpu_host_uses_two_line_sub_layout() -> None:
    payload = _sample_payload(wide_host=True)
    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}), "human"
    )
    lines = rendered.splitlines()
    g1_line = next(line for line in lines if line.startswith("g1"))
    assert "4/8 reserved" in g1_line
    assert "wt70v0tg7w1c" not in g1_line  # waiting tasks go on sub-lines for >4 GPU hosts
    assert any("wt70v0tg7w1c" in line and "◀═" in line and "needs 8 GPUs · 4 unreserved" in line for line in lines)
    assert any("ab12cd34ef56" in line and "#2 · g1 · ready · first observed candidate" in line for line in lines)


def test_80col_and_60col_never_truncate_copyable_task_ids() -> None:
    payload = _sample_payload()
    for width in (80, 60):
        rendered = render(
            CliOutput(OutputKind.QUEUE, payload, {"terminal_width": width, "color": False, "ascii": False}),
            "human",
        )
        assert "free" not in rendered.lower()
        for tid in ("wt70v0tg7w1c", "attd29xsdgcr", "sp45ab67cd89", "kp90xy12ab34", "cpu012345678"):
            assert tid in rendered
        if width < 70:
            assert "1. wt70v0tg7w1c" in rendered


def test_ascii_and_no_color_modes_emit_zero_ansi_and_plain_ascii() -> None:
    payload = _sample_payload(shared_divergent=True)
    rendered_ascii = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 80, "color": False, "ascii": True}),
        "human",
    )
    assert _ANSI_RE.search(rendered_ascii) is None
    assert "<==" in rendered_ascii
    assert "[ -- ]" in rendered_ascii or "[  --  ]" in rendered_ascii or "--" in rendered_ascii
    assert "<->" in rendered_ascii
    assert "◀" not in rendered_ascii
    assert "↔" not in rendered_ascii

    rendered_no_color = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}),
        "human",
    )
    assert _ANSI_RE.search(rendered_no_color) is None
    assert "↔" in rendered_no_color


def test_non_contiguous_gpu_slots_never_merge() -> None:
    payload = _sample_payload()
    payload["machines"][0]["gpu_slots"] = [
        {
            "gpu_id": 0,
            "state": "reserved_this_project",
            "reservation_id": "res-a",
            "task_id": "aaaaaaaaaaaa",
            "task_name": "TaskA",
            "group_name": None,
            "attempt_id": "a-1",
        },
        {
            "gpu_id": 1,
            "state": "reserved_this_project",
            "reservation_id": "res-b",
            "task_id": "bbbbbbbbbbbb",
            "task_name": "TaskB",
            "group_name": None,
            "attempt_id": "b-1",
        },
        {
            "gpu_id": 2,
            "state": "reserved_this_project",
            "reservation_id": "res-a",
            "task_id": "aaaaaaaaaaaa",
            "task_name": "TaskA",
            "group_name": None,
            "attempt_id": "a-1",
        },
        {
            "gpu_id": 3,
            "state": "unreserved",
            "reservation_id": None,
            "task_id": None,
            "task_name": None,
            "group_name": None,
            "attempt_id": None,
        },
    ]
    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}), "human"
    )
    g1_line = next(line for line in rendered.splitlines() if line.startswith("g1"))
    assert g1_line.count("TaskA") == 2
    assert g1_line.count("TaskB") == 1
    assert "unres" in g1_line


def test_cjk_task_names_align_cleanly_and_preserve_task_ids() -> None:
    payload = _sample_payload()
    payload["machines"][0]["gpu_slots"][0]["task_name"] = "中文训练模型"
    payload["machines"][0]["gpu_slots"][1]["task_name"] = "中文训练模型"
    payload["machines"][0]["waiting_candidates"][0]["name"] = "大模型编译任务"
    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}), "human"
    )
    assert "wt70v0tg7w1c" in rendered
    assert "大模型编译任务" in rendered
    # Verify cell width calculation doesn't crash or misalign brackets.
    g1_line = next(line for line in rendered.splitlines() if line.startswith("g1"))
    assert cell_len(g1_line) > len(g1_line)  # contains CJK wide chars


def test_details_json_byte_identical_while_human_details_adds_evidence() -> None:
    payload = _sample_payload()
    json_default = render(CliOutput(OutputKind.QUEUE, payload, {"details": False}), "json")
    json_details = render(CliOutput(OutputKind.QUEUE, payload, {"details": True}), "json")
    assert json_default == json_details

    human_details = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "details": True}),
        "human",
    )
    assert "ready_v3: group.overnight/pool.gpu.2(r1,2)" in human_details
    assert "Observation budget:" in human_details


def test_paused_candidate_displays_rank_placement_and_redirected_stdout_uses_ascii(monkeypatch) -> None:
    """Paused candidate displays rank, placement tag, and 'task paused'; non-TTY defaults to ASCII."""
    payload = _sample_payload(shared_divergent=True)
    payload["machines"][0]["waiting_candidates"][2]["paused"] = True
    payload["machines"][0]["waiting_candidates"][2]["reason"] = "task_paused"

    rendered_unicode = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}),
        "human",
    )
    assert "#3 · group · task paused" in rendered_unicode

    # Without explicit `ascii` override and with non-TTY stdout, renderer degrades to plain ASCII.
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    rendered_redirected = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False}),
        "human",
    )
    assert "<==" in rendered_redirected
    assert "◀" not in rendered_redirected
    assert "↔" not in rendered_redirected


def test_missing_resource_snapshot_sparse_physical_gpu_headers_and_strict_ascii() -> None:
    """Regression (#16 Findings 6, 7, 8): missing gpu.json -> [ ? ] + gpu missing; physical GPU IDs; strict ASCII."""
    payload = _sample_payload(shared_divergent=True)
    # Sparse physical GPU IDs on g1 ([2, 5]) and different physical GPU IDs on g2 ([0, 1]) -> per-machine headers.
    payload["machines"][0]["gpu_slots"] = [
        {**payload["machines"][0]["gpu_slots"][0], "gpu_id": 2},
        {**payload["machines"][0]["gpu_slots"][2], "gpu_id": 5},
    ]
    payload["machines"][1]["gpu_slots"] = []
    payload["machines"][1]["resource_freshness"] = "missing"
    payload["machines"][1]["freshness"] = "fresh"
    payload["machines"][1]["waiting_candidates"] = []

    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}),
        "human",
    )
    assert "GPU 2" in rendered and "GPU 5" in rendered
    assert "GPU 0" not in rendered
    assert "[ no GPUs ]" not in rendered
    assert "gpu missing" in rendered
    assert "agent fresh" not in rendered
    assert "[ ? ]" in rendered or "[   ?    ]" in rendered or "?" in rendered

    # Strict ASCII mode on ASCII fixture must be 100% ASCII-encodable (zero middle dots or Unicode glyphs).
    rendered_ascii = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": True}),
        "human",
    )
    rendered_ascii.encode("ascii")


def test_pitch_alignment_120col_more_queued_humanized_reasons_and_group_gpu_limit() -> None:
    """Regression (#36/#38): 120-col <=4G +K more queued, humanized external/CPU reasons, group GPU limit (used/limit on M)."""
    payload = _sample_payload(shared_divergent=True, wide_host=False)
    g1 = payload["machines"][0]
    base_cand = g1["waiting_candidates"][0]
    g1["waiting_candidates"] = [
        {
            **base_cand,
            "task_id": "t1aaaaaaaaaa",
            "name": "job-1",
            "reason": "group_gpu_limit",
            "group_used_gpus": 2,
            "gpu_limit_gpus": 2,
        },
        {**base_cand, "task_id": "t2bbbbbbbbbb", "name": "job-2", "reason": "group_gpu_limit"},
        {**base_cand, "task_id": "t3cccccccccc", "name": "job-3", "reason": "queued"},
        {**base_cand, "task_id": "t4dddddddddd", "name": "job-4", "reason": "queued"},
    ]
    g1["external_blockers"] = [
        {
            "task_id": "ext123456789",
            "group_name": "other",
            "lane": "gpu",
            "requested_gpus": 2,
            "reason": "first_observed_candidate",
        }
    ]
    payload["cpu_waiting"] = [
        {
            "task_id": "cpu012345678",
            "name": "prep",
            "group_name": "overnight",
            "requested_cpus": 2,
            "eligible_machines": ["g1"],
            "reason": "hol_waiting_cpus",
        }
    ]

    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}),
        "human",
    )
    lines = rendered.splitlines()
    g1_line = next(line for line in lines if line.startswith("g1"))
    # Line 1 must NOT show misleading +3 when lines 3-4 show jobs 2-3; footer shows +1 more queued.
    assert "+3" not in g1_line
    assert "+1 more queued" in rendered
    assert "t2bbbbbbbbbb" in rendered
    assert "t3cccccccccc" in rendered
    # group_gpu_limit shows (2/2 on g1) when counts are available, and falls back cleanly otherwise.
    assert "group GPU limit (2/2 on g1)" in rendered
    assert "group GPU limit on g1" in rendered
    # External blocker and CPU waiting reasons must be humanized (no raw snake_case enum strings).
    assert "external ahead: ext123456789 (other, 2G, ready)" in rendered
    assert "first_observed_candidate" not in rendered
    assert "waiting for CPUs" in rendered
    assert "hol_waiting_cpus" not in rendered


def test_queue_cell_width_truncation_and_elision_preserve_unicode_clusters() -> None:
    samples = [
        "ascii-task",
        "中文训练模型",
        "cafe\u0301",
        "a\u0300\u0301b",
        "中e\u0301文",
        "🚀",
    ]
    for sample in samples:
        assert _cell_width(sample) == cell_len(sample)

    # Prefix truncation keeps combining sequences intact and respects CJK cell widths.
    assert _truncate_cells("e\u0301abcdef", 2, ascii_mode=False) == "e\u0301…"
    assert cell_len(_truncate_cells("e\u0301abcdef", 2, ascii_mode=False)) <= 2
    assert _truncate_cells("中文训练模型", 5, ascii_mode=False) == "中文…"
    assert cell_len(_truncate_cells("中文训练模型", 5, ascii_mode=False)) == 5
    assert _truncate_cells("中文训练模型", 4, ascii_mode=False) == "中…"
    assert cell_len(_truncate_cells("中文训练模型", 4, ascii_mode=False)) <= 4
    assert _truncate_cells("中文训练模型", 6, ascii_mode=True) == "中..."
    assert cell_len(_truncate_cells("中文训练模型", 6, ascii_mode=True)) <= 6

    # Suffix elision never orphans combining marks onto the leading ellipsis.
    assert _suffix_elide_cells("abce\u0301f", 2, ascii_mode=False) == "…f"
    assert _suffix_elide_cells("abcde\u0301", 2, ascii_mode=False) == "…e\u0301"
    assert cell_len(_suffix_elide_cells("abcde\u0301", 2, ascii_mode=False)) == 2
    assert _suffix_elide_cells("中文训练模型", 5, ascii_mode=False) == "…模型"
    assert cell_len(_suffix_elide_cells("中文训练模型", 5, ascii_mode=False)) == 5
    assert _suffix_elide_cells("中文训练模型", 4, ascii_mode=False) == "…型"
    assert cell_len(_suffix_elide_cells("中文训练模型", 4, ascii_mode=False)) <= 4
    assert _suffix_elide_cells("中文训练模型", 6, ascii_mode=True) == "..模型"
    assert cell_len(_suffix_elide_cells("中文训练模型", 6, ascii_mode=True)) == 6

    # End-to-end rendering with combining sequences and long CJK labels aligns cleanly.
    payload = _sample_payload()
    payload["machines"][0]["gpu_slots"][0]["task_name"] = "项目cafe\u0301训练长名称"
    payload["machines"][0]["gpu_slots"][1]["task_name"] = "项目cafe\u0301训练长名称"
    payload["machines"][0]["waiting_candidates"][0]["name"] = "cafe\u0301-大模型编译超长任务名称测试"
    rendered = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}),
        "human",
    )
    assert "wt70v0tg7w1c" in rendered
    assert "cafe\u0301-大模型编译" in rendered
    assert "…\u0301" not in rendered


def test_queue_renderer_works_without_rich_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _sample_payload()
    payload["machines"][0]["gpu_slots"][0]["task_name"] = "模型e\u0301"
    payload["machines"][0]["gpu_slots"][1]["task_name"] = "模型e\u0301"
    payload["machines"][0]["waiting_candidates"][0]["name"] = "cafe\u0301-中文训练"

    class _BlockRichFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
            if fullname == "rich" or fullname.startswith("rich."):
                raise ModuleNotFoundError("No module named 'rich'", name="rich")
            return None

    for mod_name in [name for name in sys.modules if name == "rich" or name.startswith("rich.")]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BlockRichFinder(), *sys.meta_path])

    queue_mod = importlib.reload(importlib.import_module("qqtools.plugins.qexp.cli.output.queue"))
    json_out = render(CliOutput(OutputKind.QUEUE, payload, {}), "json")
    assert json.loads(json_out)["schema_version"] == 1

    human_unicode = queue_mod.render_queue(
        payload,
        {"terminal_width": 120, "color": False, "ascii": False, "watch_interval": 0.5},
    )
    assert "QUEUE" in human_unicode
    assert "cafe\u0301-中文训练" in human_unicode
    assert "Watching every 0.5s" in human_unicode

    human_ascii = queue_mod.render_queue(
        payload,
        {
            "terminal_width": 80,
            "color": False,
            "ascii": True,
            "stale_banner": "Stale view: refresh failed",
        },
    )
    assert "Stale view: refresh failed" in human_ascii
    assert "wt70v0tg7w1c" in human_ascii
    assert "rich" not in sys.modules


def test_gather_rendering_unicode_ascii_narrow_and_cross_group_disclosure() -> None:
    payload = _sample_payload(shared_divergent=False, wide_host=False)
    g1 = payload["machines"][0]
    g1["gather"] = {
        "target_machine": "g1",
        "task_id": "wt70v0tg7w1c",
        "gather_id": "gth_01",
        "generation": 17,
        "slot_state": "active",
        "state": "accumulating",
        "requested_gpus": 4,
        "usable_unreserved_gpus": 2,
        "group_name": "alpha",
        "has_other_project_reservations": True,
    }
    g1["waiting_candidates"][0]["is_gather_target"] = True
    g1["waiting_candidates"][1]["fit"] = "fits"
    g1["waiting_candidates"][1]["reason"] = "held_by_gather"
    g1["waiting_candidates"][1]["held_by_task_id"] = "wt70v0tg7w1c"

    # Gather disables Approach A collapse on shared tracks.
    assert _can_use_approach_a(payload, details=False) is False

    rendered_unicode = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}),
        "human",
    )
    assert "◆ wt70v0tg7w1c" in rendered_unicode
    assert "Gathering (this Project) · needs 4 GPUs · 2 usable" in rendered_unicode
    assert "Other Projects' primary work may still use unreserved capacity." in rendered_unicode
    assert "held_by_gather (wt70v0tg7w1c)" in rendered_unicode

    rendered_ascii = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 80, "color": False, "ascii": True}),
        "human",
    )
    assert "[*] wt70v0tg7w1c" in rendered_ascii
    assert "Gathering (this Project) - needs 4 GPUs - 2 usable" in rendered_ascii
    assert "held_by_gather (wt70v0tg7w1c)" in rendered_ascii

    rendered_narrow = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 60, "color": False, "ascii": False}),
        "human",
    )
    assert "◆ wt70v0tg7w1c" in rendered_narrow
    assert "held_by_gather (wt70v0tg7w1c)" in rendered_narrow

    # Honest --group disclosure when Gather belongs to another Group.
    payload["filters"] = {"worker": None, "group": "beta"}
    rendered_other_group = render(
        CliOutput(OutputKind.QUEUE, payload, {"terminal_width": 120, "color": False, "ascii": False}),
        "human",
    )
    assert "Gathering (this Project · group alpha) · needs 4 GPUs · 2 usable" in rendered_other_group
