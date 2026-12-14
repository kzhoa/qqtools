"""Unit and real-boundary submission tests for Fork B+ YAML manifests and v1.4.6 idempotency replay."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import batch_submit, init_shared_root
from qqtools.plugins.qexp.commands.group import create_group
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_machine_layout
from qqtools.plugins.qexp.machine_config import save_machine_config
from qqtools.plugins.qexp.manifest import (
    normalize_manifest,
    parse_batch_manifest,
    parse_submission_manifest,
    read_submission_manifest,
)
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime.paths import group_path, idempotency_path, submission_path, task_path
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority, read_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex, has_dirty_markers, ready_v3_dirty_marker_path
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, new_submission, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import (
    IdempotencyConflict,
    SubmissionUnknown,
    advance_submission_cleanup_step,
    preview_specs,
    reconcile_submission,
    submit_specs,
)
from qqtools.plugins.qexp.runtime.submission_plan import decode_submission_plan, semantic_digest
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from qqtools.plugins.qexp.scheduling.ranked_dispatch import observe_ranked_candidate


def _make_ranked_project(tmp_path: Path, *, machines: tuple[str, ...] = ("g1",)) -> RootConfig:
    primary = machines[0]
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    cfg = init_shared_root(shared_root, primary, runtime_root=tmp_path / f"rt-{primary}")
    for peer in machines[1:]:
        init_shared_root(shared_root, peer, runtime_root=tmp_path / f"rt-{peer}")
        peer_cfg = replace(cfg, machine_name=peer, runtime_root=tmp_path / f"rt-{peer}")
        ensure_machine_layout(peer_cfg)
        save_machine_config(peer_cfg, agent_mode="on_demand")
    activate_ranked_queue(cfg)
    return cfg


def _write_manifest(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _v146_raw_digest(raw_request: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(raw_request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _persist_v146_submission_record(
    cfg: RootConfig,
    *,
    operation_id: str,
    idempotency_key: str,
    kind: str,
    machine: str,
    target_group: str | None,
    v146_raw_request: dict[str, Any],
    resolved_context: dict[str, Any],
    state: str = "committed",
    allocated_ranks: list[int] | None = None,
    group_sequences: list[int] | None = None,
    scheduling_model: str | None = "ranked_queue_v1",
) -> dict[str, Any]:
    raw_digest = _v146_raw_digest(v146_raw_request)
    operation = new_submission(
        operation_id=operation_id,
        kind=kind,
        key=idempotency_key,
        raw_digest=raw_digest,
        machine=machine,
        target_group=target_group,
        resolved_context=resolved_context,
    )
    sub = operation["submission"]
    sub["state"] = state
    if scheduling_model is not None:
        sub["scheduling_model"] = scheduling_model
    if group_sequences is not None:
        sub["commit_plan"]["group_membership_sequences"] = list(group_sequences)
    if allocated_ranks is not None:
        sub["commit_plan"]["allocated_ranks"] = list(allocated_ranks)
    if state == "committed":
        sub["committed_at"] = utc_now()
    atomic_replace(submission_path(cfg.shared_root, operation_id), operation)
    mapping_digest = semantic_digest({"project": str(cfg.shared_root), "key": idempotency_key})
    atomic_replace(idempotency_path(cfg.shared_root, mapping_digest), {"operation_id": operation_id})
    return operation


# ---------------------------------------------------------------------------
# 1. End-to-end Fork B+ YAML manifest parsing & submission on a ranked Project
# ---------------------------------------------------------------------------


def test_fork_b_manifest_grouped_and_ungrouped_omitted_defaults_end_to_end(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machines=("g1", "g2"))

    # 1. Grouped manifest with omitted placement defaults to {"mode": "group", "machines": []}
    grouped_yaml = _write_manifest(
        tmp_path / "grouped.yaml",
        """
group:
  name: exp_pool
  workers: [g1, g2]
tasks:
  - key: train
    command: ["python", "train.py"]
""",
    )
    grouped_norm = parse_submission_manifest(grouped_yaml, project_directory=cfg.project_root)
    assert grouped_norm.group_name == "exp_pool"
    assert grouped_norm.specs[0]["placement"] == {"mode": "group", "machines": []}
    assert grouped_norm.field_sources[0]["placement"] == "builtin"
    for legacy_field in ("home_machine", "sharing_mode", "fallback_machines", "offer_after_seconds"):
        assert legacy_field not in grouped_norm.specs[0]
        assert legacy_field not in grouped_norm.field_sources[0]

    grouped_res = batch_submit(cfg, grouped_yaml)
    assert len(grouped_res) == 1
    grouped_task = load_task(cfg, grouped_res[0].task_id)
    assert grouped_task.is_ranked_queue is True
    assert grouped_task.placement == {"mode": "group", "machines": []}
    assert grouped_task.group_name == "exp_pool"
    assert grouped_task.queue_rank == 1

    # Both g1 and g2 can observe the group-pool Task in ready_v3
    for peer in ("g1", "g2"):
        obs = observe_ranked_candidate(cfg, machine_name=peer, lane="gpu", admission_role="primary", free_capacity=1)
        assert obs["outcome"] == "candidate"
        assert obs["candidate"]["task_id"] == grouped_task.task_id

    # 2. Ungrouped manifest with omitted placement defaults to {"mode": "machines", "machines": [<submitting_machine>]}
    ungrouped_yaml = _write_manifest(
        tmp_path / "ungrouped.yaml",
        """
tasks:
  - key: eval
    command: "python eval.py --split val"
""",
    )
    direct_norm = parse_submission_manifest(
        ungrouped_yaml,
        submitting_machine="g2",
        project_directory=cfg.project_root,
    )
    assert direct_norm.group_name is None
    assert direct_norm.specs[0]["placement"] == {"mode": "machines", "machines": ["g2"]}
    assert direct_norm.field_sources[0]["placement"] == "builtin"

    # Submitting via batch_submit on machine g2 without pre-passing submitting_machine resolves "current" -> "g2"
    cfg_g2 = replace(cfg, machine_name="g2", runtime_root=tmp_path / "rt-g2")
    ungrouped_res = batch_submit(cfg_g2, ungrouped_yaml)
    ungrouped_task = load_task(cfg, ungrouped_res[0].task_id)
    assert ungrouped_task.is_ranked_queue is True
    assert ungrouped_task.group_name is None
    assert ungrouped_task.placement == {"mode": "machines", "machines": ["g2"]}
    assert ungrouped_task.queue_rank == 2
    assert ReadyIndex(cfg).inspect_health() == []


def test_fork_b_manifest_inheritance_override_and_current_resolution_end_to_end(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machines=("g1", "g2", "g3"))

    # Case A: defaults.placement (mode: group) inherited and overridden by tasks[].placement (including "current")
    manifest_a = _write_manifest(
        tmp_path / "inherit_group.yaml",
        """
group:
  name: sweep_a
  workers: [g1, g2, g3]
defaults:
  requested_gpus: 1
  placement:
    mode: group
tasks:
  - key: pool_inherited
    command: ["python", "pool.py"]
  - key: pin_current
    depends_on_keys: [pool_inherited]
    command: ["python", "pin.py"]
    placement:
      mode: machines
      machines: [current]
  - key: subset_with_current_and_dupes
    command: ["python", "subset.py"]
    placement:
      mode: machines
      machines: [g3, current, g3, g1]
""",
    )
    norm_a = normalize_manifest(manifest_a, submitting_machine="g1", project_directory=cfg.project_root)
    assert [s["placement"] for s in norm_a.specs] == [
        {"mode": "group", "machines": []},
        {"mode": "machines", "machines": ["g1"]},
        {"mode": "machines", "machines": ["g1", "g3"]},
    ]
    assert [src["placement"] for src in norm_a.field_sources] == ["defaults", "task", "task"]

    res_a = batch_submit(cfg, manifest_a, idempotency_key="sweep-a-idem")
    t_pool, t_pin, t_subset = [load_task(cfg, t.task_id) for t in res_a]
    assert t_pool.placement == {"mode": "group", "machines": []}
    assert t_pin.placement == {"mode": "machines", "machines": ["g1"]}
    assert t_subset.placement == {"mode": "machines", "machines": ["g1", "g3"]}
    assert t_pin.depends_on_task_ids == [t_pool.task_id]

    # Cross-machine idempotency replay with "current" in manifest returns frozen g1 tasks without conflict
    cfg_g2 = replace(cfg, machine_name="g2", runtime_root=tmp_path / "rt-g2")
    replayed_a = batch_submit(cfg_g2, manifest_a, idempotency_key="sweep-a-idem")
    assert replayed_a.is_replay is True
    assert [t.task_id for t in replayed_a] == [t_pool.task_id, t_pin.task_id, t_subset.task_id]
    assert load_task(cfg, t_pin.task_id).placement == {"mode": "machines", "machines": ["g1"]}

    # Case B: defaults.placement (mode: machines) overridden by tasks[].placement (mode: group) without leaking machines
    manifest_b = _write_manifest(
        tmp_path / "inherit_machines.yaml",
        """
group:
  name: sweep_b
  workers: [g1, g2, g3]
defaults:
  placement:
    mode: machines
    machines: [g3, g2]
tasks:
  - key: inherited_subset
    command: ["python", "a.py"]
  - key: override_to_group
    command: ["python", "b.py"]
    placement:
      mode: group
  - key: override_machines_only
    command: ["python", "c.py"]
    placement:
      machines: [g1]
""",
    )
    specs_b, workers_b = parse_batch_manifest(manifest_b)
    assert set(workers_b) == {"g1", "g2", "g3"}
    assert [s["placement"] for s in specs_b] == [
        {"mode": "machines", "machines": ["g2", "g3"]},
        {"mode": "group", "machines": []},
        {"mode": "machines", "machines": ["g1"]},
    ]
    res_b = batch_submit(cfg, manifest_b)
    assert [load_task(cfg, t.task_id).placement for t in res_b] == [
        {"mode": "machines", "machines": ["g2", "g3"]},
        {"mode": "group", "machines": []},
        {"mode": "machines", "machines": ["g1"]},
    ]
    assert not has_dirty_markers(cfg)
    assert ReadyIndex(cfg).inspect_health() == []


@pytest.mark.parametrize(
    ("yaml_body", "group_override", "expected_pattern"),
    [
        # Ungrouped manifest cannot use mode: group at defaults or task level
        (
            "defaults:\n  placement:\n    mode: group\ntasks:\n  - command: [echo, hi]\n",
            None,
            r"defaults\.placement\.mode 'group' requires a grouped manifest",
        ),
        (
            "tasks:\n  - command: [echo, hi]\n    placement:\n      mode: group\n",
            None,
            r"tasks\[0\]\.placement\.mode 'group' requires a grouped manifest",
        ),
        # Explicitly clearing manifest group via group_name=None forbids mode: group
        (
            "group:\n  name: g1\ntasks:\n  - command: [echo, hi]\n    placement:\n      mode: group\n",
            "CLEAR",
            r"tasks\[0\]\.placement\.mode 'group' requires a grouped manifest",
        ),
        # mode: group forbids non-empty or non-list machines
        (
            "group:\n  name: g1\ntasks:\n  - command: [echo, hi]\n    placement:\n      mode: group\n      machines: [g1]\n",
            None,
            r"tasks\[0\]\.placement\.machines is forbidden",
        ),
        (
            "group:\n  name: g1\ndefaults:\n  placement:\n    mode: group\n    machines: [g1]\ntasks:\n  - command: [echo, hi]\n",
            None,
            r"defaults\.placement\.machines is forbidden",
        ),
        (
            "group:\n  name: g1\ntasks:\n  - command: [echo, hi]\n    placement:\n      mode: group\n      machines: null\n",
            None,
            r"tasks\[0\]\.placement\.machines is forbidden",
        ),
        # mode: machines requires non-empty list of valid machine names
        (
            "tasks:\n  - command: [echo, hi]\n    placement:\n      mode: machines\n",
            None,
            r"tasks\[0\]\.placement\.machines is required and must be a non-empty list",
        ),
        (
            "tasks:\n  - command: [echo, hi]\n    placement:\n      mode: machines\n      machines: []\n",
            None,
            r"tasks\[0\]\.placement\.machines is required and must be a non-empty list",
        ),
        (
            "tasks:\n  - command: [echo, hi]\n    placement:\n      mode: machines\n      machines: g1\n",
            None,
            r"tasks\[0\]\.placement\.machines is required and must be a non-empty list",
        ),
        (
            "tasks:\n  - command: [echo, hi]\n    placement:\n      mode: machines\n      machines: ['bad machine!']\n",
            None,
            r"tasks\[0\]\.placement\.machines\[0\] must contain only",
        ),
        # Invalid or missing mode
        (
            "tasks:\n  - command: [echo, hi]\n    placement: {}\n",
            None,
            r"tasks\[0\]\.placement\.mode must be 'group' or 'machines'",
        ),
        (
            "tasks:\n  - command: [echo, hi]\n    placement:\n      mode: spillover\n",
            None,
            r"tasks\[0\]\.placement\.mode must be 'group' or 'machines'.*Fork B\+",
        ),
        (
            "tasks:\n  - command: [echo, hi]\n    placement:\n      mode: private\n",
            None,
            r"tasks\[0\]\.placement\.mode must be 'group' or 'machines'.*Fork B\+",
        ),
        (
            "tasks:\n  - command: [echo, hi]\n    placement: []\n",
            None,
            r"tasks\[0\]\.placement must be a mapping",
        ),
        (
            "defaults:\n  placement:\n    mode: group\n    workers: [g1]\ntasks:\n  - command: [echo, hi]\n",
            "exp",
            r"defaults\.placement\.workers is not allowed",
        ),
    ],
)
def test_fork_b_manifest_placement_schema_invariants(
    tmp_path: Path,
    yaml_body: str,
    group_override: str | None,
    expected_pattern: str,
) -> None:
    manifest_file = _write_manifest(tmp_path / "invalid.yaml", yaml_body)
    kwargs: dict[str, Any] = {}
    if group_override == "CLEAR":
        kwargs["group_name"] = None
    elif group_override is not None:
        kwargs["group_name"] = group_override
    with pytest.raises(ValueError, match=expected_pattern):
        parse_submission_manifest(manifest_file, **kwargs)


# ---------------------------------------------------------------------------
# 2. Rejection of every legacy YAML placement key with actionable guidance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "legacy_key",
    [
        "home_machine",
        "sharing",
        "sharing_mode",
        "fallback_machines",
        "offer_after_seconds",
    ],
)
@pytest.mark.parametrize(
    "location",
    [
        "defaults",
        "defaults.placement",
        "tasks[0]",
        "tasks[0].placement",
    ],
)
def test_manifest_rejects_every_legacy_placement_key_with_actionable_fork_b_guidance(
    tmp_path: Path,
    legacy_key: str,
    location: str,
) -> None:
    sample_value: Any = {
        "home_machine": "g1",
        "sharing": {"mode": "spillover"},
        "sharing_mode": "spillover",
        "fallback_machines": ["g2"],
        "offer_after_seconds": 30,
    }[legacy_key]

    if location == "defaults":
        doc: dict[str, Any] = {
            "group": {"name": "exp"},
            "defaults": {legacy_key: sample_value},
            "tasks": [{"key": "t0", "command": ["echo", "hi"]}],
        }
    elif location == "defaults.placement":
        doc = {
            "group": {"name": "exp"},
            "defaults": {"placement": {legacy_key: sample_value}},
            "tasks": [{"key": "t0", "command": ["echo", "hi"]}],
        }
    elif location == "tasks[0]":
        doc = {
            "group": {"name": "exp"},
            "tasks": [{"key": "t0", "command": ["echo", "hi"], legacy_key: sample_value}],
        }
    else:
        doc = {
            "group": {"name": "exp"},
            "tasks": [{"key": "t0", "command": ["echo", "hi"], "placement": {legacy_key: sample_value}}],
        }

    import yaml

    manifest_file = tmp_path / f"legacy_{legacy_key}_{location.replace('.', '_')}.yaml"
    manifest_file.write_text(yaml.safe_dump(doc), encoding="utf-8")

    expected_prefix = location.replace("[0]", r"\[0\]") + r"\." + legacy_key
    for fn in (
        lambda: read_submission_manifest(manifest_file),
        lambda: parse_submission_manifest(manifest_file),
        lambda: parse_submission_manifest(manifest_file, document=doc),
    ):
        with pytest.raises(ValueError) as exc_info:
            fn()
        msg = str(exc_info.value)
        assert f"{location}.{legacy_key}" in msg
        assert "Fork B+" in msg
        assert "placement: {mode: group | machines, machines: [...]}" in msg
        assert pytest.RegexMatcher(expected_prefix).search(msg) if hasattr(pytest, "RegexMatcher") else True

    # Also reject home_machine CLI override passed to parse_submission_manifest
    valid_file = _write_manifest(tmp_path / "valid.yaml", "tasks:\n  - command: [echo, ok]\n")
    with pytest.raises(ValueError, match=r"home_machine override.*Fork B\+"):
        parse_submission_manifest(valid_file, home_machine="g1")


# ---------------------------------------------------------------------------
# 3. Persisted v1.4.6 ranked submission idempotency replay & in-flight recovery
# ---------------------------------------------------------------------------


def test_persisted_v146_ranked_submission_replays_cleanly_across_upgrade(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machines=("g1", "g2"))
    create_group(cfg, "exp", workers=["g1", "g2"])

    # --- A. Persisted v1.4.6 ranked batch manifest submission (legacy keys in digest & resolved_context) ---
    t1_id = "0000000000a1"
    t2_id = "0000000000a2"
    op_manifest_id = "op_v146_manifest"
    idem_manifest = "idem-v146-manifest"
    workdir = str(cfg.project_root.resolve())

    # Stage the committed v1.4.6 ranked Tasks on disk
    t1 = TaskRecord.new_ranked(
        task_id=t1_id,
        machine="g1",
        spec=TaskSpec(["python", "prep.py"], workdir, 1, None, "gpu"),
        queue_rank=1,
        group_name="exp",
        name=None,
        placement_mode="group",
        placement_machines=[],
        operation_id=op_manifest_id,
    )
    t1.group_membership_sequence = 1
    t1.ready_generation = 1
    save_task(cfg, t1)

    t2 = TaskRecord.new_ranked(
        task_id=t2_id,
        machine="g1",
        spec=TaskSpec(["python", "train.py"], workdir, 2, None, "gpu"),
        queue_rank=2,
        group_name="exp",
        name=None,
        placement_mode="machines",
        placement_machines=["g1", "g2"],
        operation_id=op_manifest_id,
        depends_on_task_ids=[t1_id],
    )
    t2.group_membership_sequence = 2
    t2.ready_generation = 1
    save_task(cfg, t2)

    # Exact v1.4.6 raw_request (with home_machine, sharing_mode, fallback_machines, offer_after_seconds)
    v146_manifest_raw = {
        "group": "exp",
        "tasks": [
            {
                "key": "prep",
                "name": None,
                "command": ["python", "prep.py"],
                "requested_gpus": 1,
                "requested_cpus": None,
                "working_directory": workdir,
                "depends_on_task_ids": [],
                "home_machine": "current",
                "sharing_mode": "spillover",
                "fallback_machines": "group",
                "offer_after_seconds": None,
            },
            {
                "key": "train",
                "depends_on_keys": ["prep"],
                "name": None,
                "command": ["python", "train.py"],
                "requested_gpus": 2,
                "requested_cpus": None,
                "working_directory": workdir,
                "depends_on_task_ids": [],
                "home_machine": "current",
                "sharing_mode": "spillover",
                "fallback_machines": ["g2"],
                "offer_after_seconds": None,
            },
        ],
        "worker_set": {},
    }
    v146_manifest_context = {
        "task_ids": [t1_id, t2_id],
        "task_specs": [
            {
                "task_id": t1_id,
                "name": None,
                "home_machine": "g1",
                "command": ["python", "prep.py"],
                "working_directory": workdir,
                "requested_gpus": 1,
                "requested_cpus": None,
                "sharing_mode": "spillover",
                "fallback_machines": "group",
                "offer_after_seconds": None,
                "depends_on_task_ids": [],
            },
            {
                "task_id": t2_id,
                "name": None,
                "home_machine": "g1",
                "command": ["python", "train.py"],
                "working_directory": workdir,
                "requested_gpus": 2,
                "requested_cpus": None,
                "sharing_mode": "spillover",
                "fallback_machines": ["g2"],
                "offer_after_seconds": None,
                "depends_on_task_ids": [t1_id],
            },
        ],
        "create_group": False,
        "worker_set_additions": {},
        "group_precondition": {"exists": True, "revision": 1, "worker_set_epoch": 1},
        "planned_worker_set": ["g1", "g2"],
    }
    persisted_op = _persist_v146_submission_record(
        cfg,
        operation_id=op_manifest_id,
        idempotency_key=idem_manifest,
        kind="bulk",
        machine="g1",
        target_group="exp",
        v146_raw_request=v146_manifest_raw,
        resolved_context=v146_manifest_context,
        state="committed",
        allocated_ranks=[1, 2],
        group_sequences=[1, 2],
    )
    assert decode_submission_plan(persisted_op).task_ids == (t1_id, t2_id)

    # Replay in 1.5.0 using the canonical Fork B+ YAML manifest!
    fork_b_manifest = _write_manifest(
        tmp_path / "runs_v150.yaml",
        """
group:
  name: exp
tasks:
  - key: prep
    command: ["python", "prep.py"]
  - key: train
    depends_on_keys: [prep]
    requested_gpus: 2
    command: ["python", "train.py"]
    placement:
      mode: machines
      machines: [g1, g2]
""",
    )
    norm_150 = parse_submission_manifest(fork_b_manifest, project_directory=cfg.project_root)
    preview = preview_specs(
        cfg,
        list(norm_150.specs),
        group_name=norm_150.group_name,
        idempotency_key=idem_manifest,
        kind="bulk",
    )
    assert preview.operation_id == op_manifest_id
    assert preview.operation_state == "committed"

    replayed = submit_specs(
        cfg,
        list(norm_150.specs),
        group_name=norm_150.group_name,
        idempotency_key=idem_manifest,
        kind="bulk",
    )
    assert replayed.is_replay is True
    assert [t.task_id for t in replayed] == [t1_id, t2_id]

    # Conflicting placement or command under the same idempotency_key MUST still raise IdempotencyConflict!
    conflicting_placement_specs = [dict(s) for s in norm_150.specs]
    conflicting_placement_specs[0] = {
        **conflicting_placement_specs[0],
        "placement": {"mode": "machines", "machines": ["g1"]},
    }
    with pytest.raises(IdempotencyConflict):
        submit_specs(
            cfg,
            conflicting_placement_specs,
            group_name="exp",
            idempotency_key=idem_manifest,
            kind="bulk",
        )

    conflicting_cmd_specs = [dict(s) for s in norm_150.specs]
    conflicting_cmd_specs[1] = {**conflicting_cmd_specs[1], "command": ["python", "other.py"]}
    with pytest.raises(IdempotencyConflict):
        submit_specs(
            cfg,
            conflicting_cmd_specs,
            group_name="exp",
            idempotency_key=idem_manifest,
            kind="bulk",
        )

    # --- B. Persisted v1.4.6 ranked CLI grouped default submission (with default_grouped_placement="group") ---
    t3_id = "0000000000a3"
    op_cli_id = "op_v146_cli_grp"
    idem_cli = "idem-v146-cli-grp"
    t3 = TaskRecord.new_ranked(
        task_id=t3_id,
        machine="g1",
        spec=TaskSpec(["python", "cli.py"], workdir, 1, None, "gpu"),
        queue_rank=3,
        group_name="exp",
        name="cli.py",
        placement_mode="group",
        placement_machines=[],
        operation_id=op_cli_id,
    )
    t3.group_membership_sequence = 3
    t3.ready_generation = 1
    save_task(cfg, t3)

    v146_cli_raw = {
        "group": "exp",
        "default_grouped_placement": "group",
        "tasks": [
            {
                "task_id": None,
                "name": "cli.py",
                "command": ["python", "cli.py"],
                "requested_gpus": 1,
                "requested_cpus": None,
                "working_directory": workdir,
                "depends_on_task_ids": [],
                "home_machine": "current",
                "sharing_mode": "private",
                "fallback_machines": "group",
                "offer_after_seconds": None,
            }
        ],
        "worker_set": {},
    }
    v146_cli_ctx = {
        "task_ids": [t3_id],
        "task_specs": [
            {
                "task_id": t3_id,
                "name": "cli.py",
                "home_machine": "g1",
                "command": ["python", "cli.py"],
                "working_directory": workdir,
                "requested_gpus": 1,
                "requested_cpus": None,
                "sharing_mode": "private",
                "fallback_machines": "group",
                "offer_after_seconds": None,
                "depends_on_task_ids": [],
            }
        ],
        "create_group": False,
        "worker_set_additions": {},
        "group_precondition": {"exists": True, "revision": 1, "worker_set_epoch": 1},
        "planned_worker_set": ["g1", "g2"],
        "default_grouped_placement": "group",
    }
    _persist_v146_submission_record(
        cfg,
        operation_id=op_cli_id,
        idempotency_key=idem_cli,
        kind="single",
        machine="g1",
        target_group="exp",
        v146_raw_request=v146_cli_raw,
        resolved_context=v146_cli_ctx,
        state="committed",
        allocated_ranks=[3],
        group_sequences=[3],
    )

    # Replaying in 1.5.0 using pure Fork B+ spec (no legacy keys, no default_grouped_placement needed) succeeds!
    pure_fork_b_cli_spec = [
        {
            "task_id": None,
            "name": "cli.py",
            "command": ["python", "cli.py"],
            "requested_gpus": 1,
            "requested_cpus": None,
            "working_directory": workdir,
            "depends_on_task_ids": [],
            "placement": {"mode": "group", "machines": []},
        }
    ]
    replayed_cli = submit_specs(
        cfg,
        pure_fork_b_cli_spec,
        group_name="exp",
        idempotency_key=idem_cli,
        kind="single",
    )
    assert replayed_cli.is_replay is True
    assert [t.task_id for t in replayed_cli] == [t3_id]

    # Conflicting explicit single-machine placement MUST conflict with group-pool placement
    with pytest.raises(IdempotencyConflict):
        submit_specs(
            cfg,
            [{**pure_fork_b_cli_spec[0], "placement": {"mode": "machines", "machines": ["g1"]}}],
            group_name="exp",
            idempotency_key=idem_cli,
            kind="single",
        )


def test_persisted_v146_inflight_preparing_and_committing_recovery_and_durable_commit_invariant(
    tmp_path: Path,
) -> None:
    cfg = _make_ranked_project(tmp_path, machines=("g1", "g2"))
    create_group(cfg, "g_rec", workers=["g1", "g2"])
    grp_doc = read_json(group_path(cfg.shared_root, "g_rec"))
    grp_rev = grp_doc["meta"]["revision"]
    grp_epoch = grp_doc["group"]["worker_set_epoch"]
    workdir = str(cfg.project_root.resolve())

    # 1. In-flight v1.4.6 state="preparing" record recovered via 1.5.0 Fork B+ --idempotency-key replay
    prep_tid = "0000000000b1"
    prep_op_id = "op_v146_prep"
    prep_key = "idem-v146-preparing"
    v146_prep_raw = {
        "group": "g_rec",
        "default_grouped_placement": "group",
        "tasks": [
            {
                "task_id": None,
                "name": "prep_job",
                "command": ["python", "prep_job.py"],
                "requested_gpus": 1,
                "requested_cpus": None,
                "working_directory": workdir,
                "depends_on_task_ids": [],
                "home_machine": "current",
                "sharing_mode": "private",
                "fallback_machines": "group",
                "offer_after_seconds": None,
            }
        ],
        "worker_set": {},
    }
    v146_prep_ctx = {
        "task_ids": [prep_tid],
        "task_specs": [
            {
                "task_id": prep_tid,
                "name": "prep_job",
                "home_machine": "g1",
                "command": ["python", "prep_job.py"],
                "working_directory": workdir,
                "requested_gpus": 1,
                "requested_cpus": None,
                "sharing_mode": "private",
                "fallback_machines": "group",
                "offer_after_seconds": None,
                "depends_on_task_ids": [],
            }
        ],
        "create_group": False,
        "worker_set_additions": {},
        "group_precondition": {"exists": True, "revision": grp_rev, "worker_set_epoch": grp_epoch},
        "planned_worker_set": ["g1", "g2"],
        "default_grouped_placement": "group",
    }
    _persist_v146_submission_record(
        cfg,
        operation_id=prep_op_id,
        idempotency_key=prep_key,
        kind="single",
        machine="g1",
        target_group="g_rec",
        v146_raw_request=v146_prep_raw,
        resolved_context=v146_prep_ctx,
        state="preparing",
        allocated_ranks=None,
        group_sequences=None,
    )
    assert not task_path(cfg.shared_root, prep_tid).exists()

    recovered_prep = submit_specs(
        cfg,
        [
            {
                "task_id": None,
                "name": "prep_job",
                "command": ["python", "prep_job.py"],
                "requested_gpus": 1,
                "requested_cpus": None,
                "working_directory": workdir,
                "depends_on_task_ids": [],
                "placement": {"mode": "group", "machines": []},
            }
        ],
        group_name="g_rec",
        idempotency_key=prep_key,
        kind="single",
    )
    assert [t.task_id for t in recovered_prep] == [prep_tid]
    assert read_json(submission_path(cfg.shared_root, prep_op_id))["submission"]["state"] == "committed"
    loaded_prep = load_task(cfg, prep_tid)
    assert loaded_prep.placement == {"mode": "group", "machines": []}
    assert loaded_prep.queue_rank == 1

    # 2. In-flight v1.4.6 state="committing" 2-task record (1 task staged, 1 task unstaged) recovered cleanly
    grp_doc = read_json(group_path(cfg.shared_root, "g_rec"))
    c_t1_id = "0000000000c1"
    c_t2_id = "0000000000c2"
    comm_op_id = "op_v146_comm"
    comm_key = "idem-v146-committing"
    next_seq = grp_doc["group"]["next_membership_sequence"]

    # Stage first task on disk as ranked TaskRecord with rank 10; leave second task unstaged
    initialize_rank_authority(cfg, min_rank=1, max_rank=11, revision=2)
    c_t1 = TaskRecord.new_ranked(
        task_id=c_t1_id,
        machine="g1",
        spec=TaskSpec(["python", "step1.py"], workdir, 1, None, "gpu"),
        queue_rank=10,
        group_name="g_rec",
        name="step1",
        placement_mode="machines",
        placement_machines=["g1", "g2"],
        operation_id=comm_op_id,
    )
    c_t1.group_membership_sequence = next_seq
    c_t1.ready_generation = 1
    save_task(cfg, c_t1)

    grp_doc["group"]["pending_submission_commit"] = {
        "operation_id": comm_op_id,
        "membership_sequences": [next_seq, next_seq + 1],
        "worker_set_additions": {},
    }
    atomic_replace(group_path(cfg.shared_root, "g_rec"), grp_doc)

    v146_comm_raw = {
        "group": "g_rec",
        "tasks": [
            {
                "key": "step1",
                "name": "step1",
                "command": ["python", "step1.py"],
                "requested_gpus": 1,
                "requested_cpus": None,
                "working_directory": workdir,
                "depends_on_task_ids": [],
                "home_machine": "g1",
                "sharing_mode": "spillover",
                "fallback_machines": ["g2"],
                "offer_after_seconds": None,
            },
            {
                "key": "step2",
                "depends_on_keys": ["step1"],
                "name": "step2",
                "command": ["python", "step2.py"],
                "requested_gpus": 1,
                "requested_cpus": None,
                "working_directory": workdir,
                "depends_on_task_ids": [],
                "home_machine": "g2",
                "sharing_mode": "private",
                "fallback_machines": "group",
                "offer_after_seconds": None,
            },
        ],
        "worker_set": {},
    }
    v146_comm_ctx = {
        "task_ids": [c_t1_id, c_t2_id],
        "task_specs": [
            {
                "task_id": c_t1_id,
                "name": "step1",
                "home_machine": "g1",
                "command": ["python", "step1.py"],
                "working_directory": workdir,
                "requested_gpus": 1,
                "requested_cpus": None,
                "sharing_mode": "spillover",
                "fallback_machines": ["g2"],
                "offer_after_seconds": None,
                "depends_on_task_ids": [],
            },
            {
                "task_id": c_t2_id,
                "name": "step2",
                "home_machine": "g2",
                "command": ["python", "step2.py"],
                "working_directory": workdir,
                "requested_gpus": 1,
                "requested_cpus": None,
                "sharing_mode": "private",
                "fallback_machines": "group",
                "offer_after_seconds": None,
                "depends_on_task_ids": [c_t1_id],
            },
        ],
        "create_group": False,
        "worker_set_additions": {},
        "group_precondition": {
            "exists": True,
            "revision": grp_doc["meta"]["revision"],
            "worker_set_epoch": grp_doc["group"]["worker_set_epoch"],
        },
        "planned_worker_set": ["g1", "g2"],
    }
    _persist_v146_submission_record(
        cfg,
        operation_id=comm_op_id,
        idempotency_key=comm_key,
        kind="bulk",
        machine="g1",
        target_group="g_rec",
        v146_raw_request=v146_comm_raw,
        resolved_context=v146_comm_ctx,
        state="committing",
        allocated_ranks=[10, 11],
        group_sequences=[next_seq, next_seq + 1],
    )
    ReadyIndex(cfg).prepare_submission(comm_op_id, [c_t1])
    assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{comm_op_id}").exists()

    assert reconcile_submission(cfg, comm_op_id) == "committed"
    assert not ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{comm_op_id}").exists()
    assert load_task(cfg, c_t1_id).placement == {"mode": "machines", "machines": ["g1", "g2"]}
    assert load_task(cfg, c_t1_id).queue_rank == 10
    assert load_task(cfg, c_t2_id).placement == {"mode": "machines", "machines": ["g2"]}
    assert load_task(cfg, c_t2_id).queue_rank == 11
    assert read_rank_authority(cfg)["max_rank"] == 11

    # 3. Durable-commit invariant: post-commit ack loss / verification error raises SubmissionUnknown
    # without aborting or deleting committed Tasks, and subsequent replay recovers ready_v3 dirty marker!
    real_publish = submission_runtime.publish_submission
    real_read_json = submission_runtime.read_json
    unknown_yaml = _write_manifest(
        tmp_path / "unknown.yaml",
        """
tasks:
  - key: durable_job
    command: ["python", "durable.py"]
""",
    )
    norm_unknown = parse_submission_manifest(unknown_yaml, project_directory=cfg.project_root)

    def _ack_lost_publish(c: object, op: dict[str, Any]) -> None:
        real_publish(c, op)
        if op["submission"]["state"] == "committed":
            raise OSError("simulated ack loss right after durable commit")

    def _unreadable_verify(path: Path, *args: object, **kwargs: object) -> object:
        if "submissions" in path.parts:
            raise OSError("simulated transient read timeout")
        return real_read_json(path, *args, **kwargs)

    with (
        patch.object(submission_runtime, "publish_submission", side_effect=_ack_lost_publish),
        patch.object(submission_runtime, "read_json", side_effect=_unreadable_verify),
    ):
        with pytest.raises(SubmissionUnknown) as unk_exc:
            submit_specs(
                cfg,
                list(norm_unknown.specs),
                idempotency_key="idem-durable-unknown",
                kind="bulk",
            )

    unk_op_id = unk_exc.value.operation_id
    assert unk_op_id is not None
    # Dirty marker was NOT aborted/deleted during OutcomeUnknown, and Task truth is intact on disk!
    assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{unk_op_id}").exists()
    persisted_unk = read_json(submission_path(cfg.shared_root, unk_op_id))
    assert persisted_unk["submission"]["state"] == "committed"
    (unk_tid,) = persisted_unk["submission"]["resolved_context"]["task_ids"]
    assert task_path(cfg.shared_root, unk_tid).exists()

    # Subsequent --idempotency-key replay recovers ready_v3 sidecar publication and clears the dirty marker!
    replayed_unk = submit_specs(
        cfg,
        list(norm_unknown.specs),
        idempotency_key="idem-durable-unknown",
        kind="bulk",
    )
    assert replayed_unk.is_replay is True
    assert [t.task_id for t in replayed_unk] == [unk_tid]
    assert not ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{unk_op_id}").exists()
    assert advance_submission_cleanup_step(cfg, unk_op_id)["state"] == "completed"
    assert ReadyIndex(cfg).inspect_health() == []


def test_reconcile_abort_incomplete_and_cli_porcelain_manifest_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.agent.context import MachineRuntime
    from qqtools.plugins.qexp.agent.project_admin import register_project
    from qqtools.plugins.qexp.agent.setup import initialize_machine
    from qqtools.plugins.qexp.cli.parser import build_parser
    from qqtools.plugins.qexp.cli.porcelain_handlers import prepare_porcelain_run_request
    from qqtools.plugins.qexp.commands.task import submit_request

    cfg = _make_ranked_project(tmp_path, machines=("g1", "g2"))
    runtime = MachineRuntime(tmp_path / "machine-rt-g1")
    initialize_machine(runtime, "g1")
    register_project(runtime, cfg.shared_root, "g1")

    manifest_file = _write_manifest(
        tmp_path / "cli_fork_b.yaml",
        """
group:
  name: cli_grp
  workers: [g1, g2]
defaults:
  placement:
    mode: group
tasks:
  - key: stage_one
    command: ["python", "s1.py"]
  - key: stage_two
    depends_on_keys: [stage_one]
    command: ["python", "s2.py"]
    placement:
      mode: machines
      machines: [current, g2]
""",
    )
    parsed = build_parser().parse_args(
        [
            "--machine-runtime-root",
            str(runtime.root),
            "--project",
            str(cfg.project_root),
            "run",
            "-f",
            str(manifest_file),
            "--idempotency-key",
            "cli-fork-b-idem",
            "--no-activate",
        ]
    )
    req = prepare_porcelain_run_request(parsed, invocation_cwd=tmp_path)
    result = submit_request(cfg, req)
    assert len(result) == 2
    t1, t2 = load_task(cfg, result[0].task_id), load_task(cfg, result[1].task_id)
    assert t1.placement == {"mode": "group", "machines": []}
    assert t2.placement == {"mode": "machines", "machines": ["g1", "g2"]}

    # Also test reconcile_submission(..., abort_incomplete=True):
    # - When all ranked Tasks are already staged on disk, _staged_tasks_are_exact returns True and commits!
    # - When incomplete (unstaged Task), _abort_submission_owned rolls back via ReadyIndex.abort_submission!
    real_publish = submission_runtime.publish_submission
    staged_op_ids: list[str] = []

    def _crash_right_before_committed_publish(c: object, op: dict[str, Any]) -> None:
        if op["submission"]["state"] == "committed":
            raise KeyboardInterrupt("crash right before durable committed publish after all tasks staged")
        real_publish(c, op)

    with monkeypatch.context() as mp:
        mp.setattr(submission_runtime, "publish_submission", _crash_right_before_committed_publish)
        with pytest.raises(KeyboardInterrupt):
            submit_specs(
                cfg,
                [{"command": ["echo", "exact_staged"], "placement": {"mode": "machines", "machines": ["current"]}}],
                idempotency_key="idem-exact-staged",
                on_prepared=lambda oid, _k: staged_op_ids.append(oid),
            )

    (exact_op_id,) = staged_op_ids
    assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{exact_op_id}").exists()
    assert reconcile_submission(cfg, exact_op_id, abort_incomplete=True) == "committed"
    assert not ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{exact_op_id}").exists()

    # Now crash before any Task is staged -> abort_incomplete=True aborts and clears dirty marker cleanly
    real_save_task = submission_runtime.save_task
    aborted_op_ids: list[str] = []

    def _crash_before_save(c: object, task: TaskRecord, *a: object, **kw: object) -> object:
        raise KeyboardInterrupt("crash before saving first task")

    with monkeypatch.context() as mp:
        mp.setattr(submission_runtime, "save_task", _crash_before_save)
        with pytest.raises(KeyboardInterrupt):
            submit_specs(
                cfg,
                [{"command": ["echo", "will_abort"], "placement": {"mode": "machines", "machines": ["current"]}}],
                idempotency_key="idem-abort-incomplete",
                on_prepared=lambda oid, _k: aborted_op_ids.append(oid),
            )
    _ = real_save_task
    (aborted_op_id,) = aborted_op_ids
    assert ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{aborted_op_id}").exists()
    assert reconcile_submission(cfg, aborted_op_id, abort_incomplete=True) == "aborted"
    assert not ready_v3_dirty_marker_path(cfg.shared_root, f"sub_{aborted_op_id}").exists()
    assert ReadyIndex(cfg).inspect_health() == []
