"""End-to-end regression tests for Card C Round-3 Codex findings (submission, CLI, activation, rank authority, prelaunch recovery)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import init_shared_root, prelaunch_recovery, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_admin import register_project
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.dispatch import dispatch_command
from qqtools.plugins.qexp.cli.parser import build_parser
from qqtools.plugins.qexp.cli.porcelain_handlers import prepare_porcelain_run_request
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.infrastructure.clock import ClockCapability, ClockObservation
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime import submission as submission_runtime
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
from qqtools.plugins.qexp.runtime.paths import (
    attempt_path,
    group_path,
    local_paths,
    machine_path,
    machine_registration_path,
    shared_paths,
    submission_path,
    task_path,
)
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    is_ranked_queue_project,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import (
    allocate_back,
    allocate_front,
    initialize_rank_authority,
    repair_rank_authority,
)
from qqtools.plugins.qexp.runtime.ready_v3 import ensure_ready_v3_initialized
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, new_group, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity, active_reservations
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import (
    IdempotencyConflict,
    SubmissionUnknown,
    preview_specs,
    reconcile_submission,
    submit_specs,
)
from qqtools.plugins.qexp.runtime.submission_plan import SubmissionTargetInvalid
from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks, pause_tasks, resume_tasks, set_task_placement
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import (
    activate_ranked_queue,
    activation_journal_path,
    migrated_claim_provenance_path,
)
from qqtools.plugins.qexp.scheduling.ranked_dispatch import observe_ranked_candidate
from tests.helpers.qexp.scheduling import claim_task

pytestmark = pytest.mark.integration


def _init_project(
    root_dir: Path,
    *,
    machine: str = "g1",
    ranked: bool = True,
    project_id: str = "fedcba9876543210",
    bind_runtime: bool = True,
) -> tuple[RootConfig, MachineRuntime]:
    project_root = root_dir.resolve() / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = root_dir.resolve() / f"runtime-{machine}"
    project_root.mkdir(parents=True, exist_ok=True)
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machine)
    cfg = RootConfig(
        project_root=project_root, shared_root=shared_root, runtime_root=runtime_root, machine_name=machine
    )
    ensure_shared_layout(cfg)
    caps = [RANKED_QUEUE_CAPABILITY] if ranked else []
    writer_caps = ["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY]
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": caps,
            }
        },
    )
    atomic_replace(
        shared_root / "project" / "identity.json",
        {"project": {"project_id": project_id, "shared_root": str(shared_root)}},
    )
    assert initialize_empty_log_inventory(shared_root, project_id) is True
    atomic_replace(
        machine_path(shared_root, machine),
        {
            "machine": {
                "machine_name": machine,
                "project_id": project_id,
                "shared_root": str(shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(runtime_root),
                "visible_gpu_ids": [0, 1, 2, 3],
            }
        },
    )
    rt_identity = read_json(runtime.root / "identity.json")
    runtime_instance_id = rt_identity["machine_runtime"]["runtime_id"]
    atomic_replace(
        machine_registration_path(shared_root, machine),
        {
            "registration": {
                "version": 1,
                "project_id": project_id,
                "shared_root": str(shared_root),
                "machine_name": machine,
                "generation": "gen-1",
                "runtime_instance_id": runtime_instance_id,
                "runtime_root": str(runtime_root),
                "state": "eligible",
                "eligibility_expires_at": "2099-01-01T00:00:00Z",
                "registered_at": utc_now(),
                "recovery_prepared": True,
            }
        },
    )
    atomic_replace(
        shared_paths(shared_root)["machines"] / machine / "state" / "agent.json",
        {
            "agent": {
                "machine_name": machine,
                "registration_generation": "gen-1",
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 10.0,
                "writer_capabilities": writer_caps,
            }
        },
    )
    initialize_group_authority(shared_root, project_id)
    initialize_index(shared_root)
    initialize_empty_projection(cfg)
    initialize_empty_group_service(cfg)
    if ranked:
        initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=1)
        ensure_ready_v3_initialized(cfg)
    if bind_runtime:
        runtime.add_binding(cfg.shared_root, machine)
    return cfg, runtime


def _run_cli(argv: list[str], *, capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    args = build_parser().parse_args(argv)
    code = dispatch_command(args, argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _strict_decode_3e22b186_resolved_context(operation: dict) -> dict:
    """Replicate exact 3e22b186 strict resolved_context key-set and digest verification."""
    submission = operation["submission"]
    context = submission["resolved_context"]
    required_context = {
        "task_ids",
        "task_specs",
        "create_group",
        "worker_set_additions",
        "group_precondition",
        "planned_worker_set",
    }
    allowed_context = required_context | {"worker_set_declared"}
    if set(context) - allowed_context or not required_context.issubset(context):
        raise RuntimeError(f"3e22b186 strict decoder rejected resolved_context keys: {sorted(context)}")
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    if digest != submission["resolved_context_digest"]:
        raise RuntimeError("3e22b186 strict decoder rejected resolved_context_digest mismatch")
    assert "scheduling_model" not in submission
    return context


def test_p0_1_legacy_cli_submission_3e22b186_strict_decode_and_resumed_private_placement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1 (L1 / B3): legacy cursor_v1 submissions omit default_grouped_placement and keep private placement across activation."""
    runtime = MachineRuntime(tmp_path / "rt-legacy-p01")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    cfg_shared = init_shared_root(tmp_path / "legacy_p01" / ".qexp", "g1")
    binding = register_project(runtime, cfg_shared.shared_root, "g1").binding
    cfg = replace(cfg_shared, runtime_root=runtime.project_paths(binding.project_id)["root"])
    publish_machine_snapshots(
        cfg,
        instance_id=binding.runtime_instance_id,
        pid=12345,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=None,
    )
    agent_file = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json"
    agent_doc = read_json(agent_file)
    agent_doc["agent"]["registration_generation"] = binding.generation
    atomic_replace(agent_file, agent_doc)
    prefix = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root)]

    # 1. prepare_porcelain_run_request on legacy Project must NOT set default_grouped_placement
    parsed = build_parser().parse_args([*prefix, "run", "--group", "gLegacy", "--", "echo", "legacy_ok"])
    req = prepare_porcelain_run_request(parsed, invocation_cwd=tmp_path)
    assert req.default_grouped_placement is None

    # 2. Real CLI submission on legacy cursor_v1 Project passes strict 3e22b186 decoder
    code, out, err = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gLegacy",
            "--idempotency-key",
            "k-legacy-3e22",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "ok",
        ],
        capsys=capsys,
    )
    assert code == 0, f"out={out!r} err={err!r}"
    payload = json.loads(out)
    op_id = payload["operation"]["id"]
    persisted_op = read_json(submission_path(cfg.shared_root, op_id))
    decoded_ctx = _strict_decode_3e22b186_resolved_context(persisted_op)
    assert "default_grouped_placement" not in decoded_ctx

    # Even if a caller explicitly passes default_grouped_placement="group" to submit_specs on cursor_v1,
    # the planner under schema_writer_lock strips it and never persists it to resolved_context.
    direct_res = submit_specs(
        cfg,
        [{"command": ["echo", "direct_legacy"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        group_name="gLegacy",
        idempotency_key="k-direct-legacy",
        default_grouped_placement="group",
    )
    direct_op = read_json(submission_path(cfg.shared_root, direct_res.operation_id))
    assert "default_grouped_placement" not in _strict_decode_3e22b186_resolved_context(direct_op)

    # 3. Unfinished 2-task legacy grouped submission interrupted mid-commit (1 staged, 1 unstaged),
    # then resumed after ranked-queue-v1 activation -> BOTH Tasks retain private placement ("machines", ["g1"])!
    real_save_task = submission_runtime.save_task
    saved_count = {"n": 0}

    def _crash_after_first_task(c: object, task: TaskRecord, *a: object, **kw: object) -> object:
        res = real_save_task(c, task, *a, **kw)
        saved_count["n"] += 1
        if saved_count["n"] == 1:
            raise KeyboardInterrupt("simulated mid-commit crash after first staged Task")
        return res

    prepared_ops: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(submission_runtime, "save_task", _crash_after_first_task)
        with pytest.raises(KeyboardInterrupt):
            submit_specs(
                cfg,
                [
                    {"command": ["echo", "t1"], "working_directory": str(tmp_path), "requested_gpus": 1},
                    {"command": ["echo", "t2"], "working_directory": str(tmp_path), "requested_gpus": 1},
                ],
                group_name="gLegacy",
                idempotency_key="k-unfinished-across-act",
                default_grouped_placement="group",
                on_prepared=lambda oid, _k: prepared_ops.append(oid),
            )

    (unfinished_op_id,) = prepared_ops
    unfinished_doc = read_json(submission_path(cfg.shared_root, unfinished_op_id))
    assert "default_grouped_placement" not in _strict_decode_3e22b186_resolved_context(unfinished_doc)
    t1_id, t2_id = unfinished_doc["submission"]["resolved_context"]["task_ids"]
    assert task_path(cfg.shared_root, t1_id).exists()
    assert not task_path(cfg.shared_root, t2_id).exists()

    # Activate ranked-queue-v1 and resume the unfinished legacy submission
    act = activate_ranked_queue(cfg)
    assert act["status"] == "activated"
    assert is_ranked_queue_project(cfg) is True

    assert reconcile_submission(cfg, unfinished_op_id) == "committed"
    t1_after = load_task(cfg, t1_id)
    t2_after = load_task(cfg, t2_id)
    assert t1_after.is_ranked_queue is True
    assert t2_after.is_ranked_queue is True
    assert t1_after.placement == {"mode": "machines", "machines": ["g1"]}
    assert t2_after.placement == {"mode": "machines", "machines": ["g1"]}

    # Historical legacy CLI command replays cleanly after activation without IdempotencyConflict!
    code_hist, out_hist, err_hist = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gLegacy",
            "--idempotency-key",
            "k-legacy-3e22",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "ok",
        ],
        capsys=capsys,
    )
    assert code_hist == 0, f"out={out_hist!r} err={err_hist!r}"
    assert json.loads(out_hist)["task_ids"] == payload["task_ids"]


def test_p0_2_ranked_idempotency_distinguishes_group_pool_and_explicit_private(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P0-2 (B3): ranked idempotency rejects conflating `run --group G` and `run --group G --sharing private` in both orders."""
    cfg, runtime = _init_project(tmp_path / "ranked_p02", machine="g1", ranked=True, bind_runtime=True)
    prefix = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root)]

    # Order A: implicit group-pool first -> explicit --sharing private with same key MUST conflict!
    c1, out1, err1 = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gIdem",
            "--idempotency-key",
            "idem-pool-first",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "x",
        ],
        capsys=capsys,
    )
    assert c1 == 0, f"out={out1!r} err={err1!r}"
    tid_pool = json.loads(out1)["task_ids"][0]
    assert load_task(cfg, tid_pool).placement == {"mode": "group", "machines": []}

    c_conf1, out_conf1, _ = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gIdem",
            "--sharing",
            "private",
            "--idempotency-key",
            "idem-pool-first",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "x",
        ],
        capsys=capsys,
    )
    assert c_conf1 == 1
    assert json.loads(out_conf1)["error"]["code"] == "idempotency_conflict"

    # Dry-run preview with conflicting placement also raises IdempotencyConflict
    c_dry_conf, out_dry_conf, _ = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gIdem",
            "--sharing",
            "private",
            "--idempotency-key",
            "idem-pool-first",
            "--dry-run",
            "--json",
            "--",
            "echo",
            "x",
        ],
        capsys=capsys,
    )
    assert c_dry_conf == 1
    assert json.loads(out_dry_conf)["error"]["code"] == "idempotency_conflict"

    # Same implicit group-pool request replays cleanly
    c_rep1, out_rep1, _ = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gIdem",
            "--idempotency-key",
            "idem-pool-first",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "x",
        ],
        capsys=capsys,
    )
    assert c_rep1 == 0
    assert json.loads(out_rep1)["task_ids"] == [tid_pool]

    # Order B: explicit --sharing private first -> implicit group-pool with same key MUST conflict!
    c2, out2, err2 = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gIdem",
            "--sharing",
            "private",
            "--idempotency-key",
            "idem-priv-first",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "y",
        ],
        capsys=capsys,
    )
    assert c2 == 0, f"out={out2!r} err={err2!r}"
    tid_priv = json.loads(out2)["task_ids"][0]
    assert load_task(cfg, tid_priv).placement == {"mode": "machines", "machines": ["g1"]}

    c_conf2, out_conf2, _ = _run_cli(
        [
            *prefix,
            "run",
            "--group",
            "gIdem",
            "--idempotency-key",
            "idem-priv-first",
            "--no-activate",
            "--json",
            "--",
            "echo",
            "y",
        ],
        capsys=capsys,
    )
    assert c_conf2 == 1
    assert json.loads(out_conf2)["error"]["code"] == "idempotency_conflict"
    assert load_task(cfg, tid_priv).placement == {"mode": "machines", "machines": ["g1"]}


def test_p0_6_crash_after_schema_swap_with_oversized_activating_journal_recovers_migrated_claim(
    tmp_path: Path,
) -> None:
    """P0-6 (S2): crash after ranked-queue-v1 swap before journal completion (with >1 MiB journal) recovers migrated prelaunch claim."""
    runtime = MachineRuntime(tmp_path / "rt-g1")
    initialize_machine(runtime, "g1", agent_mode="daemon")
    cfg_shared = init_shared_root(tmp_path / "proj-p06" / ".qexp", "g1")
    binding = register_project(runtime, cfg_shared.shared_root, "g1").binding
    cfg = replace(cfg_shared, runtime_root=runtime.project_paths(binding.project_id)["root"])

    stamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    observation = ClockObservation(
        "a" * 32,
        "linux_adjtimex",
        stamp,
        time.monotonic(),
        Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        -0.001,
        0.001,
        0.0,
        0.001,
    )
    atomic_replace(
        local_paths(cfg.runtime_root)["clock_health"],
        {
            "clock_capability": {
                "status": "healthy",
                "providers": ["linux_adjtimex"],
                "observation": asdict(observation),
            }
        },
    )
    publish_machine_snapshots(
        cfg,
        instance_id=binding.runtime_instance_id,
        pid=12345,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=None,
    )
    # Ensure agent.json carries registration_generation matching binding.generation
    agent_file = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json"
    agent_doc = read_json(agent_file)
    agent_doc["agent"]["registration_generation"] = binding.generation
    atomic_replace(agent_file, agent_doc)

    # Create a real legacy prelaunch claim (queue_origin="home") before activation!
    legacy_task = submit(cfg, ["echo", "migrated_prelaunch"], requested_gpus=1, working_dir=tmp_path)
    attempt = claim_task(
        cfg,
        legacy_task.task_id,
        [0],
        project_id=binding.project_id,
        reservation_runtime_root=runtime.root,
    )
    assert attempt is not None and attempt.authority_mode == "bounded_lease"
    res_list = active_reservations(runtime.root)
    assert len(res_list) == 1
    identity = ReservationIdentity.from_record(res_list[0])

    # Expire the bounded lease so it becomes eligible for prelaunch recovery
    expired_at = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat().replace("+00:00", "Z")
    claimed_at = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    t_live = load_task(cfg, legacy_task.task_id)
    assert t_live.claim_control["active_claim"]["queue_origin"] == "home"
    t_live.claim_control["active_claim"].update(lease_expires_at=expired_at, claimed_at=claimed_at)
    atomic_replace(task_path(cfg.shared_root, t_live.task_id), t_live.to_dict())
    attempt.lease.update(expires_at=expired_at, claimed_at=claimed_at, renewed_at=claimed_at)
    atomic_replace(attempt_path(cfg.shared_root, t_live.task_id, attempt.attempt_number), attempt.to_dict())

    # Inject crash RIGHT AFTER final ranked-queue-v1 schema swap and BEFORE completed journal write,
    # AND bloat ranked-queue-activation.json > 1.2 MiB while still in state="activating"!
    journal_file = activation_journal_path(cfg.shared_root)

    def _crash_after_final_schema_swap() -> None:
        assert is_ranked_queue_project(cfg) is True
        jdoc = read_json(journal_file)
        assert jdoc["ranked_queue_activation"]["state"] == "activating"
        huge_ranks = {f"padtask{i:06d}": i + 10 for i in range(60000)}
        huge_ranks[legacy_task.task_id] = 1
        jdoc["ranked_queue_activation"]["task_ranks"] = huge_ranks
        atomic_replace(journal_file, jdoc)
        assert journal_file.stat().st_size > 1024 * 1024
        raise RuntimeError("simulated crash after final schema swap before completed journal")

    with pytest.raises(RuntimeError, match="simulated crash after final schema swap"):
        activate_ranked_queue(cfg, before_journal_complete_hook=_crash_after_final_schema_swap)

    # Verify schema is ranked-queue-v1, journal is STILL "activating" AND > 1 MiB,
    # and compact per-Task provenance record exists (< 1 KiB)!
    assert is_ranked_queue_project(cfg) is True
    assert read_json(journal_file)["ranked_queue_activation"]["state"] == "activating"
    assert journal_file.stat().st_size > 1024 * 1024
    prov_file = migrated_claim_provenance_path(cfg.shared_root, legacy_task.task_id)
    assert prov_file.is_file() and prov_file.stat().st_size < 1024

    # Run REAL reconcile_prelaunch(..., apply=True) using production 1 MiB _read_record reader!
    healthy_cap = ClockCapability(
        status="healthy",
        reason="ok",
        observation=ClockObservation(
            "b" * 32,
            "linux_adjtimex",
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            time.monotonic(),
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            -0.001,
            0.001,
            0.0,
            0.001,
        ),
        providers=("linux_adjtimex",),
    )
    recovery_res = prelaunch_recovery.reconcile_prelaunch(
        cfg,
        identity,
        runtime_root=runtime.root,
        runtime_id=binding.runtime_instance_id,
        apply=True,
        _acquire_clock=lambda _c, _p: healthy_cap,
    )
    assert recovery_res["reason"] == "lease_expired_before_launch"
    assert recovery_res["project_outcome"] == "requeued"
    assert recovery_res["machine_outcome"] == "released"
    assert recovery_res["attempt_phase"] == "cancelled"

    requeued = load_task(cfg, legacy_task.task_id)
    assert requeued.is_ranked_queue is True
    assert requeued.state["projection"] == "queued"
    assert requeued.claim_control["active_claim"] is None
    obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs["outcome"] == "candidate"
    assert obs["candidate"]["task_id"] == legacy_task.task_id

    # Subsequent activate_ranked_queue returns already_active AND idempotently finalizes journal to completed!
    post_act = activate_ranked_queue(cfg)
    assert post_act["status"] == "already_active"
    assert read_json(journal_file)["ranked_queue_activation"]["state"] == "completed"


def test_p0_9_malformed_post_commit_verification_envelope_raises_unknown_and_preserves_tasks(
    tmp_path: Path,
) -> None:
    """P0-9 (B6): malformed `{\"submission\": null}` or incomplete verification envelope raises SubmissionUnknown without abort cleanup."""
    cfg, _rt = _init_project(tmp_path / "p09", machine="g1", ranked=True)
    real_publish = submission_runtime.publish_submission
    real_read_json = submission_runtime.read_json

    for idx, bad_envelope in enumerate(
        [{"submission": null_val} for null_val in (None, "not-a-dict", {"state": "committed"})]
    ):
        idem_key = f"idem-p09-{idx}"

        def _flaky_publish(c: object, op: dict) -> None:
            real_publish(c, op)
            if op["submission"]["state"] == "committed":
                raise OSError("simulated ack loss after durable commit")

        def _corrupt_reread(path: Path, *a: object, **kw: object) -> object:
            if "submissions" in path.parts:
                return bad_envelope
            return real_read_json(path, *a, **kw)

        with (
            patch.object(submission_runtime, "publish_submission", side_effect=_flaky_publish),
            patch.object(submission_runtime, "read_json", side_effect=_corrupt_reread),
        ):
            with pytest.raises(SubmissionUnknown):
                submit_specs(
                    cfg,
                    [{"command": ["echo", f"p09_{idx}"], "working_directory": str(tmp_path), "requested_gpus": 1}],
                    idempotency_key=idem_key,
                )

        # Replay proves the committed Submission and its Task were NEVER aborted or deleted!
        replayed = submit_specs(
            cfg,
            [{"command": ["echo", f"p09_{idx}"], "working_directory": str(tmp_path), "requested_gpus": 1}],
            idempotency_key=idem_key,
        )
        assert replayed.is_replay is True
        assert replayed.state == "committed"
        assert load_task(cfg, replayed[0].task_id).state["projection"] == "queued"


def test_p1_4_implicit_group_pool_submission_from_non_member_machine_succeeds_at_commit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-4 (S11): g1 (not in Group gRemote) submits implicit group-pool Task to Group whose active worker is g2."""
    cfg, runtime = _init_project(tmp_path / "p14", machine="g1", ranked=True, bind_runtime=True)
    atomic_replace(
        machine_path(cfg.shared_root, "g2"),
        {
            "machine": {
                "machine_name": "g2",
                "project_id": "fedcba9876543210",
                "shared_root": str(cfg.shared_root),
                "agent_runtime": "machine",
                "runtime_root": str(tmp_path / "runtime-g2"),
                "visible_gpu_ids": [0, 1],
            }
        },
    )
    grp = new_group("gRemote", "g2")
    grp["group"]["worker_set"] = {
        "g2": new_worker_member(scheduling_role="primary", gpu_limit_gpus=2),
    }
    atomic_replace(group_path(cfg.shared_root, "gRemote"), grp)

    prefix = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root)]
    code, out, err = _run_cli(
        [*prefix, "run", "--group", "gRemote", "--gpus", "2", "--no-activate", "--json", "--", "echo", "pool_ok"],
        capsys=capsys,
    )
    assert code == 0, f"out={out!r} err={err!r}"
    tid = json.loads(out)["task_ids"][0]
    created = load_task(cfg, tid)
    assert created.placement == {"mode": "group", "machines": []}
    assert created.group_name == "gRemote"

    # Requesting 4 GPUs when the only active Group worker g2 has gpu_limit_gpus=2 is rejected!
    with pytest.raises(SubmissionTargetInvalid, match="permits 4 GPU"):
        submit_specs(
            cfg,
            [{"command": ["echo", "too_wide"], "working_directory": str(tmp_path), "requested_gpus": 4}],
            group_name="gRemote",
            default_grouped_placement="group",
        )


def test_p1_5_strict_rank_block_validation_and_preparing_rank_authority_repair(
    tmp_path: Path,
) -> None:
    """P1-5 (S8): reject partial/malformed allocated_ranks & missing commit_plan in activation; include preparing in rank repair."""
    # 1. Missing commit_plan on preparing submission rejected during activation
    cfg_no_plan, _ = _init_project(tmp_path / "no_plan", machine="g1", ranked=False)
    atomic_replace(
        submission_path(cfg_no_plan.shared_root, "sub_no_plan"),
        {
            "submission": {
                "operation_id": "sub_no_plan",
                "state": "preparing",
                "resolved_context": {"task_ids": ["task00000001"]},
            }
        },
    )
    with pytest.raises(RuntimeError, match="commit_plan"):
        activate_ranked_queue(cfg_no_plan)

    # 2. Partial/malformed allocated_ranks rejected during activation recovery
    for idx, bad_ranks in enumerate(([10], [10, "bad"], [True, 11], [10, 10])):
        cfg_bad, _ = _init_project(tmp_path / f"bad_alloc_{idx}", machine="g1", ranked=False)
        schema = read_json(schema_version_path(cfg_bad))
        schema["schema"]["required_capabilities"] = [RANKED_QUEUE_ACTIVATING_FENCE]
        atomic_replace(schema_version_path(cfg_bad), schema)
        atomic_replace(
            submission_path(cfg_bad.shared_root, "sub_bad_ranks"),
            {
                "submission": {
                    "operation_id": "sub_bad_ranks",
                    "state": "committing",
                    "resolved_context": {"task_ids": ["task00000001", "task00000002"]},
                    "commit_plan": {
                        "group_membership_sequences": None,
                        "pending_group_revision": None,
                        "allocated_ranks": bad_ranks,
                    },
                }
            },
        )
        with pytest.raises(RuntimeError, match="allocated_ranks"):
            activate_ranked_queue(cfg_bad)

    # 3. Rank-authority repair includes preparing submissions' reserved rank blocks!
    cfg_rep, _ = _init_project(tmp_path / "repair_prep", machine="g1", ranked=True)
    atomic_replace(
        submission_path(cfg_rep.shared_root, "sub_prep_reserved"),
        {
            "submission": {
                "operation_id": "sub_prep_reserved",
                "state": "preparing",
                "resolved_context": {"task_ids": ["prep00000001", "prep00000002"]},
                "commit_plan": {
                    "group_membership_sequences": None,
                    "pending_group_revision": None,
                    "allocated_ranks": [-15, 77],
                },
            }
        },
    )
    (shared_paths(cfg_rep.shared_root)["rank_authority"]).unlink()
    repaired = repair_rank_authority(cfg_rep)
    assert repaired["min_rank"] == -15
    assert repaired["max_rank"] == 77
    assert allocate_front(cfg_rep, 1) == [-16]
    assert allocate_back(cfg_rep, 1) == [78]


def test_p1_6_queued_handle_fails_closed_on_missing_submission_and_rejects_uncommitted_tasks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-6 (S9): @queued returns exit 6 on missing/corrupt submission; explicit uncommitted Task ID is rejected by queue controls."""
    cfg, runtime = _init_project(tmp_path / "p16", machine="g1", ranked=True, bind_runtime=True)
    prefix = ["--machine-runtime-root", str(runtime.root), "--project", str(cfg.project_root)]

    committed_res = submit_specs(
        cfg,
        [{"command": ["echo", "committed"], "working_directory": str(tmp_path), "requested_gpus": 1}],
        idempotency_key="idem-p16-committed",
    )
    committed_tid = committed_res[0].task_id

    # Stage an uncommitted Task owned by a committing submission
    uncommitted_tid = "uncomm000001"
    atomic_replace(
        submission_path(cfg.shared_root, "sub_still_committing"),
        {
            "submission": {
                "operation_id": "sub_still_committing",
                "state": "committing",
                "resolved_context": {"task_ids": [uncommitted_tid]},
                "commit_plan": {
                    "group_membership_sequences": None,
                    "pending_group_revision": None,
                    "allocated_ranks": [99],
                },
            }
        },
    )
    staged_task = TaskRecord.new_ranked(
        task_id=uncommitted_tid,
        machine="g1",
        spec=TaskSpec(command=["echo", "staged"], working_directory=str(tmp_path), requested_gpus=1, lane="gpu"),
        queue_rank=99,
        operation_id="sub_still_committing",
    )
    staged_task.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, uncommitted_tid), staged_task.to_dict())

    # 1. Known uncommitted Task is omitted from @queued (only committed_tid is paused -> exit 0)
    c_q, out_q, err_q = _run_cli([*prefix, "task", "pause", "@queued", "--json"], capsys=capsys)
    assert c_q == 0, f"out={out_q!r} err={err_q!r}"
    assert [x["task_id"] for x in json.loads(out_q)["accepted"]] == [committed_tid]
    assert load_task(cfg, uncommitted_tid).is_paused is False

    # 2. Explicit uncommitted Task ID is rejected by all queue controls (CLI & runtime API)
    for argv_tail in (
        ["task", "pause", uncommitted_tid, "--json"],
        ["task", "move", uncommitted_tid, "--front", "--json"],
        ["task", "resume", uncommitted_tid, "--json"],
        ["task", "placement", "set", uncommitted_tid, "--worker", "g1", "--json"],
    ):
        c_exp, out_exp, _ = _run_cli([*prefix, *argv_tail], capsys=capsys)
        assert c_exp == 1
        failed = json.loads(out_exp)["failed"]
        assert len(failed) == 1 and failed[0]["reason"] == "submission_not_committed"

    assert move_tasks(cfg, [uncommitted_tid], position="front")["failed"][0]["reason"] == "submission_not_committed"
    assert pause_tasks(cfg, [uncommitted_tid])["failed"][0]["reason"] == "submission_not_committed"
    assert resume_tasks(cfg, [uncommitted_tid])["failed"][0]["reason"] == "submission_not_committed"
    assert (
        set_task_placement(cfg, [uncommitted_tid], mode="machines", machines=["g1"])["failed"][0]["reason"]
        == "submission_not_committed"
    )
    assert load_task(cfg, uncommitted_tid).queue_rank == 99

    # 3. Missing or corrupt submission evidence fails closed with exit code 6 (ObservationError)!
    submission_path(cfg.shared_root, "sub_still_committing").write_text("{corrupt", encoding="utf-8")
    c_corrupt_q, _o1, err_corrupt_q = _run_cli([*prefix, "task", "resume", "@queued"], capsys=capsys)
    assert c_corrupt_q == 6
    assert "submission" in err_corrupt_q.lower()

    submission_path(cfg.shared_root, "sub_still_committing").unlink()
    c_missing_q, _o2, err_missing_q = _run_cli([*prefix, "task", "resume", "@queued"], capsys=capsys)
    assert c_missing_q == 6
    assert "submission" in err_missing_q.lower()

    c_missing_exp, _o3, err_missing_exp = _run_cli([*prefix, "task", "pause", uncommitted_tid], capsys=capsys)
    assert c_missing_exp == 6
    assert "submission" in err_missing_exp.lower()


def test_p1_10_activation_heartbeat_rejects_future_timestamp_missing_machine_and_invalid_intervals(
    tmp_path: Path,
) -> None:
    """P1-10 (S1): activation peer check rejects missing machine_name, future heartbeat_at, bool interval, and unbounded interval."""
    cfg, _rt = _init_project(tmp_path / "p110", machine="g1", ranked=False)
    agent_file = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json"
    valid_agent = read_json(agent_file)["agent"]

    future_ts = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    invalid_variants = [
        {**valid_agent, "machine_name": None},
        {k: v for k, v in valid_agent.items() if k != "machine_name"},
        {**valid_agent, "machine_name": "g_other"},
        {**valid_agent, "heartbeat_at": future_ts},
        {**valid_agent, "heartbeat_interval_seconds": True},
        {**valid_agent, "heartbeat_interval_seconds": False},
        {**valid_agent, "heartbeat_interval_seconds": 100000.0},
        {**valid_agent, "heartbeat_interval_seconds": 0.0},
        {**valid_agent, "heartbeat_interval_seconds": -10.0},
    ]
    for bad_agent in invalid_variants:
        atomic_replace(agent_file, {"agent": bad_agent})
        with pytest.raises(RuntimeError, match="g1"):
            activate_ranked_queue(cfg)
        assert is_ranked_queue_project(cfg) is False

    # Restore valid heartbeat -> activation succeeds cleanly
    atomic_replace(agent_file, {"agent": {**valid_agent, "heartbeat_at": utc_now()}})
    res = activate_ranked_queue(cfg)
    assert res["status"] == "activated"
    assert is_ranked_queue_project(cfg) is True


def test_p1_3_retry_supersession_and_prelaunch_recovery_respect_subset_cap(tmp_path: Path) -> None:
    """P1-3: retry/supersession fail cleanly BEFORE Task/Claim/Attempt writes; prelaunch expiry degrades cleanly."""
    from qqtools.plugins.qexp.commands.task import retry as cmd_retry
    from qqtools.plugins.qexp.runtime.ready_v3 import (
        MAX_SUBSETS_PER_OWNER,
        read_ready_v3_state,
        ready_v3_dirty_dir,
        rebuild_ready_v3,
    )
    from qqtools.plugins.qexp.runtime.records import AttemptRecord
    from qqtools.plugins.qexp.runtime.resources.reservations import attach, reserve

    cfg, rt = _init_project(tmp_path / "p13_retry", machine="g1", ranked=True)
    # Register 65 extra machines so standalone can hit MAX_SUBSETS_PER_OWNER=64
    extra_machines = [f"m_r{i:02d}" for i in range(65)]
    for m in extra_machines:
        atomic_replace(
            machine_path(cfg.shared_root, m),
            {
                "machine": {
                    "machine_name": m,
                    "project_id": "fedcba9876543210",
                    "shared_root": str(cfg.shared_root),
                    "agent_runtime": "machine",
                    "visible_gpu_ids": [0, 1],
                }
            },
        )
    # Fill 64 distinct active subsets in standalone
    for i in range(MAX_SUBSETS_PER_OWNER):
        t = TaskRecord.new_ranked(
            task_id=f"fill_{i:02d}",
            machine="g1",
            spec=TaskSpec(command=["echo", "fill"], working_directory=str(tmp_path), requested_gpus=1),
            queue_rank=i + 1,
            placement_mode="machines",
            placement_machines=["g1", extra_machines[i]],
        )
        t.ready_generation = 1
        atomic_replace(task_path(cfg.shared_root, t.task_id), t.to_dict())
    rebuild_ready_v3(cfg)

    # 1. Failed Task needing 65th subset (`g1` + `extra_machines[64]`) MUST reject BEFORE mutating Task truth!
    t_fail = TaskRecord.new_ranked(
        task_id="t_failed_sub",
        machine="g1",
        spec=TaskSpec(command=["echo", "f"], working_directory=str(tmp_path), requested_gpus=1),
        queue_rank=200,
        placement_mode="machines",
        placement_machines=["g1", extra_machines[64]],
    )
    t_fail.ready_generation = 1
    t_fail.state.update(projection="failed", reason="boom")
    t_fail.attempt_control["current_attempt_id"] = "att_fail_1"
    t_fail.attempt_control["current_attempt_number"] = 1
    t_fail.attempt_control["next_attempt_number"] = 2
    atomic_replace(task_path(cfg.shared_root, t_fail.task_id), t_fail.to_dict())
    att_fail = AttemptRecord.claimed(
        t_fail, "g1", [0], "res_f1", 1, authority_mode="bounded_lease", clock_evidence=None, attempt_id="att_fail_1"
    )
    att_fail.attempt_number = 1
    att_fail.phase = "failed"
    att_fail.timestamps["finished_at"] = utc_now()
    att_fail.result = {"exit_code": 1, "reason": "boom"}
    atomic_replace(attempt_path(cfg.shared_root, t_fail.task_id, 1), att_fail.to_dict())

    with pytest.raises(RuntimeError, match="subset cap"):
        cmd_retry(cfg, t_fail.task_id)
    assert load_task(cfg, t_fail.task_id).state["projection"] == "failed"
    assert load_task(cfg, t_fail.task_id).ready_generation == 1
    assert (
        not any(ready_v3_dirty_dir(cfg.shared_root).iterdir()) if ready_v3_dirty_dir(cfg.shared_root).exists() else True
    )

    # 2. Superseded active claim needing 65th subset MUST reject BEFORE archiving claim or mutating Task!
    t_sup = TaskRecord.new_ranked(
        task_id="t_sup_sub",
        machine="g1",
        spec=TaskSpec(command=["echo", "s"], working_directory=str(tmp_path), requested_gpus=1),
        queue_rank=201,
        placement_mode="machines",
        placement_machines=["g1", extra_machines[64]],
    )
    t_sup.ready_generation = 1
    t_sup.state.update(projection="running", reason=None)
    t_sup.attempt_control["current_attempt_id"] = "att_sup_1"
    t_sup.attempt_control["current_attempt_number"] = 1
    t_sup.attempt_control["next_attempt_number"] = 2
    t_sup.claim_control["fencing_epoch"] = 1
    claim_doc = {
        "attempt_id": "att_sup_1",
        "attempt_number": 1,
        "machine_name": "g1",
        "reservation_id": "res_s1",
        "fencing_token": 1,
        "assigned_gpus": [0],
        "authority_mode": "holder_bound",
        "launch_state": "running",
        "launch_id": "launch_s1",
        "claimed_at": utc_now(),
    }
    t_sup.claim_control["active_claim"] = claim_doc
    atomic_replace(task_path(cfg.shared_root, t_sup.task_id), t_sup.to_dict())
    att_sup = AttemptRecord.claimed(
        t_sup, "g1", [0], "res_s1", 1, authority_mode="holder_bound", clock_evidence=None, attempt_id="att_sup_1"
    )
    att_sup.attempt_number = 1
    att_sup.phase = "running"
    att_sup.authorization["launch_id"] = "launch_s1"
    atomic_replace(attempt_path(cfg.shared_root, t_sup.task_id, 1), att_sup.to_dict())

    with pytest.raises(RuntimeError, match="subset cap"):
        cmd_retry(cfg, t_sup.task_id, supersede_attempt="att_sup_1")
    t_sup_after = load_task(cfg, t_sup.task_id)
    assert t_sup_after.state["projection"] == "running"
    assert t_sup_after.claim_control["active_claim"] is not None
    archive_file = shared_paths(cfg.shared_root)["claim_archive"] / t_sup.task_id / "1.json"
    assert not archive_file.exists()
    assert (
        not any(ready_v3_dirty_dir(cfg.shared_root).iterdir()) if ready_v3_dirty_dir(cfg.shared_root).exists() else True
    )

    # 3. Involuntary prelaunch expired-claim recovery when 64 subsets exist MUST still release claim cleanly
    #    and fall back into deterministic ready_v3 state="degraded" with 0 leftover dirty markers!
    t_exp = TaskRecord.new_ranked(
        task_id="t_exp_sub",
        machine="g1",
        spec=TaskSpec(command=["echo", "e"], working_directory=str(tmp_path), requested_gpus=1),
        queue_rank=202,
        placement_mode="machines",
        placement_machines=["g1", extra_machines[64]],
    )
    rt_exp = MachineRuntime(tmp_path / "rt-exp-g1")
    initialize_machine(rt_exp, "g1", agent_mode="daemon")
    machine_registration_path(cfg.shared_root, "g1").unlink(missing_ok=True)
    binding = register_project(rt_exp, cfg.shared_root, "g1").binding
    cfg_exp = replace(cfg, runtime_root=rt_exp.project_paths(binding.project_id)["root"])
    agent_file = shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json"
    agent_doc = read_json(agent_file)
    agent_doc["agent"]["registration_generation"] = binding.generation
    atomic_replace(agent_file, agent_doc)
    res_rec = reserve(
        rt_exp.root,
        t_exp.task_id,
        [1],
        attempt_id="att_exp_1",
        fencing_token=1,
        project_id=binding.project_id,
        shared_root=str(cfg.shared_root),
        machine_name="g1",
    )
    res_id = res_rec["reservation"]["reservation_id"]
    attach(rt_exp.root, res_id, "att_exp_1", 1)
    identity = ReservationIdentity.from_record(active_reservations(rt_exp.root)[0])
    t_exp.ready_generation = 1
    t_exp.state.update(projection="running", reason=None)
    t_exp.attempt_control["current_attempt_id"] = "att_exp_1"
    t_exp.attempt_control["current_attempt_number"] = 1
    t_exp.attempt_control["next_attempt_number"] = 2
    t_exp.claim_control["fencing_epoch"] = 1
    expired_at = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat().replace("+00:00", "Z")
    claimed_at = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    exp_claim = {
        "attempt_id": "att_exp_1",
        "attempt_number": 1,
        "machine_name": "g1",
        "reservation_id": res_id,
        "fencing_token": 1,
        "assigned_gpus": [1],
        "launch_state": "claimed",
        "queue_origin": "ranked_v3",
        "authority_mode": "bounded_lease",
        "clock_error_bound_seconds": 0.001,
        "clock_provider": "linux_adjtimex",
        "clock_observation_id": "c" * 32,
        "claimed_at": claimed_at,
        "lease_expires_at": expired_at,
    }
    t_exp.claim_control["active_claim"] = exp_claim
    atomic_replace(task_path(cfg.shared_root, t_exp.task_id), t_exp.to_dict())
    att_exp = AttemptRecord.claimed(
        t_exp,
        "g1",
        [1],
        res_id,
        1,
        authority_mode="bounded_lease",
        clock_evidence={
            "clock_error_bound_seconds": 0.001,
            "provider": "linux_adjtimex",
            "observation_id": "c" * 32,
        },
        attempt_id="att_exp_1",
    )
    att_exp.attempt_number = 1
    att_exp.lease.update(expires_at=expired_at, claimed_at=claimed_at, renewed_at=claimed_at)
    atomic_replace(attempt_path(cfg.shared_root, t_exp.task_id, 1), att_exp.to_dict())
    healthy_cap = ClockCapability(
        status="healthy",
        reason="ok",
        observation=ClockObservation(
            "c" * 32,
            "linux_adjtimex",
            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            time.monotonic(),
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            -0.0005,
            0.0005,
            0.0,
            0.0005,
        ),
        providers=("linux_adjtimex",),
    )
    atomic_replace(
        shared_paths(cfg.shared_root)["clock_observations"] / "g1" / f"{'c' * 32}.json",
        {"clock_observation": healthy_cap.observation.to_dict()},
    )
    publish_machine_snapshots(
        cfg_exp,
        instance_id=binding.runtime_instance_id,
        pid=12345,
        agent_mode="daemon",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1],
        reserved_gpu_ids=[1],
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=None,
    )
    rec = prelaunch_recovery.reconcile_prelaunch(
        cfg_exp,
        identity,
        runtime_root=rt_exp.root,
        runtime_id=binding.runtime_instance_id,
        apply=True,
        _acquire_clock=lambda _c, _p: healthy_cap,
    )
    assert rec["reason"] == "lease_expired_before_launch"
    assert rec["project_outcome"] == "requeued"
    assert rec["machine_outcome"] == "released"
    assert load_task(cfg, t_exp.task_id).state["projection"] == "queued"
    assert load_task(cfg, t_exp.task_id).claim_control["active_claim"] is None
    assert read_ready_v3_state(cfg)["state"] == "degraded"
    assert (
        not any(ready_v3_dirty_dir(cfg.shared_root).iterdir()) if ready_v3_dirty_dir(cfg.shared_root).exists() else True
    )
