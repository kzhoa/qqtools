"""Unit tests for A-11 submission LaunchIntent encoded budget validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.execution.evidence import EVIDENCE_MAX_BYTES as EVIDENCE_MOD_MAX_BYTES
from qqtools.plugins.qexp.execution.evidence import LaunchIntentRecord
from qqtools.plugins.qexp.kernel import (
    EVIDENCE_MAX_BYTES,
    MAX_GPU_INDEX,
    AcquisitionId,
    AttemptId,
    BootId,
    FencingToken,
    HostId,
    Incarnation,
    Lane,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    ValidationError,
    VerifiedActor,
    canonical_gpu_ids,
    estimate_launch_intent_max_bytes,
)
from qqtools.plugins.qexp.kernel.policies import _canonical_json_str_bytes
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.submission import (
    SubmissionItemInput,
    SubmissionRequest,
    SubmissionService,
    _normalize_request,
)
from qqtools.plugins.qexp.storage import DurableStore, canonical_json_bytes

_PROJECT_ID = ProjectId("p" * 128)
_MACHINE = MachineName("gpu-01")
_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)
_PLACEMENT = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,))
_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)


def _worst_case_launch_intent(
    command: tuple[str, ...],
    working_directory: str,
    *,
    requested_gpus: int = 0,
) -> LaunchIntentRecord:
    """Build a LaunchIntentRecord with maximum-length valid dynamic metadata."""
    max_int64 = (1 << 63) - 1  # 19 decimal digits (<= 20-digit budget)
    task_id = TaskId("0" * 12)
    attempt_number = max_int64
    assigned_gpus = tuple(1000 + i for i in range(requested_gpus))
    claimant = LaunchClaimant(
        runtime_id=RuntimeId("a" * 64),
        project_id=_PROJECT_ID,
        binding_gen=Incarnation("b" * 128),
        acquisition_id=AcquisitionId("c" * 128),
        attempt_id=AttemptId(task_id, attempt_number),
        fencing_token=FencingToken(max_int64),
        launch_id=LaunchId("d" * 128),
        runner_nonce=Nonce("e" * 64),
        host_id=HostId("h" * 128),
        boot_id=BootId("12345678-1234-5678-1234-567812345678"),
        pid_ns=max_int64,
        wrapper_pid=max_int64,
        wrapper_start_ticks=max_int64,
    )
    return LaunchIntentRecord(
        claimant=claimant,
        task_id=task_id,
        attempt_number=attempt_number,
        assigned_gpus=assigned_gpus,
        is_cpu_only=(requested_gpus == 0),
        command=command,
        working_directory=working_directory,
        consume_winner_proof={
            "cell_incarnation": "f" * 128,
            "rev": max_int64,
            "tx_id": "t" * 128,
            "commit_nonce": "n" * 128,
        },
        created_at="2026-12-31T23:59:59.999999+00:00",
    )


def _make_item(
    command: tuple[str, ...],
    *,
    working_directory: str = "/tmp",
    lane: Lane = Lane.CPU,
    requested_gpus: int | None = None,
) -> SubmissionItemInput:
    return SubmissionItemInput(
        command=command,
        working_directory=working_directory,
        lane=lane,
        requested_gpus=requested_gpus,
        placement=_PLACEMENT,
    )


def _make_service(tmp_path: Path) -> SubmissionService:
    root = tmp_path / "project"
    storage = DurableStore()
    initialize_shared_root(root, project_id=ProjectId("proj-budget"), storage=storage, created_at=_T0)
    return SubmissionService(root, project_id=ProjectId("proj-budget"), storage=storage)


def test_single_source_of_truth_constant() -> None:
    assert EVIDENCE_MOD_MAX_BYTES == EVIDENCE_MAX_BYTES
    assert EVIDENCE_MAX_BYTES == 65_536


@pytest.mark.parametrize(
    "sample",
    [
        "plain-ascii-123",
        'quotes "and" \\backslashes\\',
        "\b\f\n\r\t",
        "".join(chr(c) for c in range(0x01, 0x20)),
        "café naïve résumé",
        "中文参数测试",
        "emoji-🚀-🔥",
        'mix:"\\\x01\x1f中🚀',
    ],
)
def test_canonical_json_str_bytes_exact(sample: str) -> None:
    expected = len(json.dumps(sample, ensure_ascii=False).encode("utf-8"))
    assert _canonical_json_str_bytes(sample) == expected


@pytest.mark.parametrize(
    ("command", "working_directory", "requested_gpus"),
    [
        (("python", "-c", "print(1)"), "/tmp/work", 0),
        (("python", "-c", "print(1)"), "/tmp/work", 1),
        (("python", "-c", "print(1)"), "/tmp/work", 8),
        (('"' * 4000, "\\" * 4000, "\x01" * 1000), "/" + "é" * 500, 4),
        (("中" * 1300, "🚀" * 1000), "/" + "a" * 3000, 2),
    ],
)
def test_estimate_is_tight_upper_bound_for_worst_case_record(
    command: tuple[str, ...],
    working_directory: str,
    requested_gpus: int,
) -> None:
    record = _worst_case_launch_intent(command, working_directory, requested_gpus=requested_gpus)
    actual_bytes = len(canonical_json_bytes(record.to_dict(), record_type="intent"))
    estimated = estimate_launch_intent_max_bytes(command, working_directory, requested_gpus=requested_gpus)
    assert actual_bytes <= estimated
    # 7 int64 fields (19 digits vs 20-digit budget) contribute 7 bytes slack; CPU adds 1 byte ("true" vs "false").
    expected_slack = 7 + (1 if requested_gpus == 0 else 0)
    assert estimated == actual_bytes + expected_slack


def test_exact_boundary_accepts_max_fit_and_rejects_one_byte_over() -> None:
    base_cmd = ("a" * 4000,) * 15
    base_est = estimate_launch_intent_max_bytes(base_cmd, "/tmp", requested_gpus=0)
    # One more token adds: 1 comma + 2 quotes + token_len bytes
    remaining_token_bytes = EVIDENCE_MAX_BYTES - base_est - 3
    assert 1 <= remaining_token_bytes <= 4096

    cmd_fit = (*base_cmd, "b" * remaining_token_bytes)
    assert estimate_launch_intent_max_bytes(cmd_fit, "/tmp", requested_gpus=0) == EVIDENCE_MAX_BYTES
    req_fit = SubmissionRequest(items=(_make_item(cmd_fit),))
    _normalize_request(req_fit, mode="preview")
    record = _worst_case_launch_intent(cmd_fit, "/tmp", requested_gpus=0)
    assert len(canonical_json_bytes(record.to_dict(), record_type="intent")) <= EVIDENCE_MAX_BYTES

    cmd_over = (*base_cmd, "b" * (remaining_token_bytes + 1))
    assert estimate_launch_intent_max_bytes(cmd_over, "/tmp", requested_gpus=0) == EVIDENCE_MAX_BYTES + 1
    req_over = SubmissionRequest(items=(_make_item(cmd_over),))
    with pytest.raises(ValidationError) as exc_info:
        _normalize_request(req_over, mode="preview")
    assert exc_info.value.code == "command_exceeds_launch_evidence_budget"


def test_json_escaped_control_chars_and_quotes_rejected() -> None:
    # 3 tokens * 4000 control chars = 12,000 raw bytes, but 72,000 JSON bytes (\u0001).
    cmd_ctrl = ("python", *("\x01" * 4000 for _ in range(3)))
    with pytest.raises(ValidationError) as exc_ctrl:
        _normalize_request(SubmissionRequest(items=(_make_item(cmd_ctrl),)), mode="preview")
    assert exc_ctrl.value.code == "command_exceeds_launch_evidence_budget"

    # 9 tokens * 4000 quotes = 36,000 raw bytes, but 72,000 JSON bytes (\").
    cmd_quotes = ("python", *('"' * 4000 for _ in range(9)))
    with pytest.raises(ValidationError) as exc_quotes:
        _normalize_request(SubmissionRequest(items=(_make_item(cmd_quotes),)), mode="preview")
    assert exc_quotes.value.code == "command_exceeds_launch_evidence_budget"

    # 9 tokens * 4000 backslashes = 36,000 raw bytes, but 72,000 JSON bytes (\\).
    cmd_backslash = ("python", *("\\" * 4000 for _ in range(9)))
    with pytest.raises(ValidationError) as exc_bs:
        _normalize_request(SubmissionRequest(items=(_make_item(cmd_backslash),)), mode="preview")
    assert exc_bs.value.code == "command_exceeds_launch_evidence_budget"


def test_large_working_directory_counts_toward_budget() -> None:
    base_cmd = ("a" * 4000,) * 15
    base_est = estimate_launch_intent_max_bytes(base_cmd, "/tmp", requested_gpus=0)
    # Use a workdir near the 4096-byte token limit to push total over EVIDENCE_MAX_BYTES.
    pad = max(1, EVIDENCE_MAX_BYTES - base_est + 10)
    assert pad < 4095
    big_workdir = "/" + ("w" * pad)
    req = SubmissionRequest(items=(_make_item(base_cmd, working_directory=big_workdir),))
    with pytest.raises(ValidationError) as exc_info:
        _normalize_request(req, mode="preview")
    assert exc_info.value.code == "command_exceeds_launch_evidence_budget"


def test_preview_and_prepare_reject_oversized_without_committing_tasks(tmp_path: Path) -> None:
    service = _make_service(tmp_path)
    cmd = ("python", *(("z" * 4000,) * 17))
    req = SubmissionRequest(items=(_make_item(cmd),))

    with pytest.raises(ValidationError) as exc_preview:
        service.preview_submission(req, actor=_ACTOR)
    assert exc_preview.value.code == "command_exceeds_launch_evidence_budget"
    with pytest.raises(ValidationError) as exc_prepare:
        service.prepare_submission(req, actor=_ACTOR, updated_at=_T0)
    assert exc_prepare.value.code == "command_exceeds_launch_evidence_budget"

    # Zero tasks or manifests persisted.
    tasks_dir = tmp_path / "project" / "tasks"
    if tasks_dir.exists():
        assert list(tasks_dir.iterdir()) == []
    submissions_dir = tmp_path / "project" / "operations" / "submissions"
    if submissions_dir.exists():
        assert list(submissions_dir.iterdir()) == []


def test_multibyte_utf8_and_gpu_count_enforced() -> None:
    # 16 tokens * 1300 CJK chars (3 UTF-8 bytes each = 3900 bytes <= 4096) => 62,400+ bytes.
    cjk_token = "中" * 1300
    cmd = ("python", *(cjk_token for _ in range(17)))
    with pytest.raises(ValidationError) as exc_info:
        _normalize_request(SubmissionRequest(items=(_make_item(cmd, lane=Lane.GPU, requested_gpus=4),)), mode="preview")
    assert exc_info.value.code == "command_exceeds_launch_evidence_budget"

    # Small normal command succeeds.
    small_cmd = ("python", "train.py", "--epochs", "10")
    req_ok = SubmissionRequest(items=(_make_item(small_cmd, lane=Lane.GPU, requested_gpus=2),))
    _normalize_request(req_ok, mode="preview")


@pytest.mark.parametrize("field", ["cell_incarnation", "tx_id", "commit_nonce"])
def test_adversarial_escaped_winner_proof_rejected(field: str) -> None:
    base = _worst_case_launch_intent(("python", "-c", "1"), "/tmp", requested_gpus=1)
    proof = dict(base.consume_winner_proof)
    proof[field] = '"' * 128
    with pytest.raises(ValidationError):
        LaunchIntentRecord(
            claimant=base.claimant,
            task_id=base.task_id,
            attempt_number=base.attempt_number,
            assigned_gpus=base.assigned_gpus,
            is_cpu_only=base.is_cpu_only,
            command=base.command,
            working_directory=base.working_directory,
            consume_winner_proof=proof,
            created_at=base.created_at,
        )


def test_gpu_index_boundary_enforced() -> None:
    base = _worst_case_launch_intent(("python", "-c", "1"), "/tmp", requested_gpus=1)
    # MAX_GPU_INDEX (9999) is accepted and stays within estimate.
    ok_record = LaunchIntentRecord(
        claimant=base.claimant,
        task_id=base.task_id,
        attempt_number=base.attempt_number,
        assigned_gpus=(MAX_GPU_INDEX,),
        is_cpu_only=False,
        command=base.command,
        working_directory=base.working_directory,
        consume_winner_proof=dict(base.consume_winner_proof),
        created_at=base.created_at,
    )
    actual_bytes = len(canonical_json_bytes(ok_record.to_dict(), record_type="intent"))
    assert actual_bytes <= estimate_launch_intent_max_bytes(base.command, "/tmp", requested_gpus=1)

    # canonical_gpu_ids itself rejects > MAX_GPU_INDEX upfront (before LaunchIntent).
    with pytest.raises(ValidationError) as exc_canon:
        canonical_gpu_ids((MAX_GPU_INDEX + 1,))
    assert exc_canon.value.code == "int_out_of_range"

    # MAX_GPU_INDEX + 1 (10000) is rejected by LaunchIntentRecord.
    with pytest.raises(ValidationError) as exc_info:
        LaunchIntentRecord(
            claimant=base.claimant,
            task_id=base.task_id,
            attempt_number=base.attempt_number,
            assigned_gpus=(MAX_GPU_INDEX + 1,),
            is_cpu_only=False,
            command=base.command,
            working_directory=base.working_directory,
            consume_winner_proof=dict(base.consume_winner_proof),
            created_at=base.created_at,
        )
    assert exc_info.value.code == "int_out_of_range"


def test_int64_bounds_enforced_on_launch_intent() -> None:
    base = _worst_case_launch_intent(("python", "-c", "1"), "/tmp", requested_gpus=1)
    over_int64 = 1 << 63

    # rev = (1 << 63) - 1 fits within estimate.
    assert len(canonical_json_bytes(base.to_dict(), record_type="intent")) <= estimate_launch_intent_max_bytes(
        base.command, "/tmp", requested_gpus=1
    )

    # rev = 1 << 63 is rejected.
    bad_proof = dict(base.consume_winner_proof)
    bad_proof["rev"] = over_int64
    with pytest.raises(ValidationError) as exc_rev:
        LaunchIntentRecord(
            claimant=base.claimant,
            task_id=base.task_id,
            attempt_number=base.attempt_number,
            assigned_gpus=base.assigned_gpus,
            is_cpu_only=False,
            command=base.command,
            working_directory=base.working_directory,
            consume_winner_proof=bad_proof,
            created_at=base.created_at,
        )
    assert exc_rev.value.code == "int_out_of_range"

    # attempt_number = 1 << 63 is rejected.
    bad_attempt_claimant = LaunchClaimant(
        runtime_id=base.claimant.runtime_id,
        project_id=base.claimant.project_id,
        binding_gen=base.claimant.binding_gen,
        acquisition_id=base.claimant.acquisition_id,
        attempt_id=AttemptId(base.task_id, over_int64),
        fencing_token=base.claimant.fencing_token,
        launch_id=base.claimant.launch_id,
        runner_nonce=base.claimant.runner_nonce,
        host_id=base.claimant.host_id,
        boot_id=base.claimant.boot_id,
        pid_ns=base.claimant.pid_ns,
        wrapper_pid=base.claimant.wrapper_pid,
        wrapper_start_ticks=base.claimant.wrapper_start_ticks,
    )
    with pytest.raises(ValidationError) as exc_att:
        LaunchIntentRecord(
            claimant=bad_attempt_claimant,
            task_id=base.task_id,
            attempt_number=over_int64,
            assigned_gpus=base.assigned_gpus,
            is_cpu_only=False,
            command=base.command,
            working_directory=base.working_directory,
            consume_winner_proof=dict(base.consume_winner_proof),
            created_at=base.created_at,
        )
    assert exc_att.value.code == "int_out_of_range"

    # fencing_token = 1 << 63 is rejected.
    bad_token_claimant = LaunchClaimant(
        runtime_id=base.claimant.runtime_id,
        project_id=base.claimant.project_id,
        binding_gen=base.claimant.binding_gen,
        acquisition_id=base.claimant.acquisition_id,
        attempt_id=base.claimant.attempt_id,
        fencing_token=FencingToken(over_int64),
        launch_id=base.claimant.launch_id,
        runner_nonce=base.claimant.runner_nonce,
        host_id=base.claimant.host_id,
        boot_id=base.claimant.boot_id,
        pid_ns=base.claimant.pid_ns,
        wrapper_pid=base.claimant.wrapper_pid,
        wrapper_start_ticks=base.claimant.wrapper_start_ticks,
    )
    with pytest.raises(ValidationError) as exc_tok:
        LaunchIntentRecord(
            claimant=bad_token_claimant,
            task_id=base.task_id,
            attempt_number=base.attempt_number,
            assigned_gpus=base.assigned_gpus,
            is_cpu_only=False,
            command=base.command,
            working_directory=base.working_directory,
            consume_winner_proof=dict(base.consume_winner_proof),
            created_at=base.created_at,
        )
    assert exc_tok.value.code == "int_out_of_range"


def test_commit_claim_request_rejects_gpu_index_above_max() -> None:
    with pytest.raises(ValidationError) as exc_info:
        CommitClaimRequest(
            task_id=TaskId("0" * 12),
            tx_id=TxId("tx-claim-gpu-bound"),
            machine_name=_MACHINE,
            acquisition_id=AcquisitionId("acq-gpu-bound"),
            assigned_gpus=(MAX_GPU_INDEX + 1,),
        )
    assert exc_info.value.code == "int_out_of_range"
