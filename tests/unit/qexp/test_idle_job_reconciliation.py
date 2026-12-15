"""Ownership reconciliation acts only on the exact sample and valid witnesses."""

from dataclasses import replace

import pytest

from qqtools.plugins.qexp.agent.idle_job_policy import AbsentOwner, ExactOwner, UnobservedOwner
from qqtools.plugins.qexp.agent.idle_job_process import IdleJobProcessObservation
from qqtools.plugins.qexp.agent.idle_job_reconciliation import OwnershipSample, classify

OWNER = {
    "version": 2,
    "runtime_id": "machine",
    "boot_id": "12345678-1234-1234-1234-123456789abc",
    "instance_id": "a" * 32,
    "phase": "launching",
    "config_revision": 1,
    "gpu_ids": [0],
    "parent_pid": 10,
    "parent_start_ticks": 100,
    "created_at": "2026-12-15T00:00:00Z",
}
PROCESS = {
    **{key: OWNER[key] for key in ("runtime_id", "boot_id", "instance_id")},
    "version": 1,
    "supervisor_pid": 11,
    "supervisor_start_ticks": 110,
    "pid": 12,
    "start_time_ticks": 120,
    "process_group_id": 12,
    "started_at": OWNER["created_at"],
}


@pytest.mark.parametrize(
    ("sample", "expected", "kind", "reason"),
    [
        (OwnershipSample(None), UnobservedOwner(), "empty", None),
        (OwnershipSample(None), AbsentOwner(), "empty", None),
        (OwnershipSample(None), ExactOwner.from_record(OWNER), "changed", "ownership_changed"),
        (OwnershipSample(OWNER), AbsentOwner(), "changed", "ownership_changed"),
        (OwnershipSample(None, error="malformed_ownership"), AbsentOwner(), "blocked", "malformed_ownership"),
        (
            OwnershipSample({**OWNER, "runtime_id": "other"}),
            UnobservedOwner(),
            "blocked",
            "foreign_ownership",
        ),
        (OwnershipSample(OWNER, error="cleanup_uncertain"), UnobservedOwner(), "blocked", "cleanup_uncertain"),
    ],
)
def test_classifies_slot_before_process_evidence(sample, expected, kind, reason):
    result = classify(sample, expected=expected, runtime_id="machine", may_seal=True)
    assert (result.kind, result.reason, result.stop_allowed) == (kind, reason, False)
    assert result.sample is sample
    assert result.owner is sample.owner
    assert result.target == sample.target
    if result.kind == "empty":
        assert isinstance(result.target, AbsentOwner)
    if reason == "malformed_ownership":
        assert isinstance(result.target, UnobservedOwner)


@pytest.mark.parametrize(
    ("version", "phase", "registration", "started", "kind", "reason"),
    [
        (1, "launching", PROCESS, True, "promote", None),
        (1, "running", PROCESS, True, "active", None),
        (1, "stopping", None, False, "active", None),
        (2, "prepared", None, False, "active", None),
        (2, "prepared", PROCESS, False, "active", None),
        (2, "prepared", {**PROCESS, "command_started": True}, True, "blocked", "unexpected_command_start"),
        (2, "launching", PROCESS, False, "active", None),
        (2, "launching", {**PROCESS, "command_started": True}, True, "promote", None),
        (2, "running", PROCESS, False, "blocked", "process_unregistered"),
        (2, "running", {**PROCESS, "command_started": True}, True, "active", None),
        (2, "stopping", PROCESS, False, "active", None),
    ],
)
def test_only_valid_command_witness_supported_by_phase_can_establish_running(
    version, phase, registration, started, kind, reason
):
    owner = {**OWNER, "version": version, "phase": phase}
    observation = IdleJobProcessObservation("present", registration, command_started=started)
    sample = OwnershipSample(owner, observation)
    result = classify(
        sample, expected=ExactOwner.from_record({**owner, "phase": "launching"}), runtime_id="machine", may_seal=False
    )
    assert (result.kind, result.reason) == (kind, reason)
    assert result.stop_allowed is (kind != "blocked")
    assert result.process is (registration if started and kind != "blocked" else None)
    assert result.sample.process is observation
    assert result.owner["phase"] == phase


@pytest.mark.parametrize(
    ("observed_reason", "public_reason", "stop_allowed", "may_seal"),
    [
        ("foreign_intent", "foreign_instance", False, True),
        ("foreign_instance", "foreign_instance", False, True),
        ("foreign_process", "foreign_process", False, True),
        ("foreign_supervisor", "foreign_instance", False, True),
        ("missing_intent", "malformed_process", False, True),
        ("unreadable_process", "malformed_process", False, True),
        ("invalid_supervisor", "malformed_process", False, True),
        ("invalid_exit", "cleanup_uncertain", False, True),
        ("unreadable_instance", "cleanup_uncertain", False, True),
        ("unreadable_boot", "cleanup_uncertain", False, True),
        ("read_failed", "cleanup_uncertain", True, False),
        ("unreadable_lock", "cleanup_uncertain", True, False),
    ],
)
def test_untrusted_process_facts_block_release_and_replacement(observed_reason, public_reason, stop_allowed, may_seal):
    sample = OwnershipSample(OWNER, IdleJobProcessObservation("unknown", reason=observed_reason))
    result = classify(sample, expected=UnobservedOwner(), runtime_id="machine", may_seal=may_seal)
    assert (result.kind, result.reason, result.stop_allowed) == ("blocked", public_reason, stop_allowed)
    assert result.sample is sample
    assert result.target == ExactOwner.from_record(OWNER)


@pytest.mark.parametrize("reason", ["parent_present", "lock_held"])
def test_sealing_requires_local_proof_and_a_fresh_sample(reason):
    pending = OwnershipSample(OWNER, IdleJobProcessObservation("unknown", reason=reason))
    expected = ExactOwner.from_record(OWNER)
    assert classify(pending, expected=expected, runtime_id="machine", may_seal=False).kind == "active"
    assert classify(pending, expected=expected, runtime_id="machine", may_seal=True).kind == "seal"

    absent = replace(pending, process=IdleJobProcessObservation("absent"))
    assert classify(absent, expected=expected, runtime_id="machine", may_seal=False).kind == "release"
    replacement = replace(absent, owner={**OWNER, "instance_id": "b" * 32})
    assert classify(replacement, expected=expected, runtime_id="machine", may_seal=False).kind == "changed"
    malformed = replace(pending, process=IdleJobProcessObservation("unknown", reason="invalid_exit"))
    assert classify(malformed, expected=expected, runtime_id="machine", may_seal=False).kind == "blocked"
    registered = replace(pending, process=IdleJobProcessObservation("present", PROCESS))
    assert classify(registered, expected=expected, runtime_id="machine", may_seal=True).kind == "active"


@pytest.mark.parametrize("has_receipt", [False, True])
def test_verified_process_absence_supports_exact_release(has_receipt):
    receipt = (
        {
            **{key: OWNER[key] for key in ("runtime_id", "boot_id", "instance_id")},
            "version": 1,
            "returncode": None,
            "reason": "launch_failed",
            "exited_at": OWNER["created_at"],
        }
        if has_receipt
        else None
    )
    observation = IdleJobProcessObservation("absent", exit_record=receipt)
    sample = OwnershipSample(OWNER, observation)
    result = classify(sample, expected=ExactOwner.from_record(OWNER), runtime_id="machine", may_seal=True)
    assert (result.kind, result.reason, result.stop_allowed) == ("release", None, False)
    assert result.owner is OWNER
    assert result.sample.process is observation
    assert result.sample.process.exit_record is receipt
