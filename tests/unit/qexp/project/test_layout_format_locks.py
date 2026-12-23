"""Unit tests for ``qexp_v2.project.{layout,format,locks}`` (no filesystem/subprocess I/O)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp.kernel import (
    AttemptId,
    BucketAddress,
    Digest,
    Epoch,
    FailClosedError,
    Generation,
    GroupName,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    ProjectId,
    Revision,
    ScopeKey,
    TaskControl,
    TaskId,
    TaskPhase,
    TaskPlacement,
    TaskRecord,
    TaskScheduling,
    TaskSpec,
    TxId,
    ValidationError,
    machine_subset_id,
    stable_shard_index,
)
from qqtools.plugins.qexp.project.format import (
    FORMAT_VERSION,
    SCHEMA_NAME,
    ProjectIdentity,
    ProjectSchema,
    SharedSchemaLockRank,
)
from qqtools.plugins.qexp.project.layout import (
    BLOB_MAX_BYTES,
    DEPENDENCY_SHARD_COUNT,
    GATHER_SLOT_MAX_BYTES,
    GROUP_MAX_BYTES,
    LEASE_MAX_BYTES,
    OBLIGATION_ITEM_MAX_BYTES,
    OBLIGATION_OUTBOX_MAX_BYTES,
    OBSERVATION_SHARD_COUNT,
    REGISTRATION_MAX_BYTES,
    SCOPE_FENCE_MAX_BYTES,
    SUBMISSION_MANIFEST_MAX_BYTES,
    TASK_MAX_BYTES,
    TOMBSTONE_MAX_BYTES,
    ProjectLayout,
    dependency_shard_index,
    dependency_shard_scope_key,
    lexical_absolute_path,
    observation_shard_index,
    observation_shard_scope_key,
    ready_eligibility_key,
    ready_owner_scope_key,
    validate_safe_attempt_log_path,
)
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS, LockSpec, ProjectLockManager, sort_lock_specs
from qqtools.plugins.qexp.storage import LockKey, LockOrderViolationError

_TASK_A = TaskId("0123456789ab")
_TASK_B = TaskId("abcdefghjkmn")
_ATTEMPT_A1 = AttemptId(_TASK_A, 1)
_ATTEMPT_B1 = AttemptId(_TASK_B, 1)
_GROUP = GroupName("exp-alpha")
_M1 = MachineName("gpu-01")
_M2 = MachineName("gpu-02")
_DIGEST = Digest("a" * 64)
_OP_ID = OperationId("op-0001")
_TX_ID = TxId("tx-0001")
_UTC = datetime(2026, 12, 21, 6, 40, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T06:40:00Z"


def _make_task_record(
    *,
    group_name: GroupName | None,
    placement: TaskPlacement,
) -> TaskRecord:
    return TaskRecord(
        task_id=_TASK_A,
        revision=Revision(1),
        created_at=_UTC,
        group_name=group_name,
        group_membership_sequence=1 if group_name is not None else None,
        submission_operation_id=_OP_ID,
        name="unit-task",
        depends_on=(),
        ready_generation=Generation(1),
        spec=TaskSpec(
            command=("python", "train.py"),
            working_directory="/work",
            lane=Lane.GPU,
            requested_gpus=1,
        ),
        placement=placement,
        scheduling=TaskScheduling(queue_rank=1),
        phase=TaskPhase.QUEUED,
        reason=None,
        phase_changed_at=_UTC,
        control=TaskControl(),
        next_attempt_number=1,
        current_attempt_id=None,
        fencing_epoch=Epoch(0),
        active_claim=None,
    )


def test_shard_counts_and_format7_byte_limits() -> None:
    assert OBSERVATION_SHARD_COUNT == 16
    assert DEPENDENCY_SHARD_COUNT == 16

    assert TASK_MAX_BYTES == 16 * 1024
    assert GROUP_MAX_BYTES == 16 * 1024
    assert SCOPE_FENCE_MAX_BYTES == 16 * 1024
    assert SUBMISSION_MANIFEST_MAX_BYTES == 16 * 1024
    assert OBLIGATION_OUTBOX_MAX_BYTES == 16 * 1024
    assert OBLIGATION_ITEM_MAX_BYTES == 16 * 1024
    assert TOMBSTONE_MAX_BYTES == 8 * 1024
    assert GATHER_SLOT_MAX_BYTES == 8 * 1024
    assert REGISTRATION_MAX_BYTES == 8 * 1024
    assert LEASE_MAX_BYTES == 2 * 1024
    assert BLOB_MAX_BYTES == 1024 * 1024


def test_project_layout_paths_and_reserved_dirs() -> None:
    root = Path("/nonexistent-qexp-unit/proj/.qexp")
    layout = ProjectLayout(root)

    assert layout.shared_root == root
    assert layout.initializing_sentinel_file == root / ".initializing-project.json"
    assert layout.schema_version_file == root / "schema" / "version.json"
    assert layout.identity_file == root / "project" / "identity.json"
    assert layout.lease_policy_file == root / "project" / "lease-policy.json"
    assert layout.launch_handoff_policy_file == root / "project" / "launch-handoff-policy.json"
    assert layout.progress_policy_file == root / "project" / "progress-policy.json"
    assert layout.mount_qualification_file == root / "project" / "mount-qualification.json"
    assert layout.activity_hint_file == root / "hints" / "activity.json"
    assert layout.blob_file(_DIGEST) == root / "blobs" / f"{_DIGEST.value}.json"
    assert layout.idempotency_file(_DIGEST) == root / "idempotency" / "submissions" / f"{_DIGEST.value}.json"
    assert layout.submission_manifest_dir(_OP_ID) == root / "operations" / "submissions" / _OP_ID.value / "manifest"
    assert layout.submission_pages_dir(_OP_ID) == root / "operations" / "submissions" / _OP_ID.value / "pages"
    assert layout.dependency_graph_dir == root / "scheduling" / "dependency-graph"
    assert layout.rank_authority_dir == root / "scheduling" / "rank-authority"
    assert layout.gather_dir(_M1) == root / "scheduling" / "gathers" / _M1.value
    assert layout.group_dir(_GROUP) == root / "groups" / _GROUP.value
    assert layout.group_intervals_dir(_GROUP) == root / "groups" / _GROUP.value / "intervals"
    assert layout.task_dir(_TASK_A) == root / "tasks" / _TASK_A.value
    assert layout.task_lease_file(_TASK_A, 3) == root / "tasks" / _TASK_A.value / "lease.3.json"
    assert layout.task_decision_file(_TASK_A, _TX_ID) == root / "tasks" / _TASK_A.value / "decisions" / "tx-0001.json"
    assert layout.tombstone_file(_TASK_A) == root / "tombstones" / f"{_TASK_A.value}.json"
    assert layout.attempt_log_file(_TASK_A, _ATTEMPT_A1) == root / "logs" / _TASK_A.value / f"{_ATTEMPT_A1.value}.log"
    assert layout.notifications_dir == root / "notifications"
    assert layout.progress_dir == root / "progress-v3"
    assert layout.task_progress_dir(_TASK_A) == root / "progress-v3" / _TASK_A.value
    assert layout.observation_shards_dir == root / "indexes" / "observation" / "shards"
    assert layout.dependency_shards_dir == root / "indexes" / "dependency" / "shards"
    assert layout.ready_indexes_dir == root / "indexes" / "ready"

    # Byte-limit class attributes are ClassVar, not overridable instance fields.
    with pytest.raises(TypeError):
        ProjectLayout(root, TASK_MAX_BYTES=1)  # type: ignore[call-arg]

    core_dirs = layout.core_directories()
    assert layout.notifications_dir in core_dirs
    assert layout.progress_dir in core_dirs
    assert layout.observation_scopes_dir in core_dirs
    assert layout.dependency_scopes_dir in core_dirs

    # All 6 ScopeKey families map to exact lock & scope directories.
    assert layout.scope_lock_file(ScopeKey("ready:catalog")) == root / "locks/scopes/ready/catalog.lock"
    assert layout.scope_lock_file(ScopeKey("ready:gather.gpu-01")) == root / "locks/scopes/ready/gather.gpu-01.lock"
    assert layout.scope_lock_file(ScopeKey("ready:group.exp-alpha")) == root / "locks/scopes/ready/group.exp-alpha.lock"
    assert layout.scope_lock_file(ScopeKey("ready:machine.gpu-01")) == root / "locks/scopes/ready/machine.gpu-01.lock"
    assert layout.scope_lock_file(ScopeKey("ready:standalone")) == root / "locks/scopes/ready/standalone.lock"
    assert layout.scope_lock_file(ScopeKey("obs:0a")) == root / "locks/scopes/observation/0a.lock"
    assert layout.scope_lock_file(ScopeKey("dep:graph")) == root / "locks/scopes/dependency/graph.lock"
    assert layout.scope_lock_file(ScopeKey("dep:0f")) == root / "locks/scopes/dependency/0f.lock"

    assert layout.scope_dir(ScopeKey("ready:catalog")) == root / "scheduling/scopes/catalog"
    assert layout.scope_dir(ScopeKey("ready:gather.gpu-01")) == root / "scheduling/scopes/gather.gpu-01"
    assert layout.scope_dir(ScopeKey("obs:0a")) == root / "indexes/observation/scopes/0a"
    assert layout.scope_dir(ScopeKey("dep:graph")) == root / "indexes/dependency/scopes/graph"
    assert layout.scope_dir(ScopeKey("dep:0f")) == root / "indexes/dependency/scopes/0f"
    assert layout.scope_pages_dir(ScopeKey("ready:catalog")) == root / "scheduling/scopes/catalog/pages"
    assert layout.obligations_lock_file == root / "locks/obligations.lock"

    precreated = layout.precreated_lock_files()
    assert len(precreated) == 41
    assert layout.schema_lock_file in precreated
    assert layout.obligations_lock_file in precreated
    assert layout.project_config_lock_file in precreated
    assert layout.scope_lock_file(ScopeKey("ready:catalog")) in precreated
    assert layout.scope_lock_file(ScopeKey("ready:standalone")) in precreated
    assert layout.scope_lock_file(ScopeKey("dep:graph")) in precreated
    assert layout.scope_lock_file(ScopeKey("obs:00")) in precreated
    assert layout.scope_lock_file(ScopeKey("dep:0f")) in precreated


def test_ready_owner_scope_key_and_eligibility_key() -> None:
    group_placement = TaskPlacement(mode=PlacementMode.GROUP)
    single_placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_M1,))
    subset_placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_M1, _M2))

    assert ready_owner_scope_key(_make_task_record(group_name=_GROUP, placement=group_placement)) == ScopeKey(
        "ready:group.exp-alpha"
    )
    assert ready_owner_scope_key(_make_task_record(group_name=_GROUP, placement=subset_placement)) == ScopeKey(
        "ready:group.exp-alpha"
    )
    assert ready_owner_scope_key(_make_task_record(group_name=None, placement=single_placement)) == ScopeKey(
        "ready:machine.gpu-01"
    )
    assert ready_owner_scope_key(_make_task_record(group_name=None, placement=subset_placement)) == ScopeKey(
        "ready:standalone"
    )

    assert ready_owner_scope_key(group_placement, group_name=_GROUP) == ScopeKey("ready:group.exp-alpha")
    assert ready_owner_scope_key(single_placement) == ScopeKey("ready:machine.gpu-01")
    assert ready_owner_scope_key(subset_placement) == ScopeKey("ready:standalone")

    bucket = BucketAddress(owner_key="group.exp-alpha", eligibility_key="pool", lane=Lane.GPU, width=1)
    assert ready_owner_scope_key(bucket) == ScopeKey("ready:group.exp-alpha")

    assert ready_eligibility_key(group_placement) == "pool"
    assert ready_eligibility_key(single_placement) == "pin.gpu-01"
    assert ready_eligibility_key(subset_placement) == f"subset.{machine_subset_id((_M1, _M2))}"

    with pytest.raises(ValidationError):
        ready_owner_scope_key(group_placement)
    with pytest.raises(ValidationError):
        ready_owner_scope_key(
            _make_task_record(group_name=_GROUP, placement=group_placement),
            group_name=GroupName("other"),
        )


def test_deterministic_16_shards() -> None:
    obs_idx = observation_shard_index(_TASK_A)
    dep_idx = dependency_shard_index(_TASK_A)
    assert 0 <= obs_idx < 16
    assert 0 <= dep_idx < 16
    assert obs_idx == stable_shard_index(_TASK_A.value, 16)
    assert dep_idx == stable_shard_index(_TASK_A.value, 16)
    assert observation_shard_scope_key(_TASK_A) == ScopeKey(f"obs:{obs_idx:02x}")
    assert dependency_shard_scope_key(_TASK_A) == ScopeKey(f"dep:{dep_idx:02x}")
    assert observation_shard_scope_key(_TASK_A.value) == observation_shard_scope_key(_TASK_A)
    assert dependency_shard_scope_key(_TASK_B.value) == dependency_shard_scope_key(_TASK_B)


def test_lexical_path_and_attempt_log_validation() -> None:
    assert lexical_absolute_path("//nonexistent/a/../b/.") == Path("/nonexistent/b")
    with pytest.raises(ValidationError):
        lexical_absolute_path("")
    with pytest.raises(ValidationError):
        lexical_absolute_path("/bad\x00path")

    root = Path("/nonexistent-qexp-log-unit/.qexp")
    expected = root / "logs" / _TASK_A.value / f"{_ATTEMPT_A1.value}.log"
    assert validate_safe_attempt_log_path(root, _TASK_A, _ATTEMPT_A1) == expected
    assert validate_safe_attempt_log_path(root, _TASK_A.value, _ATTEMPT_A1.value) == expected

    with pytest.raises(ValidationError):
        validate_safe_attempt_log_path(root, _TASK_A, _ATTEMPT_B1)
    with pytest.raises(ValidationError):
        validate_safe_attempt_log_path(root, "../escape", _ATTEMPT_A1.value)
    with pytest.raises(ValidationError):
        validate_safe_attempt_log_path(root, _TASK_A, f"{_TASK_A.value}-attempt-0")


def test_format_models_and_schema_lock_rank() -> None:
    assert FORMAT_VERSION == 7
    assert issubclass(SharedSchemaLockRank, IntEnum)
    assert list(SharedSchemaLockRank.__members__) == ["SCHEMA"]
    assert SharedSchemaLockRank.SCHEMA == 10

    schema = ProjectSchema(
        name=SCHEMA_NAME,
        format=7,
        minimum_reader_format=7,
        created_at=_UTC_STR,
    )
    assert ProjectSchema.from_dict(schema.to_dict()) == schema

    for bad_format in (4, 5, 6, 8, True):
        with pytest.raises((FailClosedError, ValidationError)):
            ProjectSchema.from_dict({**schema.to_dict(), "format": bad_format})

    with pytest.raises(FailClosedError):
        ProjectSchema.from_dict({**schema.to_dict(), "extra": 1})
    with pytest.raises(FailClosedError):
        ProjectSchema.from_dict({**schema.to_dict(), "created_at": "2026-12-21T06:40:00"})

    identity = ProjectIdentity(
        format=7,
        project_id=ProjectId("0123456789abcdef"),
        canonical_shared_root="/nonexistent-qexp-unit/.qexp",
        created_at=_UTC_STR,
    )
    assert ProjectIdentity.from_dict(identity.to_dict()) == identity
    with pytest.raises(FailClosedError):
        ProjectIdentity.from_dict({**identity.to_dict(), "canonical_shared_root": "/a/../b"})


def test_shared_lock_ranks_and_lock_spec_sorting() -> None:
    assert isinstance(SHARED_LOCK_RANKS, MappingProxyType)
    assert SHARED_LOCK_RANKS == {
        "SCHEMA": 10,
        "IDEMPOTENCY": 20,
        "DEPENDENCY_GRAPH": 30,
        "GROUP": 40,
        "TASK": 50,
        "GATHER": 60,
        "RANK_AUTHORITY": 65,
        "REGISTRATIONS": 66,
        "MACHINE": 67,
        "PROJECT_CONFIG": 69,
        "OBLIGATIONS": 70,
        "PROGRESS_PROJECTION": 75,
        "SCOPE_ROOT": 80,
        "SCOPE_SHARD": 81,
        "PROJECTION_LEAF": 90,
    }
    with pytest.raises(TypeError):
        SHARED_LOCK_RANKS["EXTRA"] = 999  # type: ignore[index]

    layout = ProjectLayout(Path("/nonexistent-qexp-lock-unit/.qexp"))
    mgr = ProjectLockManager(layout)

    specs = [
        LockSpec(mgr.scope_key(ScopeKey("ready:group.aaa")), mode="exclusive"),
        LockSpec(mgr.scope_key(ScopeKey("obs:00")), mode="exclusive"),
        LockSpec(mgr.scope_key(ScopeKey("dep:00")), mode="exclusive"),
        LockSpec(mgr.scope_key(ScopeKey("ready:catalog")), mode="shared"),
        LockSpec(mgr.scope_key(ScopeKey("dep:graph")), mode="exclusive"),
        LockSpec(mgr.obligations_key(), mode="shared"),
        LockSpec(mgr.task_key(_TASK_B), mode="exclusive"),
        LockSpec(mgr.task_key(_TASK_A), mode="exclusive"),
        LockSpec(mgr.schema_key(), mode="shared"),
    ]
    ordered = sort_lock_specs(specs)
    assert [(s.key.rank, s.key.canonical_path) for s in ordered] == [
        (10, str(layout.schema_lock_file)),
        (50, str(layout.task_lock_file(_TASK_A))),
        (50, str(layout.task_lock_file(_TASK_B))),
        (70, str(layout.obligations_lock_file)),
        (80, str(layout.scope_lock_file(ScopeKey("dep:graph")))),
        (80, str(layout.scope_lock_file(ScopeKey("ready:catalog")))),
        (81, str(layout.scope_lock_file(ScopeKey("dep:00")))),
        (81, str(layout.scope_lock_file(ScopeKey("obs:00")))),
        (81, str(layout.scope_lock_file(ScopeKey("ready:group.aaa")))),
    ]
    # Shared defaults to create=False; exclusive defaults to create=True.
    assert ordered[0].effective_create is False
    assert ordered[1].effective_create is True
    assert ordered[3].effective_create is False

    # Cross-domain LockKey rejected.
    local_key = LockKey(domain="local", rank=10, path=Path("/tmp/scheduler.lock"))
    with pytest.raises(LockOrderViolationError, match="cross_domain_lock_forbidden"):
        LockSpec(local_key)

    # Duplicate path rejected.
    with pytest.raises(LockOrderViolationError, match="duplicate_lock_forbidden"):
        sort_lock_specs([LockSpec(mgr.task_key(_TASK_A)), LockSpec(mgr.task_key(_TASK_A))])

    # EX-only ranks reject shared mode (Rank 70 OBLIGATIONS allows SH).
    for ex_only_key in (
        mgr.idempotency_key(_DIGEST),
        mgr.dependency_graph_key(),
        mgr.group_key(_GROUP),
        mgr.task_key(_TASK_A),
        mgr.gather_key(_M1),
        mgr.rank_authority_key(),
        mgr.registrations_key(),
        mgr.progress_projection_key(_TASK_A),
    ):
        with pytest.raises(LockOrderViolationError, match="shared_mode_forbidden_for_rank"):
            LockSpec(ex_only_key, mode="shared")

    # RANK_AUTHORITY(65) leaf rule forbids combining with ranks 70..90.
    with pytest.raises(LockOrderViolationError, match="rank_authority_leaf_violation"):
        sort_lock_specs([LockSpec(mgr.rank_authority_key()), LockSpec(mgr.obligations_key())])
    with pytest.raises(LockOrderViolationError, match="rank_authority_leaf_violation"):
        sort_lock_specs([LockSpec(mgr.rank_authority_key()), LockSpec(mgr.scope_key(ScopeKey("ready:catalog")))])

    # Conflicting rank for identical path rejected.
    bad_rank_key = LockKey(domain="shared", rank=99, path=layout.task_lock_file(_TASK_A))
    with pytest.raises(LockOrderViolationError, match="inconsistent_rank_for_path"):
        sort_lock_specs([LockSpec(mgr.task_key(_TASK_A)), LockSpec(bad_rank_key)])
