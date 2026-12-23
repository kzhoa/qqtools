"""Unit tests for qexp_v2 project Stage P0 events, task naming, and task env."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.kernel import (
    Digest,
    GroupName,
    MachineName,
    OperationId,
    ProtocolBounds,
    ReasonRef,
    Revision,
    ScopeKey,
    TaskEnvSpec,
    TaskId,
    TxId,
    ValidationError,
)
from qqtools.plugins.qexp.project.events import (
    ACTIVITY_HINT_MAX_BYTES,
    NULL_PROJECTION_SINK,
    PROJECT_REASON_NAMESPACE,
    ActivityHint,
    DependencyGraphUpdatedEvent,
    DomainEvent,
    GatherSlotUpdatedEvent,
    GroupUpdatedEvent,
    NullProjectionSink,
    ProjectionSink,
    ProjectReasonCode,
    ScopeCatalogChangedEvent,
    SubmissionCommittedEvent,
    TaskCleanedEvent,
    TaskUpsertedEvent,
    project_reason,
    write_activity_hint_monotonic,
)
from qqtools.plugins.qexp.project.task_env import (
    INLINE_ENV_MAX_BYTES,
    RESERVED_ENV_KEYS,
    SENSITIVE_ENV_PATTERNS,
    NormalizedTaskEnv,
    is_reserved_env_key,
    is_sensitive_env_key,
    normalize_task_env_spec,
    validate_task_env,
)
from qqtools.plugins.qexp.project.task_naming import MAX_TASK_NAME_LENGTH, derive_task_name, normalize_task_name
from qqtools.plugins.qexp.storage import (
    DurableStore,
    MutationFence,
    MutationFenceError,
    ReadOnlyViolationError,
    canonical_json_digest,
    fenced_mutations,
    read_only_guard,
)

_TASK_A = TaskId("00000000000a")
_TASK_B = TaskId("00000000000b")
_DIGEST_A = Digest("a" * 64)
_GROUP = GroupName("exp-a")
_MACHINE = MachineName("gpu-01")
_OP = OperationId("sub_001")
_TX_1 = TxId("tx_001")
_TX_2 = TxId("tx_002")
_SCOPE_GROUP = ScopeKey("ready:group.exp-a")
_SCOPE_DEP = ScopeKey("dep:0a")


@dataclass(frozen=True, slots=True)
class _FrozenSnapshot:
    task_id: TaskId


@dataclass(frozen=True, slots=True)
class _FrozenSnapshotWithMutableField:
    items: list[int]


@dataclass(frozen=True, slots=True)
class _FrozenSnapshotWithProxy:
    meta: MappingProxyType[str, object]


@dataclass
class _MutableSnapshot:
    task_id: TaskId


def _make_all_events() -> tuple[DomainEvent, ...]:
    return (
        TaskUpsertedEvent(
            task_id=_TASK_A,
            task_rev=Revision(1),
            tx_id=_TX_1,
            previous_ready_owner=None,
            current_ready_owner=_SCOPE_GROUP,
            entered_terminal=False,
            snapshot=_FrozenSnapshot(task_id=_TASK_A),
        ),
        TaskCleanedEvent(
            task_id=_TASK_A,
            final_task_rev=Revision(5),
            tx_id=_TX_1,
            previous_ready_owner=_SCOPE_GROUP,
        ),
        GroupUpdatedEvent(
            group_name=_GROUP,
            group_rev=Revision(2),
            group_epoch_digest=_DIGEST_A,
            tx_id=_TX_1,
        ),
        DependencyGraphUpdatedEvent(
            graph_rev=Revision(3),
            tx_id=_TX_1,
            affected_task_ids=(_TASK_A, _TASK_B),
            affected_dep_shards=(_SCOPE_DEP,),
        ),
        GatherSlotUpdatedEvent(
            machine_name=_MACHINE,
            gather_rev=Revision(4),
            tx_id=_TX_1,
            phase="ARMING",
            affected_task_ids=(_TASK_A,),
        ),
        SubmissionCommittedEvent(
            operation_id=_OP,
            group_name=_GROUP,
            task_ids=(_TASK_A, _TASK_B),
            tx_id=_TX_1,
        ),
        ScopeCatalogChangedEvent(
            catalog_rev=Revision(6),
            owner_keys_digest=_DIGEST_A,
            tx_id=_TX_1,
        ),
    )


def test_project_reason_codes_namespace_and_validation() -> None:
    assert PROJECT_REASON_NAMESPACE == "project"
    for code in ProjectReasonCode:
        ref = project_reason(code)
        assert isinstance(ref, ReasonRef)
        assert ref.namespace == "project"
        assert ref.code == code.value
        assert ref == code.to_reason_ref()
        assert ref.qualified == f"project:{code.value}"

    with pytest.raises(ValidationError):
        project_reason("cas_conflict")  # type: ignore[arg-type]


def test_domain_events_are_immutable_and_validated() -> None:
    events = _make_all_events()
    assert len(events) == 7

    with pytest.raises(FrozenInstanceError):
        events[0].entered_terminal = True  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        events[1].final_task_rev = Revision(9)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        events[2].group_rev = Revision(9)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        events[3].graph_rev = Revision(9)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        events[4].phase = "ACTIVE"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        events[5].group_name = None  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        events[6].catalog_rev = Revision(9)  # type: ignore[misc]

    # Invalid gather phase rejected
    with pytest.raises(ValidationError):
        GatherSlotUpdatedEvent(
            machine_name=_MACHINE,
            gather_rev=Revision(1),
            tx_id=_TX_1,
            phase="INVALID",  # type: ignore[arg-type]
            affected_task_ids=(),
        )

    # Non-dep ScopeKey rejected in affected_dep_shards
    with pytest.raises(ValidationError):
        DependencyGraphUpdatedEvent(
            graph_rev=Revision(1),
            tx_id=_TX_1,
            affected_task_ids=(),
            affected_dep_shards=(_SCOPE_GROUP,),
        )

    # Mutable / non-frozen snapshots rejected (frozen dataclass or immutable MappingProxyType required)
    for bad_snapshot in (
        None,
        SimpleNamespace(task_id=_TASK_A),
        {"task_id": _TASK_A.value},
        _MutableSnapshot(task_id=_TASK_A),
        _FrozenSnapshotWithMutableField(items=[2]),
        _FrozenSnapshotWithProxy(meta=MappingProxyType({"x": [1, 2]})),
        MappingProxyType({"nested": [1, 2]}),
        MappingProxyType({"nested": {"a": 1}}),
    ):
        with pytest.raises(ValidationError):
            TaskUpsertedEvent(
                task_id=_TASK_A,
                task_rev=Revision(1),
                tx_id=_TX_1,
                previous_ready_owner=None,
                current_ready_owner=None,
                entered_terminal=False,
                snapshot=bad_snapshot,
            )

    # Frozen dataclass with MappingProxyType field is defensively cloned against backing-dict mutation.
    dc_backing = {"x": 1}
    ev_dc_proxy = TaskUpsertedEvent(
        task_id=_TASK_A,
        task_rev=Revision(1),
        tx_id=_TX_1,
        previous_ready_owner=None,
        current_ready_owner=None,
        entered_terminal=False,
        snapshot=_FrozenSnapshotWithProxy(meta=MappingProxyType(dc_backing)),
    )
    dc_backing["x"] = 99
    assert ev_dc_proxy.snapshot.meta["x"] == 1

    # Deeply immutable MappingProxyType snapshot is defensively cloned against backing-dict mutation
    inner_backing = {"k": "v"}
    outer_backing: dict[str, object] = {
        "task_id": _TASK_A.value,
        "tags": ("a", "b"),
        "nested": MappingProxyType(inner_backing),
    }
    ev_proxy = TaskUpsertedEvent(
        task_id=_TASK_A,
        task_rev=Revision(1),
        tx_id=_TX_1,
        previous_ready_owner=None,
        current_ready_owner=None,
        entered_terminal=False,
        snapshot=MappingProxyType(outer_backing),
    )
    outer_backing["task_id"] = "mutated"
    outer_backing["extra"] = 123
    inner_backing["k"] = "mutated"
    assert ev_proxy.snapshot["task_id"] == _TASK_A.value
    assert "extra" not in ev_proxy.snapshot
    assert ev_proxy.snapshot["tags"] == ("a", "b")
    assert ev_proxy.snapshot["nested"]["k"] == "v"

    # Non-bool entered_terminal rejected
    with pytest.raises(ValidationError):
        TaskUpsertedEvent(
            task_id=_TASK_A,
            task_rev=Revision(1),
            tx_id=_TX_1,
            previous_ready_owner=None,
            current_ready_owner=None,
            entered_terminal=1,  # type: ignore[arg-type]
            snapshot=_FrozenSnapshot(task_id=_TASK_A),
        )


def test_projection_sink_protocol_and_null_sink() -> None:
    assert isinstance(NULL_PROJECTION_SINK, NullProjectionSink)
    assert isinstance(NULL_PROJECTION_SINK, ProjectionSink)
    assert hasattr(ProjectionSink, "on_committed_events")
    assert not hasattr(ProjectionSink, "on_truth_committed")

    events = _make_all_events()
    assert NULL_PROJECTION_SINK.on_committed_events(events) is None


def test_activity_hint_monotonic_write_and_recovery(tmp_path: Path) -> None:
    store = DurableStore()
    t1 = datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 21, 6, 0, 5, tzinfo=timezone.utc)
    t0 = datetime(2026, 12, 21, 5, 59, 0, tzinfo=timezone.utc)

    events = _make_all_events()
    h1 = write_activity_hint_monotonic(
        tmp_path,
        storage=store,
        tx_id=_TX_1,
        updated_at=t1,
        domain_events=events,
    )
    assert isinstance(h1, ActivityHint)
    assert h1.hint_seq == 1
    assert h1.tx_id == _TX_1
    assert h1.event_count == 7
    hint_path = tmp_path / "hints" / "activity.json"
    assert hint_path.exists()
    assert hint_path.stat().st_size <= ACTIVITY_HINT_MAX_BYTES

    # Older timestamp does not regress hint
    h_stale = write_activity_hint_monotonic(
        tmp_path,
        storage=store,
        tx_id=_TX_2,
        updated_at=t0,
        domain_events=events[:1],
    )
    assert h_stale == h1

    # Same timestamp + same tx_id is idempotent
    h_dup = write_activity_hint_monotonic(
        tmp_path,
        storage=store,
        tx_id=_TX_1,
        updated_at=t1,
        domain_events=events[:1],
    )
    assert h_dup == h1

    # Same timestamp + smaller tx_id does not regress
    h_tie_older = write_activity_hint_monotonic(
        tmp_path,
        storage=store,
        tx_id=TxId("tx_000"),
        updated_at=t1,
        domain_events=events[:1],
    )
    assert h_tie_older == h1

    # Newer timestamp advances monotonically
    h2 = write_activity_hint_monotonic(
        tmp_path,
        storage=store,
        tx_id=_TX_2,
        updated_at=t2,
        domain_events=events[:2],
    )
    assert h2 is not None
    assert h2.hint_seq == 2
    assert h2.tx_id == _TX_2
    assert h2.event_count == 2

    # Corrupt file is self-healed on next write
    hint_path.write_bytes(b"{corrupt")
    h3 = write_activity_hint_monotonic(
        tmp_path,
        storage=store,
        tx_id=_TX_2,
        updated_at=t2,
        domain_events=events[:1],
    )
    assert h3 is not None
    assert h3.hint_seq == 1

    # Advisory write failure (OSError) is swallowed and returns None
    with patch.object(store, "atomic_replace_advisory", side_effect=OSError("disk full")):
        h_err = write_activity_hint_monotonic(
            tmp_path,
            storage=store,
            tx_id=TxId("tx_003"),
            updated_at=datetime(2026, 12, 21, 7, 0, 0, tzinfo=timezone.utc),
            domain_events=events[:1],
        )
        assert h_err is None

    # Active read_only_guard propagates rather than masking violation
    with read_only_guard("test"), pytest.raises(ReadOnlyViolationError):
        write_activity_hint_monotonic(
            tmp_path,
            storage=store,
            tx_id=TxId("tx_004"),
            updated_at=datetime(2026, 12, 21, 8, 0, 0, tzinfo=timezone.utc),
            domain_events=events[:1],
        )


def test_activity_hint_propagates_external_mutation_fence(tmp_path: Path) -> None:
    store = DurableStore()
    events = _make_all_events()[:1]
    hint_path = tmp_path / "hints" / "activity.json"

    def _boom() -> None:
        raise MutationFenceError("external_fence")

    with (
        fenced_mutations(MutationFence(hint_path.parent, _boom)),
        pytest.raises(MutationFenceError, match="external_fence"),
    ):
        write_activity_hint_monotonic(
            tmp_path,
            storage=store,
            tx_id=TxId("tx_after"),
            updated_at=datetime(2026, 12, 21, 7, 0, 0, tzinfo=timezone.utc),
            domain_events=events,
        )


def test_activity_hint_bounds_large_event_batches(tmp_path: Path) -> None:
    store = DurableStore()
    many_events = tuple(
        GroupUpdatedEvent(
            group_name=GroupName(f"group-{idx:03d}-long-descriptive-name-for-testing"),
            group_rev=Revision(idx),
            group_epoch_digest=_DIGEST_A,
            tx_id=_TX_1,
        )
        for idx in range(200)
    )
    hint = write_activity_hint_monotonic(
        tmp_path,
        storage=store,
        tx_id=_TX_1,
        updated_at="2026-12-21T06:40:00Z",
        domain_events=many_events,
    )
    assert hint is not None
    assert hint.truncated is True
    assert hint.event_count == 200
    assert (tmp_path / "hints" / "activity.json").stat().st_size <= ACTIVITY_HINT_MAX_BYTES


def test_task_naming_normalize_and_derive() -> None:
    assert normalize_task_name("  train / resnet50  ") == "train-resnet50"
    long_name = "a" * 120
    assert len(normalize_task_name(long_name)) == MAX_TASK_NAME_LENGTH
    assert normalize_task_name("..my.task--") == "my.task"

    with pytest.raises(ValidationError):
        normalize_task_name("")
    with pytest.raises(ValidationError):
        normalize_task_name("...")
    with pytest.raises(ValidationError):
        normalize_task_name("---")
    with pytest.raises(ValidationError):
        normalize_task_name(123)  # type: ignore[arg-type]

    assert derive_task_name(["python", "train.py"], explicit_name="custom/run") == "custom-run"
    assert derive_task_name(["python", "scripts/train.py", "--config", "configs/resnet50/config.yaml"]) == (
        "train-resnet50"
    )
    assert derive_task_name(["env", "FOO=1", "uv", "run", "python3", "-m", "pkg.runner"]) == "runner"
    assert derive_task_name(["torchrun", "--nproc_per_node=4", "train.py"]) == "train"
    assert derive_task_name(["python", "-c", "print(1)"]) == "python_inline"
    assert derive_task_name(["bash", "-lc", "echo hi"]) == "shell_inline"
    assert derive_task_name([], fallback_prefix="custom_fb") == "custom_fb"
    assert derive_task_name(None) == "task"

    with pytest.raises(ValidationError):
        derive_task_name("python train.py")  # type: ignore[arg-type]


def test_task_env_validation_guards_and_blob_overflow() -> None:
    assert "CUDA_VISIBLE_DEVICES" in RESERVED_ENV_KEYS
    assert "NVIDIA_VISIBLE_DEVICES" in RESERVED_ENV_KEYS
    assert len(SENSITIVE_ENV_PATTERNS) >= 3
    assert INLINE_ENV_MAX_BYTES == 2048

    assert is_reserved_env_key("CUDA_VISIBLE_DEVICES") is True
    assert is_reserved_env_key("NVIDIA_VISIBLE_DEVICES") is True
    assert is_reserved_env_key("QEXP_RUN_ID") is True
    assert is_reserved_env_key("OMP_NUM_THREADS") is False

    from qqtools.plugins.qexp.execution import env as execution_env
    from qqtools.plugins.qexp.kernel import is_reserved_env_key as kernel_is_reserved_env_key
    from qqtools.plugins.qexp.kernel import is_valid_env_key as kernel_is_valid_env_key

    assert is_reserved_env_key is kernel_is_reserved_env_key
    assert execution_env.is_reserved_env_key is kernel_is_reserved_env_key
    assert kernel_is_valid_env_key("OMP_NUM_THREADS") is True
    assert kernel_is_valid_env_key("1BAD") is False
    assert kernel_is_valid_env_key(123) is False

    assert is_sensitive_env_key("AWS_SECRET_ACCESS_KEY") is True
    assert is_sensitive_env_key("HF_TOKEN") is True
    assert is_sensitive_env_key("MY_SERVICE_API_KEY") is True
    assert is_sensitive_env_key("my_password") is True
    for standalone in ("TOKEN", "PASSWORD", "API_KEY", "SECRET", "PASSWD", "PRIVATE_KEY", "CREDENTIAL", "AUTH"):
        assert is_sensitive_env_key(standalone) is True
        assert is_sensitive_env_key(standalone.lower()) is True
    assert is_sensitive_env_key("OMP_NUM_THREADS") is False
    assert is_sensitive_env_key("PATH") is False
    assert is_sensitive_env_key("TOKENIZERS_PARALLELISM") is False
    assert is_sensitive_env_key("AUTHOR") is False

    validated = validate_task_env({"Z_VAR": "1", "A_VAR": "2", "TOKENIZERS_PARALLELISM": "false"})
    assert list(validated.keys()) == ["A_VAR", "TOKENIZERS_PARALLELISM", "Z_VAR"]
    assert validate_task_env(None) == {}

    # Reject reserved keys
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "QEXP_INTERNAL"):
        with pytest.raises(ValidationError) as exc_info:
            validate_task_env({key: "val"})
        assert exc_info.value.code == "reserved_env_key"

    # Reject standalone and prefixed/suffixed sensitive keys without leaking secret values
    secret_val = "super-secret-value-xyz"
    for key in (
        "AWS_ACCESS_KEY_ID",
        "OPENAI_API_KEY",
        "CUSTOM_TOKEN",
        "DB_PASSWORD",
        "TOKEN",
        "PASSWORD",
        "API_KEY",
        "SECRET",
        "PASSWD",
        "PRIVATE_KEY",
        "CREDENTIAL",
        "AUTH",
    ):
        with pytest.raises(ValidationError) as exc_info:
            validate_task_env({key: secret_val})
        assert exc_info.value.code == "sensitive_env_key"
        assert secret_val not in str(exc_info.value)

    # Reject invalid key / value / count
    with pytest.raises(ValidationError):
        validate_task_env({"1BAD": "x"})
    with pytest.raises(ValidationError):
        validate_task_env({"GOOD": "bad\x00val"})
    with pytest.raises(ValidationError):
        validate_task_env({"GOOD": 123})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        validate_task_env({f"K_{i}": "v" for i in range(ProtocolBounds.MAX_ENV_KEYS + 1)})

    # Inline small env
    small = normalize_task_env_spec({"OMP_NUM_THREADS": "4", "FOO": "bar"}, inherit_mode="local")
    assert isinstance(small, NormalizedTaskEnv)
    assert isinstance(small.spec, TaskEnvSpec)
    assert isinstance(small.digest, Digest)
    assert small.spec.inherit_mode == "local"
    assert small.requires_blob is False
    expected_digest = canonical_json_digest(
        {"inherit_mode": "local", "explicit_env": {"FOO": "bar", "OMP_NUM_THREADS": "4"}}
    )
    assert small.digest.value == expected_digest

    # Re-normalizing a TaskEnvSpec yields identical digest
    assert normalize_task_env_spec(small.spec).digest == small.digest

    # Large env crosses INLINE_ENV_MAX_BYTES and flags blob overflow
    large = normalize_task_env_spec({"BIG_VAR": "x" * (INLINE_ENV_MAX_BYTES + 16)})
    assert large.encoded_bytes > INLINE_ENV_MAX_BYTES
    assert large.requires_blob is True


def test_curated_env_capture_parity_redaction_and_backward_decode() -> None:
    from qqtools.plugins.qexp.execution import env as exec_env
    from qqtools.plugins.qexp.kernel import RuntimeId
    from qqtools.plugins.qexp.project.task_env import (
        PORTABLE_ENV_KEYS,
        TASK_ENV_CURATED_KEYS,
        TOOLCHAIN_ENV_KEYS,
        TaskEnvCapture,
        capture_submission_env,
        decode_task_env_record,
        encode_task_env_payload,
    )

    assert TOOLCHAIN_ENV_KEYS == exec_env.TOOLCHAIN_ENV_KEYS
    assert PORTABLE_ENV_KEYS == exec_env.PORTABLE_ENV_KEYS
    assert TASK_ENV_CURATED_KEYS == exec_env.TASK_ENV_CURATED_KEYS
    assert len(TOOLCHAIN_ENV_KEYS) == 8
    assert len(PORTABLE_ENV_KEYS) == 7

    rid = RuntimeId("1" * 64)
    raw_shell = {
        "PATH": "/opt/conda/bin:/usr/bin",
        "CONDA_DEFAULT_ENV": "train-env",
        "HF_ENDPOINT": "https://mirror.example",
        "WANDB_MODE": "offline",
        "UNRELATED_USER_VAR": "should-not-capture",
        "AWS_SECRET_ACCESS_KEY": "secret-aws-value",
        "HF_TOKEN": "hf_secret_token",
        "OPENAI_API_KEY": "sk-secret",
        "DB_PASSWORD": "db-password",
    }

    # inherit_mode="none" produces empty capture.
    none_cap = capture_submission_env(raw_shell, submitting_runtime_id=rid, inherit_mode="none")
    assert none_cap.is_empty is True
    assert none_cap.submitting_runtime_id is None
    assert dict(none_cap.captured_present) == {}
    assert none_cap.captured_unset == ()

    # inherit_mode="auto" / "local" captures ONLY the 15 curated keys (zero sensitive leakage).
    cap = capture_submission_env(raw_shell, submitting_runtime_id=rid, inherit_mode="auto")
    assert cap.is_empty is False
    assert cap.submitting_runtime_id == rid
    assert dict(cap.captured_present) == {
        "CONDA_DEFAULT_ENV": "train-env",
        "HF_ENDPOINT": "https://mirror.example",
        "PATH": "/opt/conda/bin:/usr/bin",
        "WANDB_MODE": "offline",
    }
    assert set(cap.captured_present) | set(cap.captured_unset) == TASK_ENV_CURATED_KEYS
    assert set(cap.captured_present).isdisjoint(cap.captured_unset)
    assert list(cap.captured_unset) == sorted(cap.captured_unset)

    # Round-trip encode/decode preserves capture and digest.
    norm = normalize_task_env_spec({"EXPLICIT": "1"}, inherit_mode="auto", capture=cap)
    encoded = encode_task_env_payload(norm)
    assert encoded["submitting_runtime_id"] == rid.value
    decoded = decode_task_env_record(encoded)
    assert decoded.spec == norm.spec
    assert decoded.capture == cap
    assert decoded.env_digest == norm.digest

    # inherit_mode="none" strips capture even when passed explicitly to normalize_task_env_spec.
    norm_none = normalize_task_env_spec({"EXPLICIT": "1"}, inherit_mode="none", capture=cap)
    assert norm_none.capture.is_empty is True
    encoded_none = encode_task_env_payload(norm_none)
    assert "captured_present" not in encoded_none
    assert "captured_unset" not in encoded_none
    assert "submitting_runtime_id" not in encoded_none

    # Backward-read tolerance: older pre-capture Format-7 payloads decode with empty capture.
    legacy_3key = decode_task_env_record(
        {
            "inherit_mode": "auto",
            "explicit_env": {"FOO": "bar"},
            "env_digest": canonical_json_digest({"inherit_mode": "auto", "explicit_env": {"FOO": "bar"}}),
        }
    )
    assert legacy_3key.spec == TaskEnvSpec(inherit_mode="auto", explicit_env={"FOO": "bar"})
    assert legacy_3key.capture.is_empty is True

    legacy_raw = decode_task_env_record({"FOO": "bar"})
    assert legacy_raw.spec == TaskEnvSpec(inherit_mode="auto", explicit_env={"FOO": "bar"})
    assert legacy_raw.capture.is_empty is True

    # Malformed curated values fail closed without leaking the value.
    secret_bad = "bad-secret-payload\x00tail"
    with pytest.raises(ValidationError) as bad_val_exc:
        capture_submission_env({"PATH": secret_bad}, submitting_runtime_id=rid)
    assert secret_bad not in str(bad_val_exc.value)

    with pytest.raises(ValidationError):
        capture_submission_env({"PATH": "x" * (ProtocolBounds.MAX_ENV_VALUE_BYTES + 1)}, submitting_runtime_id=rid)

    # Malformed persisted capture fields fail closed on decode.
    for bad_payload in (
        {"inherit_mode": "auto", "explicit_env": {}, "unknown_key": 1},
        {"inherit_mode": "auto", "explicit_env": {}, "captured_present": {"HF_TOKEN": "leak"}},
        {"inherit_mode": "auto", "explicit_env": {}, "captured_unset": ["HF_TOKEN"]},
        {"inherit_mode": "auto", "explicit_env": {}, "captured_unset": ["WANDB_MODE", "PATH"]},
        {"inherit_mode": "auto", "explicit_env": {}, "captured_present": {"PATH": "/bin"}, "captured_unset": ["PATH"]},
        {"inherit_mode": "auto", "explicit_env": {}, "submitting_runtime_id": "not-a-runtime-id"},
    ):
        with pytest.raises(ValidationError):
            decode_task_env_record(bad_payload)

    assert TaskEnvCapture().is_empty is True


def test_decode_task_env_record_verifies_persisted_env_digest_fail_closed() -> None:
    from qqtools.plugins.qexp.kernel import RuntimeId
    from qqtools.plugins.qexp.project.task_env import (
        capture_submission_env,
        decode_task_env_record,
        encode_task_env_payload,
    )

    rid = RuntimeId("2" * 64)
    cap = capture_submission_env({"PATH": "/opt/bin", "WANDB_MODE": "offline"}, submitting_runtime_id=rid)
    norm = normalize_task_env_spec({"FOO": "bar"}, inherit_mode="auto", capture=cap)
    encoded = encode_task_env_payload(norm)

    # Valid digest decodes cleanly.
    decoded = decode_task_env_record(encoded)
    assert decoded.env_digest == norm.digest

    # Tampered env_digest on a valid capture payload fails closed.
    tampered_digest = dict(encoded)
    tampered_digest["env_digest"] = "0" * 64
    with pytest.raises(ValidationError) as exc_info:
        decode_task_env_record(tampered_digest)
    assert exc_info.value.code == "task_env_digest_mismatch"

    # Tampered captured_present with original env_digest fails closed.
    tampered_capture = dict(encoded)
    tampered_capture["captured_present"] = {**encoded["captured_present"], "WANDB_MODE": "online"}
    with pytest.raises(ValidationError) as exc_cap:
        decode_task_env_record(tampered_capture)
    assert exc_cap.value.code == "task_env_digest_mismatch"

    # Tampered explicit_env on pre-capture 3-key payload fails closed.
    legacy_tampered = {
        "inherit_mode": "auto",
        "explicit_env": {"FOO": "tampered"},
        "env_digest": canonical_json_digest({"inherit_mode": "auto", "explicit_env": {"FOO": "bar"}}),
    }
    with pytest.raises(ValidationError) as exc_legacy:
        decode_task_env_record(legacy_tampered)
    assert exc_legacy.value.code == "task_env_digest_mismatch"

    # Explicit null env_digest fails closed.
    null_digest = dict(encoded)
    null_digest["env_digest"] = None
    with pytest.raises(ValidationError):
        decode_task_env_record(null_digest)

    # Historical payloads omitting env_digest entirely remain tolerated.
    no_digest = {k: v for k, v in encoded.items() if k != "env_digest"}
    decoded_no_digest = decode_task_env_record(no_digest)
    assert decoded_no_digest.env_digest is None
    assert decoded_no_digest.spec == norm.spec
    assert decoded_no_digest.capture == cap
