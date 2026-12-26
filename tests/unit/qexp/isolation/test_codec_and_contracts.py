"""Pure unit tests for ``qexp_v2.isolation.{codec, contracts, __init__}``."""

from __future__ import annotations

import ast
import errno
import math
import struct
import time
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, Union

import pytest

from qqtools.plugins.qexp import isolation
from qqtools.plugins.qexp.isolation import (
    DRAIN_CONVERGENCE_OBLIGATIONS,
    FRAME_FLAG_RESPONSE,
    FRAME_FLAG_WORKER_RETIRING,
    FRAME_HEADER_FORMAT,
    FRAME_HEADER_SIZE,
    FRAME_MAGIC,
    ISOLATION_REASON_NAMESPACE,
    MAX_FRAME_BYTES,
    OPERATION_CONTRACTS,
    PROTOCOL_VERSION,
    AdvanceObligationStepRequestPayload,
    AdvanceObligationStepResponsePayload,
    AuthorizeLaunchRequestPayload,
    AuthorizeLaunchResponsePayload,
    BindingKey,
    BindingPolicy,
    CodecConstraintError,
    CodecDepthError,
    CodecDuplicateKeyError,
    CodecSchemaError,
    CodecSizeError,
    CodecTypeError,
    CodecValueError,
    CommitClaimRequestPayload,
    CommitClaimResponsePayload,
    CommitTerminalAttemptRequestPayload,
    CommitTerminalAttemptResponsePayload,
    CommitTerminationSignalRequestPayload,
    CommitTerminationSignalResponsePayload,
    ContractViolationError,
    EffectModel,
    FrameProtocolError,
    FrameReader,
    FrameTruncatedError,
    FrameWriter,
    IntRange,
    IsolationReasonCode,
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    MappingRule,
    ObserveCandidatesRequestPayload,
    ObserveCandidatesResponsePayload,
    ObservedTaskState,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishMachineSnapshotResponsePayload,
    PublishProgressRequestPayload,
    PublishProgressResponsePayload,
    ReconcileTxRequestPayload,
    ReconcileTxResponsePayload,
    RequestEnvelope,
    ResponseEnvelope,
    SchemaCodec,
    SchemaDefinitionError,
    StrRule,
    SyncRunningAttemptRequestPayload,
    SyncRunningAttemptResponsePayload,
    TupleRule,
    ValidateAndRenewRegistrationRequestPayload,
    ValidateAndRenewRegistrationResponsePayload,
    validate_port_request,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    BootId,
    ConsumeLaunchStatus,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Generation,
    HostId,
    Incarnation,
    InstanceId,
    LaunchId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProgressScope,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    ValidationError,
    WaitScope,
    effective_capabilities,
)
from qqtools.plugins.qexp.storage.codec import StrictJsonCodec, canonical_json_digest
from qqtools.plugins.qexp.storage.errors import StrictJsonError

# ---------------------------------------------------------------------------
# Sample Fixtures & Module-Scope Helper Schemas
# ---------------------------------------------------------------------------

_RUNTIME_ID = RuntimeId("a" * 64)
_DIGEST_1 = Digest("1" * 64)
_DIGEST_2 = Digest("2" * 64)
_INSTANCE_ID = InstanceId("b" * 32)
_PROJECT_ID = ProjectId("proj-alpha")
_BINDING_GEN = Incarnation("bind-gen-0001")
_BINDING_KEY = BindingKey(runtime_id=_RUNTIME_ID, project_id=_PROJECT_ID, binding_gen=_BINDING_GEN)
_MACHINE = MachineName("node-01")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_ACQ_ID = AcquisitionId("acq-0001")
_OP_ID = OperationId("op-0001")
_TX_ID = TxId("tx-0001")
_REQ_ID = RequestId("req-0001")
_LAUNCH_ID = LaunchId("launch-0001")
_BOOT_ID = BootId("12345678-1234-4123-8123-123456789abc")
_HOST_ID = HostId("host-0001")
_PROC_ID = ProcessIdentity(
    host_id=_HOST_ID,
    boot_id=_BOOT_ID,
    pid_ns=4026531836,
    wrapper_pid=100,
    wrapper_start_ticks=200,
    process_group_id=101,
    process_group_start_ticks=201,
)
_REASON = ReasonRef(namespace="isolation", code="capability_denied")


class _Priority(IntEnum):
    LOW = 1
    HIGH = 2


@dataclass(frozen=True, slots=True)
class _ScalarRecord:
    flag: bool
    count: Annotated[int, IntRange(min_value=-10, max_value=100)]
    ratio: float
    label: Annotated[str, StrRule(min_len=1, max_len=16, pattern=r"[a-z0-9_-]+")]
    priority: _Priority
    items: Annotated[tuple[int, ...], TupleRule(min_len=0, max_len=4)]
    pair: tuple[str, int]
    meta: Annotated[Mapping[str, int], MappingRule(min_len=0, max_len=4, key_rule=StrRule(min_len=1, max_len=8))]
    optional_note: str | None = None


@dataclass(frozen=True, slots=True)
class _NestedNode:
    child: _NestedNode | None


@dataclass(frozen=True, slots=True)
class _AnyField:
    value: Any


@dataclass(frozen=True, slots=True)
class _ObjectField:
    value: object


@dataclass(frozen=True, slots=True)
class _ListField:
    values: list[int]


@dataclass(frozen=True, slots=True)
class _DictField:
    values: dict[str, int]


@dataclass(frozen=True, slots=True)
class _SetField:
    values: set[str]


@dataclass(frozen=True, slots=True)
class _BareTupleField:
    values: tuple


@dataclass(frozen=True, slots=True)
class _IntKeyMapField:
    values: Mapping[int, str]


@dataclass(slots=True)
class _MutableDataclass:
    x: int


@dataclass(frozen=True, slots=True)
class _UnionIntStr:
    value: int | str


@dataclass(frozen=True, slots=True)
class _UnionOverlapKernel:
    value: Revision | Epoch


@dataclass(frozen=True, slots=True)
class _UnionStrDigest:
    value: str | Digest


@dataclass(frozen=True, slots=True)
class _UnionIntFloat:
    value: int | float


@dataclass(frozen=True, slots=True)
class _UnionBoolInt:
    value: bool | int


@dataclass(frozen=True, slots=True)
class _BranchA:
    x: int


@dataclass(frozen=True, slots=True)
class _BranchB:
    y: str


@dataclass(frozen=True, slots=True)
class _UntaggedDcUnion:
    value: _BranchA | _BranchB


@dataclass(frozen=True, slots=True)
class _TaggedA:
    kind: Literal["a"]
    x: int


@dataclass(frozen=True, slots=True)
class _TaggedB:
    kind: Literal["b"]
    y: str


@dataclass(frozen=True, slots=True)
class _TaggedDcUnion:
    value: _TaggedA | _TaggedB


@dataclass(frozen=True, slots=True)
class _FloatRecord:
    x: float


@dataclass(frozen=True, slots=True)
class _IntRecord:
    x: int


@dataclass(frozen=True, slots=True)
class _StrRecord:
    x: str


@dataclass(frozen=True, slots=True)
class _CapsRecord:
    caps: PrincipalCapabilities


def _nested_json_bytes(depth: int) -> bytes:
    """Build valid JSON nested ``depth`` objects deep (outermost dict is depth 1)."""
    return (b'{"a":' * (depth - 1)) + b"{}" + (b"}" * (depth - 1))


def _make_request(
    kind: OperationKind,
    payload: Any,
    *,
    delegator: PrincipalKind = PrincipalKind.LIVE_AGENT,
    capabilities: PrincipalCapabilities | None = None,
    binding_enabled: bool = True,
) -> PortRequest[Any]:
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=delegator) if capabilities is None else capabilities
    return PortRequest(
        request_id=_REQ_ID,
        tx_id=_TX_ID,
        operation_kind=kind,
        binding_key=_BINDING_KEY,
        canonical_shared_root="/mnt/shared/.qexp",
        registry_revision=Revision(3),
        delegator_principal=delegator,  # type: ignore[arg-type]
        actor_capabilities=caps,
        binding_enabled=binding_enabled,
        source_revisions={"task": Revision(2), "digest": _DIGEST_1, "absent": None},
        payload=payload,
        deadline_mono=123.5,
    )


def _sample_request_payloads() -> dict[OperationKind, Any]:
    return {
        OperationKind.VALIDATE_AND_RENEW_REGISTRATION: ValidateAndRenewRegistrationRequestPayload(
            action="validate",
            machine_name=_MACHINE,
            expected_registration_gen=_BINDING_GEN,
            expected_revision=ExpectedRevision(Revision(1)),
        ),
        OperationKind.PUBLISH_MACHINE_SNAPSHOT: PublishMachineSnapshotRequestPayload(
            machine_name=_MACHINE,
            instance_id=_INSTANCE_ID,
            snapshot_seq=Revision(7),
            stop_snapshot=False,
            observed_at="2026-12-21T00:00:00Z",
            usable_gpu_count=4,
            free_gpu_count=2,
            usable_cpu_count=16,
            free_cpu_count=8,
            drain_active=False,
        ),
        OperationKind.OBSERVE_SCOPE_STATE: ObserveScopeStateRequestPayload(
            scope_kind="scope_fence",
            scope_keys=("ready:catalog", "obs:00"),
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            expected_vector_digest=_DIGEST_1,
            require_enabled_binding=False,
        ),
        OperationKind.OBSERVE_CANDIDATES: ObserveCandidatesRequestPayload(
            lane="gpu",
            admission_role="primary",
            round_id=_OP_ID,
            max_candidates=32,
            continuation_cursor="cur-1",
            expected_capacity_digest=_DIGEST_1,
        ),
        OperationKind.COMMIT_CLAIM: CommitClaimRequestPayload(
            task_id=_TASK_ID,
            acquisition_id=_ACQ_ID,
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(Revision(4)),
            claim_digest=_DIGEST_1,
            gpu_ids=(0, 1),
            cpu_count=4,
        ),
        OperationKind.AUTHORIZE_LAUNCH: AuthorizeLaunchRequestPayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            launch_id=_LAUNCH_ID,
            acquisition_id=_ACQ_ID,
            expected_task_rev=ExpectedRevision(Revision(5)),
            authorization_digest=_DIGEST_2,
        ),
        OperationKind.RECONCILE_TX: ReconcileTxRequestPayload(
            mode="execution_reconcile",
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            task_id=_TASK_ID,
            original_tx_id=_TX_ID,
            input_digest=_DIGEST_1,
            attempt_id=_ATTEMPT_ID,
            acquisition_id=_ACQ_ID,
            scope_key=None,
        ),
        OperationKind.SYNC_RUNNING_ATTEMPT: SyncRunningAttemptRequestPayload(
            sync_kind="renew_lease",
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            lease_expires_at="2026-12-21T00:05:00Z",
            process_identity=_PROC_ID,
            expected_task_rev=ExpectedRevision(Revision(6)),
        ),
        OperationKind.COMMIT_TERMINATION_SIGNAL: CommitTerminationSignalRequestPayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            signal_kind="sigterm",
            decision_id=_OP_ID,
            requested_at="2026-12-21T00:01:00Z",
            reason=_REASON,
        ),
        OperationKind.COMMIT_TERMINAL_ATTEMPT: CommitTerminalAttemptRequestPayload(
            mode="active_terminal",
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            transition_digest=_DIGEST_2,
            acquisition_id=_ACQ_ID,
            exit_code=0,
            terminal_status="succeeded",
            terminated_at="2026-12-21T00:02:00Z",
            expected_task_rev=ExpectedRevision(Revision(7)),
        ),
        OperationKind.ADVANCE_OBLIGATION_STEP: AdvanceObligationStepRequestPayload(
            obligation_id=_OP_ID,
            obligation_kind="terminal_cleanup",
            generation=Generation(1),
            phase="local_cleanup",
            expected_cursor="c0",
            expected_cursor_digest=_DIGEST_1,
            expected_progress_rev=Revision(2),
            draining_only=False,
            completed_local_cleanup_acks=(
                LocalCleanupAckEvidence(
                    proof_kind="cleanup_receipt",
                    receipt_id="rcpt-0001",
                    receipt_digest=_DIGEST_2,
                    cleaned_acquisition_ids=(_ACQ_ID,),
                    verified_attempt_ids=(_ATTEMPT_ID,),
                    completed_at="2026-12-21T00:03:00Z",
                ),
            ),
        ),
        OperationKind.PUBLISH_PROGRESS: PublishProgressRequestPayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            producer_context_id="prod-1",
            progress_seq=1_000_000_001,
            payload_json='{"step":10}',
            payload_digest=_DIGEST_1,
        ),
    }


def _sample_response_payloads() -> dict[OperationKind, Any]:
    return {
        OperationKind.VALIDATE_AND_RENEW_REGISTRATION: ValidateAndRenewRegistrationResponsePayload(
            action="validate",
            machine_name=_MACHINE,
            registration_gen=_BINDING_GEN,
            registration_revision=Revision(2),
            eligible=True,
            lease_expires_at="2026-12-21T01:00:00Z",
            reason=None,
        ),
        OperationKind.PUBLISH_MACHINE_SNAPSHOT: PublishMachineSnapshotResponsePayload(
            machine_name=_MACHINE,
            accepted_snapshot_seq=Revision(7),
            superseded=False,
            published_at="2026-12-21T00:00:01Z",
        ),
        OperationKind.OBSERVE_SCOPE_STATE: ObserveScopeStateResponsePayload(
            scope_kind="scope_fence",
            verdict=ProofVerdict.VERIFIED,
            scope_vector_digest=_DIGEST_2,
            has_demand=True,
            quiescent=False,
            continuation_cursor=None,
            summary_entries=MappingProxyType({"ready:catalog": "clean"}),
        ),
        OperationKind.OBSERVE_CANDIDATES: ObserveCandidatesResponsePayload(
            round_id=_OP_ID,
            verdict=ProofVerdict.VERIFIED,
            candidate_task_ids=(_TASK_ID,),
            continuation_cursor="cur-2",
            more=True,
            scope_vector_digest=_DIGEST_1,
        ),
        OperationKind.COMMIT_CLAIM: CommitClaimResponsePayload(
            task_id=_TASK_ID,
            acquisition_id=_ACQ_ID,
            decision=TxDecisionStatus.COMMITTED,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            task_rev=Revision(5),
            reason=None,
        ),
        OperationKind.AUTHORIZE_LAUNCH: AuthorizeLaunchResponsePayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            launch_id=_LAUNCH_ID,
            decision=TxDecisionStatus.COMMITTED,
            task_rev=Revision(6),
            consume_status=ConsumeLaunchStatus.FIRST_GRANTED,
            reason=None,
        ),
        OperationKind.RECONCILE_TX: ReconcileTxResponsePayload(
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            acquisition_id=_ACQ_ID,
            tx_id=_TX_ID,
            input_digest=_DIGEST_1,
            decision=TxDecisionStatus.SEALED_REJECTED,
            current_disposition="absent_sealed",
            reason=None,
        ),
        OperationKind.SYNC_RUNNING_ATTEMPT: SyncRunningAttemptResponsePayload(
            sync_kind="renew_lease",
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            accepted=True,
            lease_expires_at="2026-12-21T00:10:00Z",
            task_rev=Revision(6),
            reason=None,
        ),
        OperationKind.COMMIT_TERMINATION_SIGNAL: CommitTerminationSignalResponsePayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            decision_id=_OP_ID,
            decision=TxDecisionStatus.COMMITTED,
            task_rev=Revision(7),
            reason=None,
        ),
        OperationKind.COMMIT_TERMINAL_ATTEMPT: CommitTerminalAttemptResponsePayload(
            mode="active_terminal",
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            decision=TxDecisionStatus.COMMITTED,
            task_rev=Revision(8),
            release_due_acked=True,
            reason=None,
        ),
        OperationKind.ADVANCE_OBLIGATION_STEP: AdvanceObligationStepResponsePayload(
            obligation_id=_OP_ID,
            progress_scope=ProgressScope.LOCAL,
            wait_scope=WaitScope.LOCAL_BLOCKER,
            next_cursor="c1",
            more=True,
            idle_blocking=True,
            local_cleanup_intent=LocalCleanupIntent(
                obligation_id=_OP_ID,
                task_id=_TASK_ID,
                cleanup_revision=Revision(3),
                required_local_machine=_MACHINE,
                expected_attempt_ids=(_ATTEMPT_ID,),
                shared_proof_kind="tombstone",
                shared_proof_ref="tasks/tombstones/0123456789ab.json",
                shared_proof_digest=_DIGEST_2,
            ),
        ),
        OperationKind.PUBLISH_PROGRESS: PublishProgressResponsePayload(
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            accepted_progress_seq=1_000_000_001,
            superseded=False,
        ),
    }


# ---------------------------------------------------------------------------
# Fake Non-Blocking Socket for Deterministic FrameWriter Tests
# ---------------------------------------------------------------------------


class _FakeSocket:
    def __init__(self, script: list[int | BaseException]) -> None:
        self._script = list(script)
        self.sent = bytearray()

    def send(self, view: memoryview) -> int:
        if not self._script:
            data = view.tobytes()
            self.sent.extend(data)
            return len(data)
        action = self._script.pop(0)
        if isinstance(action, BaseException):
            raise action
        chunk = view[:action].tobytes()
        self.sent.extend(chunk)
        return len(chunk)


# ---------------------------------------------------------------------------
# Static Purity & Facade Checks
# ---------------------------------------------------------------------------


def test_isolation_exports_and_import_purity() -> None:
    assert all(not name.startswith("_") for name in isolation.__all__)
    iso_dir = Path(isolation.__file__).resolve().parent
    forbidden_roots = {"json", "hashlib", "fcntl", "threading", "asyncio", "subprocess", "multiprocessing"}
    forbidden_siblings = {"machine", "project", "projections", "execution", "agent", "app", "entry"}

    for rel_name in ("__init__.py", "codec.py", "contracts.py"):
        source = (iso_dir / rel_name).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden_roots, f"{rel_name}: forbidden import {alias.name}"
                    assert not alias.name.startswith("qqtools.plugins.qexp"), f"{rel_name}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module is not None:
                    root = node.module.split(".", 1)[0]
                    assert root not in forbidden_roots, f"{rel_name}: forbidden import {node.module}"
                    assert not node.module.startswith("qqtools.plugins.qexp"), f"{rel_name}: {node.module}"
                elif node.level == 2 and node.module is not None:
                    target = node.module.split(".", 1)[0]
                    assert target not in forbidden_siblings, f"{rel_name}: forbidden sibling import {node.module}"


# ---------------------------------------------------------------------------
# ST-07 Parity & SchemaCodec Tests
# ---------------------------------------------------------------------------


def test_schema_codec_st07_canonical_parity_with_strict_json_codec() -> None:
    codec = SchemaCodec()
    strict = StrictJsonCodec(max_depth=16)

    record = _ScalarRecord(
        flag=True,
        count=42,
        ratio=1.5,
        label="alpha_1-z",
        priority=_Priority.HIGH,
        items=(1, 2, 3),
        pair=("x", 7),
        meta=MappingProxyType({"k2": 2, "k1": 1}),
        optional_note=None,
    )
    plain = {
        "flag": True,
        "count": 42,
        "ratio": 1.5,
        "label": "alpha_1-z",
        "priority": 2,
        "items": [1, 2, 3],
        "pair": ["x", 7],
        "meta": {"k2": 2, "k1": 1},
        "optional_note": None,
    }
    encoded = codec.encode_bytes(_ScalarRecord, record, max_bytes=4096)
    expected = strict.encode_canonical_bytes(plain, max_bytes=4096, record_type="_ScalarRecord")
    assert encoded == expected
    assert codec.canonical_digest(_ScalarRecord, record, max_bytes=4096) == Digest(canonical_json_digest(plain))

    decoded = codec.decode_bytes(_ScalarRecord, encoded, max_bytes=4096)
    assert decoded == record
    assert isinstance(decoded.meta, MappingProxyType)
    with pytest.raises(TypeError):
        decoded.meta["k3"] = 3  # type: ignore[index]

    # Omitted optional field falls back to default None.
    omitted = dict(plain)
    del omitted["optional_note"]
    raw_omitted = strict.encode_canonical_bytes(omitted, max_bytes=4096)
    assert codec.decode_bytes(_ScalarRecord, raw_omitted, max_bytes=4096) == record

    # PrincipalCapabilities encodes as strict bitmask int.
    caps_rec = _CapsRecord(caps=PrincipalCapabilities.OBSERVE | PrincipalCapabilities.PUBLISH_EXECUTION_STATE)
    caps_raw = codec.encode_bytes(_CapsRecord, caps_rec, max_bytes=1024)
    assert codec.decode_bytes(_CapsRecord, caps_raw, max_bytes=1024) == caps_rec
    with pytest.raises(CodecTypeError):
        codec.decode_bytes(_CapsRecord, b'{"caps":true}', max_bytes=1024)
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_CapsRecord, b'{"caps":65536}', max_bytes=1024)


def test_schema_codec_rejects_duplicate_keys_non_finite_depth_size_and_utf8() -> None:
    codec = SchemaCodec()
    strict = StrictJsonCodec(max_depth=16)

    # Duplicate keys (top-level dataclass, top-level mapping, and nested mapping)
    with pytest.raises(CodecDuplicateKeyError):
        codec.decode_bytes(_IntRecord, b'{"x":1,"x":2}', max_bytes=1024)
    with pytest.raises(CodecDuplicateKeyError):
        codec.decode_bytes(Mapping[str, int], b'{"a":1,"a":2}', max_bytes=1024)  # type: ignore[arg-type]
    with pytest.raises(CodecDuplicateKeyError):
        codec.decode_bytes(
            Mapping[str, Mapping[str, int]],  # type: ignore[arg-type]
            b'{"outer":{"x":1,"x":2}}',
            max_bytes=1024,
        )

    # Non-finite floats on decode and encode
    for bad_json in (b'{"x":NaN}', b'{"x":Infinity}', b'{"x":-Infinity}'):
        with pytest.raises(CodecValueError):
            codec.decode_bytes(_FloatRecord, bad_json, max_bytes=1024)
    for bad_float in (math.nan, math.inf, -math.inf):
        with pytest.raises(CodecValueError):
            codec.encode_bytes(_FloatRecord, _FloatRecord(x=bad_float), max_bytes=1024)
    with pytest.raises(CodecTypeError):
        codec.decode_bytes(_FloatRecord, b'{"x":true}', max_bytes=1024)

    # Depth 16 accepted, depth 17 rejected (matches StrictJsonCodec(max_depth=16))
    raw_d16 = _nested_json_bytes(16)
    raw_d17 = _nested_json_bytes(17)
    strict.decode_bytes(raw_d16, max_bytes=1024)
    with pytest.raises(StrictJsonError):
        strict.decode_bytes(raw_d17, max_bytes=1024)

    nested_16: Any = int
    for _ in range(16):
        nested_16 = tuple[nested_16, ...]  # type: ignore[valid-type]
    raw_16_array = (b"[" * 16) + b"1" + (b"]" * 16)
    assert codec.decode_bytes(nested_16, raw_16_array, max_bytes=1024) is not None

    nested_17: Any = int
    for _ in range(17):
        nested_17 = tuple[nested_17, ...]  # type: ignore[valid-type]
    raw_17_array = (b"[" * 17) + b"1" + (b"]" * 17)
    with pytest.raises(CodecDepthError):
        codec.decode_bytes(nested_17, raw_17_array, max_bytes=1024)

    # RecordSizeError -> CodecSizeError on both decode and encode
    with pytest.raises(CodecSizeError):
        codec.decode_bytes(_StrRecord, b'{"x":"' + (b"a" * 64) + b'"}', max_bytes=16)
    with pytest.raises(CodecSizeError):
        codec.encode_bytes(_StrRecord, _StrRecord(x="a" * 64), max_bytes=16)

    # Invalid UTF-8 & syntax error
    with pytest.raises(CodecValueError):
        codec.decode_bytes(_StrRecord, b'{"x":"\xff"}', max_bytes=64)
    with pytest.raises(CodecValueError):
        codec.decode_bytes(_StrRecord, b"{bad json", max_bytes=64)


def test_schema_codec_runtime_schema_type_and_constraint_errors() -> None:
    codec = SchemaCodec()

    # Unknown and missing keys
    base = b'{"flag":true,"count":1,"ratio":1.0,"label":"ok","priority":1,"items":[1],"pair":["a",2],"meta":{"k":1}}'
    assert codec.decode_bytes(_ScalarRecord, base, max_bytes=1024).count == 1
    with pytest.raises(CodecSchemaError):
        codec.decode_bytes(_ScalarRecord, base[:-1] + b',"extra":1}', max_bytes=1024)
    with pytest.raises(CodecSchemaError):
        codec.decode_bytes(_ScalarRecord, b'{"flag":true}', max_bytes=1024)

    # bool-as-int rejected
    with pytest.raises(CodecTypeError):
        codec.decode_bytes(_IntRecord, b'{"x":true}', max_bytes=64)
    with pytest.raises(CodecTypeError):
        codec.decode_bytes(_IntRecord, b'{"x":false}', max_bytes=64)
    with pytest.raises(CodecTypeError):
        codec.encode_bytes(_IntRecord, _IntRecord(x=True), max_bytes=64)  # type: ignore[arg-type]
    with pytest.raises(CodecTypeError):
        codec.decode_bytes(Revision, b"true", max_bytes=64)

    # 64-bit signed int overflow
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_IntRecord, f'{{"x":{1 << 63}}}'.encode(), max_bytes=128)
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_IntRecord, f'{{"x":{-(1 << 63) - 1}}}'.encode(), max_bytes=128)

    # NUL byte and Annotated rule violations
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_StrRecord, b'{"x":"bad\\u0000str"}', max_bytes=64)
    with pytest.raises(CodecConstraintError):
        codec.encode_bytes(_StrRecord, _StrRecord(x="bad\x00str"), max_bytes=64)
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_ScalarRecord, base.replace(b'"count":1', b'"count":101'), max_bytes=1024)
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_ScalarRecord, base.replace(b'"label":"ok"', b'"label":"BAD!"'), max_bytes=1024)
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_ScalarRecord, base.replace(b'"items":[1]', b'"items":[1,2,3,4,5]'), max_bytes=1024)
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(_ScalarRecord, base.replace(b'"pair":["a",2]', b'"pair":["a"]'), max_bytes=1024)
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(
            _ScalarRecord,
            base.replace(b'"meta":{"k":1}', b'"meta":{"a":1,"b":2,"c":3,"d":4,"e":5}'),
            max_bytes=1024,
        )
    with pytest.raises(CodecConstraintError):
        codec.decode_bytes(ProjectId, b'"bad/project"', max_bytes=64)

    # Discriminated dataclass union roundtrips cleanly
    a = _TaggedDcUnion(value=_TaggedA(kind="a", x=3))
    b = _TaggedDcUnion(value=_TaggedB(kind="b", y="hi"))
    assert codec.decode_bytes(_TaggedDcUnion, codec.encode_bytes(_TaggedDcUnion, a, max_bytes=256), max_bytes=256) == a
    assert codec.decode_bytes(_TaggedDcUnion, codec.encode_bytes(_TaggedDcUnion, b, max_bytes=256), max_bytes=256) == b
    with pytest.raises(CodecValueError):
        codec.decode_bytes(_TaggedDcUnion, b'{"value":{"kind":"c","x":1}}', max_bytes=256)


@pytest.mark.parametrize(
    "bad_schema",
    [
        Any,
        object,
        type(None),
        list,
        dict,
        set,
        frozenset,
        tuple,
        bytes,
        bytearray,
        Mapping,
        _AnyField,
        _ObjectField,
        _ListField,
        _DictField,
        _SetField,
        _BareTupleField,
        _IntKeyMapField,
        _MutableDataclass,
        _UnionIntStr,
        _UnionOverlapKernel,
        _UnionStrDigest,
        _UnionIntFloat,
        _UnionBoolInt,
        _UntaggedDcUnion,
        _NestedNode,
        Union[int, str],
        Literal[True, 1],  # type: ignore[valid-type]
        Literal["a", 1],  # type: ignore[valid-type]
        RequestEnvelope,
    ],
)
def test_schema_codec_rejects_unsafe_schemas_at_compile_time(bad_schema: Any) -> None:
    codec = SchemaCodec()
    with pytest.raises(SchemaDefinitionError):
        codec.compile(bad_schema)


# ---------------------------------------------------------------------------
# Binary Framing Tests (FrameReader & FrameWriter)
# ---------------------------------------------------------------------------


def test_frame_constants_and_1byte_incremental_decoding() -> None:
    assert FRAME_MAGIC == b"QXP2"
    assert PROTOCOL_VERSION == 2
    assert FRAME_HEADER_FORMAT == "!4sHHII"
    assert FRAME_HEADER_SIZE == 16
    assert MAX_FRAME_BYTES == 262_144
    assert FRAME_FLAG_RESPONSE == 0x0001
    assert FRAME_FLAG_WORKER_RETIRING == 0x0002

    writer = FrameWriter()
    payload_1 = b'{"hello":"world"}'
    payload_2 = b'{"bye":1}'
    writer.enqueue(0, payload_1)
    writer.enqueue(FRAME_FLAG_RESPONSE | FRAME_FLAG_WORKER_RETIRING, payload_2)
    assert writer.has_pending_bytes

    sock = _FakeSocket([3, BlockingIOError(), 5, OSError(errno.EAGAIN, "again"), 4, OSError(errno.EWOULDBLOCK, "wb")])
    assert writer.flush(sock) is False
    assert writer.has_pending_bytes
    assert writer.flush(sock) is False
    assert writer.flush(sock) is False
    assert writer.flush(sock) is True
    assert not writer.has_pending_bytes

    wire = bytes(sock.sent)
    reader = FrameReader()
    received: list[tuple[int, bytes]] = []
    for i in range(len(wire)):
        received.extend(reader.feed(wire[i : i + 1]))
        if i < len(wire) - 1:
            assert reader.has_buffered_bytes or len(received) == 1
    assert not reader.has_buffered_bytes
    reader.on_eof()
    assert received == [
        (0, payload_1),
        (FRAME_FLAG_RESPONSE | FRAME_FLAG_WORKER_RETIRING, payload_2),
    ]


def test_frame_reader_rejects_truncation_malicious_length_crc_and_flags() -> None:
    # Partial header at EOF
    r_hdr = FrameReader()
    assert r_hdr.feed(b"QXP2\x00\x02") == []
    assert r_hdr.has_buffered_bytes
    with pytest.raises(FrameTruncatedError):
        r_hdr.on_eof()

    # Partial payload at EOF
    payload = b'{"ok":true}'
    good_hdr = struct.pack(
        FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, 0, len(payload), zlib.crc32(payload) & 0xFFFFFFFF
    )
    r_body = FrameReader()
    assert r_body.feed(good_hdr + payload[:4]) == []
    with pytest.raises(FrameTruncatedError):
        r_body.on_eof()

    # Malicious 100 MiB header rejected immediately at 16 bytes with zero large allocation
    evil_hdr = struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, 0, 100 * 1024 * 1024, 0)
    r_evil = FrameReader(max_frame_bytes=MAX_FRAME_BYTES)
    with pytest.raises(FrameProtocolError):
        r_evil.feed(evil_hdr)

    # Zero-length payload, bad magic, bad version, unknown flags
    bad_headers = [
        struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, 0, 0, 0),
        struct.pack(FRAME_HEADER_FORMAT, b"BAD!", PROTOCOL_VERSION, 0, 4, 0),
        struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, 1, 0, 4, 0),
        struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, 0x0004, 4, 0),
        struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, 0x8000, 4, 0),
    ]
    for hdr in bad_headers:
        with pytest.raises(FrameProtocolError):
            FrameReader().feed(hdr)

    # CRC mismatch
    bad_crc_hdr = struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, 0, len(payload), 0xDEADBEEF)
    with pytest.raises(FrameProtocolError):
        FrameReader().feed(bad_crc_hdr + payload)

    # FrameWriter input guards
    writer = FrameWriter()
    with pytest.raises(FrameProtocolError):
        writer.enqueue(0, b"")
    with pytest.raises(FrameProtocolError):
        writer.enqueue(0, b"x" * (MAX_FRAME_BYTES + 1))
    with pytest.raises(FrameProtocolError):
        writer.enqueue(0x0004, b"ok")


# ---------------------------------------------------------------------------
# 12-Family Contracts, DTO Roundtrips & Permission Matrix
# ---------------------------------------------------------------------------


def test_contract_metadata_invariants_and_reason_codes() -> None:
    assert isinstance(OPERATION_CONTRACTS, MappingProxyType)
    assert set(OPERATION_CONTRACTS.keys()) == set(OperationKind)
    assert len(OPERATION_CONTRACTS) == 12

    assert ISOLATION_REASON_NAMESPACE == "isolation"
    assert len(IsolationReasonCode) == 14
    for member in IsolationReasonCode:
        assert member.to_ref() == ReasonRef(namespace="isolation", code=member.value)

    assert DRAIN_CONVERGENCE_OBLIGATIONS == frozenset(
        {
            "terminal_cleanup",
            "release_due_convergence",
            "outbox_tail_drain",
            "recovery_rebind_convergence",
        }
    )

    assert [f.name for f in fields(LocalCleanupIntent)] == [
        "obligation_id",
        "task_id",
        "cleanup_revision",
        "required_local_machine",
        "expected_attempt_ids",
        "shared_proof_kind",
        "shared_proof_ref",
        "shared_proof_digest",
    ]

    for kind, contract in OPERATION_CONTRACTS.items():
        assert contract.kind is kind
        assert contract.requires_send_gate is (kind is OperationKind.COMMIT_CLAIM)
        if kind in (OperationKind.OBSERVE_SCOPE_STATE, OperationKind.OBSERVE_CANDIDATES):
            assert contract.max_response_bytes == 131_072
        else:
            assert contract.max_response_bytes == 65_536
        if kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
            assert contract.effect_model is EffectModel.MODE_DEPENDENT
            assert contract.binding_policy is BindingPolicy.ALLOW_PRE_ELIGIBLE
        elif kind is OperationKind.ADVANCE_OBLIGATION_STEP:
            assert contract.binding_policy is BindingPolicy.ALLOW_DRAINING

    # LocalCleanupAckEvidence rejects none_present and invalid receipt_id both directly and via codec
    with pytest.raises(ValidationError):
        LocalCleanupAckEvidence(
            proof_kind="none_present",  # type: ignore[arg-type]
            receipt_id="rcpt-1",
            receipt_digest=_DIGEST_1,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(),
            completed_at="2026-12-21T00:00:00Z",
        )
    with pytest.raises(ValidationError):
        LocalCleanupAckEvidence(
            proof_kind="cleanup_receipt",
            receipt_id="",
            receipt_digest=_DIGEST_1,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(),
            completed_at="2026-12-21T00:00:00Z",
        )
    with pytest.raises(ValidationError):
        LocalCleanupAckEvidence(
            proof_kind="cleanup_receipt",
            receipt_id="x" * 129,
            receipt_digest=_DIGEST_1,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(),
            completed_at="2026-12-21T00:00:00Z",
        )
    codec = SchemaCodec()
    with pytest.raises(CodecValueError):
        codec.decode_bytes(
            LocalCleanupAckEvidence,
            (
                b'{"proof_kind":"none_present","receipt_id":"r1",'
                + f'"receipt_digest":"{_DIGEST_1.value}",'.encode()
                + b'"cleaned_acquisition_ids":[],"verified_attempt_ids":[],'
                b'"completed_at":"2026-12-21T00:00:00Z"}'
            ),
            max_bytes=1024,
        )


@pytest.mark.parametrize("kind", list(OperationKind))
def test_all_12_request_response_dtos_and_envelopes_roundtrip(kind: OperationKind) -> None:
    codec = SchemaCodec()
    contract = OPERATION_CONTRACTS[kind]
    req_payload = _sample_request_payloads()[kind]
    res_payload = _sample_response_payloads()[kind]

    req_raw = codec.encode_bytes(contract.request_payload_type, req_payload, max_bytes=contract.max_request_bytes)
    assert (
        codec.decode_bytes(contract.request_payload_type, req_raw, max_bytes=contract.max_request_bytes) == req_payload
    )

    res_raw = codec.encode_bytes(contract.response_payload_type, res_payload, max_bytes=contract.max_response_bytes)
    assert (
        codec.decode_bytes(contract.response_payload_type, res_raw, max_bytes=contract.max_response_bytes)
        == res_payload
    )

    req_env_type = RequestEnvelope[contract.request_payload_type]  # type: ignore[valid-type]
    req_env = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(2),
        request_id=_REQ_ID,
        tx_id=_TX_ID,
        operation_kind=kind,
        binding_key=_BINDING_KEY,
        canonical_shared_root="/mnt/shared/.qexp",
        registry_revision=Revision(3),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions=MappingProxyType({"rev": Revision(9), "dig": _DIGEST_1, "none": None}),
        deadline_mono=time.monotonic() + 4.5,
        payload=req_payload,
    )
    env_raw = codec.encode_bytes(req_env_type, req_env, max_bytes=MAX_FRAME_BYTES)
    decoded_env = codec.decode_bytes(req_env_type, env_raw, max_bytes=MAX_FRAME_BYTES)
    assert decoded_env == req_env
    assert decoded_env.delegator_principal is PrincipalKind.LIVE_AGENT

    res_env_type = ResponseEnvelope[contract.response_payload_type]  # type: ignore[valid-type]
    res_env = ResponseEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(2),
        request_id=_REQ_ID,
        tx_id=_TX_ID,
        operation_kind=kind,
        binding_key=_BINDING_KEY,
        registry_revision=Revision(3),
        worker_slot=1,
        worker_pid=4120,
        worker_start_ticks=99812,
        authority_status=AuthorityStatus.CURRENT,
        effect_status=EffectStatus.COMMITTED,
        reason=None,
        worker_retiring=False,
        payload=res_payload,
    )
    res_env_raw = codec.encode_bytes(res_env_type, res_env, max_bytes=MAX_FRAME_BYTES)
    assert codec.decode_bytes(res_env_type, res_env_raw, max_bytes=MAX_FRAME_BYTES) == res_env


_PERMISSION_MATRIX: list[tuple[OperationKind, str, PrincipalKind, bool]] = [
    # #1 ValidateAndRenewRegistration (validate & renew)
    (OperationKind.VALIDATE_AND_RENEW_REGISTRATION, "validate", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.VALIDATE_AND_RENEW_REGISTRATION, "validate", PrincipalKind.CLI, True),
    (OperationKind.VALIDATE_AND_RENEW_REGISTRATION, "validate", PrincipalKind.CLI_DRAIN, False),
    (OperationKind.VALIDATE_AND_RENEW_REGISTRATION, "renew", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.VALIDATE_AND_RENEW_REGISTRATION, "renew", PrincipalKind.CLI, True),
    (OperationKind.VALIDATE_AND_RENEW_REGISTRATION, "renew", PrincipalKind.CLI_DRAIN, False),
    # #2 PublishMachineSnapshot
    (OperationKind.PUBLISH_MACHINE_SNAPSHOT, "default", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.PUBLISH_MACHINE_SNAPSHOT, "default", PrincipalKind.CLI, False),
    (OperationKind.PUBLISH_MACHINE_SNAPSHOT, "default", PrincipalKind.CLI_DRAIN, False),
    # #3 ObserveScopeState
    (OperationKind.OBSERVE_SCOPE_STATE, "default", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.OBSERVE_SCOPE_STATE, "default", PrincipalKind.CLI, True),
    (OperationKind.OBSERVE_SCOPE_STATE, "default", PrincipalKind.CLI_DRAIN, True),
    # #4 ObserveCandidates
    (OperationKind.OBSERVE_CANDIDATES, "default", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.OBSERVE_CANDIDATES, "default", PrincipalKind.CLI, False),
    (OperationKind.OBSERVE_CANDIDATES, "default", PrincipalKind.CLI_DRAIN, False),
    # #5 CommitClaim
    (OperationKind.COMMIT_CLAIM, "default", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.COMMIT_CLAIM, "default", PrincipalKind.CLI, False),
    (OperationKind.COMMIT_CLAIM, "default", PrincipalKind.CLI_DRAIN, False),
    # #6 AuthorizeLaunch
    (OperationKind.AUTHORIZE_LAUNCH, "default", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.AUTHORIZE_LAUNCH, "default", PrincipalKind.CLI, False),
    (OperationKind.AUTHORIZE_LAUNCH, "default", PrincipalKind.CLI_DRAIN, False),
    # #7 ReconcileTx (both modes)
    (OperationKind.RECONCILE_TX, "execution_reconcile", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.RECONCILE_TX, "execution_reconcile", PrincipalKind.CLI, False),
    (OperationKind.RECONCILE_TX, "execution_reconcile", PrincipalKind.CLI_DRAIN, True),
    (OperationKind.RECONCILE_TX, "scope_fence_seal", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.RECONCILE_TX, "scope_fence_seal", PrincipalKind.CLI, True),
    (OperationKind.RECONCILE_TX, "scope_fence_seal", PrincipalKind.CLI_DRAIN, False),
    # #8 SyncRunningAttempt (both sync_kind values)
    (OperationKind.SYNC_RUNNING_ATTEMPT, "renew_lease", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.SYNC_RUNNING_ATTEMPT, "renew_lease", PrincipalKind.CLI, False),
    (OperationKind.SYNC_RUNNING_ATTEMPT, "renew_lease", PrincipalKind.CLI_DRAIN, False),
    (OperationKind.SYNC_RUNNING_ATTEMPT, "publish_running", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.SYNC_RUNNING_ATTEMPT, "publish_running", PrincipalKind.CLI, False),
    (OperationKind.SYNC_RUNNING_ATTEMPT, "publish_running", PrincipalKind.CLI_DRAIN, False),
    # #9 CommitTerminationSignal (PUBLISH_EXECUTION_STATE only, never SEND_SIGNAL)
    (OperationKind.COMMIT_TERMINATION_SIGNAL, "default", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.COMMIT_TERMINATION_SIGNAL, "default", PrincipalKind.CLI, False),
    (OperationKind.COMMIT_TERMINATION_SIGNAL, "default", PrincipalKind.CLI_DRAIN, False),
    # #10 CommitTerminalAttempt (all 5 modes)
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "active_terminal", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "active_terminal", PrincipalKind.CLI, False),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "active_terminal", PrincipalKind.CLI_DRAIN, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "historical_terminal", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "historical_terminal", PrincipalKind.CLI, False),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "historical_terminal", PrincipalKind.CLI_DRAIN, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "ack_release_due", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "ack_release_due", PrincipalKind.CLI, False),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "ack_release_due", PrincipalKind.CLI_DRAIN, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "expire_prelaunch", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "expire_prelaunch", PrincipalKind.CLI, False),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "expire_prelaunch", PrincipalKind.CLI_DRAIN, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "close_unconsumed_launch", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "close_unconsumed_launch", PrincipalKind.CLI, False),
    (OperationKind.COMMIT_TERMINAL_ATTEMPT, "close_unconsumed_launch", PrincipalKind.CLI_DRAIN, False),
    # #11 AdvanceObligationStep (drain allowlist obligation)
    (OperationKind.ADVANCE_OBLIGATION_STEP, "terminal_cleanup", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.ADVANCE_OBLIGATION_STEP, "terminal_cleanup", PrincipalKind.CLI, True),
    (OperationKind.ADVANCE_OBLIGATION_STEP, "terminal_cleanup", PrincipalKind.CLI_DRAIN, True),
    # #12 PublishProgress
    (OperationKind.PUBLISH_PROGRESS, "default", PrincipalKind.LIVE_AGENT, True),
    (OperationKind.PUBLISH_PROGRESS, "default", PrincipalKind.CLI, False),
    (OperationKind.PUBLISH_PROGRESS, "default", PrincipalKind.CLI_DRAIN, False),
]


def _payload_for_variant(kind: OperationKind, variant: str) -> Any:
    base = _sample_request_payloads()[kind]
    if variant == "default":
        return base
    if kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
        return ValidateAndRenewRegistrationRequestPayload(action=variant, machine_name=_MACHINE)  # type: ignore[arg-type]
    if kind is OperationKind.RECONCILE_TX:
        return ReconcileTxRequestPayload(
            mode=variant,  # type: ignore[arg-type]
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            task_id=_TASK_ID,
            original_tx_id=_TX_ID,
            input_digest=_DIGEST_1,
        )
    if kind is OperationKind.SYNC_RUNNING_ATTEMPT:
        return SyncRunningAttemptRequestPayload(
            sync_kind=variant,  # type: ignore[arg-type]
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
        )
    if kind is OperationKind.COMMIT_TERMINAL_ATTEMPT:
        return CommitTerminalAttemptRequestPayload(
            mode=variant,  # type: ignore[arg-type]
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=FencingToken(2),
            transition_digest=_DIGEST_2,
        )
    if kind is OperationKind.ADVANCE_OBLIGATION_STEP:
        return AdvanceObligationStepRequestPayload(
            obligation_id=_OP_ID,
            obligation_kind=variant,
            generation=Generation(1),
            phase="step",
        )
    raise AssertionError(f"Unexpected variant {variant!r} for {kind!r}")


@pytest.mark.parametrize(("kind", "variant", "delegator", "expected_allowed"), _PERMISSION_MATRIX)
def test_12_by_3_delegator_permission_matrix(
    kind: OperationKind,
    variant: str,
    delegator: PrincipalKind,
    expected_allowed: bool,
) -> None:
    contract = OPERATION_CONTRACTS[kind]
    req = _make_request(kind, _payload_for_variant(kind, variant), delegator=delegator, binding_enabled=True)
    if expected_allowed:
        validate_port_request(req, contract=contract)
    else:
        with pytest.raises(ContractViolationError) as exc_info:
            validate_port_request(req, contract=contract)
        assert exc_info.value.reason == IsolationReasonCode.CAPABILITY_DENIED.to_ref()


def test_specific_capability_and_allow_draining_hard_boundaries() -> None:
    # #9 checks PUBLISH_EXECUTION_STATE only — never SEND_SIGNAL (stripped from WORKER).
    term_sig_contract = OPERATION_CONTRACTS[OperationKind.COMMIT_TERMINATION_SIGNAL]
    term_sig_payload = _sample_request_payloads()[OperationKind.COMMIT_TERMINATION_SIGNAL]
    req_pub_only = _make_request(
        OperationKind.COMMIT_TERMINATION_SIGNAL,
        term_sig_payload,
        delegator=PrincipalKind.LIVE_AGENT,
        capabilities=PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
    )
    validate_port_request(req_pub_only, contract=term_sig_contract)
    assert PrincipalCapabilities.SEND_SIGNAL not in req_pub_only.actor_capabilities

    req_send_signal = _make_request(
        OperationKind.COMMIT_TERMINATION_SIGNAL,
        term_sig_payload,
        delegator=PrincipalKind.LIVE_AGENT,
        capabilities=PrincipalCapabilities.SEND_SIGNAL,
    )
    with pytest.raises(ContractViolationError):
        validate_port_request(req_send_signal, contract=term_sig_contract)

    # #10 close_unconsumed_launch denies RECONCILE_SETTLED_CLEANUP alone even under LIVE_AGENT.
    term_contract = OPERATION_CONTRACTS[OperationKind.COMMIT_TERMINAL_ATTEMPT]
    req_close_narrow = _make_request(
        OperationKind.COMMIT_TERMINAL_ATTEMPT,
        _payload_for_variant(OperationKind.COMMIT_TERMINAL_ATTEMPT, "close_unconsumed_launch"),
        delegator=PrincipalKind.LIVE_AGENT,
        capabilities=PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP,
    )
    with pytest.raises(ContractViolationError):
        validate_port_request(req_close_narrow, contract=term_contract)

    # #11 ALLOW_DRAINING allows exact 4 obligations and rejects non-drain kinds.
    obl_contract = OPERATION_CONTRACTS[OperationKind.ADVANCE_OBLIGATION_STEP]
    for ok_kind in sorted(DRAIN_CONVERGENCE_OBLIGATIONS):
        for delegator in (PrincipalKind.LIVE_AGENT, PrincipalKind.CLI, PrincipalKind.CLI_DRAIN):
            req = _make_request(
                OperationKind.ADVANCE_OBLIGATION_STEP,
                _payload_for_variant(OperationKind.ADVANCE_OBLIGATION_STEP, ok_kind),
                delegator=delegator,
                binding_enabled=False,
            )
            validate_port_request(req, contract=obl_contract)

    for bad_kind in (
        None,
        "ready_index_build",
        "submission_bootstrap",
        "new_upgrade_start",
        "group_new_admission_prep",
    ):
        for delegator in (PrincipalKind.LIVE_AGENT, PrincipalKind.CLI, PrincipalKind.CLI_DRAIN):
            payload = AdvanceObligationStepRequestPayload(
                obligation_id=_OP_ID,
                obligation_kind=bad_kind,
                generation=Generation(1),
                phase="step",
            )
            req = _make_request(
                OperationKind.ADVANCE_OBLIGATION_STEP,
                payload,
                delegator=delegator,
                binding_enabled=False,
            )
            with pytest.raises(ContractViolationError) as exc_info:
                validate_port_request(req, contract=obl_contract)
            assert exc_info.value.reason == IsolationReasonCode.ALLOW_DRAINING_VIOLATION.to_ref()

    # Even with binding_enabled=True, CLI_DRAIN cannot run non-drain obligations; CLI can run ready_index_build.
    ready_payload = _payload_for_variant(OperationKind.ADVANCE_OBLIGATION_STEP, "ready_index_build")
    validate_port_request(
        _make_request(
            OperationKind.ADVANCE_OBLIGATION_STEP, ready_payload, delegator=PrincipalKind.CLI, binding_enabled=True
        ),
        contract=obl_contract,
    )
    with pytest.raises(ContractViolationError) as exc_info:
        validate_port_request(
            _make_request(
                OperationKind.ADVANCE_OBLIGATION_STEP,
                ready_payload,
                delegator=PrincipalKind.CLI_DRAIN,
                binding_enabled=True,
            ),
            contract=obl_contract,
        )
    assert exc_info.value.reason == IsolationReasonCode.ALLOW_DRAINING_VIOLATION.to_ref()

    # BindingPolicy.ENABLED_ONLY rejects disabled bindings.
    with pytest.raises(ContractViolationError) as exc_info:
        validate_port_request(
            _make_request(
                OperationKind.COMMIT_CLAIM,
                _sample_request_payloads()[OperationKind.COMMIT_CLAIM],
                binding_enabled=False,
            ),
            contract=OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM],
        )
    assert exc_info.value.reason == IsolationReasonCode.BINDING_AUTHORITY_FENCED.to_ref()

    # Escalated capabilities (CLEANUP_RECEIPT on CLI_DRAIN) rejected.
    with pytest.raises(ContractViolationError):
        validate_port_request(
            _make_request(
                OperationKind.OBSERVE_SCOPE_STATE,
                _sample_request_payloads()[OperationKind.OBSERVE_SCOPE_STATE],
                delegator=PrincipalKind.CLI_DRAIN,
                capabilities=PrincipalCapabilities.OBSERVE | PrincipalCapabilities.CLEANUP_RECEIPT,
            ),
            contract=OPERATION_CONTRACTS[OperationKind.OBSERVE_SCOPE_STATE],
        )

    # Mismatched operation_kind, wrong payload type, and oversize payload rejected.
    with pytest.raises(ContractViolationError):
        validate_port_request(
            _make_request(
                OperationKind.COMMIT_CLAIM,
                _sample_request_payloads()[OperationKind.COMMIT_CLAIM],
            ),
            contract=OPERATION_CONTRACTS[OperationKind.AUTHORIZE_LAUNCH],
        )
    with pytest.raises(ContractViolationError):
        validate_port_request(
            _make_request(
                OperationKind.COMMIT_CLAIM,
                _sample_request_payloads()[OperationKind.AUTHORIZE_LAUNCH],
            ),
            contract=OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM],
        )
    huge_progress = PublishProgressRequestPayload(
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=FencingToken(1),
        producer_context_id="prod-1",
        progress_seq=1,
        payload_json="x" * 70_000,
        payload_digest=_DIGEST_1,
    )
    with pytest.raises(ContractViolationError) as exc_info:
        validate_port_request(
            _make_request(OperationKind.PUBLISH_PROGRESS, huge_progress),
            contract=OPERATION_CONTRACTS[OperationKind.PUBLISH_PROGRESS],
        )
    assert exc_info.value.reason == IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref()


def test_observe_scope_state_typed_pagination_codec_and_budget_policy() -> None:
    from qqtools.plugins.qexp.isolation.worker import build_work_budget

    codec = SchemaCodec()
    contract = OPERATION_CONTRACTS[OperationKind.OBSERVE_SCOPE_STATE]

    # 512 ObservedTaskState entries + 4,096-char cursor round-trip well below 128 KiB payload cap.
    states_512 = tuple(
        ObservedTaskState(
            task_id=TaskId.from_entropy(i.to_bytes(8, "big")),
            phase="succeeded" if i % 2 == 0 else "queued",
        )
        for i in range(1, 513)
    )
    cursor_4096 = "c" * 4096
    res_512 = ObserveScopeStateResponsePayload(
        scope_kind="attempt",
        verdict=ProofVerdict.VERIFIED,
        scope_vector_digest=_DIGEST_1,
        continuation_cursor=cursor_4096,
        summary_entries=MappingProxyType({"group_name": "grp-big", "coverage_state": "verified"}),
        more=True,
        task_states=states_512,
    )
    encoded_res = codec.encode_bytes(
        ObserveScopeStateResponsePayload,
        res_512,
        max_bytes=contract.max_response_bytes,
    )
    assert len(encoded_res) <= contract.max_response_bytes
    assert len(encoded_res) <= 65_536
    decoded_res = codec.decode_bytes(
        ObserveScopeStateResponsePayload,
        encoded_res,
        max_bytes=contract.max_response_bytes,
    )
    assert decoded_res == res_512

    # 513 ObservedTaskState entries are rejected by TupleRule(max_len=512).
    states_513 = (
        *states_512,
        ObservedTaskState(task_id=TaskId.from_entropy((513).to_bytes(8, "big")), phase="running"),
    )
    with pytest.raises(CodecConstraintError):
        codec.encode_bytes(
            ObserveScopeStateResponsePayload,
            ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=ProofVerdict.VERIFIED,
                task_states=states_513,
            ),
            max_bytes=contract.max_response_bytes,
        )

    # Default mapping limit (128) in isolation/codec.py remains untouched and rejects 129 entries.
    with pytest.raises(CodecConstraintError):
        codec.encode_bytes(
            ObserveScopeStateResponsePayload,
            ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=ProofVerdict.VERIFIED,
                summary_entries=MappingProxyType({f"k{i}": "v" for i in range(129)}),
            ),
            max_bytes=contract.max_response_bytes,
        )

    # Request pagination fields validate bounds: max_entries in [1, 512], cursor in [1, 4096].
    req_ok = ObserveScopeStateRequestPayload(
        scope_kind="attempt",
        scope_keys=("group:grp-big",),
        expected_vector_digest=_DIGEST_1,
        continuation_cursor=cursor_4096,
        max_entries=512,
    )
    raw_req = codec.encode_bytes(ObserveScopeStateRequestPayload, req_ok, max_bytes=contract.max_request_bytes)
    assert codec.decode_bytes(ObserveScopeStateRequestPayload, raw_req, max_bytes=contract.max_request_bytes) == req_ok
    for bad_req in (
        ObserveScopeStateRequestPayload(scope_kind="attempt", max_entries=0),
        ObserveScopeStateRequestPayload(scope_kind="attempt", max_entries=513),
        ObserveScopeStateRequestPayload(scope_kind="attempt", continuation_cursor=""),
        ObserveScopeStateRequestPayload(scope_kind="attempt", continuation_cursor="c" * 4097),
    ):
        with pytest.raises(CodecConstraintError):
            codec.encode_bytes(ObserveScopeStateRequestPayload, bad_req, max_bytes=contract.max_request_bytes)

    # Per-contract WorkBudgetPolicy for OBSERVE_SCOPE_STATE is (512, 640, 8 MiB, <=2000ms).
    req_env = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        request_id=_REQ_ID,
        tx_id=_TX_ID,
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=_BINDING_KEY,
        canonical_shared_root="/mnt/shared/.qexp",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.CLI,
        binding_enabled=True,
        source_revisions=MappingProxyType({}),
        deadline_mono=None,
        payload=req_ok,
    )
    obs_budget = build_work_budget(req_env, contract)
    assert obs_budget.policy.items_limit == 512
    assert obs_budget.policy.operations_limit == 640
    assert obs_budget.policy.bytes_limit == 8 * 1024 * 1024
    assert obs_budget.policy.soft_deadline_ms == 2000

    clamped_env = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        request_id=_REQ_ID,
        tx_id=_TX_ID,
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=_BINDING_KEY,
        canonical_shared_root="/mnt/shared/.qexp",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.CLI,
        binding_enabled=True,
        source_revisions=MappingProxyType({}),
        deadline_mono=time.monotonic() + 0.75,
        payload=req_ok,
    )
    clamped_budget = build_work_budget(clamped_env, contract)
    assert 0 < clamped_budget.policy.soft_deadline_ms <= 750
    candidate = build_work_budget(req_env, OPERATION_CONTRACTS[OperationKind.OBSERVE_CANDIDATES])
    assert candidate.policy.items_limit == 64
    assert candidate.policy.operations_limit == 640
    assert candidate.policy.bytes_limit == 8 * 1024 * 1024

    # Other contracts preserve default (64, 256, 256 KiB) policy.
    claim_contract = OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM]
    claim_budget = build_work_budget(req_env, claim_contract)
    assert claim_budget.policy.items_limit == 64
    assert claim_budget.policy.operations_limit == 256
    assert claim_budget.policy.bytes_limit == 256 * 1024


def test_stage0_additive_optional_fields_roundtrip_and_omit_if_none() -> None:
    codec = SchemaCodec()

    # 1. CommitClaimRequestPayload: omit_if_none preserves wire bytes when None, round-trips when set.
    claim_default = CommitClaimRequestPayload(
        task_id=_TASK_ID,
        acquisition_id=_ACQ_ID,
        machine_name=_MACHINE,
        lane="gpu",
        expected_task_rev=ExpectedRevision(Revision(4)),
        claim_digest=_DIGEST_1,
        gpu_ids=(0, 1),
        cpu_count=4,
    )
    claim_max = OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM].max_request_bytes
    claim_default_bytes = codec.encode_bytes(CommitClaimRequestPayload, claim_default, max_bytes=claim_max)
    assert b"expected_group_worker_set_epoch" not in claim_default_bytes
    assert b"expected_worker_state_epoch" not in claim_default_bytes
    assert b"gather_target_group_gpu_usage" not in claim_default_bytes
    assert b"gather_target_group_name" not in claim_default_bytes
    assert codec.decode_bytes(CommitClaimRequestPayload, claim_default_bytes, max_bytes=claim_max) == claim_default

    claim_pop = CommitClaimRequestPayload(
        task_id=_TASK_ID,
        acquisition_id=_ACQ_ID,
        machine_name=_MACHINE,
        lane="gpu",
        expected_task_rev=ExpectedRevision(Revision(4)),
        claim_digest=_DIGEST_1,
        gpu_ids=(0, 1),
        cpu_count=4,
        admitted_as_borrow=True,
        expected_group_worker_set_epoch=3,
        expected_worker_state_epoch=7,
        gather_target_group_gpu_usage=2,
        gather_target_group_name="grp-a",
    )
    claim_pop_bytes = codec.encode_bytes(CommitClaimRequestPayload, claim_pop, max_bytes=claim_max)
    assert codec.decode_bytes(CommitClaimRequestPayload, claim_pop_bytes, max_bytes=claim_max) == claim_pop

    # 2. CommitTerminalAttemptRequestPayload: release_due_effect_id & signal.
    term_default = CommitTerminalAttemptRequestPayload(
        mode="ack_release_due",
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=FencingToken(2),
        transition_digest=_DIGEST_2,
    )
    term_max = OPERATION_CONTRACTS[OperationKind.COMMIT_TERMINAL_ATTEMPT].max_request_bytes
    term_default_bytes = codec.encode_bytes(CommitTerminalAttemptRequestPayload, term_default, max_bytes=term_max)
    assert b"release_due_effect_id" not in term_default_bytes
    assert b"signal" not in term_default_bytes
    assert (
        codec.decode_bytes(CommitTerminalAttemptRequestPayload, term_default_bytes, max_bytes=term_max) == term_default
    )

    term_pop = CommitTerminalAttemptRequestPayload(
        mode="active_terminal",
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=FencingToken(2),
        transition_digest=_DIGEST_2,
        release_due_effect_id="eff-123",
        signal=15,
    )
    term_pop_bytes = codec.encode_bytes(CommitTerminalAttemptRequestPayload, term_pop, max_bytes=term_max)
    assert codec.decode_bytes(CommitTerminalAttemptRequestPayload, term_pop_bytes, max_bytes=term_max) == term_pop

    # 3. ObserveCandidatesResponsePayload: gather_maintenance_task_id & gather_maintenance_reason.
    obs_default = ObserveCandidatesResponsePayload(
        round_id=_OP_ID,
        verdict=ProofVerdict.VERIFIED,
    )
    obs_max = OPERATION_CONTRACTS[OperationKind.OBSERVE_CANDIDATES].max_response_bytes
    obs_default_bytes = codec.encode_bytes(ObserveCandidatesResponsePayload, obs_default, max_bytes=obs_max)
    assert b"gather_maintenance_task_id" not in obs_default_bytes
    assert b"gather_maintenance_reason" not in obs_default_bytes
    assert codec.decode_bytes(ObserveCandidatesResponsePayload, obs_default_bytes, max_bytes=obs_max) == obs_default

    obs_pop = ObserveCandidatesResponsePayload(
        round_id=_OP_ID,
        verdict=ProofVerdict.VERIFIED,
        gather_maintenance_task_id=_TASK_ID.value,
        gather_maintenance_reason="gather_target_ineligible",
    )
    obs_pop_bytes = codec.encode_bytes(ObserveCandidatesResponsePayload, obs_pop, max_bytes=obs_max)
    assert codec.decode_bytes(ObserveCandidatesResponsePayload, obs_pop_bytes, max_bytes=obs_max) == obs_pop
