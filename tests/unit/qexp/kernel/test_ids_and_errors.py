"""T2 unit tests for ``qexp_v2.kernel.errors`` and ``qexp_v2.kernel.ids``."""

from __future__ import annotations

import dataclasses
from enum import IntEnum
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityDomain,
    AuthorityStaleError,
    BindingOwner,
    BootId,
    BudgetExhaustedError,
    CasPrecondition,
    ConflictError,
    ConsumeLaunchStatus,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    FencingToken,
    GatherId,
    Generation,
    GroupName,
    HostId,
    Incarnation,
    InstanceId,
    InvariantViolationError,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    ProcessIdentity,
    ProjectId,
    ProtocolBounds,
    QexpError,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    ValidationError,
    canonical_gpu_ids,
    errors,
    ids,
    machine_subset_id,
    parse_gpu_id_list,
    require_bounded_utf8,
    require_canonical_uuid,
    require_finite_float,
    require_hex_token,
    require_identifier,
    require_strict_bool,
    require_strict_int,
    stable_shard_index,
    validate_agent_version,
)

_VALID_BOOT_UUID = "550e8400-e29b-41d4-a716-446655440000"
_VALID_DIGEST = "a" * 64
_VALID_RUNTIME_ID = "0123456789abcdef" * 4
_VALID_INSTANCE_ID = "0123456789abcdef" * 2
_VALID_NONCE = "deadbeef01234567"
_VALID_TASK_ID = "0123456789ab"


class _FakeInt(IntEnum):
    ONE = 1


class _IntSubclass(int):
    pass


def _make_claimant(**overrides: object) -> LaunchClaimant:
    kwargs: dict[str, object] = {
        "runtime_id": RuntimeId(_VALID_RUNTIME_ID),
        "project_id": ProjectId("proj-1"),
        "binding_gen": Incarnation("bind-gen-1"),
        "acquisition_id": AcquisitionId("acq-1"),
        "attempt_id": AttemptId(TaskId(_VALID_TASK_ID), 1),
        "fencing_token": FencingToken(3),
        "launch_id": LaunchId("launch-1"),
        "runner_nonce": Nonce(_VALID_NONCE),
        "host_id": HostId("host-abc"),
        "boot_id": BootId(_VALID_BOOT_UUID),
        "pid_ns": 4026531836,
        "wrapper_pid": 1234,
        "wrapper_start_ticks": 56789,
    }
    kwargs.update(overrides)
    return LaunchClaimant(**kwargs)  # type: ignore[arg-type]


def _make_process_identity(**overrides: object) -> ProcessIdentity:
    kwargs: dict[str, object] = {
        "host_id": HostId("host-abc"),
        "boot_id": BootId(_VALID_BOOT_UUID),
        "pid_ns": 4026531836,
        "wrapper_pid": 1234,
        "wrapper_start_ticks": 56789,
        "process_group_id": 2345,
        "process_group_start_ticks": 56800,
    }
    kwargs.update(overrides)
    return ProcessIdentity(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Exports, value-object immutability, and ProtocolBounds
# ---------------------------------------------------------------------------


def test_facade_reexports_all_errors_and_ids() -> None:
    """Sealed kernel facade includes all errors & ids exports (exact 8-module set checked in test_policies.py)."""
    expected = set(errors.__all__) | set(ids.__all__)
    assert expected <= set(kernel.__all__)
    for name in expected:
        assert hasattr(kernel, name)
        assert not name.startswith("_")


def test_protocol_bounds_has_no_observation_shard_count() -> None:
    assert not hasattr(ProtocolBounds, "OBSERVATION_SHARD_COUNT")
    assert ProtocolBounds.TASK_ID_LENGTH == 12
    assert len(ProtocolBounds.TASK_ID_ALPHABET) == 32
    assert ProtocolBounds.CAS_NO_REUSE_DEPTH_THRESHOLD == 128
    assert ProtocolBounds.WORKER_SANDBOX_MAX_SLOTS == 4
    assert ProtocolBounds.LOCAL_RESPONSIBILITY_BACKPRESSURE_LIMIT == 4_096
    assert ProtocolBounds.MAX_ENV_KEYS == 128
    assert ProtocolBounds.MAX_ENV_VALUE_BYTES == 16 * 1024
    assert ProtocolBounds.MAX_ENV_TOTAL_BYTES == 64 * 1024


@pytest.mark.parametrize(
    "cls",
    [
        ReasonRef,
        ProjectId,
        MachineName,
        RuntimeId,
        InstanceId,
        HostId,
        TaskId,
        AttemptId,
        GroupName,
        AcquisitionId,
        OperationId,
        TxId,
        LaunchId,
        GatherId,
        BootId,
        RequestId,
        ScopeKey,
        BindingOwner,
        ProcessIdentity,
        Digest,
        Nonce,
        FencingToken,
        Revision,
        ExpectedRevision,
        Generation,
        Epoch,
        Incarnation,
        CasPrecondition,
        LaunchClaimant,
    ],
)
def test_all_value_objects_are_frozen_with_slots(cls: type) -> None:
    assert dataclasses.is_dataclass(cls)
    assert cls.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
    assert "__slots__" in cls.__dict__
    assert "__dict__" not in cls.__dict__


# ---------------------------------------------------------------------------
# errors.py
# ---------------------------------------------------------------------------


def test_authority_domain_and_error_hierarchy() -> None:
    assert {d.name: d.value for d in AuthorityDomain} == {
        "MACHINE": "M",
        "WORK": "W",
        "EXECUTION": "E",
        "GOVERNANCE": "G",
    }
    assert issubclass(ValidationError, QexpError)
    assert issubclass(ValidationError, ValueError)
    for err_cls in (
        InvariantViolationError,
        ConflictError,
        AuthorityStaleError,
        BudgetExhaustedError,
        FailClosedError,
    ):
        assert issubclass(err_cls, QexpError)

    caller_details = {"k": "v"}
    reason = ReasonRef("kernel.gather", "held_by_gather")
    err = QexpError(
        "some_code",
        "something failed",
        domain=AuthorityDomain.WORK,
        reason=reason,
        retryable=True,
        details=caller_details,
    )
    assert err.code == "some_code"
    assert err.message == "something failed"
    assert str(err) == "something failed"
    assert err.domain is AuthorityDomain.WORK
    assert err.reason == reason
    assert err.retryable is True
    assert isinstance(err.details, MappingProxyType)
    caller_details["k"] = "mutated"
    assert err.details["k"] == "v"
    with pytest.raises(TypeError):
        err.details["new"] = "nope"  # type: ignore[index]

    default_err = ValidationError("bad", "bad input")
    assert default_err.domain is None
    assert default_err.reason is None
    assert default_err.retryable is False
    assert isinstance(default_err.details, MappingProxyType)
    assert len(default_err.details) == 0


def test_reason_ref_valid_and_invalid() -> None:
    ref = ReasonRef("project.claim_v2", "held_by_gather")
    assert ref.qualified == "project.claim_v2:held_by_gather"
    assert ReasonRef("a" * 32, "z" * 64).qualified == f"{'a' * 32}:{'z' * 64}"

    for bad_ns in ("", "Bad Space", "Upper", "1abc", "_abc", "a" * 33, "ns:colon", "a b"):
        with pytest.raises(ValidationError) as exc_info:
            ReasonRef(bad_ns, "ok_code")
        assert exc_info.value.code == "invalid_reason_namespace"

    for bad_code in ("", "UPPER", "1bad", "_bad", "a-b", "a.b", "a" * 65, "a b"):
        with pytest.raises(ValidationError) as exc_info:
            ReasonRef("machine", bad_code)
        assert exc_info.value.code == "invalid_reason_code"

    with pytest.raises(ValidationError):
        ReasonRef(123, "ok")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ReasonRef("machine", 123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Scalar and string validators
# ---------------------------------------------------------------------------


def test_require_strict_int() -> None:
    assert require_strict_int(0, "x", min_value=0, max_value=10) == 0
    assert require_strict_int(10, "x", min_value=0, max_value=10) == 10
    for bad in (True, False, 1.0, "1", None, _FakeInt.ONE, _IntSubclass(1)):
        with pytest.raises(ValidationError) as exc_info:
            require_strict_int(bad, "x")
        assert exc_info.value.code == "expected_strict_int"
    with pytest.raises(ValidationError) as exc_info:
        require_strict_int(-1, "x", min_value=0)
    assert exc_info.value.code == "int_out_of_range"
    with pytest.raises(ValidationError) as exc_info:
        require_strict_int(11, "x", max_value=10)
    assert exc_info.value.code == "int_out_of_range"


def test_require_finite_float() -> None:
    assert require_finite_float(0, "x", min_value=0.0) == 0.0
    assert require_finite_float(1.5, "x", min_value=0.0, max_value=2.0) == 1.5
    for bad in (True, False, "1.5", None, _FakeInt.ONE):
        with pytest.raises(ValidationError) as exc_info:
            require_finite_float(bad, "x")
        assert exc_info.value.code == "expected_finite_float"
    for non_finite in (float("nan"), float("inf"), float("-inf"), 10**400):
        with pytest.raises(ValidationError) as exc_info:
            require_finite_float(non_finite, "x")
        assert exc_info.value.code == "non_finite_float"
    with pytest.raises(ValidationError) as exc_info:
        require_finite_float(-0.1, "x", min_value=0.0)
    assert exc_info.value.code == "float_out_of_range"
    with pytest.raises(ValidationError) as exc_info:
        require_finite_float(2.1, "x", max_value=2.0)
    assert exc_info.value.code == "float_out_of_range"


def test_require_strict_bool() -> None:
    assert require_strict_bool(True, "flag") is True
    assert require_strict_bool(False, "flag") is False
    for bad in (0, 1, "true", None, []):
        with pytest.raises(ValidationError) as exc_info:
            require_strict_bool(bad, "flag")
        assert exc_info.value.code == "expected_strict_bool"


def test_require_bounded_utf8() -> None:
    assert require_bounded_utf8("ok", "s", max_bytes=2) == "ok"
    assert require_bounded_utf8("", "s", max_bytes=4, allow_empty=True) == ""
    assert require_bounded_utf8("a\nb\tc", "s", max_bytes=10, reject_control=False) == "a\nb\tc"
    assert require_bounded_utf8("键", "s", max_bytes=3) == "键"

    with pytest.raises(ValidationError) as exc_info:
        require_bounded_utf8("键", "s", max_bytes=2)
    assert exc_info.value.code == "string_too_long"

    with pytest.raises(ValidationError) as exc_info:
        require_bounded_utf8("", "s", max_bytes=4)
    assert exc_info.value.code == "empty_string"

    with pytest.raises(ValidationError) as exc_info:
        require_bounded_utf8("a\x00b", "s", max_bytes=10, reject_control=False)
    assert exc_info.value.code == "nul_byte_forbidden"

    for surrogate in ("\ud800", "\udfff", "x\ud83dy"):
        with pytest.raises(ValidationError) as exc_info:
            require_bounded_utf8(surrogate, "s", max_bytes=32, reject_control=False)
        assert exc_info.value.code == "invalid_utf8"

    for ctrl in ("\x01", "\x1f", "\n", "\t", "\x7f", "\x80", "\x9f"):
        with pytest.raises(ValidationError) as exc_info:
            require_bounded_utf8(f"a{ctrl}b", "s", max_bytes=10, reject_control=True)
        assert exc_info.value.code == "control_char_forbidden"

    with pytest.raises(ValidationError):
        require_bounded_utf8(b"bytes", "s", max_bytes=10)


def test_require_identifier_uuid_hex_and_agent_version() -> None:
    assert require_identifier("abc_123.def-4", "id") == "abc_123.def-4"
    for bad in ("", ".", "..", "a/b", "a b", "é", "a" * 129, 42):
        with pytest.raises(ValidationError) as exc_info:
            require_identifier(bad, "id")
        assert exc_info.value.code == "invalid_identifier"

    assert require_canonical_uuid(_VALID_BOOT_UUID, "boot_id") == _VALID_BOOT_UUID
    for bad_uuid in (
        _VALID_BOOT_UUID.upper(),
        _VALID_BOOT_UUID.replace("-", ""),
        f"{{{_VALID_BOOT_UUID}}}",
        "not-a-uuid",
        "",
        123,
    ):
        with pytest.raises(ValidationError) as exc_info:
            require_canonical_uuid(bad_uuid, "boot_id")
        assert exc_info.value.code == "invalid_uuid"

    assert require_hex_token("0123abcd", "tok", min_length=8) == "0123abcd"
    assert require_hex_token(_VALID_NONCE, "tok", min_length=16, max_length=64) == _VALID_NONCE
    for bad_hex in ("0123ABCD", "0123abc", "0123abcde", "zzzzzzzz", "", 123):
        with pytest.raises(ValidationError) as exc_info:
            require_hex_token(bad_hex, "tok", min_length=8)
        assert exc_info.value.code == "invalid_hex_token"

    assert validate_agent_version("2.0.0-alpha.1+build7") == "2.0.0-alpha.1+build7"
    for bad_ver in ("", "v" * 65, "1.0 beta", "1.0\n", "1.0\x7f", "1.0\x85", "1.0\u200b", 123):
        with pytest.raises(ValidationError) as exc_info:
            validate_agent_version(bad_ver)
        assert exc_info.value.code == "invalid_agent_version"


def test_parse_gpu_id_list_and_canonical_gpu_ids() -> None:
    assert parse_gpu_id_list("0") == (0,)
    assert parse_gpu_id_list("3,0,2,1") == (0, 1, 2, 3)
    assert canonical_gpu_ids([]) == ()
    assert canonical_gpu_ids((i for i in [2, 0, 1])) == (0, 1, 2)

    for bad_raw in ("", " ", "0, 1", "0,", ",0", "0-2", "+0", "-1", "0,0", "０", "a", 0):
        with pytest.raises(ValidationError):
            parse_gpu_id_list(bad_raw)

    with pytest.raises(ValidationError) as exc_info:
        parse_gpu_id_list("9" * 5000)
    assert exc_info.value.code == "invalid_gpu_id_list"

    with pytest.raises(ValidationError):
        canonical_gpu_ids([], allow_empty=False)
    for bad_seq in ("01", b"01", {0: "a"}, [True], [-1], [1.0], [0, 0]):
        with pytest.raises(ValidationError):
            canonical_gpu_ids(bad_seq)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Entity IDs, ScopeKey, HostId, BindingOwner, ProcessIdentity, handoff carriers
# ---------------------------------------------------------------------------


def test_task_id_and_from_entropy() -> None:
    tid = TaskId.from_entropy(b"\x00" * 8)
    assert tid == TaskId("000000000000")
    tid_max = TaskId.from_entropy(b"\xff" * 8)
    assert tid_max == TaskId("zzzzzzzzzzzz")
    # High 4 bits ignored (60-bit mask).
    assert TaskId.from_entropy(b"\xf0" + b"\x00" * 7) == TaskId("000000000000")
    assert TaskId.from_entropy(b"\x01\x23\x45\x67\x89\xab\xcd\xef\x99") == TaskId.from_entropy(
        b"\x01\x23\x45\x67\x89\xab\xcd\xef"
    )
    assert TaskId("000000000001") < TaskId("000000000002")

    for bad in ("../escape1234", "ABCDEFGHJKMN", "0123456789il", "0123456789ou", "0123456789a", "0123456789abc", 1):
        with pytest.raises(ValidationError) as exc_info:
            TaskId(bad)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_task_id"

    for bad_entropy in (b"", b"\x00" * 7, "01234567", bytearray(8)):
        with pytest.raises(ValidationError) as exc_info:
            TaskId.from_entropy(bad_entropy)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_entropy"


def test_attempt_id_and_parse() -> None:
    aid = AttemptId.parse(f"{_VALID_TASK_ID}-attempt-12")
    assert aid.task_id == TaskId(_VALID_TASK_ID)
    assert aid.attempt_number == 12
    assert aid.value == f"{_VALID_TASK_ID}-attempt-12"
    assert AttemptId(TaskId(_VALID_TASK_ID), 2) < AttemptId(TaskId(_VALID_TASK_ID), 10)

    for bad in (
        f"{_VALID_TASK_ID}-attempt-0",
        f"{_VALID_TASK_ID}-attempt-01",
        f"{_VALID_TASK_ID}-attempt--1",
        "bad-attempt-1",
        f"{_VALID_TASK_ID}-att-1",
        123,
    ):
        with pytest.raises(ValidationError):
            AttemptId.parse(bad)  # type: ignore[arg-type]

    with pytest.raises(ValidationError) as exc_info:
        AttemptId.parse(f"{_VALID_TASK_ID}-attempt-{'9' * 5000}")
    assert exc_info.value.code == "invalid_attempt_id"

    with pytest.raises(ValidationError):
        AttemptId(TaskId(_VALID_TASK_ID), 0)
    with pytest.raises(ValidationError):
        AttemptId(TaskId(_VALID_TASK_ID), True)
    with pytest.raises(ValidationError):
        AttemptId(_VALID_TASK_ID, 1)  # type: ignore[arg-type]


def test_group_name_machine_name_host_id_and_other_entity_ids() -> None:
    assert GroupName("train_01.v2") < GroupName("train_02.v2")
    for bad_group in ("experiments", "qqtools_internal", ".hidden", "-flag", "a..b", "", "a" * 65, "a/b"):
        with pytest.raises(ValidationError) as exc_info:
            GroupName(bad_group)
        assert exc_info.value.code == "invalid_group_name"

    assert MachineName("gpu-01.lab") < MachineName("gpu-02.lab")
    for bad_machine in (".hidden", "-flag", "a..b", "", "a" * 65, "a/b"):
        with pytest.raises(ValidationError) as exc_info:
            MachineName(bad_machine)
        assert exc_info.value.code == "invalid_machine_name"

    assert HostId("node-01.cluster").value == "node-01.cluster"
    for bad_host in ("", ".", "..", "../host", "a/b", "a b", "h" * 129):
        with pytest.raises(ValidationError):
            HostId(bad_host)

    assert ProjectId("proj_1").value == "proj_1"
    assert RuntimeId(_VALID_RUNTIME_ID).value == _VALID_RUNTIME_ID
    assert InstanceId(_VALID_INSTANCE_ID).value == _VALID_INSTANCE_ID
    assert AcquisitionId("acq-1").value == "acq-1"
    assert OperationId("op-1").value == "op-1"
    assert TxId("tx-1").value == "tx-1"
    assert LaunchId("launch-1").value == "launch-1"
    assert GatherId("gather-1").value == "gather-1"
    assert BootId(_VALID_BOOT_UUID).value == _VALID_BOOT_UUID
    assert RequestId("req-1").value == "req-1"

    with pytest.raises(ValidationError):
        RuntimeId("a" * 32)
    with pytest.raises(ValidationError):
        InstanceId("a" * 64)
    with pytest.raises(ValidationError):
        BootId(_VALID_BOOT_UUID.upper())


def test_scope_key_accepts_only_eight_canonical_families() -> None:
    valid_keys = [
        "ready:catalog",
        "ready:gather.gpu-01",
        "ready:group.my_group",
        "ready:machine.node.1",
        "ready:standalone",
        "dep:graph",
        *(f"obs:{i:02x}" for i in range(16)),
        *(f"dep:{i:02x}" for i in range(16)),
    ]
    for raw in valid_keys:
        assert ScopeKey(raw).value == raw
    assert ScopeKey("dep:00") < ScopeKey("dep:0f")

    invalid_keys = [
        "",
        "ready:unknown",
        "ready:catalog.extra",
        "ready:standalone.extra",
        "ready:gather.",
        "ready:gather.-bad",
        "ready:gather.a..b",
        "ready:group.experiments",
        "ready:group.qqtools_internal",
        "ready:group..hidden",
        "ready:machine.-flag",
        "ready:machine.a..b",
        "obs:10",
        "obs:0F",
        "obs:0",
        "obs:000",
        "obs:ff",
        "dep:10",
        "dep:0F",
        "dep:0",
        "dep:graphs",
        "ready:catalog ",
        123,
    ]
    for raw in invalid_keys:
        with pytest.raises(ValidationError) as exc_info:
            ScopeKey(raw)  # type: ignore[arg-type]
        assert exc_info.value.code == "invalid_scope_key"


def test_binding_owner_process_identity_and_handoff_carriers() -> None:
    owner = BindingOwner(ProjectId("proj"), MachineName("gpu-01"), Incarnation("bind-1"))
    assert owner.project_id == ProjectId("proj")
    with pytest.raises(ValidationError):
        BindingOwner("proj", MachineName("gpu-01"), Incarnation("bind-1"))  # type: ignore[arg-type]

    p1 = _make_process_identity()
    p2 = _make_process_identity()
    p_no_wrapper = _make_process_identity(wrapper_pid=None, wrapper_start_ticks=None)
    p_other_host = _make_process_identity(host_id=HostId("host-xyz"))
    assert p1.matches(p2) is True
    assert p1.matches(p_no_wrapper) is False
    assert p1.matches(p_other_host) is False
    assert p1.matches("not-a-process") is False  # type: ignore[arg-type]

    with pytest.raises(ValidationError) as exc_info:
        _make_process_identity(wrapper_pid=1234, wrapper_start_ticks=None)
    assert exc_info.value.code == "invalid_process_identity"
    with pytest.raises(ValidationError) as exc_info:
        _make_process_identity(wrapper_pid=None, wrapper_start_ticks=10)
    assert exc_info.value.code == "invalid_process_identity"
    with pytest.raises(ValidationError):
        _make_process_identity(pid_ns=0)
    with pytest.raises(ValidationError):
        _make_process_identity(pid_ns=True)
    with pytest.raises(ValidationError):
        _make_process_identity(process_group_id=0)
    with pytest.raises(ValidationError):
        _make_process_identity(process_group_start_ticks=-1)

    claimant = _make_claimant()
    assert len(dataclasses.fields(claimant)) == 13
    assert claimant.wrapper_start_ticks == 56789
    with pytest.raises(ValidationError):
        _make_claimant(pid_ns=True)
    with pytest.raises(ValidationError):
        _make_claimant(wrapper_pid=0)
    with pytest.raises(ValidationError):
        _make_claimant(wrapper_start_ticks=-1)
    with pytest.raises(ValidationError):
        _make_claimant(host_id="host-abc")

    # Pure to_mapping() projections preserve exact wire keys and primitive values.
    p1_map = p1.to_mapping()
    assert p1_map == {
        "host_id": p1.host_id.value,
        "boot_id": p1.boot_id.value,
        "pid_ns": p1.pid_ns,
        "wrapper_pid": p1.wrapper_pid,
        "wrapper_start_ticks": p1.wrapper_start_ticks,
        "process_group_id": p1.process_group_id,
        "process_group_start_ticks": p1.process_group_start_ticks,
    }
    assert set(p1_map) == {f.name for f in dataclasses.fields(p1)}
    assert all(type(v) in (str, int) for v in p1_map.values())

    p_no_wrapper_map = p_no_wrapper.to_mapping()
    assert set(p_no_wrapper_map) == set(p1_map)
    assert p_no_wrapper_map["wrapper_pid"] is None
    assert p_no_wrapper_map["wrapper_start_ticks"] is None

    claimant_map = claimant.to_mapping()
    assert claimant_map == {
        "runtime_id": claimant.runtime_id.value,
        "project_id": claimant.project_id.value,
        "binding_gen": claimant.binding_gen.value,
        "acquisition_id": claimant.acquisition_id.value,
        "attempt_id": claimant.attempt_id.value,
        "fencing_token": claimant.fencing_token.value,
        "launch_id": claimant.launch_id.value,
        "runner_nonce": claimant.runner_nonce.value,
        "host_id": claimant.host_id.value,
        "boot_id": claimant.boot_id.value,
        "pid_ns": claimant.pid_ns,
        "wrapper_pid": claimant.wrapper_pid,
        "wrapper_start_ticks": claimant.wrapper_start_ticks,
    }
    assert set(claimant_map) == {f.name for f in dataclasses.fields(claimant)}
    assert all(type(v) in (str, int) for v in claimant_map.values())

    # Symmetric from_mapping() round-trips and strict key/type rejection.
    assert ProcessIdentity.from_mapping(p1_map) == p1
    assert ProcessIdentity.from_mapping(p_no_wrapper_map) == p_no_wrapper
    assert LaunchClaimant.from_mapping(claimant_map) == claimant

    with pytest.raises(ValidationError) as exc_info:
        ProcessIdentity.from_mapping(["not", "a", "mapping"])
    assert exc_info.value.code == "expected_mapping"

    bad_pi_extra = {**p1_map, "unexpected": 1}
    with pytest.raises(ValidationError) as exc_info:
        ProcessIdentity.from_mapping(bad_pi_extra)
    assert exc_info.value.code == "invalid_mapping_keys"

    bad_pi_missing = {k: v for k, v in p1_map.items() if k != "boot_id"}
    with pytest.raises(ValidationError) as exc_info:
        ProcessIdentity.from_mapping(bad_pi_missing)
    assert exc_info.value.code == "invalid_mapping_keys"

    bad_pi_non_str_key = {**bad_pi_missing, 123: p1_map["boot_id"]}
    with pytest.raises(ValidationError) as exc_info:
        ProcessIdentity.from_mapping(bad_pi_non_str_key)
    assert exc_info.value.code == "invalid_mapping_keys"

    bad_pi_type = {**p1_map, "pid_ns": True}
    with pytest.raises(ValidationError) as exc_info:
        ProcessIdentity.from_mapping(bad_pi_type)
    assert exc_info.value.code == "expected_strict_int"

    with pytest.raises(ValidationError) as exc_info:
        LaunchClaimant.from_mapping("not-a-mapping")
    assert exc_info.value.code == "expected_mapping"

    bad_claimant_missing = {k: v for k, v in claimant_map.items() if k != "launch_id"}
    with pytest.raises(ValidationError) as exc_info:
        LaunchClaimant.from_mapping(bad_claimant_missing)
    assert exc_info.value.code == "invalid_mapping_keys"

    bad_claimant_attempt = {**claimant_map, "attempt_id": "not-an-attempt"}
    with pytest.raises(ValidationError) as exc_info:
        LaunchClaimant.from_mapping(bad_claimant_attempt)
    assert exc_info.value.code == "invalid_attempt_id"

    assert [s.value for s in ConsumeLaunchStatus] == [
        "first_granted",
        "already_consumed",
        "revoked",
        "unknown",
    ]
    assert [s.value for s in TxSubjectKind] == [
        "commit_claim",
        "authorize_launch",
        "termination_signal",
        "terminal_attempt",
        "historical_terminal",
        "task_workload_mutation",
    ]
    assert [s.value for s in TxDecisionStatus] == [
        "committed",
        "sealed_rejected",
        "task_cleaned",
    ]


# ---------------------------------------------------------------------------
# Anti-ABA primitives
# ---------------------------------------------------------------------------


def test_anti_aba_primitives_forbid_cross_type_comparisons() -> None:
    assert FencingToken(1).next() == FencingToken(2)
    assert Revision(0).next() == Revision(1)
    assert Generation(1).next() == Generation(2)
    assert Epoch(0).next() == Epoch(1)

    assert (Revision(1) == Generation(1)) is False
    assert (Revision(1) == Epoch(1)) is False
    assert (Revision(1) == FencingToken(1)) is False
    assert (Revision(1) == 1) is False
    assert (Generation(1) == Epoch(1)) is False
    assert (Digest(_VALID_DIGEST) == Nonce(_VALID_DIGEST)) is False
    assert (Incarnation(_VALID_DIGEST) == Digest(_VALID_DIGEST)) is False
    assert (Incarnation("abc") == "abc") is False

    for left, right in (
        (Revision(1), Epoch(2)),
        (Revision(1), Generation(2)),
        (Revision(1), FencingToken(2)),
        (Revision(1), 2),
        (Generation(1), Epoch(2)),
        (ExpectedRevision(Revision(1)), ExpectedRevision(Revision(2))),
        (Incarnation("a"), Incarnation("b")),
        (Digest(_VALID_DIGEST), Digest("b" * 64)),
        (Nonce(_VALID_NONCE), Nonce("f" * 16)),
    ):
        with pytest.raises(TypeError):
            _ = left < right  # type: ignore[operator]

    with pytest.raises(ValidationError) as exc_info:
        ExpectedRevision(1)  # type: ignore[arg-type]
    assert exc_info.value.code == "invalid_expected_revision"

    exp = ExpectedRevision(Revision(5))
    assert exp.matches(Revision(5)) is True
    assert exp.matches(Revision(6)) is False
    with pytest.raises(ValidationError) as exc_info:
        exp.matches(5)  # type: ignore[arg-type]
    assert exc_info.value.code == "type_mismatch"
    with pytest.raises(ValidationError) as exc_info:
        exp.matches(Generation(5))  # type: ignore[arg-type]
    assert exc_info.value.code == "type_mismatch"

    for bad_cls, bad_val in (
        (FencingToken, True),
        (FencingToken, 0),
        (Revision, True),
        (Revision, -1),
        (Generation, True),
        (Generation, 0),
        (Epoch, True),
        (Epoch, -1),
        (Nonce, "a" * 15),
        (Nonce, "a" * 65),
        (Digest, "A" * 64),
        (Incarnation, ".."),
    ):
        with pytest.raises(ValidationError):
            bad_cls(bad_val)  # type: ignore[arg-type]


def test_cas_precondition_matches_and_blocks_aba() -> None:
    inc_a = Incarnation("cell-a")
    inc_b = Incarnation("cell-b")
    tok_2 = FencingToken(2)
    tok_3 = FencingToken(3)
    pre = CasPrecondition(ExpectedRevision(Revision(5)), incarnation=inc_a, fencing_token=tok_2)

    assert pre.satisfied_by(actual_revision=Revision(5), actual_incarnation=inc_a, actual_token=tok_2) is True
    # Recreated cell with same revision but different incarnation.
    assert pre.satisfied_by(actual_revision=Revision(5), actual_incarnation=inc_b, actual_token=tok_2) is False
    assert pre.satisfied_by(actual_revision=Revision(5), actual_incarnation=None, actual_token=tok_2) is False
    assert pre.satisfied_by(actual_revision=Revision(5), actual_incarnation=inc_a, actual_token=tok_3) is False
    assert pre.satisfied_by(actual_revision=Revision(6), actual_incarnation=inc_a, actual_token=tok_2) is False
    with pytest.raises(ValidationError):
        pre.satisfied_by(actual_revision=5, actual_incarnation=inc_a, actual_token=tok_2)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Sharding & machine subset ID
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("task-alpha", {1: 0, 7: 4, 16: 2, 64: 34, 257: 184}),
        ("0123456789ab", {1: 0, 7: 4, 16: 4, 64: 52, 257: 194}),
        ("unicode-键", {1: 0, 7: 4, 16: 7, 64: 23, 257: 187}),
    ],
)
def test_stable_shard_index_fixed_vectors(key: str, expected: dict[int, int]) -> None:
    for shard_count, expected_idx in expected.items():
        actual = stable_shard_index(key, shard_count)
        assert actual == expected_idx
        assert 0 <= actual < shard_count


def test_stable_shard_index_rejects_invalid_inputs() -> None:
    for bad_count in (0, -1, True, 1.0, (1 << 31) + 1):
        with pytest.raises(ValidationError):
            stable_shard_index("k", bad_count)  # type: ignore[arg-type]
    for bad_key in ("", "a\x00b", "x" * 1025, 123):
        with pytest.raises(ValidationError):
            stable_shard_index(bad_key, 16)  # type: ignore[arg-type]


def test_machine_subset_id_deterministic_and_validated() -> None:
    m_a = MachineName("gpu-a")
    m_b = MachineName("gpu-b")
    assert machine_subset_id([m_b, m_a, m_a]) == "a24794f3c933"
    assert machine_subset_id([m_a, m_b]) == "a24794f3c933"

    with pytest.raises(ValidationError):
        machine_subset_id([])
    with pytest.raises(ValidationError):
        machine_subset_id([m_a])
    with pytest.raises(ValidationError):
        machine_subset_id([m_a, m_a])
    with pytest.raises(ValidationError):
        machine_subset_id(["gpu-a", "gpu-b"])  # type: ignore[list-item]
