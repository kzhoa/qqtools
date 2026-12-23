"""ST-07 unit tests for ``storage.codec`` and ``storage.errors``."""

from __future__ import annotations

import errno
import hashlib
import math
from pathlib import Path
from types import MappingProxyType

import pytest

from qqtools.plugins.qexp import storage
from qqtools.plugins.qexp.storage import codec
from qqtools.plugins.qexp.storage.codec import (
    DEFAULT_MAX_JSON_DEPTH,
    MappingKeyDiff,
    StrictJsonCodec,
    canonical_json_bytes,
    canonical_json_digest,
    decode_strict_json,
    decode_strict_json_object,
    encoded_json_size,
    freeze_json_value,
    inspect_mapping_keys,
    require_mapping_exact_keys,
    require_strict_bool,
    require_strict_int,
    require_strict_str,
    thaw_json_value,
)
from qqtools.plugins.qexp.storage.errors import (
    AlreadyExistsError,
    AtomicReplaceError,
    BlobCorruptionError,
    CausalVerificationIndeterminateError,
    CellDurabilityError,
    InvalidFileTypeError,
    IoBoundaryViolationError,
    JournalCorruptionError,
    LockFileReplacedError,
    LockOrderViolationError,
    MountQualificationError,
    MutationFenceError,
    OsProbeError,
    ReadOnlyViolationError,
    RecordSizeError,
    StorageConfigurationError,
    StorageError,
    StrictJsonError,
    SymlinkRejectedError,
)


def _nested_dict(depth: int) -> dict[str, object]:
    cur: dict[str, object] = {}
    for i in range(depth - 1):
        cur = {f"k{i}": cur}
    return cur


def _nested_list(depth: int) -> list[object]:
    cur: list[object] = []
    for _ in range(depth - 1):
        cur = [cur]
    return cur


def _nested_dict_json(depth: int) -> bytes:
    return (b'{"a":' * depth) + b"1" + (b"}" * depth)


def _nested_list_json(depth: int) -> bytes:
    return (b"[" * depth) + b"1" + (b"]" * depth)


class TestCanonicalEncoding:
    def test_canonical_bytes_sorting_compact_and_unicode(self) -> None:
        payload = {"b": 2, "a": {"z": "中文", "y": "🚀", "x": [True, False, None, 1.5]}}
        encoded = canonical_json_bytes(payload)
        assert encoded == '{"a":{"x":[true,false,null,1.5],"y":"🚀","z":"中文"},"b":2}'.encode()
        assert b"\\u4e2d" not in encoded
        assert b": " not in encoded
        assert b", " not in encoded
        assert encoded_json_size(payload) == len(encoded)
        assert canonical_json_digest(payload) == hashlib.sha256(encoded).hexdigest()

    def test_digest_deterministic_across_key_order(self) -> None:
        first = {"beta": 1, "alpha": {"d": 4, "c": "测试"}}
        second = {"alpha": {"c": "测试", "d": 4}, "beta": 1}
        assert canonical_json_bytes(first) == canonical_json_bytes(second)
        assert canonical_json_digest(first) == canonical_json_digest(second)

    def test_encode_accepts_mapping_proxy(self) -> None:
        payload = MappingProxyType({"k": MappingProxyType({"nested": (1, 2)})})
        encoded = canonical_json_bytes(payload)
        assert encoded == b'{"k":{"nested":[1,2]}}'
        assert canonical_json_digest(payload) == canonical_json_digest({"k": {"nested": [1, 2]}})

    def test_encode_pretty_bytes_format(self) -> None:
        c = StrictJsonCodec()
        payload = {"b": "值", "a": 1}
        pretty = c.encode_pretty_bytes(payload)
        assert pretty == '{\n  "a": 1,\n  "b": "值"\n}\n'.encode()
        assert pretty.endswith(b"\n")

    def test_encode_rejects_non_finite_floats(self) -> None:
        c = StrictJsonCodec()
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(StrictJsonError) as exc_info:
                c.encode_canonical_bytes({"v": bad}, record_type="metrics")
            assert exc_info.value.reason == "non_finite_number"
            assert exc_info.value.record_type == "metrics"

            with pytest.raises(StrictJsonError) as exc_info_pretty:
                c.encode_pretty_bytes([bad], record_type="metrics")
            assert exc_info_pretty.value.reason == "non_finite_number"

            with pytest.raises(StrictJsonError) as exc_info_key:
                c.encode_canonical_bytes({bad: 1}, record_type="metrics")
            assert exc_info_key.value.reason == "non_finite_number"

    def test_encode_rejects_lone_surrogate(self) -> None:
        c = StrictJsonCodec()
        with pytest.raises(StrictJsonError) as exc_info:
            c.encode_canonical_bytes({"s": "\ud800"}, record_type="bad_utf8")
        assert exc_info.value.reason == "invalid_utf8"
        assert exc_info.value.record_type == "bad_utf8"

    def test_encode_size_limit_raises_record_size_error(self) -> None:
        c = StrictJsonCodec()
        payload = {"key": "value"}
        exact = c.encode_canonical_bytes(payload)
        assert c.encode_canonical_bytes(payload, max_bytes=len(exact)) == exact

        with pytest.raises(RecordSizeError) as exc_info:
            c.encode_canonical_bytes(payload, max_bytes=len(exact) - 1, record_type="cell_payload")
        assert exc_info.value.record_type == "cell_payload"
        assert exc_info.value.actual_bytes == len(exact)
        assert exc_info.value.limit_bytes == len(exact) - 1

        pretty = c.encode_pretty_bytes(payload)
        with pytest.raises(RecordSizeError) as exc_pretty:
            c.encode_pretty_bytes(payload, max_bytes=len(pretty) - 1, record_type="config")
        assert exc_pretty.value.record_type == "config"
        assert exc_pretty.value.actual_bytes == len(pretty)
        assert exc_pretty.value.limit_bytes == len(pretty) - 1

    def test_encode_rejects_cyclic_container(self) -> None:
        c = StrictJsonCodec(max_depth=16)
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        with pytest.raises(StrictJsonError) as exc_info:
            c.encode_canonical_bytes(cyclic, record_type="cycle")
        assert exc_info.value.reason == "max_depth_exceeded"


class TestStrictDecoding:
    def test_preserves_legitimate_booleans(self) -> None:
        raw = b'{"enabled":true,"disabled":false,"items":[true,false,1,0]}'
        decoded = decode_strict_json_object(raw, max_bytes=1024)
        assert decoded["enabled"] is True
        assert decoded["disabled"] is False
        assert decoded["items"][0] is True
        assert decoded["items"][1] is False
        assert type(decoded["items"][2]) is int
        assert type(decoded["items"][3]) is int

    @pytest.mark.parametrize(
        "raw",
        [
            b'{"a":1,"a":2}',
            b'{"outer":{"inner":1,"inner":2}}',
            b'[{"x":true,"x":false}]',
        ],
    )
    def test_rejects_duplicate_keys(self, raw: bytes) -> None:
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json(raw, max_bytes=1024, record_type="dup_test")
        assert exc_info.value.reason == "duplicate_key"
        assert exc_info.value.record_type == "dup_test"

    @pytest.mark.parametrize(
        "raw",
        [
            b'{"v":NaN}',
            b'{"v":Infinity}',
            b'{"v":-Infinity}',
            b"[NaN]",
            b"[Infinity]",
            b"[-Infinity]",
            b'{"n":1e999}',
            b'{"n":-1e999}',
            b"1e999",
            b'{"a":[1e999]}',
        ],
    )
    def test_rejects_non_finite_constants(self, raw: bytes) -> None:
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json(raw, max_bytes=1024, record_type="nan_test")
        assert exc_info.value.reason == "non_finite_number"
        assert exc_info.value.record_type == "nan_test"

    def test_accepts_near_limit_finite_float(self) -> None:
        raw = b'{"n":1.7976931348623157e308}'
        decoded = decode_strict_json_object(raw, max_bytes=64, record_type="finite_float")
        assert decoded == {"n": 1.7976931348623157e308}
        assert math.isfinite(decoded["n"])

    def test_byte_limit_precedence_over_non_finite_float(self) -> None:
        raw = b'{"n":1e999}'
        with pytest.raises(RecordSizeError) as exc_info:
            decode_strict_json_object(raw, max_bytes=len(raw) - 1, record_type="overflow_limit")
        assert exc_info.value.record_type == "overflow_limit"
        assert exc_info.value.actual_bytes == len(raw)
        assert exc_info.value.limit_bytes == len(raw) - 1

    def test_decoded_tree_validation_rejects_non_finite_float(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(codec.json, "loads", lambda *args, **kwargs: {"n": float("inf")})
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json_object(b'{"n":1}', max_bytes=64, record_type="defense_in_depth")
        assert exc_info.value.reason == "non_finite_number"
        assert exc_info.value.record_type == "defense_in_depth"

        monkeypatch.setattr(codec.json, "loads", lambda *args, **kwargs: float("-inf"))
        with pytest.raises(StrictJsonError) as exc_scalar:
            decode_strict_json(b"1", max_bytes=64, record_type="defense_in_depth_scalar")
        assert exc_scalar.value.reason == "non_finite_number"
        assert exc_scalar.value.record_type == "defense_in_depth_scalar"

    def test_rejects_invalid_utf8(self) -> None:
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json(b'{"k":"\xff\xfe"}', max_bytes=1024, record_type="utf8_test")
        assert exc_info.value.reason == "invalid_utf8"
        assert exc_info.value.record_type == "utf8_test"

    @pytest.mark.parametrize(
        "raw",
        [
            b'"\\ud800"',
            b'{"k":"\\ud800"}',
            b'{"\\ud800":1}',
            b'["\\udfff"]',
        ],
    )
    def test_rejects_decoded_lone_surrogates(self, raw: bytes) -> None:
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json(raw, max_bytes=1024, record_type="surrogate_test")
        assert exc_info.value.reason == "invalid_utf8"
        assert exc_info.value.record_type == "surrogate_test"

    def test_accepts_valid_surrogate_pair_and_round_trips(self) -> None:
        raw = b'{"emoji":"\\ud83d\\ude80"}'
        decoded = decode_strict_json_object(raw, max_bytes=1024)
        assert decoded == {"emoji": "🚀"}
        assert canonical_json_bytes(decoded) == '{"emoji":"🚀"}'.encode()

    def test_large_integer_conversion_limit_translated_with_size_precedence(self) -> None:
        raw = b'{"n":' + (b"9" * 4500) + b"}"
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json_object(raw, max_bytes=len(raw) + 16, record_type="huge_int")
        assert exc_info.value.reason == "syntax_error"
        assert exc_info.value.record_type == "huge_int"

        with pytest.raises(RecordSizeError) as exc_size:
            decode_strict_json_object(raw, max_bytes=1024, record_type="huge_int_limit")
        assert exc_size.value.record_type == "huge_int_limit"
        assert exc_size.value.actual_bytes == len(raw)
        assert exc_size.value.limit_bytes == 1024

    @pytest.mark.parametrize(
        "raw",
        [
            b"",
            b"{",
            b'{"a":1,}',
            b'{"a":1} trailing',
            b"undefined",
        ],
    )
    def test_rejects_syntax_errors(self, raw: bytes) -> None:
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json(raw, max_bytes=1024, record_type="syntax_test")
        assert exc_info.value.reason == "syntax_error"
        assert exc_info.value.record_type == "syntax_test"

    def test_size_limit_checked_before_utf8_and_syntax(self) -> None:
        oversized_garbage = b"\xff" * 64
        with pytest.raises(RecordSizeError) as exc_info:
            decode_strict_json(oversized_garbage, max_bytes=16, record_type="oversized")
        assert exc_info.value.record_type == "oversized"
        assert exc_info.value.actual_bytes == 64
        assert exc_info.value.limit_bytes == 16

        with pytest.raises(RecordSizeError) as exc_obj:
            decode_strict_json_object(b'{"a":1}', max_bytes=4, record_type="obj_limit")
        assert exc_obj.value.record_type == "obj_limit"
        assert exc_obj.value.actual_bytes == 7
        assert exc_obj.value.limit_bytes == 4

    @pytest.mark.parametrize("raw", [b"[]", b'"hello"', b"42", b"true", b"null"])
    def test_decode_object_rejects_non_object(self, raw: bytes) -> None:
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json_object(raw, max_bytes=128, record_type="obj_check")
        assert exc_info.value.reason == "not_json_object"
        assert exc_info.value.record_type == "obj_check"

    @pytest.mark.parametrize("max_depth", [DEFAULT_MAX_JSON_DEPTH, 16])
    def test_max_depth_enforced_consistently_on_encode_and_decode(self, max_depth: int) -> None:
        c = StrictJsonCodec(max_depth=max_depth)
        assert DEFAULT_MAX_JSON_DEPTH == 32

        # Exactly max_depth succeeds for dicts and lists
        ok_dict = _nested_dict(max_depth)
        encoded_dict = c.encode_canonical_bytes(ok_dict)
        assert c.decode_object(encoded_dict, max_bytes=1024) == ok_dict

        ok_list = _nested_list(max_depth)
        encoded_list = c.encode_canonical_bytes(ok_list)
        assert c.decode_bytes(encoded_list, max_bytes=1024) == ok_list

        # max_depth + 1 fails on encode and decode
        too_deep_dict = _nested_dict(max_depth + 1)
        with pytest.raises(StrictJsonError) as exc_enc_d:
            c.encode_canonical_bytes(too_deep_dict, record_type="depth_enc")
        assert exc_enc_d.value.reason == "max_depth_exceeded"

        with pytest.raises(StrictJsonError) as exc_dec_d:
            decode_strict_json_object(_nested_dict_json(max_depth + 1), max_bytes=4096, max_depth=max_depth)
        assert exc_dec_d.value.reason == "max_depth_exceeded"

        too_deep_list = _nested_list(max_depth + 1)
        with pytest.raises(StrictJsonError) as exc_enc_l:
            c.encode_canonical_bytes(too_deep_list, record_type="depth_enc")
        assert exc_enc_l.value.reason == "max_depth_exceeded"

        with pytest.raises(StrictJsonError) as exc_dec_l:
            decode_strict_json(_nested_list_json(max_depth + 1), max_bytes=4096, max_depth=max_depth)
        assert exc_dec_l.value.reason == "max_depth_exceeded"

    def test_extreme_nesting_raises_max_depth_not_recursion_error(self) -> None:
        raw = _nested_list_json(5000)
        with pytest.raises(StrictJsonError) as exc_info:
            decode_strict_json(raw, max_bytes=len(raw) + 16, record_type="extreme")
        assert exc_info.value.reason == "max_depth_exceeded"

    def test_invalid_max_depth_rejected(self) -> None:
        for bad in (0, -1, True):
            with pytest.raises(ValueError):
                StrictJsonCodec(max_depth=bad)  # type: ignore[arg-type]


class TestStrictNumericValidators:
    def test_require_strict_int(self) -> None:
        assert StrictJsonCodec.require_strict_int(0) == 0
        assert StrictJsonCodec.require_strict_int(-7) == -7
        assert StrictJsonCodec.require_strict_int(42) == 42

        for bad_bool in (True, False):
            with pytest.raises(StrictJsonError) as exc_info:
                StrictJsonCodec.require_strict_int(bad_bool, field_name="rev")
            assert exc_info.value.reason == "bool_as_int"
            assert exc_info.value.record_type == "rev"

        for bad_type in (1.0, "1", None, [], {}):
            with pytest.raises(StrictJsonError) as exc_info:
                StrictJsonCodec.require_strict_int(bad_type, field_name="rev")
            assert exc_info.value.reason == "invalid_number_type"
            assert exc_info.value.record_type == "rev"

    def test_require_finite_float(self) -> None:
        assert StrictJsonCodec.require_finite_float(0) == 0.0
        assert StrictJsonCodec.require_finite_float(3) == 3.0
        assert math.isclose(StrictJsonCodec.require_finite_float(-2.5), -2.5)

        for bad_bool in (True, False):
            with pytest.raises(StrictJsonError) as exc_info:
                StrictJsonCodec.require_finite_float(bad_bool, field_name="timeout")
            assert exc_info.value.reason == "bool_as_int"
            assert exc_info.value.record_type == "timeout"

        for bad_num in (float("nan"), float("inf"), float("-inf"), 10**400):
            with pytest.raises(StrictJsonError) as exc_info:
                StrictJsonCodec.require_finite_float(bad_num, field_name="timeout")
            assert exc_info.value.reason == "non_finite_number"
            assert exc_info.value.record_type == "timeout"

        for bad_type in ("1.5", None, [], {}):
            with pytest.raises(StrictJsonError) as exc_info:
                StrictJsonCodec.require_finite_float(bad_type, field_name="timeout")
            assert exc_info.value.reason == "invalid_number_type"
            assert exc_info.value.record_type == "timeout"


class TestStorageErrorsAndExports:
    @pytest.mark.parametrize(
        ("stage", "expected_outcome"),
        [
            ("pre_replace", "not_replaced"),
            ("replace_unknown", "replacement_unknown"),
            ("post_replace", "durability_unknown"),
        ],
    )
    def test_atomic_replace_error_contract(self, stage: str, expected_outcome: str) -> None:
        orig = OSError(errno.EIO, "disk fault", "/tmp/target.json")
        err = AtomicReplaceError(stage, orig)  # type: ignore[arg-type]
        assert isinstance(err, OSError)
        assert not isinstance(err, StorageError)
        assert err.stage == stage
        assert err.outcome == expected_outcome
        assert err.original_exception is orig
        assert err.errno == errno.EIO
        assert err.filename == "/tmp/target.json"

    def test_atomic_replace_error_rejects_unknown_stage(self) -> None:
        with pytest.raises(ValueError):
            AtomicReplaceError("invalid_stage", OSError("boom"))  # type: ignore[arg-type]

    def test_atomic_replace_error_without_errno(self) -> None:
        orig = OSError("plain os error")
        err = AtomicReplaceError("pre_replace", orig)
        assert err.stage == "pre_replace"
        assert err.outcome == "not_replaced"
        assert err.errno is None
        assert "pre_replace" in str(err)

    def test_io_boundary_violation_error_attributes(self) -> None:
        p = Path("/mnt/shared/.qexp/tasks")
        err = IoBoundaryViolationError(p, "forbidden_shared_root")
        assert isinstance(err, StorageError)
        assert err.path == p
        assert err.reason == "forbidden_shared_root"
        assert "forbidden_shared_root" in str(err)

    def test_all_storage_error_subclasses_inherit_storage_error(self) -> None:
        for cls in (
            StorageConfigurationError,
            MutationFenceError,
            ReadOnlyViolationError,
            IoBoundaryViolationError,
            RecordSizeError,
            StrictJsonError,
            SymlinkRejectedError,
            InvalidFileTypeError,
            AlreadyExistsError,
            LockOrderViolationError,
            LockFileReplacedError,
            CellDurabilityError,
            CausalVerificationIndeterminateError,
            BlobCorruptionError,
            JournalCorruptionError,
            OsProbeError,
            MountQualificationError,
        ):
            assert issubclass(cls, StorageError)

    def test_exports_do_not_leak_json_module(self) -> None:
        assert "json" not in codec.__all__
        assert "json" not in storage.__all__
        assert set(codec.__all__) == {
            "DEFAULT_MAX_JSON_DEPTH",
            "MappingKeyDiff",
            "StrictJsonCodec",
            "canonical_json_bytes",
            "canonical_json_digest",
            "decode_strict_json",
            "decode_strict_json_object",
            "encoded_json_size",
            "freeze_json_value",
            "inspect_mapping_keys",
            "require_mapping_exact_keys",
            "require_strict_bool",
            "require_strict_int",
            "require_strict_str",
            "thaw_json_value",
        }


class TestStrictMappingAndScalarValidators:
    def test_inspect_mapping_keys_exact_and_optional(self) -> None:
        diff = inspect_mapping_keys(MappingProxyType({"a": 1, "b": 2}), ("a",), optional=("b", "c"))
        assert isinstance(diff, MappingKeyDiff)
        assert diff.is_exact is True
        assert diff == MappingKeyDiff(unknown=(), missing=(), non_string_key_types=())

    def test_inspect_mapping_keys_diffs_and_non_string_keys(self) -> None:
        diff = inspect_mapping_keys(
            {"a": 1, "z": 2, "x": 3, 1: 4, (2,): 5, 9: 6},
            ("c", "a", "b"),
            optional=("opt",),
        )
        assert diff.is_exact is False
        assert diff.unknown == ("x", "z")
        assert diff.missing == ("b", "c")
        assert diff.non_string_key_types == ("int", "tuple")

    def test_require_mapping_exact_keys_accepts_and_rejects(self) -> None:
        proxy = MappingProxyType({"a": 1, "opt": 2})
        assert require_mapping_exact_keys(proxy, ("a",), optional=("opt",), record_type="rec") is proxy

        with pytest.raises(StrictJsonError) as exc_non_obj:
            require_mapping_exact_keys(["a"], ("a",), record_type="rec")
        assert exc_non_obj.value.reason == "not_json_object"
        assert exc_non_obj.value.record_type == "rec"

        for bad in ({"a": 1, "extra": 2}, {"opt": 2}, {1: "bad", "a": 1}):
            with pytest.raises(StrictJsonError) as exc_keys:
                require_mapping_exact_keys(bad, ("a",), optional=("opt",), record_type="rec")
            assert exc_keys.value.reason == "invalid_object_keys"
            assert exc_keys.value.record_type == "rec"

    def test_require_strict_str(self) -> None:
        assert require_strict_str("") == ""
        assert require_strict_str("中文🚀", non_empty=True, max_bytes=10) == "中文🚀"

        for bad_type in (None, 123, b"bytes", []):
            with pytest.raises(StrictJsonError) as exc_type:
                require_strict_str(bad_type, field_name="name")
            assert exc_type.value.reason == "invalid_field_type"
            assert exc_type.value.record_type == "name"

        for bad_utf8 in ("a\x00b", "\ud800"):
            with pytest.raises(StrictJsonError) as exc_utf8:
                require_strict_str(bad_utf8, field_name="name")
            assert exc_utf8.value.reason == "invalid_utf8"
            assert exc_utf8.value.record_type == "name"

        with pytest.raises(StrictJsonError) as exc_empty:
            require_strict_str("", field_name="name", non_empty=True)
        assert exc_empty.value.reason == "invalid_field_type"

        with pytest.raises(RecordSizeError) as exc_size:
            require_strict_str("中文", field_name="name", max_bytes=5)
        assert exc_size.value.actual_bytes == 6
        assert exc_size.value.limit_bytes == 5

    def test_require_strict_bool(self) -> None:
        assert require_strict_bool(True) is True
        assert require_strict_bool(False) is False
        for bad in (0, 1, "true", None):
            with pytest.raises(StrictJsonError) as exc_info:
                require_strict_bool(bad, field_name="enabled")
            assert exc_info.value.reason == "invalid_field_type"
            assert exc_info.value.record_type == "enabled"

    def test_require_strict_int_bounds_and_types(self) -> None:
        assert require_strict_int(0, min_value=0, max_value=10) == 0
        assert require_strict_int(10, min_value=0, max_value=10) == 10

        for bad_bool in (True, False):
            with pytest.raises(StrictJsonError) as exc_bool:
                require_strict_int(bad_bool, field_name="count")
            assert exc_bool.value.reason == "bool_as_int"
            assert exc_bool.value.record_type == "count"

        for bad in (1.0, "1", -1, 11):
            with pytest.raises(StrictJsonError) as exc_bad:
                require_strict_int(bad, field_name="count", min_value=0, max_value=10)
            assert exc_bad.value.reason == "invalid_number_type"
            assert exc_bad.value.record_type == "count"


class TestFreezeThawJsonValue:
    def test_freeze_thaw_roundtrip_and_immutability(self) -> None:
        nested_list = [1, 2.5, True, False, None, "中文"]
        source = {
            "scalar": 0,
            "flag": True,
            "proxy": MappingProxyType({"k": (10, nested_list)}),
            "seq": nested_list,
        }
        frozen = freeze_json_value(source)
        assert type(frozen) is MappingProxyType
        assert type(frozen["proxy"]) is MappingProxyType
        assert type(frozen["proxy"]["k"]) is tuple
        assert type(frozen["seq"]) is tuple
        assert frozen["scalar"] == 0 and type(frozen["scalar"]) is int
        assert frozen["flag"] is True and type(frozen["flag"]) is bool
        assert frozen["proxy"]["k"][1][2] is True
        assert frozen["proxy"]["k"][1][3] is False

        with pytest.raises(TypeError):
            frozen["scalar"] = 99  # type: ignore[index]
        with pytest.raises(TypeError):
            frozen["proxy"]["k"] = ()  # type: ignore[index]

        # Mutating original input does not affect frozen snapshot.
        nested_list.append("mutated")
        source["scalar"] = 99
        assert frozen["scalar"] == 0
        assert frozen["seq"] == (1, 2.5, True, False, None, "中文")

        thawed = thaw_json_value(frozen)
        assert type(thawed) is dict
        assert type(thawed["proxy"]) is dict
        assert type(thawed["proxy"]["k"]) is list
        assert type(thawed["seq"]) is list
        assert thawed["seq"][2] is True
        assert type(thawed["seq"][0]) is int

        # Mutating thawed output does not affect frozen snapshot.
        thawed["seq"].append("extra")
        assert frozen["seq"] == (1, 2.5, True, False, None, "中文")
        assert canonical_json_bytes(thawed["proxy"]) == canonical_json_bytes(frozen["proxy"])

    def test_rejects_non_finite_floats_in_freeze_and_thaw(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(StrictJsonError) as exc_freeze:
                freeze_json_value({"v": bad}, field_name="metrics")
            assert exc_freeze.value.reason == "non_finite_number"
            assert exc_freeze.value.record_type == "metrics.v"

            with pytest.raises(StrictJsonError) as exc_thaw:
                thaw_json_value(MappingProxyType({"v": bad}), field_name="metrics")
            assert exc_thaw.value.reason == "non_finite_number"
            assert exc_thaw.value.record_type == "metrics.v"

    def test_rejects_cycles_and_allows_shared_dag(self) -> None:
        shared = [1, 2]
        dag = {"a": shared, "b": shared}
        frozen = freeze_json_value(dag)
        assert frozen["a"] == (1, 2)
        assert frozen["b"] == (1, 2)

        cyclic_dict: dict[str, object] = {}
        cyclic_dict["self"] = cyclic_dict
        with pytest.raises(StrictJsonError) as exc_dict:
            freeze_json_value(cyclic_dict)
        assert exc_dict.value.reason == "max_depth_exceeded"
        assert "cyclic" in str(exc_dict.value)

        cyclic_list: list[object] = []
        cyclic_list.append(cyclic_list)
        with pytest.raises(StrictJsonError) as exc_list:
            thaw_json_value(cyclic_list)
        assert exc_list.value.reason == "max_depth_exceeded"
        assert "cyclic" in str(exc_list.value)

    def test_max_depth_boundary_and_validation(self) -> None:
        assert freeze_json_value({"a": 1}, max_depth=1) == MappingProxyType({"a": 1})
        assert freeze_json_value(42, max_depth=1) == 42
        with pytest.raises(StrictJsonError) as exc_info:
            freeze_json_value({"a": [1]}, max_depth=1)
        assert exc_info.value.reason == "max_depth_exceeded"
        assert freeze_json_value({"a": [1]}, max_depth=2) == MappingProxyType({"a": (1,)})

        for bad_depth in (0, -1, True, 1.5, "64"):
            with pytest.raises(ValueError, match="max_depth"):
                freeze_json_value({}, max_depth=bad_depth)  # type: ignore[arg-type]

    def test_rejects_non_string_keys_and_unsupported_types(self) -> None:
        class _StrSub(str):
            pass

        for bad_key in (1, (1, 2), True, None, 1.5, _StrSub("k")):
            with pytest.raises(StrictJsonError) as exc_key:
                freeze_json_value({bad_key: "v"})
            assert exc_key.value.reason == "invalid_object_keys"

            with pytest.raises(StrictJsonError) as exc_thaw_key:
                thaw_json_value(MappingProxyType({bad_key: "v"}))
            assert exc_thaw_key.value.reason == "invalid_object_keys"

        for bad_val in (b"bytes", bytearray(b"x"), memoryview(b"x"), {1, 2}, object(), _StrSub("s")):
            with pytest.raises(StrictJsonError) as exc_val:
                freeze_json_value(bad_val)
            assert exc_val.value.reason == "invalid_field_type"

            with pytest.raises(StrictJsonError) as exc_thaw_val:
                thaw_json_value(bad_val)
            assert exc_thaw_val.value.reason == "invalid_field_type"

        with pytest.raises(StrictJsonError) as exc_surr:
            freeze_json_value({"\ud800": 1})
        assert exc_surr.value.reason == "invalid_utf8"

        with pytest.raises(StrictJsonError) as exc_surr_val:
            freeze_json_value("\ud800")
        assert exc_surr_val.value.reason == "invalid_utf8"

    def test_bool_vs_int_distinction(self) -> None:
        frozen = freeze_json_value([True, False, 1, 0])
        assert frozen == (True, False, 1, 0)
        assert [type(x) for x in frozen] == [bool, bool, int, int]
        thawed = thaw_json_value(frozen)
        assert [type(x) for x in thawed] == [bool, bool, int, int]
