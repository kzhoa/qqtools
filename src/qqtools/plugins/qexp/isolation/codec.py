"""Binary framing (``QXP2``) and compiled dataclass ``SchemaCodec`` for ``qexp.isolation``.

Delegates all strict JSON parsing, canonical encoding, depth/size enforcement, and
canonical SHA-256 digests to L0 ``..storage.codec`` (zero bare ``json``, ``hashlib``,
or ``fcntl`` imports).
"""

from __future__ import annotations

import dataclasses
import errno
import math
import re
import socket
import struct
import time
import types
import typing
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum, IntEnum, StrEnum
from types import MappingProxyType
from typing import Annotated, Any, Final, Generic, Literal, TypeVar, Union

from ..kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    Digest,
    Epoch,
    ExpectedRevision,
    FencingToken,
    GatherId,
    Generation,
    GroupName,
    HostId,
    Incarnation,
    InstanceId,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PrincipalCapabilities,
    ProjectId,
    RequestId,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TxId,
    ValidationError,
)
from ..storage.codec import StrictJsonCodec, canonical_json_digest
from ..storage.errors import RecordSizeError, StrictJsonError

T = TypeVar("T")

FRAME_MAGIC: Final[bytes] = b"QXP2"
PROTOCOL_VERSION: Final[int] = 2
FRAME_HEADER_FORMAT: Final[str] = "!4sHHII"
FRAME_HEADER_SIZE: Final[int] = struct.calcsize(FRAME_HEADER_FORMAT)
MAX_FRAME_BYTES: Final[int] = 262_144
FRAME_FLAG_RESPONSE: Final[int] = 0x0001
FRAME_FLAG_WORKER_RETIRING: Final[int] = 0x0002
_KNOWN_FRAME_FLAGS: Final[int] = FRAME_FLAG_RESPONSE | FRAME_FLAG_WORKER_RETIRING

_HEADER_STRUCT: Final[struct.Struct] = struct.Struct(FRAME_HEADER_FORMAT)
_DEFAULT_STRICT_JSON_DEPTH: Final[int] = 16
_MIN_INT64: Final[int] = -(1 << 63)
_MAX_INT64: Final[int] = (1 << 63) - 1
_DEFAULT_MAX_TUPLE_LEN: Final[int] = 4096
_DEFAULT_MAX_MAPPING_LEN: Final[int] = 128

_ALL_CAPABILITY_BITS: Final[int] = sum(member.value for member in PrincipalCapabilities)
_UNION_ORIGINS: Final[tuple[Any, ...]] = (Union, types.UnionType)


# ---------------------------------------------------------------------------
# Frame & Codec Exception Hierarchy
# ---------------------------------------------------------------------------


class FrameError(Exception):
    """Base error for binary frame transport failures."""


class FrameTruncatedError(FrameError):
    """Socket reached EOF while partial frame bytes remained buffered."""


class FrameProtocolError(FrameError):
    """Frame violated magic, version, flags, byte-length, or CRC32 rules."""


class CodecError(Exception):
    """Base error for ``SchemaCodec`` definition, decoding, or encoding failures."""


class SchemaDefinitionError(CodecError):
    """Declared schema type is unsupported, mutable, ambiguous, or recursive."""


class CodecDuplicateKeyError(CodecError):
    """Input JSON contained duplicate object keys."""


class CodecDepthError(CodecError):
    """JSON nesting depth exceeded the configured strict JSON depth limit."""


class CodecSizeError(CodecError):
    """Raw or encoded payload bytes exceeded the permitted byte limit."""


class CodecTypeError(CodecError):
    """Value or decoded JSON node did not match the expected strict type."""


class CodecSchemaError(CodecError):
    """Decoded JSON object had unknown keys or missed required fields."""


class CodecValueError(CodecError):
    """Invalid UTF-8, JSON syntax, non-finite float, or unknown enum/literal value."""


class CodecConstraintError(CodecError):
    """Value violated int, string, tuple, mapping, or kernel strong-type constraints."""


# ---------------------------------------------------------------------------
# Declarative Annotated Field Rules
# ---------------------------------------------------------------------------


def _require_strict_int_bound(value: int, name: str) -> None:
    if type(value) is not int:
        raise SchemaDefinitionError(f"{name} must be a strict int, got {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class IntRange:
    """Inclusive signed-integer bounds rule for ``Annotated[int, IntRange(...)]``."""

    min_value: int | None = None
    max_value: int | None = None

    def __post_init__(self) -> None:
        if self.min_value is not None:
            _require_strict_int_bound(self.min_value, "IntRange.min_value")
            if not _MIN_INT64 <= self.min_value <= _MAX_INT64:
                raise SchemaDefinitionError(f"IntRange.min_value out of signed 64-bit bounds: {self.min_value}")
        if self.max_value is not None:
            _require_strict_int_bound(self.max_value, "IntRange.max_value")
            if not _MIN_INT64 <= self.max_value <= _MAX_INT64:
                raise SchemaDefinitionError(f"IntRange.max_value out of signed 64-bit bounds: {self.max_value}")
        if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
            raise SchemaDefinitionError(f"IntRange.min_value ({self.min_value}) > max_value ({self.max_value})")


@dataclass(frozen=True, slots=True)
class StrRule:
    """Length and optional regex rule for ``Annotated[str, StrRule(...)]`` (always forbids NUL)."""

    min_len: int = 0
    max_len: int = 4096
    pattern: str | None = None
    _compiled_pattern: re.Pattern[str] | None = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_strict_int_bound(self.min_len, "StrRule.min_len")
        _require_strict_int_bound(self.max_len, "StrRule.max_len")
        if self.min_len < 0 or self.max_len < self.min_len:
            raise SchemaDefinitionError(f"Invalid StrRule length bounds: [{self.min_len}, {self.max_len}]")
        compiled: re.Pattern[str] | None = None
        if self.pattern is not None:
            if type(self.pattern) is not str:
                raise SchemaDefinitionError("StrRule.pattern must be a str or None")
            try:
                compiled = re.compile(self.pattern)
            except re.error as exc:
                raise SchemaDefinitionError(f"Invalid StrRule.pattern {self.pattern!r}: {exc}") from exc
        object.__setattr__(self, "_compiled_pattern", compiled)

    @property
    def compiled_pattern(self) -> re.Pattern[str] | None:
        """Return precompiled regex pattern if configured."""
        return self._compiled_pattern


@dataclass(frozen=True, slots=True)
class TupleRule:
    """Length bounds rule for ``Annotated[tuple[...], TupleRule(...)]``."""

    min_len: int = 0
    max_len: int = _DEFAULT_MAX_TUPLE_LEN

    def __post_init__(self) -> None:
        _require_strict_int_bound(self.min_len, "TupleRule.min_len")
        _require_strict_int_bound(self.max_len, "TupleRule.max_len")
        if self.min_len < 0 or self.max_len < self.min_len:
            raise SchemaDefinitionError(f"Invalid TupleRule length bounds: [{self.min_len}, {self.max_len}]")


@dataclass(frozen=True, slots=True)
class MappingRule:
    """Entry count and key constraint rule for ``Annotated[Mapping[str, V], MappingRule(...)]``."""

    min_len: int = 0
    max_len: int = _DEFAULT_MAX_MAPPING_LEN
    key_rule: StrRule | None = None

    def __post_init__(self) -> None:
        _require_strict_int_bound(self.min_len, "MappingRule.min_len")
        _require_strict_int_bound(self.max_len, "MappingRule.max_len")
        if self.min_len < 0 or self.max_len < self.min_len:
            raise SchemaDefinitionError(f"Invalid MappingRule length bounds: [{self.min_len}, {self.max_len}]")
        if self.key_rule is not None and type(self.key_rule) is not StrRule:
            raise SchemaDefinitionError("MappingRule.key_rule must be a StrRule or None")


# ---------------------------------------------------------------------------
# Binary Framing (QXP2 16-byte big-endian header)
# ---------------------------------------------------------------------------


def _validate_max_frame_bytes(max_frame_bytes: int) -> int:
    if type(max_frame_bytes) is not int or not 1 <= max_frame_bytes <= MAX_FRAME_BYTES:
        raise ValueError(f"max_frame_bytes must be an int in [1, {MAX_FRAME_BYTES}], got {max_frame_bytes!r}")
    return max_frame_bytes


def _validate_frame_flags(frame_flags: int) -> int:
    if type(frame_flags) is not int or not 0 <= frame_flags <= 0xFFFF:
        raise FrameProtocolError(f"Invalid frame_flags value: {frame_flags!r}")
    if (frame_flags & ~_KNOWN_FRAME_FLAGS) != 0:
        raise FrameProtocolError(f"Unknown frame_flags bits set: {frame_flags:#06x}")
    return frame_flags


class FrameReader:
    """Incremental non-blocking decoder for 16-byte ``QXP2`` binary frames."""

    __slots__ = ("_max_frame_bytes", "_buffer", "_pending_header")

    def __init__(self, *, max_frame_bytes: int = MAX_FRAME_BYTES) -> None:
        self._max_frame_bytes = _validate_max_frame_bytes(max_frame_bytes)
        self._buffer = bytearray()
        self._pending_header: tuple[int, int, int] | None = None

    @property
    def has_buffered_bytes(self) -> bool:
        """Return True iff partial frame header or payload bytes remain buffered."""
        return self._pending_header is not None or bool(self._buffer)

    def feed(self, chunk: bytes | bytearray | memoryview) -> list[tuple[int, bytes]]:
        """Feed an arbitrary byte chunk and return all complete ``(frame_flags, payload)`` frames."""
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise FrameProtocolError(f"chunk must be bytes-like, got {type(chunk).__name__}")
        if chunk:
            self._buffer.extend(chunk)

        frames: list[tuple[int, bytes]] = []
        while True:
            if self._pending_header is None:
                if len(self._buffer) < FRAME_HEADER_SIZE:
                    break
                magic, version, flags, payload_len, payload_crc32 = _HEADER_STRUCT.unpack_from(self._buffer, 0)
                if magic != FRAME_MAGIC:
                    raise FrameProtocolError(f"Invalid frame magic: {magic!r}")
                if version != PROTOCOL_VERSION:
                    raise FrameProtocolError(f"Unsupported frame protocol version: {version}")
                _validate_frame_flags(flags)
                if payload_len == 0 or payload_len > self._max_frame_bytes:
                    raise FrameProtocolError(f"Frame payload_len {payload_len} outside [1, {self._max_frame_bytes}]")
                del self._buffer[:FRAME_HEADER_SIZE]
                self._pending_header = (flags, payload_len, payload_crc32)

            flags, payload_len, payload_crc32 = self._pending_header
            if len(self._buffer) < payload_len:
                break
            payload = bytes(self._buffer[:payload_len])
            del self._buffer[:payload_len]
            self._pending_header = None

            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != payload_crc32:
                raise FrameProtocolError(
                    f"Frame CRC32 mismatch: expected {payload_crc32:#010x}, got {actual_crc:#010x}"
                )
            frames.append((flags, payload))
        return frames

    def on_eof(self) -> None:
        """Verify stream closed cleanly at a frame boundary; raise ``FrameTruncatedError`` otherwise."""
        if self._pending_header is not None or self._buffer:
            pending_len = len(self._buffer)
            raise FrameTruncatedError(
                f"EOF encountered with truncated frame ({pending_len} buffered bytes, "
                f"header_pending={self._pending_header is not None})"
            )


class FrameWriter:
    """Non-blocking queued encoder for 16-byte ``QXP2`` binary frames."""

    __slots__ = ("_pending", "_offset")

    def __init__(self) -> None:
        self._pending = bytearray()
        self._offset = 0

    @property
    def has_pending_bytes(self) -> bool:
        """Return True iff unsent framed bytes remain queued."""
        return self._offset < len(self._pending)

    def enqueue(
        self,
        frame_flags: int,
        payload: bytes,
        *,
        max_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        """Validate and append one framed message to the outgoing buffer."""
        limit = _validate_max_frame_bytes(max_frame_bytes)
        flags = _validate_frame_flags(frame_flags)
        if not isinstance(payload, (bytes, bytearray)):
            raise FrameProtocolError(f"payload must be bytes, got {type(payload).__name__}")
        payload_len = len(payload)
        if payload_len == 0 or payload_len > limit:
            raise FrameProtocolError(f"Frame payload length {payload_len} outside [1, {limit}]")
        crc32 = zlib.crc32(payload) & 0xFFFFFFFF
        header = _HEADER_STRUCT.pack(FRAME_MAGIC, PROTOCOL_VERSION, flags, payload_len, crc32)
        self._pending.extend(header)
        self._pending.extend(payload)

    def flush(self, sock: socket.socket, *, deadline_mono: float | None = None) -> bool:
        """Perform non-blocking ``sock.send`` calls; return True once all queued bytes are sent."""
        while self._offset < len(self._pending):
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                raise TimeoutError("Frame send deadline expired before completing frame")
            with memoryview(self._pending) as base_view:
                with base_view[self._offset :] as view:
                    try:
                        sent = sock.send(view)
                    except BlockingIOError:
                        return False
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                            return False
                        raise
            if sent <= 0:
                raise BrokenPipeError("Socket send returned 0 bytes")
            self._offset += sent
        self._pending.clear()
        self._offset = 0
        return True


# ---------------------------------------------------------------------------
# Compiled Schema Nodes & Kernel Strong-Type Registry
# ---------------------------------------------------------------------------


def _map_strict_json_error(exc: StrictJsonError) -> CodecError:
    reason = exc.reason
    if reason == "duplicate_key":
        return CodecDuplicateKeyError(str(exc))
    if reason == "max_depth_exceeded":
        return CodecDepthError(str(exc))
    if reason in ("bool_as_int", "invalid_number_type"):
        return CodecTypeError(str(exc))
    if reason in ("non_finite_number", "invalid_utf8", "syntax_error", "not_json_object"):
        return CodecValueError(str(exc))
    return CodecError(str(exc))


def _check_str_value(value: Any, *, rule: StrRule | None, path: str) -> str:
    if type(value) is not str:
        raise CodecTypeError(f"{path}: expected str, got {type(value).__name__}")
    if "\x00" in value:
        raise CodecConstraintError(f"{path}: NUL byte forbidden in str")
    if rule is not None:
        length = len(value)
        if length < rule.min_len or length > rule.max_len:
            raise CodecConstraintError(f"{path}: str length {length} outside [{rule.min_len}, {rule.max_len}]")
        compiled = rule.compiled_pattern
        if compiled is not None and compiled.fullmatch(value) is None:
            raise CodecConstraintError(f"{path}: str does not match required pattern {rule.pattern!r}")
    return value


def _check_int_value(value: Any, *, rule: IntRange | None, path: str) -> int:
    if type(value) is not int:
        raise CodecTypeError(f"{path}: expected strict int, got {type(value).__name__}")
    if value < _MIN_INT64 or value > _MAX_INT64:
        raise CodecConstraintError(f"{path}: int {value} outside signed 64-bit bounds")
    if rule is not None:
        if rule.min_value is not None and value < rule.min_value:
            raise CodecConstraintError(f"{path}: int {value} < {rule.min_value}")
        if rule.max_value is not None and value > rule.max_value:
            raise CodecConstraintError(f"{path}: int {value} > {rule.max_value}")
    return value


def _check_float_value(value: Any, *, path: str) -> float:
    if type(value) is bool or type(value) not in (int, float):
        raise CodecTypeError(f"{path}: expected finite float or int, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise CodecValueError(f"{path}: numeric value overflows float") from exc
    if not math.isfinite(result):
        raise CodecValueError(f"{path}: float must be finite, got {result!r}")
    return result


class _SchemaNode:
    """Internal compiled schema AST node."""

    __slots__ = ("json_kind",)

    def __init__(self, json_kind: str | None = None) -> None:
        self.json_kind = json_kind

    def encode(self, value: Any, path: str) -> Any:
        raise NotImplementedError

    def decode(self, raw: Any, path: str) -> Any:
        raise NotImplementedError


class _BoolNode(_SchemaNode):
    __slots__ = ()

    def __init__(self) -> None:
        super().__init__("bool")

    def encode(self, value: Any, path: str) -> bool:
        if type(value) is not bool:
            raise CodecTypeError(f"{path}: expected bool, got {type(value).__name__}")
        return value

    def decode(self, raw: Any, path: str) -> bool:
        if type(raw) is not bool:
            raise CodecTypeError(f"{path}: expected bool, got {type(raw).__name__}")
        return raw


class _IntNode(_SchemaNode):
    __slots__ = ("_rule",)

    def __init__(self, rule: IntRange | None = None) -> None:
        super().__init__("int")
        self._rule = rule

    def encode(self, value: Any, path: str) -> int:
        return _check_int_value(value, rule=self._rule, path=path)

    def decode(self, raw: Any, path: str) -> int:
        return _check_int_value(raw, rule=self._rule, path=path)


class _FloatNode(_SchemaNode):
    __slots__ = ()

    def __init__(self) -> None:
        super().__init__("float")

    def encode(self, value: Any, path: str) -> float:
        return _check_float_value(value, path=path)

    def decode(self, raw: Any, path: str) -> float:
        return _check_float_value(raw, path=path)


class _StrNode(_SchemaNode):
    __slots__ = ("_rule",)

    def __init__(self, rule: StrRule | None = None) -> None:
        super().__init__("str")
        self._rule = rule

    def encode(self, value: Any, path: str) -> str:
        return _check_str_value(value, rule=self._rule, path=path)

    def decode(self, raw: Any, path: str) -> str:
        return _check_str_value(raw, rule=self._rule, path=path)


class _KernelScalarNode(_SchemaNode):
    """Codec node for a ``kernel`` single-value strong type or ``AttemptId``."""

    __slots__ = ("_cls", "_wire_kind", "_to_wire", "_from_wire")

    def __init__(
        self,
        cls: type[Any],
        wire_kind: str,
        to_wire: Callable[[Any], Any],
        from_wire: Callable[[Any], Any],
    ) -> None:
        super().__init__(wire_kind)
        self._cls = cls
        self._wire_kind = wire_kind
        self._to_wire = to_wire
        self._from_wire = from_wire

    def encode(self, value: Any, path: str) -> Any:
        if type(value) is not self._cls:
            raise CodecTypeError(f"{path}: expected {self._cls.__name__}, got {type(value).__name__}")
        wire = self._to_wire(value)
        if self._wire_kind == "str":
            return _check_str_value(wire, rule=None, path=path)
        return _check_int_value(wire, rule=None, path=path)

    def decode(self, raw: Any, path: str) -> Any:
        if self._wire_kind == "str":
            checked = _check_str_value(raw, rule=None, path=path)
        else:
            checked = _check_int_value(raw, rule=None, path=path)
        try:
            return self._from_wire(checked)
        except ValidationError as exc:
            raise CodecConstraintError(f"{path}: invalid {self._cls.__name__}: {exc}") from exc


class _CapabilitiesNode(_SchemaNode):
    """Codec node for ``kernel.PrincipalCapabilities`` encoded as a strict bitmask int."""

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__("int")

    def encode(self, value: Any, path: str) -> int:
        if type(value) is not PrincipalCapabilities:
            raise CodecTypeError(f"{path}: expected PrincipalCapabilities, got {type(value).__name__}")
        raw = value.value
        if (raw & ~_ALL_CAPABILITY_BITS) != 0:
            raise CodecConstraintError(f"{path}: unknown capability bits in {raw:#x}")
        return raw

    def decode(self, raw: Any, path: str) -> PrincipalCapabilities:
        checked = _check_int_value(raw, rule=None, path=path)
        if checked < 0 or (checked & ~_ALL_CAPABILITY_BITS) != 0:
            raise CodecConstraintError(f"{path}: invalid PrincipalCapabilities mask {checked:#x}")
        return PrincipalCapabilities(checked)


class _EnumNode(_SchemaNode):
    __slots__ = ("_enum_cls", "_wire_kind", "_by_value")

    def __init__(self, enum_cls: type[Enum], wire_kind: str) -> None:
        super().__init__(wire_kind)
        self._enum_cls = enum_cls
        self._wire_kind = wire_kind
        self._by_value: dict[Any, Enum] = {member.value: member for member in enum_cls}

    def encode(self, value: Any, path: str) -> Any:
        if type(value) is not self._enum_cls:
            raise CodecTypeError(f"{path}: expected {self._enum_cls.__name__}, got {type(value).__name__}")
        wire = value.value
        if self._wire_kind == "str":
            return _check_str_value(wire, rule=None, path=path)
        return _check_int_value(wire, rule=None, path=path)

    def decode(self, raw: Any, path: str) -> Any:
        if self._wire_kind == "str":
            checked = _check_str_value(raw, rule=None, path=path)
        else:
            checked = _check_int_value(raw, rule=None, path=path)
        member = self._by_value.get(checked)
        if member is None:
            raise CodecValueError(f"{path}: invalid {self._enum_cls.__name__} value {checked!r}")
        return member


class _LiteralNode(_SchemaNode):
    __slots__ = ("_kind", "_enum_cls", "_values", "_value_map")

    def __init__(
        self,
        kind: str,
        values: tuple[Any, ...],
        enum_cls: type[Enum] | None = None,
    ) -> None:
        super().__init__(kind)
        self._kind = kind
        self._enum_cls = enum_cls
        self._values = values
        self._value_map: dict[Any, Any] = {(item.value if enum_cls is not None else item): item for item in values}

    def _validate_wire(self, value: Any, path: str) -> Any:
        if self._kind == "str":
            return _check_str_value(value, rule=None, path=path)
        if self._kind == "int":
            return _check_int_value(value, rule=None, path=path)
        if self._kind == "bool":
            if type(value) is not bool:
                raise CodecTypeError(f"{path}: expected bool literal, got {type(value).__name__}")
            return value
        if value is not None:
            raise CodecTypeError(f"{path}: expected null literal, got {type(value).__name__}")
        return None

    def encode(self, value: Any, path: str) -> Any:
        if self._enum_cls is not None:
            if type(value) is not self._enum_cls:
                raise CodecTypeError(f"{path}: expected {self._enum_cls.__name__}, got {type(value).__name__}")
            wire = value.value
        else:
            wire = value
        checked = self._validate_wire(wire, path)
        if checked not in self._value_map:
            raise CodecValueError(f"{path}: value {value!r} not in allowed Literal values {self._values!r}")
        return checked

    def decode(self, raw: Any, path: str) -> Any:
        checked = self._validate_wire(raw, path)
        if checked not in self._value_map:
            raise CodecValueError(f"{path}: value {raw!r} not in allowed Literal values {self._values!r}")
        return self._value_map[checked]


class _OptionalNode(_SchemaNode):
    __slots__ = ("_inner",)

    def __init__(self, inner: _SchemaNode) -> None:
        super().__init__(None)
        self._inner = inner

    def encode(self, value: Any, path: str) -> Any:
        if value is None:
            return None
        return self._inner.encode(value, path)

    def decode(self, raw: Any, path: str) -> Any:
        if raw is None:
            return None
        return self._inner.decode(raw, path)


class _KernelUnionNode(_SchemaNode):
    """Union over distinct ``kernel`` scalar wrappers with disjoint JSON wire kinds (plus optional ``None``)."""

    __slots__ = ("_allow_none", "_by_py_type", "_by_json_kind")

    def __init__(
        self,
        *,
        allow_none: bool,
        branches: tuple[_KernelScalarNode, ...],
    ) -> None:
        super().__init__(None)
        self._allow_none = allow_none
        self._by_py_type: dict[type[Any], _KernelScalarNode] = {node._cls: node for node in branches}
        self._by_json_kind: dict[str, _KernelScalarNode] = {node._wire_kind: node for node in branches}

    def encode(self, value: Any, path: str) -> Any:
        if value is None:
            if self._allow_none:
                return None
            raise CodecTypeError(f"{path}: None is not allowed")
        node = self._by_py_type.get(type(value))
        if node is None:
            allowed = tuple(cls.__name__ for cls in self._by_py_type)
            raise CodecTypeError(f"{path}: expected one of {allowed}, got {type(value).__name__}")
        return node.encode(value, path)

    def decode(self, raw: Any, path: str) -> Any:
        if raw is None:
            if self._allow_none:
                return None
            raise CodecTypeError(f"{path}: null is not allowed")
        if type(raw) is bool:
            kind = "bool"
        elif type(raw) is int:
            kind = "int"
        elif type(raw) is str:
            kind = "str"
        elif type(raw) is float:
            kind = "float"
        else:
            raise CodecTypeError(f"{path}: unsupported JSON value type {type(raw).__name__}")
        node = self._by_json_kind.get(kind)
        if node is None:
            allowed = tuple(sorted(self._by_json_kind))
            raise CodecTypeError(f"{path}: JSON type {kind!r} not in allowed union kinds {allowed}")
        return node.decode(raw, path)


class _TaggedDataclassUnionNode(_SchemaNode):
    """Discriminated union over frozen dataclasses sharing one single-value ``Literal`` tag field."""

    __slots__ = ("_allow_none", "_tag_field", "_by_cls", "_by_tag_wire", "_tag_node_map")

    def __init__(
        self,
        *,
        allow_none: bool,
        tag_field: str,
        members: tuple[tuple[type[Any], Any, _DataclassNode], ...],
    ) -> None:
        super().__init__(None)
        self._allow_none = allow_none
        self._tag_field = tag_field
        self._by_cls: dict[type[Any], _DataclassNode] = {cls: node for cls, _, node in members}
        self._by_tag_wire: dict[Any, _DataclassNode] = {tag_wire: node for _, tag_wire, node in members}

    def encode(self, value: Any, path: str) -> Any:
        if value is None:
            if self._allow_none:
                return None
            raise CodecTypeError(f"{path}: None is not allowed")
        node = self._by_cls.get(type(value))
        if node is None:
            allowed = tuple(cls.__name__ for cls in self._by_cls)
            raise CodecTypeError(f"{path}: expected one of {allowed}, got {type(value).__name__}")
        return node.encode(value, path)

    def decode(self, raw: Any, path: str) -> Any:
        if raw is None:
            if self._allow_none:
                return None
            raise CodecTypeError(f"{path}: null is not allowed")
        if type(raw) is not dict:
            raise CodecTypeError(f"{path}: expected JSON object for tagged union, got {type(raw).__name__}")
        if self._tag_field not in raw:
            raise CodecSchemaError(f"{path}: missing union discriminator field {self._tag_field!r}")
        tag_val = raw[self._tag_field]
        if type(tag_val) is bool or type(tag_val) not in (str, int):
            raise CodecTypeError(f"{path}.{self._tag_field}: invalid discriminator type {type(tag_val).__name__}")
        node = self._by_tag_wire.get(tag_val)
        if node is None:
            raise CodecValueError(f"{path}.{self._tag_field}: unknown discriminator value {tag_val!r}")
        return node.decode(raw, path)


class _TupleVarNode(_SchemaNode):
    __slots__ = ("_item_node", "_rule")

    def __init__(self, item_node: _SchemaNode, rule: TupleRule | None) -> None:
        super().__init__("array")
        self._item_node = item_node
        self._rule = TupleRule() if rule is None else rule

    def encode(self, value: Any, path: str) -> list[Any]:
        if type(value) is not tuple:
            raise CodecTypeError(f"{path}: expected tuple, got {type(value).__name__}")
        length = len(value)
        if length < self._rule.min_len or length > self._rule.max_len:
            raise CodecConstraintError(
                f"{path}: tuple length {length} outside [{self._rule.min_len}, {self._rule.max_len}]"
            )
        return [self._item_node.encode(item, f"{path}[{idx}]") for idx, item in enumerate(value)]

    def decode(self, raw: Any, path: str) -> tuple[Any, ...]:
        if type(raw) is not list:
            raise CodecTypeError(f"{path}: expected JSON array, got {type(raw).__name__}")
        length = len(raw)
        if length < self._rule.min_len or length > self._rule.max_len:
            raise CodecConstraintError(
                f"{path}: array length {length} outside [{self._rule.min_len}, {self._rule.max_len}]"
            )
        return tuple(self._item_node.decode(item, f"{path}[{idx}]") for idx, item in enumerate(raw))


class _TupleFixedNode(_SchemaNode):
    __slots__ = ("_item_nodes",)

    def __init__(self, item_nodes: tuple[_SchemaNode, ...]) -> None:
        super().__init__("array")
        self._item_nodes = item_nodes

    def encode(self, value: Any, path: str) -> list[Any]:
        if type(value) is not tuple:
            raise CodecTypeError(f"{path}: expected tuple, got {type(value).__name__}")
        if len(value) != len(self._item_nodes):
            raise CodecConstraintError(f"{path}: tuple length {len(value)} != expected {len(self._item_nodes)}")
        return [node.encode(item, f"{path}[{idx}]") for idx, (node, item) in enumerate(zip(self._item_nodes, value))]

    def decode(self, raw: Any, path: str) -> tuple[Any, ...]:
        if type(raw) is not list:
            raise CodecTypeError(f"{path}: expected JSON array, got {type(raw).__name__}")
        if len(raw) != len(self._item_nodes):
            raise CodecConstraintError(f"{path}: array length {len(raw)} != expected {len(self._item_nodes)}")
        return tuple(node.decode(item, f"{path}[{idx}]") for idx, (node, item) in enumerate(zip(self._item_nodes, raw)))


class _MappingNode(_SchemaNode):
    __slots__ = ("_value_node", "_rule")

    def __init__(self, value_node: _SchemaNode, rule: MappingRule | None) -> None:
        super().__init__("object")
        self._value_node = value_node
        self._rule = MappingRule() if rule is None else rule

    def encode(self, value: Any, path: str) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise CodecTypeError(f"{path}: expected Mapping, got {type(value).__name__}")
        length = len(value)
        if length < self._rule.min_len or length > self._rule.max_len:
            raise CodecConstraintError(
                f"{path}: mapping size {length} outside [{self._rule.min_len}, {self._rule.max_len}]"
            )
        out: dict[str, Any] = {}
        for key, item in value.items():
            checked_key = _check_str_value(key, rule=self._rule.key_rule, path=f"{path}<key>")
            out[checked_key] = self._value_node.encode(item, f"{path}[{checked_key!r}]")
        return out

    def decode(self, raw: Any, path: str) -> Mapping[str, Any]:
        if type(raw) is not dict:
            raise CodecTypeError(f"{path}: expected JSON object, got {type(raw).__name__}")
        length = len(raw)
        if length < self._rule.min_len or length > self._rule.max_len:
            raise CodecConstraintError(
                f"{path}: object size {length} outside [{self._rule.min_len}, {self._rule.max_len}]"
            )
        out: dict[str, Any] = {}
        for key, item in raw.items():
            checked_key = _check_str_value(key, rule=self._rule.key_rule, path=f"{path}<key>")
            out[checked_key] = self._value_node.decode(item, f"{path}[{checked_key!r}]")
        return MappingProxyType(out)


class _DataclassNode(_SchemaNode):
    __slots__ = ("_cls", "_fields", "_required_names", "_all_names")

    def __init__(
        self,
        cls: type[Any],
        fields: tuple[tuple[str, _SchemaNode, bool, bool], ...],
    ) -> None:
        super().__init__("object")
        self._cls = cls
        self._fields = fields
        self._required_names = frozenset(name for name, _, required, _ in fields if required)
        self._all_names = frozenset(name for name, _, _, _ in fields)

    def encode(self, value: Any, path: str) -> dict[str, Any]:
        if type(value) is not self._cls:
            raise CodecTypeError(f"{path}: expected {self._cls.__name__}, got {type(value).__name__}")
        out: dict[str, Any] = {}
        for name, node, _, omit_if_none in self._fields:
            raw_val = getattr(value, name)
            if raw_val is None and omit_if_none:
                continue
            out[name] = node.encode(raw_val, f"{path}.{name}")
        return out

    def decode(self, raw: Any, path: str) -> Any:
        if type(raw) is not dict:
            raise CodecTypeError(f"{path}: expected JSON object for {self._cls.__name__}, got {type(raw).__name__}")
        raw_keys = raw.keys()
        extra = raw_keys - self._all_names
        if extra:
            raise CodecSchemaError(f"{path}: unknown fields for {self._cls.__name__}: {sorted(extra)!r}")
        missing = self._required_names - raw_keys
        if missing:
            raise CodecSchemaError(f"{path}: missing required fields for {self._cls.__name__}: {sorted(missing)!r}")
        kwargs: dict[str, Any] = {}
        for name, node, _, _ in self._fields:
            if name in raw:
                kwargs[name] = node.decode(raw[name], f"{path}.{name}")
        try:
            return self._cls(**kwargs)
        except ValidationError as exc:
            raise CodecConstraintError(f"{path}: invalid {self._cls.__name__}: {exc}") from exc


def _build_kernel_nodes() -> dict[type[Any], _KernelScalarNode]:
    str_types: tuple[type[Any], ...] = (
        ProjectId,
        MachineName,
        RuntimeId,
        InstanceId,
        HostId,
        TaskId,
        GroupName,
        AcquisitionId,
        OperationId,
        TxId,
        LaunchId,
        GatherId,
        BootId,
        RequestId,
        ScopeKey,
        Digest,
        Nonce,
        Incarnation,
    )
    int_types: tuple[type[Any], ...] = (
        FencingToken,
        Revision,
        Generation,
        Epoch,
    )
    nodes: dict[type[Any], _KernelScalarNode] = {}
    for cls in str_types:
        nodes[cls] = _KernelScalarNode(cls, "str", lambda v: v.value, cls)
    for cls in int_types:
        nodes[cls] = _KernelScalarNode(cls, "int", lambda v: v.value, cls)
    nodes[AttemptId] = _KernelScalarNode(AttemptId, "str", lambda v: v.value, AttemptId.parse)
    nodes[ExpectedRevision] = _KernelScalarNode(
        ExpectedRevision,
        "int",
        lambda v: v.value.value,
        lambda raw: ExpectedRevision(Revision(raw)),
    )
    return nodes


_KERNEL_SCALAR_NODES: Final[Mapping[type[Any], _KernelScalarNode]] = MappingProxyType(_build_kernel_nodes())


# ---------------------------------------------------------------------------
# Schema Compiler
# ---------------------------------------------------------------------------


def _extract_rules(
    metadata: tuple[Any, ...],
    schema_type: Any,
) -> tuple[IntRange | None, StrRule | None, TupleRule | None, MappingRule | None]:
    int_rule: IntRange | None = None
    str_rule: StrRule | None = None
    tuple_rule: TupleRule | None = None
    mapping_rule: MappingRule | None = None
    for item in metadata:
        if type(item) is IntRange:
            if int_rule is not None:
                raise SchemaDefinitionError(f"Duplicate IntRange annotation on {schema_type!r}")
            int_rule = item
        elif type(item) is StrRule:
            if str_rule is not None:
                raise SchemaDefinitionError(f"Duplicate StrRule annotation on {schema_type!r}")
            str_rule = item
        elif type(item) is TupleRule:
            if tuple_rule is not None:
                raise SchemaDefinitionError(f"Duplicate TupleRule annotation on {schema_type!r}")
            tuple_rule = item
        elif type(item) is MappingRule:
            if mapping_rule is not None:
                raise SchemaDefinitionError(f"Duplicate MappingRule annotation on {schema_type!r}")
            mapping_rule = item
    return int_rule, str_rule, tuple_rule, mapping_rule


def _substitute_typevars(tp: Any, bindings: Mapping[TypeVar, Any]) -> Any:
    if not bindings:
        return tp
    if isinstance(tp, TypeVar):
        return bindings.get(tp, tp)
    origin = typing.get_origin(tp)
    if origin is None:
        return tp
    args = typing.get_args(tp)
    if not args:
        return tp
    if origin is Annotated:
        return Annotated[(_substitute_typevars(args[0], bindings), *args[1:])]
    if origin is Literal:
        return tp
    substituted = tuple(_substitute_typevars(arg, bindings) for arg in args)
    if substituted == args:
        return tp
    if origin is types.UnionType:
        return Union[substituted]
    try:
        return origin[substituted]
    except TypeError:
        return tp


def _compile_literal(args: tuple[Any, ...]) -> _LiteralNode:
    if not args:
        raise SchemaDefinitionError("Empty Literal is not supported")
    first = args[0]
    if isinstance(first, Enum):
        enum_cls = type(first)
        if not issubclass(enum_cls, (StrEnum, IntEnum)):
            raise SchemaDefinitionError(f"Literal Enum {enum_cls.__name__} must be StrEnum or IntEnum")
        if not all(type(item) is enum_cls for item in args):
            raise SchemaDefinitionError(f"Mixed types in Literal {args!r}")
        kind = "str" if issubclass(enum_cls, StrEnum) else "int"
        return _LiteralNode(kind, args, enum_cls=enum_cls)
    if type(first) is str:
        if not all(type(item) is str for item in args):
            raise SchemaDefinitionError(f"Mixed types in Literal {args!r}")
        return _LiteralNode("str", args)
    if type(first) is int:
        if not all(type(item) is int for item in args):
            raise SchemaDefinitionError(f"Mixed types in Literal {args!r}")
        return _LiteralNode("int", args)
    if type(first) is bool:
        if not all(type(item) is bool for item in args):
            raise SchemaDefinitionError(f"Mixed types in Literal {args!r}")
        return _LiteralNode("bool", args)
    if first is None:
        if not all(item is None for item in args):
            raise SchemaDefinitionError(f"Mixed types in Literal {args!r}")
        return _LiteralNode("null", args)
    raise SchemaDefinitionError(f"Unsupported Literal value type in {args!r}")


def _single_literal_wire_value(tp: Any) -> tuple[bool, Any]:
    """Return ``(True, wire_value)`` iff ``tp`` is a single-member ``Literal``."""
    origin = typing.get_origin(tp)
    if origin is Annotated:
        tp = typing.get_args(tp)[0]
        origin = typing.get_origin(tp)
    if origin is not Literal:
        return False, None
    args = typing.get_args(tp)
    if len(args) != 1:
        return False, None
    member = args[0]
    if isinstance(member, (StrEnum, IntEnum)):
        return True, member.value
    if type(member) in (str, int):
        return True, member
    return False, None


def _compile_union(
    args: tuple[Any, ...],
    *,
    visiting: set[Any],
    bindings: Mapping[TypeVar, Any],
) -> _SchemaNode:
    none_type = type(None)
    allow_none = none_type in args
    non_none = tuple(arg for arg in args if arg is not none_type)
    if not non_none:
        raise SchemaDefinitionError("Bare NoneType schema is not supported")
    if len(non_none) == 1:
        inner = _compile_node(non_none[0], visiting=visiting, bindings=bindings)
        return _OptionalNode(inner) if allow_none else inner

    # Permit disjoint-wire-kind unions ONLY over distinct kernel strong types
    # (for example ``Revision | Digest | None`` in ``source_revisions``).
    if all(isinstance(arg, type) and arg in _KERNEL_SCALAR_NODES for arg in non_none):
        kernel_nodes = tuple(_KERNEL_SCALAR_NODES[arg] for arg in non_none)
        wire_kinds = [node._wire_kind for node in kernel_nodes]
        if len(set(wire_kinds)) == len(wire_kinds):
            return _KernelUnionNode(allow_none=allow_none, branches=kernel_nodes)
        raise SchemaDefinitionError(f"Undiscriminated kernel Union with overlapping wire types: {args!r}")

    # Permit discriminated unions of frozen dataclasses sharing one unique Literal tag field.
    if all(_is_frozen_dataclass_type(arg) for arg in non_none):
        hint_maps: list[dict[str, Any]] = []
        for arg in non_none:
            cls = typing.get_origin(arg) or arg
            try:
                hints = typing.get_type_hints(cls, include_extras=True)
            except (NameError, TypeError) as exc:
                raise SchemaDefinitionError(f"Cannot resolve type hints for {cls!r}: {exc}") from exc
            hint_maps.append(hints)
        common_fields = set.intersection(*(set(h.keys()) for h in hint_maps))
        for field_name in sorted(common_fields):
            tag_values: list[Any] = []
            valid = True
            for hints in hint_maps:
                ok, wire_val = _single_literal_wire_value(hints[field_name])
                if not ok:
                    valid = False
                    break
                tag_values.append(wire_val)
            if valid and len(set(tag_values)) == len(tag_values) and len({type(v) for v in tag_values}) == 1:
                members = tuple(
                    (
                        typing.get_origin(arg) or arg,
                        tag_val,
                        _compile_dataclass(arg, visiting=visiting, bindings=bindings),
                    )
                    for arg, tag_val in zip(non_none, tag_values)
                )
                return _TaggedDataclassUnionNode(allow_none=allow_none, tag_field=field_name, members=members)

    raise SchemaDefinitionError(f"Undiscriminated Union is forbidden: {args!r}")


def _is_frozen_dataclass_type(tp: Any) -> bool:
    candidate = typing.get_origin(tp) or tp
    if not (isinstance(candidate, type) and dataclasses.is_dataclass(candidate)):
        return False
    params = getattr(candidate, "__dataclass_params__", None)
    return bool(params is not None and params.frozen)


def _compile_dataclass(
    tp: Any,
    *,
    visiting: set[Any],
    bindings: Mapping[TypeVar, Any],
) -> _DataclassNode:
    origin = typing.get_origin(tp)
    cls = origin if origin is not None else tp
    if not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
        raise SchemaDefinitionError(f"Expected frozen dataclass, got {tp!r}")
    params = getattr(cls, "__dataclass_params__", None)
    if params is None or not params.frozen:
        raise SchemaDefinitionError(f"Dataclass {cls.__name__} must be frozen=True")

    local_bindings: dict[TypeVar, Any] = dict(bindings)
    if origin is not None:
        type_params = getattr(cls, "__parameters__", ())
        type_args = typing.get_args(tp)
        if len(type_params) != len(type_args):
            raise SchemaDefinitionError(f"Generic dataclass {tp!r} missing type arguments")
        for param, arg in zip(type_params, type_args):
            resolved_arg = _substitute_typevars(arg, bindings)
            if isinstance(resolved_arg, TypeVar):
                raise SchemaDefinitionError(f"Unbound TypeVar {resolved_arg!r} in {tp!r}")
            local_bindings[param] = resolved_arg
    elif getattr(cls, "__parameters__", ()):
        raise SchemaDefinitionError(f"Unparameterized generic dataclass {cls.__name__} is forbidden")

    cycle_key: Any = tp
    if cycle_key in visiting:
        raise SchemaDefinitionError(f"Recursive schema cycle detected at {tp!r}")
    visiting.add(cycle_key)
    try:
        try:
            hints = typing.get_type_hints(cls, include_extras=True)
        except (NameError, TypeError) as exc:
            raise SchemaDefinitionError(f"Cannot resolve type hints for {cls.__name__}: {exc}") from exc

        compiled_fields: list[tuple[str, _SchemaNode, bool, bool]] = []
        for field_info in dataclasses.fields(cls):
            if not field_info.init:
                continue
            if field_info.name not in hints:
                raise SchemaDefinitionError(f"Missing type annotation for {cls.__name__}.{field_info.name}")
            field_type = _substitute_typevars(hints[field_info.name], local_bindings)
            field_node = _compile_node(field_type, visiting=visiting, bindings=local_bindings)
            required = field_info.default is dataclasses.MISSING and field_info.default_factory is dataclasses.MISSING
            omit_if_none = bool(field_info.metadata.get("omit_if_none", False))
            compiled_fields.append((field_info.name, field_node, required, omit_if_none))
        return _DataclassNode(cls, tuple(compiled_fields))
    finally:
        visiting.discard(cycle_key)


def _compile_node(
    raw_type: Any,
    *,
    visiting: set[Any],
    bindings: Mapping[TypeVar, Any],
    rules: tuple[IntRange | None, StrRule | None, TupleRule | None, MappingRule | None] = (None, None, None, None),
) -> _SchemaNode:
    tp = _substitute_typevars(raw_type, bindings)
    if isinstance(tp, TypeVar):
        raise SchemaDefinitionError(f"Unbound TypeVar {tp!r} is forbidden")
    if tp is Any or tp is object or tp is type(None):
        raise SchemaDefinitionError(f"Forbidden schema type: {tp!r}")
    if tp in (list, dict, set, frozenset, tuple, bytes, bytearray, Mapping):
        raise SchemaDefinitionError(f"Bare or mutable container type forbidden: {tp!r}")

    int_rule, str_rule, tuple_rule, mapping_rule = rules
    origin = typing.get_origin(tp)

    if origin is Annotated:
        args = typing.get_args(tp)
        extracted = _extract_rules(args[1:], tp)
        merged = (
            extracted[0] if extracted[0] is not None else int_rule,
            extracted[1] if extracted[1] is not None else str_rule,
            extracted[2] if extracted[2] is not None else tuple_rule,
            extracted[3] if extracted[3] is not None else mapping_rule,
        )
        return _compile_node(args[0], visiting=visiting, bindings=bindings, rules=merged)

    if origin in _UNION_ORIGINS:
        if any(r is not None for r in rules):
            raise SchemaDefinitionError(f"Annotated rules cannot be applied directly to Union {tp!r}")
        return _compile_union(typing.get_args(tp), visiting=visiting, bindings=bindings)

    if origin is Literal:
        if any(r is not None for r in rules):
            raise SchemaDefinitionError(f"Annotated rules cannot be applied directly to Literal {tp!r}")
        return _compile_literal(typing.get_args(tp))

    if origin in (list, dict, set, frozenset):
        raise SchemaDefinitionError(f"Mutable or non-JSON container type forbidden: {tp!r}")

    if origin is tuple:
        if int_rule is not None or str_rule is not None or mapping_rule is not None:
            raise SchemaDefinitionError(f"Only TupleRule may annotate tuple {tp!r}")
        args = typing.get_args(tp)
        if not args:
            raise SchemaDefinitionError(f"Unparameterized tuple is forbidden: {tp!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            item_node = _compile_node(args[0], visiting=visiting, bindings=bindings)
            return _TupleVarNode(item_node, tuple_rule)
        if tuple_rule is not None:
            raise SchemaDefinitionError(f"TupleRule only applies to homogeneous tuple[T, ...], got {tp!r}")
        if any(arg is Ellipsis for arg in args):
            raise SchemaDefinitionError(f"Invalid ellipsis tuple schema: {tp!r}")
        if args == ((),):
            return _TupleFixedNode(())
        return _TupleFixedNode(tuple(_compile_node(arg, visiting=visiting, bindings=bindings) for arg in args))

    if origin is Mapping:
        if int_rule is not None or str_rule is not None or tuple_rule is not None:
            raise SchemaDefinitionError(f"Only MappingRule may annotate Mapping {tp!r}")
        args = typing.get_args(tp)
        if len(args) != 2 or args[0] is not str:
            raise SchemaDefinitionError(f"Mapping keys must be str, got {tp!r}")
        value_node = _compile_node(args[1], visiting=visiting, bindings=bindings)
        return _MappingNode(value_node, mapping_rule)

    if origin is not None and _is_frozen_dataclass_type(tp):
        if any(r is not None for r in rules):
            raise SchemaDefinitionError(f"Annotated rules cannot be applied directly to dataclass {tp!r}")
        return _compile_dataclass(tp, visiting=visiting, bindings=bindings)

    if origin is not None:
        raise SchemaDefinitionError(f"Unsupported generic schema type: {tp!r}")

    if tp is bool:
        if any(r is not None for r in rules):
            raise SchemaDefinitionError("Annotated rules cannot be applied to bool")
        return _BoolNode()
    if tp is int:
        if str_rule is not None or tuple_rule is not None or mapping_rule is not None:
            raise SchemaDefinitionError("Only IntRange may annotate int")
        return _IntNode(int_rule)
    if tp is float:
        if any(r is not None for r in rules):
            raise SchemaDefinitionError("Annotated rules cannot be applied to float")
        return _FloatNode()
    if tp is str:
        if int_rule is not None or tuple_rule is not None or mapping_rule is not None:
            raise SchemaDefinitionError("Only StrRule may annotate str")
        return _StrNode(str_rule)

    if isinstance(tp, type) and tp is PrincipalCapabilities:
        if any(r is not None for r in rules):
            raise SchemaDefinitionError("Annotated rules cannot be applied to PrincipalCapabilities")
        return _CapabilitiesNode()

    if isinstance(tp, type) and tp in _KERNEL_SCALAR_NODES:
        if any(r is not None for r in rules):
            raise SchemaDefinitionError(f"Annotated rules cannot be applied to kernel type {tp.__name__}")
        return _KERNEL_SCALAR_NODES[tp]

    if isinstance(tp, type) and issubclass(tp, StrEnum):
        if any(r is not None for r in rules):
            raise SchemaDefinitionError(f"Annotated rules cannot be applied to StrEnum {tp.__name__}")
        return _EnumNode(tp, "str")

    if isinstance(tp, type) and issubclass(tp, IntEnum):
        if any(r is not None for r in rules):
            raise SchemaDefinitionError(f"Annotated rules cannot be applied to IntEnum {tp.__name__}")
        return _EnumNode(tp, "int")

    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        if any(r is not None for r in rules):
            raise SchemaDefinitionError(f"Annotated rules cannot be applied to dataclass {tp.__name__}")
        return _compile_dataclass(tp, visiting=visiting, bindings=bindings)

    raise SchemaDefinitionError(f"Unsupported schema type: {tp!r}")


def _schema_name(schema_type: Any) -> str:
    origin = typing.get_origin(schema_type)
    if origin is not None:
        return repr(schema_type)
    if isinstance(schema_type, type):
        return schema_type.__name__
    return repr(schema_type)


class CompiledSchema(Generic[T]):
    """Immutable compiled schema validator/converter for one frozen wire type."""

    __slots__ = ("_schema_type", "_name", "_root")

    def __init__(self, schema_type: Any, name: str, root: _SchemaNode) -> None:
        self._schema_type = schema_type
        self._name = name
        self._root = root

    @property
    def schema_type(self) -> Any:
        """Original Python schema type passed to ``SchemaCodec.compile``."""
        return self._schema_type

    @property
    def name(self) -> str:
        """Human-readable schema name used in diagnostics."""
        return self._name

    def encode_value(self, value: T) -> Any:
        """Validate ``value`` and return a plain JSON-serializable object graph."""
        return self._root.encode(value, "$")

    def decode_value(self, raw: Any) -> T:
        """Validate decoded JSON ``raw`` and reconstruct the typed value ``T``."""
        return self._root.decode(raw, "$")


class SchemaCodec:
    """Compile-time frozen business schema codec layered on L0 ``StrictJsonCodec(max_depth=16)``."""

    __slots__ = ("_strict_json", "_cache")

    def __init__(self, strict_json: StrictJsonCodec | None = None) -> None:
        if strict_json is None:
            self._strict_json = StrictJsonCodec(max_depth=_DEFAULT_STRICT_JSON_DEPTH)
        else:
            if not isinstance(strict_json, StrictJsonCodec):
                raise TypeError(f"strict_json must be StrictJsonCodec or None, got {type(strict_json).__name__}")
            self._strict_json = strict_json
        self._cache: dict[Any, CompiledSchema[Any]] = {}

    @property
    def strict_json(self) -> StrictJsonCodec:
        """Underlying L0 ``StrictJsonCodec`` instance."""
        return self._strict_json

    def compile(self, schema_type: type[T]) -> CompiledSchema[T]:
        """Compile and cache a frozen schema type; reject unsafe or ambiguous declarations."""
        cacheable = True
        try:
            cached = self._cache.get(schema_type)
        except TypeError:
            cacheable = False
            cached = None
        if cached is not None:
            return cached

        root = _compile_node(schema_type, visiting=set(), bindings={})
        compiled: CompiledSchema[T] = CompiledSchema(schema_type, _schema_name(schema_type), root)
        if cacheable:
            self._cache[schema_type] = compiled
        return compiled

    def _encode_canonical_plain(self, schema: CompiledSchema[Any], plain: Any, *, max_bytes: int) -> bytes:
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")
        try:
            return self._strict_json.encode_canonical_bytes(
                plain,
                max_bytes=max_bytes,
                record_type=schema.name,
            )
        except RecordSizeError as exc:
            raise CodecSizeError(str(exc)) from exc
        except StrictJsonError as exc:
            raise _map_strict_json_error(exc) from exc

    def encode_bytes(self, schema_type: type[T], value: T, *, max_bytes: int) -> bytes:
        """Validate ``value`` against ``schema_type`` and encode to canonical UTF-8 JSON bytes."""
        schema = self.compile(schema_type)
        plain = schema.encode_value(value)
        return self._encode_canonical_plain(schema, plain, max_bytes=max_bytes)

    def decode_bytes(self, schema_type: type[T], raw: bytes, *, max_bytes: int) -> T:
        """Decode strict UTF-8 JSON bytes and validate/reconstruct ``schema_type``."""
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")
        if not isinstance(raw, bytes):
            raise CodecTypeError(f"raw payload must be bytes, got {type(raw).__name__}")
        schema = self.compile(schema_type)
        try:
            parsed = self._strict_json.decode_bytes(raw, max_bytes=max_bytes, record_type=schema.name)
        except RecordSizeError as exc:
            raise CodecSizeError(str(exc)) from exc
        except StrictJsonError as exc:
            raise _map_strict_json_error(exc) from exc
        return schema.decode_value(parsed)

    def canonical_digest(self, schema_type: type[T], value: T, *, max_bytes: int) -> Digest:
        """Return ``Digest`` of canonical JSON bytes via L0 ``storage.codec.canonical_json_digest``."""
        schema = self.compile(schema_type)
        plain = schema.encode_value(value)
        # Enforce configured strict JSON depth and byte limits before delegating digest authority.
        self._encode_canonical_plain(schema, plain, max_bytes=max_bytes)
        return Digest(canonical_json_digest(plain))


__all__ = (
    "FRAME_FLAG_RESPONSE",
    "FRAME_FLAG_WORKER_RETIRING",
    "FRAME_HEADER_FORMAT",
    "FRAME_HEADER_SIZE",
    "FRAME_MAGIC",
    "MAX_FRAME_BYTES",
    "PROTOCOL_VERSION",
    "CodecConstraintError",
    "CodecDepthError",
    "CodecDuplicateKeyError",
    "CodecError",
    "CodecSchemaError",
    "CodecSizeError",
    "CodecTypeError",
    "CodecValueError",
    "CompiledSchema",
    "FrameError",
    "FrameProtocolError",
    "FrameReader",
    "FrameTruncatedError",
    "FrameWriter",
    "IntRange",
    "MappingRule",
    "SchemaCodec",
    "SchemaDefinitionError",
    "StrRule",
    "TupleRule",
)
