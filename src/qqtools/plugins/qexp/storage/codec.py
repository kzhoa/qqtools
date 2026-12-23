"""Single strict JSON codec and canonical digest authority for ``qexp``.

Pure stdlib module with zero disk I/O and zero ``kernel/`` imports.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .errors import RecordSizeError, StrictJsonError

DEFAULT_MAX_JSON_DEPTH = 32


def _validate_max_depth(max_depth: int) -> int:
    if type(max_depth) is bool or type(max_depth) is not int or max_depth < 1:
        raise ValueError(f"max_depth must be a positive int, got {max_depth!r}")
    return max_depth


def _validate_container_and_numbers(
    value: Any,
    *,
    max_depth: int,
    record_type: str,
    normalize_mappings: bool,
) -> Any:
    """Iteratively validate nesting depth, cycles, and finite floats."""
    if not isinstance(value, (Mapping, list, tuple)):
        if type(value) is float and not math.isfinite(value):
            raise StrictJsonError("non_finite_number", record_type, f"{record_type}: non-finite float {value!r}")
        return value

    active_ids: set[int] = set()
    # Stack entries hold (obj, current_depth, is_exit_marker)
    stack: list[tuple[Any, int, bool]] = [(value, 1, False)]
    needs_mapping_copy = False

    while stack:
        obj, depth, is_exit = stack.pop()
        obj_id = id(obj)
        if is_exit:
            active_ids.discard(obj_id)
            continue

        if depth > max_depth or obj_id in active_ids:
            raise StrictJsonError(
                "max_depth_exceeded",
                record_type,
                f"{record_type}: nesting depth exceeded {max_depth}",
            )

        active_ids.add(obj_id)
        stack.append((obj, depth, True))

        if isinstance(obj, Mapping):
            if normalize_mappings and type(obj) is not dict:
                needs_mapping_copy = True
            for key, item in obj.items():
                if type(key) is float and not math.isfinite(key):
                    raise StrictJsonError(
                        "non_finite_number",
                        record_type,
                        f"{record_type}: non-finite float key {key!r}",
                    )
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, depth + 1, False))
                elif type(item) is float and not math.isfinite(item):
                    raise StrictJsonError(
                        "non_finite_number",
                        record_type,
                        f"{record_type}: non-finite float {item!r}",
                    )
        else:
            for item in obj:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, depth + 1, False))
                elif type(item) is float and not math.isfinite(item):
                    raise StrictJsonError(
                        "non_finite_number",
                        record_type,
                        f"{record_type}: non-finite float {item!r}",
                    )

    if needs_mapping_copy:
        return _materialize_mappings(value)
    return value


def _materialize_mappings(value: Any) -> Any:
    """Convert non-dict ``Mapping`` objects to plain ``dict`` after depth validation."""
    if isinstance(value, Mapping):
        return {k: _materialize_mappings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_materialize_mappings(v) for v in value]
    if isinstance(value, tuple):
        return [_materialize_mappings(v) for v in value]
    return value


def _validate_decoded_str(value: str, *, record_type: str) -> None:
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise StrictJsonError(
            "invalid_utf8",
            record_type,
            f"{record_type}: decoded string is not strictly UTF-8 encodable: {exc}",
        ) from exc


def _validate_decoded_float(value: float, *, record_type: str) -> None:
    if not math.isfinite(value):
        raise StrictJsonError(
            "non_finite_number",
            record_type,
            f"{record_type}: non-finite float {value!r}",
        )


def _validate_decoded_value(value: Any, *, max_depth: int, record_type: str) -> None:
    if not isinstance(value, (dict, list)):
        if type(value) is float:
            _validate_decoded_float(value, record_type=record_type)
        elif type(value) is str:
            _validate_decoded_str(value, record_type=record_type)
        return

    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        obj, depth = stack.pop()
        if depth > max_depth:
            raise StrictJsonError(
                "max_depth_exceeded",
                record_type,
                f"{record_type}: nesting depth exceeded {max_depth}",
            )
        if isinstance(obj, dict):
            for key, item in obj.items():
                if type(key) is str:
                    _validate_decoded_str(key, record_type=record_type)
                elif type(key) is float:
                    _validate_decoded_float(key, record_type=record_type)
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
                elif type(item) is float:
                    _validate_decoded_float(item, record_type=record_type)
                elif type(item) is str:
                    _validate_decoded_str(item, record_type=record_type)
        else:
            for item in obj:
                if isinstance(item, (dict, list)):
                    stack.append((item, depth + 1))
                elif type(item) is float:
                    _validate_decoded_float(item, record_type=record_type)
                elif type(item) is str:
                    _validate_decoded_str(item, record_type=record_type)


class StrictJsonCodec:
    """Strict canonical/pretty JSON codec enforcing depth, finiteness, UTF-8, and size limits."""

    def __init__(self, *, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> None:
        self._max_depth: int = _validate_max_depth(max_depth)

    def _encode(
        self,
        value: Any,
        *,
        max_bytes: int | None,
        record_type: str,
        pretty: bool,
    ) -> bytes:
        normalized = _validate_container_and_numbers(
            value,
            max_depth=self._max_depth,
            record_type=record_type,
            normalize_mappings=True,
        )
        try:
            if pretty:
                text = json.dumps(
                    normalized,
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                text = f"{text}\n"
            else:
                text = json.dumps(
                    normalized,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
        except ValueError as exc:
            raise StrictJsonError(
                "non_finite_number",
                record_type,
                f"{record_type}: non-finite number rejected during encoding: {exc}",
            ) from exc

        try:
            encoded = text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise StrictJsonError(
                "invalid_utf8",
                record_type,
                f"{record_type}: value is not strictly UTF-8 encodable: {exc}",
            ) from exc

        if max_bytes is not None and len(encoded) > max_bytes:
            raise RecordSizeError(record_type, len(encoded), max_bytes)
        return encoded

    def encode_canonical_bytes(
        self,
        value: Any,
        *,
        max_bytes: int | None = None,
        record_type: str = "json_record",
    ) -> bytes:
        """Encode ``value`` using the single canonical UTF-8 JSON representation."""
        return self._encode(value, max_bytes=max_bytes, record_type=record_type, pretty=False)

    def encode_pretty_bytes(
        self,
        value: Any,
        *,
        max_bytes: int | None = None,
        record_type: str = "json_record",
    ) -> bytes:
        """Encode ``value`` as indented UTF-8 JSON with a trailing newline."""
        return self._encode(value, max_bytes=max_bytes, record_type=record_type, pretty=True)

    def digest(self, value: Any) -> str:
        """Return lowercase SHA-256 hex digest of ``encode_canonical_bytes(value)``."""
        return hashlib.sha256(self.encode_canonical_bytes(value)).hexdigest()

    def decode_bytes(
        self,
        raw: bytes,
        *,
        max_bytes: int,
        record_type: str = "json_record",
    ) -> Any:
        """Strictly decode UTF-8 JSON bytes while preserving legitimate JSON booleans."""
        if len(raw) > max_bytes:
            raise RecordSizeError(record_type, len(raw), max_bytes)

        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise StrictJsonError(
                "invalid_utf8",
                record_type,
                f"{record_type}: invalid UTF-8 bytes: {exc}",
            ) from exc

        def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, item in pairs:
                if key in result:
                    raise StrictJsonError(
                        "duplicate_key",
                        record_type,
                        f"{record_type}: duplicate JSON key {key!r}",
                    )
                result[key] = item
            return result

        def _reject_constant(token: str) -> Any:
            raise StrictJsonError(
                "non_finite_number",
                record_type,
                f"{record_type}: non-finite JSON constant {token!r}",
            )

        def _parse_finite_float(token: str) -> float:
            try:
                value = float(token)
            except ValueError as exc:
                raise StrictJsonError(
                    "syntax_error",
                    record_type,
                    f"{record_type}: invalid JSON float {token!r}: {exc}",
                ) from exc
            if not math.isfinite(value):
                raise StrictJsonError(
                    "non_finite_number",
                    record_type,
                    f"{record_type}: non-finite JSON float {token!r}",
                )
            return value

        try:
            decoded = json.loads(
                text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_constant,
                parse_float=_parse_finite_float,
            )
        except json.JSONDecodeError as exc:
            raise StrictJsonError(
                "syntax_error",
                record_type,
                f"{record_type}: invalid JSON syntax: {exc}",
            ) from exc
        except ValueError as exc:
            raise StrictJsonError(
                "syntax_error",
                record_type,
                f"{record_type}: invalid JSON value: {exc}",
            ) from exc
        except RecursionError as exc:
            raise StrictJsonError(
                "max_depth_exceeded",
                record_type,
                f"{record_type}: nesting depth exceeded {self._max_depth}",
            ) from exc

        _validate_decoded_value(decoded, max_depth=self._max_depth, record_type=record_type)
        return decoded

    def decode_object(
        self,
        raw: bytes,
        *,
        max_bytes: int,
        record_type: str = "json_record",
    ) -> dict[str, Any]:
        """Strictly decode UTF-8 JSON bytes and require a top-level JSON object."""
        decoded = self.decode_bytes(raw, max_bytes=max_bytes, record_type=record_type)
        if type(decoded) is not dict:
            raise StrictJsonError(
                "not_json_object",
                record_type,
                f"{record_type}: expected JSON object, got {type(decoded).__name__}",
            )
        return decoded

    @staticmethod
    def require_strict_int(value: Any, *, field_name: str = "value") -> int:
        """Require an exact ``int``, rejecting ``bool`` and non-integer types."""
        if type(value) is bool:
            raise StrictJsonError(
                "bool_as_int",
                field_name,
                f"{field_name}: bool is not accepted as int",
            )
        if type(value) is not int:
            raise StrictJsonError(
                "invalid_number_type",
                field_name,
                f"{field_name}: expected int, got {type(value).__name__}",
            )
        return value

    @staticmethod
    def require_finite_float(value: Any, *, field_name: str = "value") -> float:
        """Require an ``int`` or ``float`` convertible to a finite ``float``."""
        if type(value) is bool:
            raise StrictJsonError(
                "bool_as_int",
                field_name,
                f"{field_name}: bool is not accepted as float",
            )
        if type(value) not in (int, float):
            raise StrictJsonError(
                "invalid_number_type",
                field_name,
                f"{field_name}: expected int or float, got {type(value).__name__}",
            )
        try:
            result = float(value)
        except OverflowError as exc:
            raise StrictJsonError(
                "non_finite_number",
                field_name,
                f"{field_name}: numeric value overflows finite float",
            ) from exc
        if not math.isfinite(result):
            raise StrictJsonError(
                "non_finite_number",
                field_name,
                f"{field_name}: number must be finite",
            )
        return result


_DEFAULT_CODEC = StrictJsonCodec(max_depth=DEFAULT_MAX_JSON_DEPTH)


def _codec_for_depth(max_depth: int) -> StrictJsonCodec:
    if max_depth == DEFAULT_MAX_JSON_DEPTH:
        return _DEFAULT_CODEC
    return StrictJsonCodec(max_depth=max_depth)


def canonical_json_bytes(
    value: Any,
    *,
    max_bytes: int | None = None,
    record_type: str = "json_record",
) -> bytes:
    """Encode ``value`` using the default canonical ``StrictJsonCodec``."""
    return _DEFAULT_CODEC.encode_canonical_bytes(value, max_bytes=max_bytes, record_type=record_type)


def canonical_json_digest(value: Any) -> str:
    """Return the canonical SHA-256 hex digest for ``value``."""
    return _DEFAULT_CODEC.digest(value)


def decode_strict_json(
    raw: bytes,
    *,
    max_bytes: int,
    record_type: str = "json_record",
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> Any:
    """Decode strict UTF-8 JSON bytes using ``max_depth``."""
    return _codec_for_depth(max_depth).decode_bytes(raw, max_bytes=max_bytes, record_type=record_type)


def decode_strict_json_object(
    raw: bytes,
    *,
    max_bytes: int,
    record_type: str = "json_record",
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> dict[str, Any]:
    """Decode strict UTF-8 JSON bytes and require a top-level object."""
    return _codec_for_depth(max_depth).decode_object(raw, max_bytes=max_bytes, record_type=record_type)


def encoded_json_size(value: Any) -> int:
    """Return the UTF-8 byte length of ``canonical_json_bytes(value)``."""
    return len(canonical_json_bytes(value))


@dataclass(frozen=True, slots=True)
class MappingKeyDiff:
    """Sorted key-set difference produced by :func:`inspect_mapping_keys`."""

    unknown: tuple[str, ...]
    missing: tuple[str, ...]
    non_string_key_types: tuple[str, ...]

    @property
    def is_exact(self) -> bool:
        """Return ``True`` when all keys are strings matching the allowed set."""
        return not (self.unknown or self.missing or self.non_string_key_types)


def inspect_mapping_keys(
    data: Mapping[Any, Any],
    required: Collection[str],
    *,
    optional: Collection[str] = (),
) -> MappingKeyDiff:
    """Compare mapping keys against ``required`` and ``optional`` string keys."""
    actual_str = {k for k in data if type(k) is str}
    non_str_types = {type(k).__name__ for k in data if type(k) is not str}
    req = frozenset(required)
    allowed = req | frozenset(optional)
    return MappingKeyDiff(
        unknown=tuple(sorted(actual_str - allowed)),
        missing=tuple(sorted(req - actual_str)),
        non_string_key_types=tuple(sorted(non_str_types)),
    )


def require_mapping_exact_keys(
    data: object,
    required: Collection[str],
    *,
    optional: Collection[str] = (),
    record_type: str = "json_record",
) -> Mapping[str, Any]:
    """Require ``data`` to be a ``Mapping`` with only ``required`` and ``optional`` keys."""
    if not isinstance(data, Mapping):
        raise StrictJsonError(
            "not_json_object", record_type, f"{record_type}: expected JSON object, got {type(data).__name__}"
        )
    diff = inspect_mapping_keys(data, required, optional=optional)
    if not diff.is_exact:
        parts = [
            *(
                []
                if not diff.non_string_key_types
                else [f"non-string key types: {', '.join(diff.non_string_key_types)}"]
            ),
            *([] if not diff.unknown else [f"unknown keys: {', '.join(diff.unknown)}"]),
            *([] if not diff.missing else [f"missing keys: {', '.join(diff.missing)}"]),
        ]
        raise StrictJsonError("invalid_object_keys", record_type, f"{record_type}: {'; '.join(parts)}")
    return data


def require_strict_str(
    value: object,
    *,
    field_name: str = "value",
    non_empty: bool = False,
    max_bytes: int | None = None,
) -> str:
    """Require an exact UTF-8 ``str`` without NUL bytes, optional non-empty and byte limit."""
    if type(value) is not str:
        raise StrictJsonError(
            "invalid_field_type", field_name, f"{field_name}: expected str, got {type(value).__name__}"
        )
    if "\x00" in value:
        raise StrictJsonError("invalid_utf8", field_name, f"{field_name}: string contains NUL byte")
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise StrictJsonError("invalid_utf8", field_name, f"{field_name}: invalid UTF-8: {exc}") from exc
    if non_empty and not value:
        raise StrictJsonError("invalid_field_type", field_name, f"{field_name}: string must not be empty")
    if max_bytes is not None and len(encoded) > max_bytes:
        raise RecordSizeError(field_name, len(encoded), max_bytes)
    return value


def require_strict_bool(value: object, *, field_name: str = "value") -> bool:
    """Require an exact ``bool`` value."""
    if type(value) is not bool:
        raise StrictJsonError(
            "invalid_field_type", field_name, f"{field_name}: expected bool, got {type(value).__name__}"
        )
    return value


def require_strict_int(
    value: object,
    *,
    field_name: str = "value",
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Require an exact ``int`` (rejecting ``bool``) within optional inclusive bounds."""
    result = StrictJsonCodec.require_strict_int(value, field_name=field_name)
    if min_value is not None and result < min_value:
        raise StrictJsonError(
            "invalid_number_type", field_name, f"{field_name}: expected int >= {min_value}, got {result}"
        )
    if max_value is not None and result > max_value:
        raise StrictJsonError(
            "invalid_number_type", field_name, f"{field_name}: expected int <= {max_value}, got {result}"
        )
    return result


def _validate_freeze_thaw_scalar(value: Any, *, field_name: str) -> Any:
    if value is None or type(value) is bool or type(value) is int:
        return value
    if type(value) is float:
        _validate_decoded_float(value, record_type=field_name)
        return value
    if type(value) is str:
        _validate_decoded_str(value, record_type=field_name)
        return value
    raise StrictJsonError(
        "invalid_field_type",
        field_name,
        f"{field_name}: unsupported JSON value type {type(value).__name__}",
    )


def _convert_json_value(
    value: Any,
    *,
    freeze: bool,
    field_name: str,
    max_depth: int,
    depth: int,
    seen: set[int],
) -> Any:
    if isinstance(value, Mapping):
        if depth > max_depth:
            raise StrictJsonError(
                "max_depth_exceeded",
                field_name,
                f"{field_name}: nesting depth exceeded {max_depth}",
            )
        obj_id = id(value)
        if obj_id in seen:
            raise StrictJsonError(
                "max_depth_exceeded",
                field_name,
                f"{field_name}: cyclic reference detected",
            )
        seen.add(obj_id)
        try:
            converted: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise StrictJsonError(
                        "invalid_object_keys",
                        field_name,
                        f"{field_name}: mapping keys must be str, got {type(key).__name__}",
                    )
                _validate_decoded_str(key, record_type=field_name)
                converted[key] = _convert_json_value(
                    item,
                    freeze=freeze,
                    field_name=f"{field_name}.{key}",
                    max_depth=max_depth,
                    depth=depth + 1,
                    seen=seen,
                )
            return MappingProxyType(converted) if freeze else converted
        finally:
            seen.discard(obj_id)

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview)):
        if depth > max_depth:
            raise StrictJsonError(
                "max_depth_exceeded",
                field_name,
                f"{field_name}: nesting depth exceeded {max_depth}",
            )
        obj_id = id(value)
        if obj_id in seen:
            raise StrictJsonError(
                "max_depth_exceeded",
                field_name,
                f"{field_name}: cyclic reference detected",
            )
        seen.add(obj_id)
        try:
            items = [
                _convert_json_value(
                    item,
                    freeze=freeze,
                    field_name=f"{field_name}[{idx}]",
                    max_depth=max_depth,
                    depth=depth + 1,
                    seen=seen,
                )
                for idx, item in enumerate(value)
            ]
            return tuple(items) if freeze else items
        finally:
            seen.discard(obj_id)

    return _validate_freeze_thaw_scalar(value, field_name=field_name)


def freeze_json_value(
    value: Any,
    *,
    field_name: str = "json_value",
    max_depth: int = 64,
) -> Any:
    """Validate and recursively freeze a JSON-compatible value into immutable containers.

    Mappings (including ``MappingProxyType``) become ``MappingProxyType`` with
    exact ``str`` keys; non-string/non-bytes ``Sequence`` instances become ``tuple``.
    Rejects non-finite floats, invalid UTF-8 strings, cyclic references, excessive
    container depth (``> max_depth``), and unsupported value types with
    :class:`StrictJsonError` (invalid ``max_depth`` raises ``ValueError``).
    """
    validated_depth = _validate_max_depth(max_depth)
    return _convert_json_value(
        value,
        freeze=True,
        field_name=field_name,
        max_depth=validated_depth,
        depth=1,
        seen=set(),
    )


def thaw_json_value(
    value: Any,
    *,
    field_name: str = "json_value",
    max_depth: int = 64,
) -> Any:
    """Validate and recursively thaw a JSON-compatible value into mutable containers.

    Mappings (including ``MappingProxyType``) become plain ``dict`` instances with
    exact ``str`` keys; non-string/non-bytes ``Sequence`` instances become ``list``.
    Rejects non-finite floats, invalid UTF-8 strings, cyclic references, excessive
    container depth (``> max_depth``), and unsupported value types with
    :class:`StrictJsonError` (invalid ``max_depth`` raises ``ValueError``).
    """
    validated_depth = _validate_max_depth(max_depth)
    return _convert_json_value(
        value,
        freeze=False,
        field_name=field_name,
        max_depth=validated_depth,
        depth=1,
        seen=set(),
    )


__all__ = (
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
)
