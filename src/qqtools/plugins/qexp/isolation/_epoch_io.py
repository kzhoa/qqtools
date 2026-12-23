"""Pure storage-only leaf module for bounded epoch fence and slot file I/O.

Depends solely on the Python standard library and ``..storage.{errors,locks,store}``
so bounded subprocess invocations (``python -s -m <pkg>.isolation._epoch_io``) never
import ``kernel/`` or the rest of ``isolation/``.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Final

from ..storage.errors import AlreadyExistsError, MutationFenceError
from ..storage.locks import ensure_lock_file
from ..storage.store import (
    MutationFence,
    atomic_replace_bytes,
    atomic_replace_json,
    create_if_absent_json,
    ensure_directory,
    fenced_mutations,
    open_directory_nofollow,
    read_json_limited,
)

EPOCH_PROTOCOL_VERSION: Final[int] = 2
EPOCH_FILE_MAX_BYTES: Final[int] = 8_192
ISOLATION_DIRNAME: Final[str] = "isolation"
EPOCHS_DIRNAME: Final[str] = "epochs"
EPOCH_FILENAME: Final[str] = "epoch.json"
VALID_EPOCH_MODES: Final[frozenset[str]] = frozenset({"normal", "stop_epoch"})

_EPOCH_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {"protocol_version", "executor_epoch", "active", "mode", "updated_at"}
)
_CANONICAL_UINT_RE: Final[re.Pattern[str]] = re.compile(r"^(?:0|[1-9][0-9]*)$")
_EPOCH_DIGITS_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+$")


def epoch_phase_rank(mode: str, active: bool) -> int:
    """Return monotonic within-epoch phase rank (1..4)."""
    if mode == "normal":
        return 1 if active else 2
    if mode == "stop_epoch":
        return 3 if active else 4
    raise ValueError(f"Invalid epoch mode: {mode!r}")


def epoch_marker_filename(epoch_val: int, rank: int) -> str:
    """Return canonical immutable epoch marker filename."""
    return f"e{epoch_val:010d}_p{rank}.json"


def parse_canonical_uint(raw: str) -> int | None:
    """Parse a canonical non-negative ASCII integer string (rejects leading zeros like ``'010'``)."""
    if type(raw) is not str or not _CANONICAL_UINT_RE.fullmatch(raw):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def parse_canonical_epoch_str(raw: str) -> int | None:
    """Parse a canonical positive epoch integer string (``>= 1``, no leading zeros)."""
    value = parse_canonical_uint(raw)
    if value is None or value < 1:
        return None
    return value


def parse_epoch_marker_name(name: str) -> tuple[int, int] | None:
    """Parse canonical ``e<epoch>_p<rank>.json`` into ``(epoch, rank)`` or ``None``."""
    if not (name.startswith("e") and name.endswith(".json")):
        return None
    body = name[1:-5]
    parts = body.split("_p")
    if len(parts) != 2:
        return None
    epoch_str, rank_str = parts
    if not epoch_str or not _EPOCH_DIGITS_RE.fullmatch(epoch_str):
        return None
    # Match canonical formatter f"e{epoch:010d}_p{rank}.json": exactly 10 digits below 10**10,
    # and unpadded (no leading zero) at or above 10**10.
    if len(epoch_str) < 10 or (len(epoch_str) > 10 and epoch_str[0] == "0"):
        return None
    rank_val = parse_canonical_uint(rank_str)
    if rank_val is None or rank_val not in (1, 2, 3, 4):
        return None
    try:
        epoch_val = int(epoch_str)
    except ValueError:
        return None
    if epoch_val < 1:
        return None
    return (epoch_val, rank_val)


class EpochFieldValidationError(ValueError):
    """Raised when one epoch fence field fails strict validation."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        super().__init__(message)


def validate_epoch_record_fields(
    protocol_version: object,
    executor_epoch: object,
    active: object,
    mode: object,
    updated_at: object,
) -> tuple[int, int]:
    """Validate epoch fence field values and return ``(epoch, phase_rank)``."""
    if type(protocol_version) is not int or protocol_version != EPOCH_PROTOCOL_VERSION:
        raise EpochFieldValidationError(
            "protocol_version",
            f"Epoch record protocol_version must be {EPOCH_PROTOCOL_VERSION}.",
        )
    if type(executor_epoch) is not int or executor_epoch < 1:
        raise EpochFieldValidationError("epoch", "Epoch record executor_epoch must be a positive int.")
    if type(active) is not bool:
        raise EpochFieldValidationError("active", "Epoch record active must be a bool.")
    if type(mode) is not str or mode not in VALID_EPOCH_MODES:
        raise EpochFieldValidationError("mode", f"Epoch record mode invalid: {mode!r}.")
    if type(updated_at) is not str or not updated_at or "\x00" in updated_at:
        raise EpochFieldValidationError("updated_at", "Epoch record updated_at must be a non-empty str.")
    return (executor_epoch, epoch_phase_rank(mode, active))


def epoch_record_key_from_mapping(raw: object) -> tuple[int, int]:
    """Validate a decoded epoch fence dict and return its monotonic ``(epoch, phase_rank)`` key."""
    if type(raw) is not dict:
        raise ValueError("Epoch record must be a dict.")
    if set(raw.keys()) != _EPOCH_RECORD_KEYS:
        raise ValueError("Epoch record keys do not match protocol schema.")
    return validate_epoch_record_fields(
        raw["protocol_version"],
        raw["executor_epoch"],
        raw["active"],
        raw["mode"],
        raw["updated_at"],
    )


def find_highest_epoch_marker(epochs_dir: Path) -> tuple[tuple[int, int], list[str]] | None:
    """Return ``(best_key, sorted_matching_names)`` in ``epochs_dir``, or ``None`` if absent/empty."""
    try:
        with open_directory_nofollow(epochs_dir) as dir_fd:
            names = os.listdir(dir_fd)
    except FileNotFoundError:
        return None

    best_key: tuple[int, int] | None = None
    best_names: list[str] = []
    for name in names:
        if name.startswith("."):
            continue
        parsed = parse_epoch_marker_name(name)
        if parsed is None:
            continue
        if best_key is None or parsed > best_key:
            best_key = parsed
            best_names = [name]
        elif parsed == best_key:
            best_names.append(name)

    if best_key is None:
        return None
    return (best_key, sorted(best_names))


def read_highest_epoch_raw(runtime_root: Path) -> dict[str, Any] | None:
    """Read and validate the strictly highest epoch dict across ``epoch.json`` and ``epochs/``."""
    iso_dir = Path(runtime_root) / ISOLATION_DIRNAME
    epoch_path = iso_dir / EPOCH_FILENAME
    epochs_dir = iso_dir / EPOCHS_DIRNAME

    best_key: tuple[int, int] | None = None
    best_raw: dict[str, Any] | None = None
    try:
        mirror_raw = read_json_limited(
            epoch_path,
            max_bytes=EPOCH_FILE_MAX_BYTES,
            record_type="epoch_fence",
        )
    except FileNotFoundError:
        pass
    else:
        best_key = epoch_record_key_from_mapping(mirror_raw)
        best_raw = mirror_raw

    highest = find_highest_epoch_marker(epochs_dir)
    if highest is not None:
        marker_key, marker_names = highest
        marker_raw: dict[str, Any] | None = None
        for name in marker_names:
            raw = read_json_limited(
                epochs_dir / name,
                max_bytes=EPOCH_FILE_MAX_BYTES,
                record_type="epoch_fence",
            )
            if epoch_record_key_from_mapping(raw) != marker_key:
                raise ValueError(f"Epoch marker {name!r} contents do not match filename {marker_key!r}.")
            marker_raw = raw
        if marker_raw is not None and (best_key is None or marker_key >= best_key):
            best_raw = marker_raw
    return best_raw


def publish_epoch_raw(
    runtime_root: Path,
    epoch_val: int,
    *,
    active: bool,
    mode: str,
    updated_at: str,
) -> dict[str, Any]:
    """Durably publish an immutable epoch marker and mirror ``epoch.json`` monotonically."""
    iso_dir = Path(runtime_root) / ISOLATION_DIRNAME
    epoch_path = iso_dir / EPOCH_FILENAME
    epochs_dir = iso_dir / EPOCHS_DIRNAME
    encoded_obj: dict[str, Any] = {
        "protocol_version": EPOCH_PROTOCOL_VERSION,
        "executor_epoch": epoch_val,
        "active": active,
        "mode": mode,
        "updated_at": updated_at,
    }
    target_key = epoch_record_key_from_mapping(encoded_obj)
    marker_path = epochs_dir / epoch_marker_filename(epoch_val, target_key[1])

    def _assert_monotonic() -> None:
        current_raw = read_highest_epoch_raw(runtime_root)
        if current_raw is None:
            return
        current_key = epoch_record_key_from_mapping(current_raw)
        if current_key > target_key:
            raise MutationFenceError(
                f"Refusing non-monotonic epoch publish: on-disk={current_key!r} > target={target_key!r}"
            )

    with fenced_mutations(MutationFence(root=iso_dir, before_write=_assert_monotonic)):
        try:
            create_if_absent_json(
                marker_path,
                encoded_obj,
                max_bytes=EPOCH_FILE_MAX_BYTES,
                mode=0o600,
            )
        except AlreadyExistsError:
            existing = read_json_limited(
                marker_path,
                max_bytes=EPOCH_FILE_MAX_BYTES,
                record_type="epoch_fence",
            )
            if epoch_record_key_from_mapping(existing) != target_key:
                raise ValueError(f"Existing epoch marker {marker_path.name!r} does not match {target_key!r}.") from None
            encoded_obj = existing
        _assert_monotonic()
        atomic_replace_json(
            epoch_path,
            encoded_obj,
            max_bytes=EPOCH_FILE_MAX_BYTES,
            mode=0o600,
        )
        _assert_monotonic()
    return encoded_obj


def write_assign_bytes(target_path: Path, payload: bytes) -> None:
    """Atomically write slot assignment bytes with mode ``0o600``."""
    atomic_replace_bytes(Path(target_path), payload, mode=0o600)


def ensure_slot_lock_file(target_path: Path) -> None:
    """Ensure the parent directory and slot lock file exist and are durable."""
    target = Path(target_path)
    ensure_directory(target.parent, mode=0o700, private=False, sync_parent=True)
    ensure_lock_file(target, mode=0o600, private=False)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point invoked via ``python -s -m <pkg>.isolation._epoch_io``."""
    args = sys.argv[1:] if argv is None else argv
    if not args:
        return 1
    cmd = args[0]

    if cmd == "--probe" and len(args) == 1:
        return 0

    if cmd == "publish-epoch" and len(args) == 6:
        runtime_root_raw, epoch_raw, active_raw, mode, updated_at = args[1:]
        epoch_val = parse_canonical_epoch_str(epoch_raw)
        if epoch_val is None or active_raw not in ("0", "1") or mode not in VALID_EPOCH_MODES:
            return 1
        try:
            record = publish_epoch_raw(
                Path(runtime_root_raw),
                epoch_val,
                active=(active_raw == "1"),
                mode=mode,
                updated_at=updated_at,
            )
        except MutationFenceError:
            return 2
        sys.stdout.write(record["updated_at"])
        sys.stdout.flush()
        return 0

    if cmd == "read-epoch" and len(args) == 2:
        record = read_highest_epoch_raw(Path(args[1]))
        if record is None:
            sys.stdout.write("ABSENT")
        else:
            active_bit = "1" if record["active"] else "0"
            sys.stdout.write(f"{record['executor_epoch']}\n{active_bit}\n{record['mode']}\n{record['updated_at']}")
        sys.stdout.flush()
        return 0

    if cmd == "write-assign" and len(args) == 3:
        write_assign_bytes(Path(args[1]), args[2].encode("utf-8"))
        return 0

    if cmd == "serve-assign" and len(args) == 1:
        for raw_line in sys.stdin.buffer:
            line = raw_line.rstrip(b"\r\n")
            if not line:
                continue
            try:
                tab_idx = line.index(b"\t")
                target_path = Path(line[:tab_idx].decode("utf-8"))
                payload = line[tab_idx + 1 :]
                write_assign_bytes(target_path, payload)
            except Exception:  # noqa: BLE001 — reply ERR so caller recycles helper cleanly.
                sys.stdout.buffer.write(b"ERR\n")
                sys.stdout.buffer.flush()
                continue
            sys.stdout.buffer.write(b"OK\n")
            sys.stdout.buffer.flush()
        return 0

    if cmd == "ensure-slot-lock" and len(args) == 2:
        ensure_slot_lock_file(Path(args[1]))
        return 0

    return 1


__all__ = (
    "EPOCH_FILENAME",
    "EPOCH_FILE_MAX_BYTES",
    "EPOCH_PROTOCOL_VERSION",
    "EPOCHS_DIRNAME",
    "EpochFieldValidationError",
    "ISOLATION_DIRNAME",
    "VALID_EPOCH_MODES",
    "ensure_slot_lock_file",
    "epoch_marker_filename",
    "epoch_phase_rank",
    "epoch_record_key_from_mapping",
    "find_highest_epoch_marker",
    "main",
    "parse_canonical_epoch_str",
    "parse_canonical_uint",
    "parse_epoch_marker_name",
    "publish_epoch_raw",
    "read_highest_epoch_raw",
    "validate_epoch_record_fields",
    "write_assign_bytes",
)


if __name__ == "__main__":
    raise SystemExit(main())
