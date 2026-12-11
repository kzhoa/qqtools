from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import uuid
import zipfile
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from ...utils.qfilelock import _FileLockWriteGuard

if TYPE_CHECKING:
    from .qdictdataset import qDictDataset

__all__ = ["qSubView"]

_SUBVIEW_ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*(?:/[a-zA-Z0-9][a-zA-Z0-9._-]*)*")
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_ALLOWED_YAML_KEYS = frozenset({"version", "id", "sha256", "source_size", "checks", "meta"})
_ALLOWED_CHECK_KEYS = frozenset({"idx", "fields"})
_REQUIRED_META_KEYS = frozenset(
    {"format_version", "kind", "storage", "subview_id", "source_size", "num_samples", "npz_sha256"}
)
_FIXED_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys and preserves timestamps as strings."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                hash(key)
            except TypeError as exc:
                raise ValueError(f"Unhashable YAML mapping key: {key!r}") from exc
            if key in mapping:
                raise ValueError(f"Duplicate YAML mapping key: {key!r}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _construct_timestamp_as_str(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> str:
    return str(loader.construct_scalar(node))


_StrictSafeLoader.add_constructor("tag:yaml.org,2002:timestamp", _construct_timestamp_as_str)


def _is_valid_subview_id(value: object) -> bool:
    return isinstance(value, str) and _SUBVIEW_ID_RE.fullmatch(value) is not None and ".." not in value.split("/")


def _validate_subview_id(value: object) -> str:
    if not _is_valid_subview_id(value):
        raise ValueError(
            f"Invalid subview id {value!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9._-]*(/[a-zA-Z0-9][a-zA-Z0-9._-]*)*$ without '..'"
        )
    assert isinstance(value, str)
    return value


def _validate_non_bool_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {value!r}")
    return value


def _validate_sha256(value: object) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"sha256 must be a 64-character hex string, got {value!r}")
    return value.lower()


def _validate_json_compatible(value: Any, *, path: str = "meta") -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite float: {value!r}")
        return value
    if isinstance(value, list):
        return [_validate_json_compatible(item, path=f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{path} keys must be strings, got {type(k).__name__}")
            out[k] = _validate_json_compatible(v, path=f"{path}.{k}")
        return out
    raise ValueError(f"{path} must be JSON-compatible, got {type(value).__name__}")


def _normalize_scalar(value: Any, *, context: str) -> bool | int | float | str:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{context}: expected scalar Tensor (numel == 1), got shape {tuple(value.shape)}")
        value = value.item()
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"{context}: expected scalar ndarray (size == 1), got shape {value.shape}")
        value = value.item()
    elif isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (bool, str, int, float)):
        return value
    raise ValueError(f"{context}: expected scalar (bool, int, float, str), got {type(value).__name__}")


def _scalars_equal(actual: bool | int | float | str, expected: bool | int | float | str) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is bool and type(expected) is bool and actual is expected
    if isinstance(actual, str) or isinstance(expected, str):
        return isinstance(actual, str) and isinstance(expected, str) and actual == expected
    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected
    a = float(actual)
    b = float(expected)
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def _validate_checks(raw_checks: object, *, source_size: int) -> list[dict[str, Any]]:
    if not isinstance(raw_checks, list):
        raise ValueError(f"checks must be a list, got {type(raw_checks).__name__}")
    validated: list[dict[str, Any]] = []
    for pos, entry in enumerate(raw_checks):
        if not isinstance(entry, dict):
            raise ValueError(f"checks[{pos}] must be a mapping, got {type(entry).__name__}")
        keys = set(entry.keys())
        unknown = keys - _ALLOWED_CHECK_KEYS
        if unknown:
            raise ValueError(f"checks[{pos}] has unknown keys: {sorted(unknown)}")
        if "idx" not in entry or "fields" not in entry:
            raise ValueError(f"checks[{pos}] must contain 'idx' and 'fields'")
        idx = _validate_non_bool_int(entry["idx"], name=f"checks[{pos}].idx")
        if idx < 0 or idx >= source_size:
            raise ValueError(f"checks[{pos}].idx={idx} out of range [0, {source_size})")
        fields = entry["fields"]
        if not isinstance(fields, dict) or not fields:
            raise ValueError(f"checks[{pos}].fields must be a non-empty mapping")
        clean_fields: dict[str, bool | int | float | str] = {}
        for k, v in fields.items():
            if not isinstance(k, str):
                raise ValueError(f"checks[{pos}].fields keys must be str, got {type(k).__name__}")
            if not isinstance(v, (bool, int, float, str)):
                raise ValueError(f"checks[{pos}].fields[{k!r}] must be a scalar, got {type(v).__name__}")
            clean_fields[k] = v
        validated.append({"idx": idx, "fields": clean_fields})
    return validated


def _normalize_indices_array(raw_indices: Any, *, source_size: int) -> np.ndarray:
    if isinstance(raw_indices, np.ndarray):
        arr = raw_indices
    else:
        if isinstance(raw_indices, (str, bytes)):
            raise ValueError("indices must be a 1D integer sequence or ndarray, not str/bytes")
        items = list(raw_indices)
        for i, item in enumerate(items):
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"indices[{i}] must be an integer (not bool), got {item!r}")
        arr = np.asarray(items, dtype=np.int64)

    if arr.ndim != 1:
        raise ValueError(f"indices must be 1D, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"indices must have an integer dtype, got {arr.dtype}")
    if arr.dtype == np.uint64 and arr.size > 0 and int(arr.max()) > np.iinfo(np.int64).max:
        raise ValueError("uint64 indices exceed int64 max")

    indices = np.ascontiguousarray(arr, dtype=np.int64)
    if indices.size > 0:
        min_idx = int(indices.min())
        max_idx = int(indices.max())
        if min_idx < 0 or max_idx >= source_size:
            raise ValueError(f"indices out of range [0, {source_size}): min={min_idx}, max={max_idx}")
        if indices.size > 1 and np.unique(indices).size != indices.size:
            raise ValueError("indices must not contain duplicates")
    indices.setflags(write=False)
    return indices


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _write_deterministic_npz(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, arr in arrays.items():
                buf = io.BytesIO()
                np.save(buf, arr, allow_pickle=False)
                info = zipfile.ZipInfo(f"{name}.npy", date_time=_FIXED_ZIP_TIMESTAMP)
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, buf.getvalue())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _close_if_newly_opened(dataset: Any, was_open: bool) -> None:
    if not was_open:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()


def _dataset_has_open_handles(dataset: Any) -> bool:
    return getattr(dataset, "_environments", None) is not None or bool(getattr(dataset, "_initialized", False))


class qSubView:
    """Portable, deterministic index-subset view over a single source dataset."""

    def __init__(
        self,
        *,
        id: str,
        source_size: int,
        sha256: str,
        indices: np.ndarray,
        checks: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.id = _validate_subview_id(id)
        self.source_size = _validate_non_bool_int(source_size, name="source_size")
        if self.source_size < 0:
            raise ValueError(f"source_size must be non-negative, got {self.source_size}")
        self.sha256 = _validate_sha256(sha256)
        self.indices = _normalize_indices_array(indices, source_size=self.source_size)
        self.checks = _validate_checks([] if checks is None else checks, source_size=self.source_size)
        raw_meta = {} if meta is None else copy.deepcopy(meta)
        if not isinstance(raw_meta, dict):
            raise ValueError(f"meta must be a mapping, got {type(raw_meta).__name__}")
        self.meta: dict[str, Any] = _validate_json_compatible(raw_meta)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> qSubView:
        """Load and validate a ``qSubView`` from a directory or ``subview.yaml`` path."""
        target = Path(path)
        yaml_path = target / "subview.yaml" if target.is_dir() else target
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Subview manifest not found: {yaml_path}")
        npz_path = yaml_path.parent / "indices.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Subview indices file not found: {npz_path}")

        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid subview YAML in {yaml_path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise ValueError(f"subview.yaml must be a mapping, got {type(raw).__name__}")
        keys = set(raw.keys())
        unknown = keys - _ALLOWED_YAML_KEYS
        if unknown:
            raise ValueError(f"Unknown top-level keys in {yaml_path}: {sorted(unknown)}")
        for required in ("version", "id", "sha256", "source_size"):
            if required not in raw:
                raise ValueError(f"Missing required key {required!r} in {yaml_path}")

        version = _validate_non_bool_int(raw["version"], name="version")
        if version != 1:
            raise ValueError(f"Unsupported subview version {version!r}; expected 1")

        subview_id = _validate_subview_id(raw["id"])
        expected_sha256 = _validate_sha256(raw["sha256"])
        source_size = _validate_non_bool_int(raw["source_size"], name="source_size")
        if source_size < 0:
            raise ValueError(f"source_size must be non-negative, got {source_size}")
        checks = _validate_checks(raw["checks"] if "checks" in raw else [], source_size=source_size)
        raw_meta = raw["meta"] if "meta" in raw else {}
        if not isinstance(raw_meta, dict):
            raise ValueError(f"meta must be a mapping, got {type(raw_meta).__name__}")
        meta = _validate_json_compatible(raw_meta)

        if verify:
            actual_sha256 = _sha256_file(npz_path)
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"Subview indices SHA-256 mismatch for {npz_path}: expected {expected_sha256}, got {actual_sha256}"
                )

        try:
            archive = np.load(npz_path, allow_pickle=False)
        except (zipfile.BadZipFile, OSError, ValueError) as exc:
            raise ValueError(f"Invalid .npz archive at {npz_path}: {exc}") from exc

        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError(f"Expected an .npz archive at {npz_path}, got {type(archive).__name__}")
        try:
            if "indices" not in archive.files:
                raise ValueError(f"Missing 'indices' array in {npz_path}")
            try:
                raw_indices = archive["indices"]
            except (zipfile.BadZipFile, EOFError, OSError, ValueError, zlib.error) as exc:
                raise ValueError(f"Corrupt 'indices' entry in {npz_path}: {exc}") from exc
        finally:
            archive.close()

        return cls(
            id=subview_id,
            source_size=source_size,
            sha256=expected_sha256,
            indices=raw_indices,
            checks=checks,
            meta=meta,
        )

    @classmethod
    def save(
        cls,
        dir_path: str | Path,
        dataset: qDictDataset,
        indices: Sequence[int] | np.ndarray,
        *,
        id: str,
        verify_fields: Sequence[str] | None = None,
        num_checks: int = 16,
        meta: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> qSubView:
        """Write a deterministic ``qSubView`` package and return the verified instance."""
        subview_id = _validate_subview_id(id)
        checked_num_checks = _validate_non_bool_int(num_checks, name="num_checks")
        if checked_num_checks < 0:
            raise ValueError(f"num_checks must be non-negative, got {checked_num_checks}")

        clean_meta = _validate_json_compatible({} if meta is None else copy.deepcopy(meta))
        if not isinstance(clean_meta, dict):
            raise ValueError(f"meta must be a mapping, got {type(clean_meta).__name__}")

        source_size = _validate_non_bool_int(int(dataset.len()), name="source_size")
        if source_size < 0:
            raise ValueError(f"source_size must be non-negative, got {source_size}")
        clean_indices = _normalize_indices_array(indices, source_size=source_size)

        target_dir = Path(dir_path)
        yaml_path = target_dir / "subview.yaml"
        npz_path = target_dir / "indices.npz"
        if not overwrite and (yaml_path.exists() or npz_path.exists()):
            raise FileExistsError(f"Subview files already exist in {target_dir}")

        checks: list[dict[str, Any]] = []
        fields = [str(f) for f in verify_fields] if verify_fields else []
        if fields and checked_num_checks > 0:
            pool = clean_indices if clean_indices.size > 0 else np.arange(source_size, dtype=np.int64)
            if pool.size > 0:
                count = min(checked_num_checks, int(pool.size))
                positions = np.linspace(0, int(pool.size) - 1, num=count, dtype=np.int64)
                sample_indices = list(dict.fromkeys(int(pool[int(p)]) for p in positions))
                was_open = _dataset_has_open_handles(dataset)
                try:
                    for src_idx in sample_indices:
                        sample = dataset.get(src_idx)
                        entry_fields: dict[str, bool | int | float | str] = {}
                        for field_name in fields:
                            if field_name not in sample:
                                raise ValueError(f"Verification field {field_name!r} missing from sample {src_idx}")
                            scalar = _normalize_scalar(
                                sample[field_name],
                                context=f"sample[{src_idx}][{field_name!r}]",
                            )
                            entry_fields[field_name] = scalar
                        checks.append({"idx": src_idx, "fields": entry_fields})
                finally:
                    _close_if_newly_opened(dataset, was_open)

        target_dir.mkdir(parents=True, exist_ok=True)
        _write_deterministic_npz(npz_path, indices=clean_indices)
        sha256 = _sha256_file(npz_path)

        manifest: dict[str, Any] = {
            "version": 1,
            "id": subview_id,
            "sha256": sha256,
            "source_size": source_size,
            "checks": checks,
            "meta": clean_meta,
        }
        _atomic_write_text(yaml_path, yaml.safe_dump(manifest, sort_keys=False))
        return cls.load(target_dir, verify=True)

    def verify_against_dataset(self, dataset: qDictDataset) -> None:
        """Verify ``source_size`` and all spot-checks against ``dataset``."""
        actual_size = int(dataset.len())
        if actual_size != self.source_size:
            raise ValueError(
                f"Subview source_size mismatch for {self.id!r}: expected {self.source_size}, dataset has {actual_size}"
            )
        if not self.checks:
            return

        was_open = _dataset_has_open_handles(dataset)
        try:
            for pos, check in enumerate(self.checks):
                idx = check["idx"]
                sample = dataset.get(idx)
                for field_name, expected in check["fields"].items():
                    if field_name not in sample:
                        raise ValueError(f"Subview check[{pos}] field {field_name!r} missing from dataset sample {idx}")
                    actual = _normalize_scalar(sample[field_name], context=f"sample[{idx}][{field_name!r}]")
                    if not _scalars_equal(actual, expected):
                        raise ValueError(
                            f"Subview check[{pos}] mismatch at idx={idx}, field={field_name!r}: "
                            f"expected {expected!r}, got {actual!r}"
                        )
        finally:
            _close_if_newly_opened(dataset, was_open)


# --- Internal subview resolution and immutable artifact guard helpers ---


@dataclass
class _SubviewRequest:
    subview: str | Path | qSubView
    materialize: bool
    subview_processed_dir: str | Path | None
    verify: bool
    handled: bool = False
    finalize: Callable[[], None] | None = None


def _resolve_subview_source_and_target(
    subview: str | Path | qSubView,
    *,
    root: Path | None,
    processed_dir: Path | None,
    materialize: bool,
    subview_processed_dir: str | Path | None,
    verify: bool,
) -> tuple[qSubView | None, Path | None, bool]:
    """Resolve ``(loaded_subview, target_dir, used_bare_id)`` per Spec §5.2."""
    if isinstance(subview, qSubView):
        sv = subview
        used_bare_id = False
    elif (
        isinstance(subview, str)
        and not subview.startswith(("./", "../", "/"))
        and not subview.endswith(".yaml")
        and "\\" not in subview
        and _is_valid_subview_id(subview)
    ):
        used_bare_id = True
        sv = None
        if root is not None:
            candidate_yaml = Path(root) / "subviews" / subview / "subview.yaml"
            if candidate_yaml.is_file():
                sv = qSubView.load(candidate_yaml, verify=verify)
                if sv.id != subview:
                    raise ValueError(f"Subview id mismatch: manifest has {sv.id!r}, expected {subview!r}")
        if sv is None:
            subview_path = Path(subview)
            if (subview_path.is_file() and subview_path.name == "subview.yaml") or (
                subview_path.is_dir() and (subview_path / "subview.yaml").is_file()
            ):
                sv = qSubView.load(subview_path, verify=verify)
                used_bare_id = False
    else:
        used_bare_id = False
        subview_path = Path(subview)
        if (subview_path.is_file() and subview_path.name == "subview.yaml") or (
            subview_path.is_dir() and (subview_path / "subview.yaml").is_file()
        ):
            sv = qSubView.load(subview_path, verify=verify)
        else:
            sv = None

    if sv is not None:
        if subview_processed_dir is not None:
            target: Path | None = Path(subview_processed_dir).expanduser().absolute()
        elif processed_dir is not None:
            target = Path(processed_dir) / "subviews" / sv.id
        else:
            target = None
        return sv, target, used_bare_id

    if materialize:
        if subview_processed_dir is not None:
            target = Path(subview_processed_dir).expanduser().absolute()
            if (target / "meta.json").is_file():
                return None, target, False
        elif processed_dir is not None and used_bare_id and isinstance(subview, str):
            target = Path(processed_dir) / "subviews" / subview
            if (target / "meta.json").is_file():
                return None, target, True

    raise FileNotFoundError(f"Unable to locate subview {subview!r}")


def _read_meta_json(meta_path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if not _REQUIRED_META_KEYS.issubset(data.keys()):
        return None
    if data.get("format_version") != 1:
        return None
    return data


def _validate_online_meta(
    meta: dict[str, Any],
    *,
    sv: qSubView,
    expected_kind: str,
    expected_storage: str,
    target: Path,
) -> None:
    mismatches: list[str] = []
    if meta.get("kind") != expected_kind:
        mismatches.append(f"kind={meta.get('kind')!r} (expected {expected_kind!r})")
    if meta.get("storage") != expected_storage:
        mismatches.append(f"storage={meta.get('storage')!r} (expected {expected_storage!r})")
    if meta.get("subview_id") != sv.id:
        mismatches.append(f"subview_id={meta.get('subview_id')!r} (expected {sv.id!r})")
    if meta.get("source_size") != sv.source_size:
        mismatches.append(f"source_size={meta.get('source_size')!r} (expected {sv.source_size!r})")
    if meta.get("npz_sha256") != sv.sha256:
        mismatches.append(f"npz_sha256={meta.get('npz_sha256')!r} (expected {sv.sha256!r})")
    if mismatches:
        raise ValueError(
            f"Incompatible materialized subview at {target}: {', '.join(mismatches)}. "
            "Delete the stale directory or pass a distinct `subview_processed_dir`."
        )


def _validate_offline_meta(
    meta_path: Path,
    *,
    expected_kind: str,
    expected_storage: str,
    expected_subview_id: str | None,
) -> dict[str, Any]:
    meta = _read_meta_json(meta_path)
    if meta is None:
        raise ValueError(f"Corrupt or invalid materialized subview manifest: {meta_path}")
    if meta.get("kind") != expected_kind:
        raise ValueError(
            f"Materialized subview kind mismatch at {meta_path.parent}: "
            f"got {meta.get('kind')!r}, expected {expected_kind!r}"
        )
    if meta.get("storage") != expected_storage:
        raise ValueError(
            f"Materialized subview storage mismatch at {meta_path.parent}: "
            f"got {meta.get('storage')!r}, expected {expected_storage!r}"
        )
    if expected_subview_id is not None and meta.get("subview_id") != expected_subview_id:
        raise ValueError(
            f"Materialized subview_id mismatch at {meta_path.parent}: "
            f"got {meta.get('subview_id')!r}, expected {expected_subview_id!r}"
        )
    return meta


def _ensure_no_subview_dir_collision(target: Path, subviews_root: Path | None) -> None:
    if subviews_root is None:
        return
    try:
        rel = target.relative_to(subviews_root)
    except ValueError:
        return
    if not rel.parts:
        return

    # Check ancestors strictly between subviews_root and target.
    current = target.parent
    while current != subviews_root:
        if (current / "meta.json").exists() or (current / "balance_meta.npz").exists():
            raise ValueError(
                f"Subview directory collision: ancestor {current} is already an active subview directory for {target}"
            )
        current = current.parent

    # Check descendants strictly below target.
    if target.is_dir():
        for descendant in target.rglob("*"):
            if descendant.parent != target and descendant.name in {"meta.json", "balance_meta.npz"}:
                raise ValueError(
                    f"Subview directory collision: descendant {descendant.parent} is already an active subview directory under {target}"
                )


def _clean_stale_staging(target: Path) -> None:
    if not target.parent.is_dir():
        return
    prefix = f".staging.{target.name}."
    for entry in target.parent.iterdir():
        if entry.name.startswith(prefix):
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)


def _build_meta_payload(
    *,
    kind: str,
    storage: str,
    sv: qSubView,
    balance_strategy: str | None = None,
    balance_seed: int | None = None,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "kind": kind,
        "storage": storage,
        "subview_id": sv.id,
        "source_size": sv.source_size,
        "num_samples": len(sv),
        "npz_sha256": sv.sha256,
        "checks": sv.checks,
        "meta": sv.meta,
        "balance_strategy": balance_strategy if kind == "rewrite" else None,
        "balance_seed": balance_seed if kind == "rewrite" else None,
    }


def _materialize_under_lock(
    *,
    target: Path,
    subviews_root: Path | None,
    is_ready: Callable[[], bool],
    check_existing_mismatch: Callable[[], None],
    build_into_staging: Callable[[Path], Any],
) -> tuple[bool, Any]:
    """Run an immutable staged build under ``_FileLockWriteGuard``."""
    _ensure_no_subview_dir_collision(target, subviews_root)
    guard = _FileLockWriteGuard(target.parent / f".lock.{target.name}", is_ready)
    result_holder: list[Any] = []

    def writer() -> None:
        _ensure_no_subview_dir_collision(target, subviews_root)
        check_existing_mismatch()
        _clean_stale_staging(target)
        staging = target.parent / f".staging.{target.name}.{os.getpid()}.{uuid.uuid4().hex}"
        staging.mkdir(parents=True, exist_ok=True)
        try:
            result = build_into_staging(staging)
            if target.exists():
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            staging.replace(target)
            result_holder.append(result)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    wrote = guard.ensure(writer)
    return wrote, (result_holder[0] if result_holder else None)
