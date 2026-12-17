---
doc_type: spec
status: active
updated_at: 2026-12-17
archived_at:
---

# qSubView Specification

`qSubView` defines a portable, deterministic index-subset artifact format and the
corresponding `qqtools` dataset loading contract for named dataset subsets.

This specification covers:
- The on-disk `qSubView` artifact format (`subview.yaml` and `indices.npz`)
- The three-directory dataset layout (`raw/`, `subviews/`, `processed/`) and flat
  per-subview derived directory (`<processed_dir>/subviews/<id>/`)
- The public Python API on `qSubView`, `qDictDataset`, and `qLmdbDataset`
- Default behaviors, boundary conditions, failure semantics, and compatibility rules

## 1. Design Principles

`qSubView` follows the `qDictDataset` model: **one dataset instance represents one
independent dataset, with no `split` concept in base classes**. Accordingly, one
`qSubView` represents one deterministic, ordered index subset over a single source dataset.

1. **Bit-exact reproducibility**: A `qSubView` is a lightweight static artifact (typically
   KB to a few MB) containing explicit 1D `int64` source indices and optional verification
   checks, rather than heavy copied payloads or fragile sampling scripts.
2. **Fail-fast integrity**: Corrupted files, mismatched source lengths, or silently
   reordered source shards fail immediately during load.
3. **Pure index view (no auxiliary-column system)**: `qSubView` carries only `indices`
   plus manifest metadata (`id`, `source_size`, `sha256`, `checks`, `meta`). Dataset
   slicing, `index_select()`, and `shuffle()` require zero subview coupling and never
   mutate sample dictionaries.
4. **Same dataset class in, same dataset class out**: `MyDataset.from_subview(...)`
   returns an instance of `MyDataset`—either as an index view (`_indices`) or backed by
   a smaller materialized storage (`data_list` or `data.lmdb`).
5. **Flat, immutable derived cache**: Each `subview_id` maps to a single clean directory
   `<processed_dir>/subviews/<id>/` with no hash or seed suffixes. Existing materialized
   caches are never silently overwritten when a source `.npz` or materialization mode
   (`view` vs `rewrite`) changes.

## 2. Directory Layout: `raw/` · `subviews/` · `processed/`

`qSubView` introduces `subviews/` as a sibling orthogonal to `raw/` and `processed/`:

| Directory | Role | Runtime Access | Typical Size |
| --- | --- | --- | --- |
| `<root>/raw/` | Upstream full source data | Read-only (may be shared read-only mount) | GB – TB |
| `<root>/subviews/<id>/` | Lightweight `qSubView` index packages | Read-only at runtime (shareable via Git/archives; also loadable from any external path) | KB – few MB |
| `<root>/processed/` | Locally derived artifacts (materialized views, balance caches) | Writable; `rm -rf processed/` never affects `raw/` or `subviews/` | On demand |

### Static Input Layout

Both standalone leaf subviews and hierarchically nested collections are supported:

```text
<root>/
├── raw/                                # [required for non-offline load, read-only]
│   └── ...
└── subviews/                           # [optional, runtime read-only]
    ├── val_id_50k/                     # Standalone leaf (id = "val_id_50k")
    │   ├── subview.yaml
    │   └── indices.npz
    └── broad_200k/                     # Nested collection (base classes remain split-agnostic)
        ├── train/                      # Leaf (id = "broad_200k/train")
        │   ├── subview.yaml
        │   └── indices.npz
        └── val_id/                     # Leaf (id = "broad_200k/val_id")
            ├── subview.yaml
            └── indices.npz
```

### Derived Layout (Flat Per-SubView Directory, Zero Hash/Seed Suffixes)

Generated when `materialize=True` (or when `balance_mode != "none"` caches balance costs;
see [balanced-sampler.md](balanced-sampler.md#qsubview-balance-integration)). Default
`materialize=False` with `balance_mode="none"` writes nothing to disk. Integrity
fingerprints live inside `meta.json`.

```text
<processed_dir>/subviews/               # Default: <root>/processed/subviews/
└── broad_200k/
    ├── .lock.train                     # FileLock at target.parent / f".lock.{target.name}"
    └── train/                          # Mirrors subview_id directly (at most one copy on disk)
        ├── data.lmdb                   # [materialize=True] qLmdbDataset copy (or data.pt for qDictDataset)
        ├── meta.json                   # [materialize=True] Self-verifying manifest (kind: "view" | "rewrite")
        └── balance_meta.npz            # [optional, owned by balanced-sampler] See balanced-sampler.md
```

Key properties of this layout:
- **Never stores duplicate LMDB copies**: One `subview_id` holds at most one `data.lmdb`.
  `meta.json["kind"]` records whether it was built in logical order (`"view"`) or
  physically pre-balanced order (`"rewrite"`).
- **Truly immutable materialized directories**: If `target / "meta.json"` already exists
  with a different `kind` (`"view"` vs `"rewrite"`), `storage`, or `npz_sha256`, loading
  raises `ValueError` instead of silently overwriting a directory that live DataLoader
  workers may be reading. Delete the stale directory or pass a distinct `subview_processed_dir`.
- **No broken `subview.yaml` in derived directories**: All manifest metadata is stored in
  `meta.json`, so derived directories are never misidentified as source subview packages.

## 3. Artifact Format Contract (Schema v1)

### 3.1 `subview.yaml`

`subview.yaml` is a flat YAML mapping parsed with strict `SafeLoader` (duplicate mapping
keys are rejected with `ValueError`; YAML timestamps are parsed as `str`; custom value
coercions such as scientific-notation rewriting are never applied):

```yaml
version: 1
id: broad_200k/train
sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
source_size: 8225293
checks:
  - idx: 0
    fields: {sid: 10001, fid: 0, natoms: 64}
  - idx: 4112646
    fields: {sid: 24819, fid: 12, natoms: 82}
meta:
  dataset: example_s2ef
  seed: 42
```

#### Field Rules

| Field | Required | Type / Constraints |
| --- | --- | --- |
| `version` | Yes | Exact integer `1` (booleans rejected). |
| `id` | Yes | String matching `^[a-zA-Z0-9][a-zA-Z0-9._-]*(/[a-zA-Z0-9][a-zA-Z0-9._-]*)*$`. No leading/trailing `/`, no `..`, no dot-prefixed hidden segments, no backslashes. |
| `sha256` | Yes | 64-character hexadecimal SHA-256 digest of the sibling `indices.npz` file (case-insensitive on input, normalized to lowercase). |
| `source_size` | Yes | Non-negative integer (booleans rejected). Must equal `dataset.len()` of the source dataset. |
| `checks` | No | Optional list of O(1) verification checks (recommended 8–16 entries for multi-shard sources to catch silent shard reordering). Defaults to `[]`. |
| `meta` | No | Free-form JSON-compatible mapping for provenance (`dict` with `str` keys, `list`, `str`, `int`, `float`, `bool`, `None`; YAML timestamps parsed as `str`). Defaults to `{}`. |

The payload file is fixed by convention to `indices.npz` in the same directory as
`subview.yaml` (no `file` field in YAML). Unknown top-level keys in `subview.yaml` are
rejected with `ValueError`; use `meta` for custom annotations.

#### Check Entry Rules

Each element in `checks` is a mapping with only the allowed keys:
- `idx` (required): integer in `[0, source_size)` (booleans rejected).
- `fields` (required): non-empty mapping of `{field_name: scalar_value}`.

**Scalar normalization for check `fields`**:
When verifying `sample = dataset.get(idx)`, each expected `field_name` is looked up in
`sample` (`sample[field_name]`; missing key raises `ValueError`) and normalized:
- `torch.Tensor` with `numel() == 1` (0-d or single-element) -> `.item()`
- `np.generic` or `np.ndarray` with `size == 1` (0-d or single-element) -> `.item()`
- `bool`: exact equality with `bool` only (`bool` is never treated equal to `int` `0`/`1`).
- `str`: exact equality.
- `int` / `float` (excluding `bool`): exact equality when both are `int`; otherwise
  compared as `float` via `math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)` (with
  `NaN == NaN` and matching signed `Inf`).

### 3.2 `.npz` Payload Contract

- Loaded strictly with `np.load(..., allow_pickle=False)`; corrupt ZIP or non-`.npz`
  files raise `ValueError`.
- **Required array `indices`**:
  - Must be 1D with an integer dtype (`np.integer`, excluding `bool`).
  - For unsigned 64-bit (`uint64`), every element must be `<= np.iinfo(np.int64).max`
    before casting.
  - Normalized on load to contiguous, read-only `np.int64` (`flags.writeable == False`).
  - Every element must satisfy `0 <= i < source_size`.
  - Duplicate indices are rejected on `load()` (`ValueError`).
  - Empty `indices` (shape `(0,)`) is valid.
  - Array order is the canonical logical order of the subview.
- Any extra arrays present in `.npz` are ignored by `qSubView` (no auxiliary-column
  loading or alignment).

### 3.3 `meta.json` Sentinel (Materialized Directory)

Written inside `<target>/meta.json`:

```json
{
  "format_version": 1,
  "kind": "rewrite",
  "storage": "lmdb",
  "subview_id": "broad_200k/train",
  "source_size": 8225293,
  "num_samples": 200000,
  "npz_sha256": "e3b0c442...",
  "checks": [{"idx": 0, "fields": {"sid": 10001, "fid": 0, "natoms": 64}}],
  "meta": {"dataset": "example_s2ef", "seed": 42},
  "balance_strategy": "v3",
  "balance_seed": 0
}
```

- `storage` is `"lmdb"` for `qLmdbDataset` and `"pt"` for `qDictDataset`.
- For `kind == "view"`, `balance_strategy` and `balance_seed` are `null`.
- For `kind == "rewrite"`, `balance_strategy` and `balance_seed` are recorded for
  provenance only and are **not** required to match on subsequent loads.
- Online hits verify `kind`, `storage`, `subview_id`, `source_size`, and `npz_sha256`;
  offline bare-ID hits verify `kind`, `storage`, and `subview_id`.

## 4. Public Python API

### 4.1 `qSubView`

Exported at `qqtools.qSubView` (lazy export, with type stub in `qqtools/__init__.pyi`),
`qqtools.torch.qdataset.qSubView`, and `qqtools.torch.qdataset.qsubview.qSubView`.

```python
class qSubView:
    id: str
    source_size: int
    sha256: str
    indices: np.ndarray              # read-only contiguous int64, shape (N,)
    meta: dict[str, Any]             # provenance mapping

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> qSubView: ...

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
    ) -> qSubView: ...

    def __len__(self) -> int: ...
    def verify_against_dataset(self, dataset: qDictDataset) -> None: ...
```

- `load(path, *, verify=True)`: accepts a directory containing `subview.yaml` or a direct
  path to `subview.yaml`. `verify=True` verifies `indices.npz` SHA-256; structural checks
  always run.
- `save(dir_path, dataset, indices, ...)`: minimal symmetric writer paired with `load()`.
  When `verify_fields` is provided (non-empty) and `num_checks > 0`, samples up to
  `num_checks` evenly spaced indices (`np.linspace`) from `indices` (or from
  `range(source_size)` when `len(indices) == 0` and `source_size > 0`) and extracts
  YAML-safe JSON-compatible scalars; when `verify_fields is None` or `num_checks == 0`,
  writes `checks: []`. Writes `indices.npz` deterministically (fixed ZIP timestamp for
  bit-exact SHA-256), writes `subview.yaml` atomically, and **returns the saved, verified
  `qSubView`**. Raises `FileExistsError` when `overwrite=False` and target files exist.
- `verify_against_dataset(dataset)`: validates `dataset.len() == self.source_size` and
  all `checks` against `dataset.get(check["idx"])`.

All validation failures raise standard Python exceptions (`ValueError`, `FileNotFoundError`,
`FileExistsError`, `IndexError`, `NotImplementedError`); no custom exception hierarchy is added.

### 4.2 `qDictDataset` & `qLmdbDataset` Integration

Existing `__init__` signatures on `qDictDataset` and `qLmdbDataset` are unchanged.

```python
class qDictDataset(torch.utils.data.Dataset, ABC):
    def load_data(self) -> list[dict] | None:
        """Optional lifecycle hook returning full data_list. Skipped on materialized subview hits."""
        return None

    @classmethod
    def from_subview(
        cls,
        subview: str | Path | qSubView | None,
        *,
        materialize: bool = False,
        subview_processed_dir: str | Path | None = None,
        verify: bool = True,
        **dataset_kwargs,
    ) -> Self: ...

    def with_subview(
        self,
        subview: str | Path | qSubView,
        *,
        verify: bool = True,
    ) -> Self: ...
```

Both `qDictDataset` and `qLmdbDataset` share this exact `from_subview()` signature
(inheriting all `cls.__init__` defaults, including `balance_seed=0`).

#### Common Usage Patterns

```python
# 1. Zero-write view over a read-only dataset root
ds = MyLmdbDataset.from_subview("broad_200k/train", root="/mnt/data")

# 2. Passthrough when subview is None (identical to MyLmdbDataset(root=...))
full_ds = MyLmdbDataset.from_subview(None, root="/mnt/data")

# 3. Materialized + balanced rewrite (single-pass LMDB build, default balance_seed=0)
fast_ds = MyLmdbDataset.from_subview(
    "broad_200k/train",
    root="/mnt/data",
    materialize=True,
    balance_mode="rewrite",
)

# 4. Offline reload after raw/ and subviews/ are removed (no need to remember build seed)
offline_ds = MyLmdbDataset.from_subview(
    "broad_200k/train",
    root="/mnt/data",
    materialize=True,
    balance_mode="rewrite",
)

# 5. Materializable qDictDataset via load_data() hook (skips full load on warm hit / offline)
class MyBigDictDataset(qDictDataset):
    def load_data(self):
        return torch.load(self.processed_paths[0], weights_only=False)

sub_mem = MyBigDictDataset.from_subview("sub_100m", root="/mnt/data", materialize=True)

# 6. Attach a subview to an already-constructed full dataset (non-mutating, never materializes)
sub_ds = full_ds.with_subview("val_id_50k")
```

## 5. Default Behaviors & Boundary Semantics

### 5.1 Index Space & Sample Dictionary Contract

- **Storage space**: `len()` and `get(true_idx)` always operate on the underlying physical
  storage.
- **View space**: `__len__()`, `__getitem__(local_idx)`, `__iter__()`, and `indices()`
  operate in the active view space.
- **Zero intrusion on slicing & shuffling**: `ds[slice]`, `ds.index_select(...)`, and
  `ds.shuffle()` behave identically to any ordinary `qDictDataset` / `qLmdbDataset`.
  Sample dictionaries returned by `__getitem__` are never mutated.

### 5.2 Subview Path Resolution Order

Shared by `from_subview(...)` and `with_subview(...)` (with Step 3 applying only when
`from_subview(..., materialize=True)`):

1. **Root-relative bare ID**: When `root` is set and `subview` is a bare `str` matching
   the `subview_id` grammar (not a `Path`, not absolute, not starting with `./` or `../`,
   not ending with `.yaml`), check `(<root>/subviews/<subview>/subview.yaml).is_file()`
   first (prevents CWD folders like `./train/` from shadowing dataset subviews). If found,
   load it and **require `loaded.id == normalized_rel_path`** (`ValueError` on mismatch).
2. **Direct filesystem path**: Otherwise, if `Path(subview)` is a `subview.yaml` file or
   a directory with `(Path(subview) / "subview.yaml").is_file()`, load it.
3. **Offline materialized lookup** (`materialize=True` only):
   - Resolve `target = Path(subview_processed_dir)` if provided (external path inputs are
     allowed here without requiring `subview` to match the `id` grammar), else
     `target = <processed_dir>/subviews/<subview>` when `root` is set and `subview` is a
     valid `subview_id` (requiring `meta["subview_id"] == subview`).
   - Verify `target / "meta.json"` exists and matches `kind` (`"rewrite"` for
     `balance_mode="rewrite"`, `"view"` for `"none"`/`"runtime"`) and `storage` (skipping
     source `npz_sha256`, `balance_strategy`, and `balance_seed`).
4. **Failure**: Otherwise raise `FileNotFoundError`.

### 5.3 Materialization & Balance Interaction

| `subview` | `materialize` | Behavior |
| --- | --- | --- |
| `None` | `False` | Unchanged legacy `cls(**dataset_kwargs)` behavior. |
| `None` | `True` (or `subview_processed_dir` set) | **Fail-fast `ValueError`**. |
| provided | `False` | Index view (`_indices = subview.indices`). Zero writes under `balance_mode="none"`. |
| provided | `True` | Materializes `<target>/` (`data.lmdb` or `data.pt` + `meta.json`). After load, `_indices` is `None`. |

For `qLmdbDataset` behavior with `balance_mode="runtime"` and `balance_mode="rewrite"`
(including `balance_meta.npz` and seed-independent `rewrite` reuse), see
[balanced-sampler.md](balanced-sampler.md#qsubview-balance-integration).

### 5.4 Boundary & Failure Rules

- **Read-only `<root>`**: `qDictDataset.__init__` ignores `OSError` on `processed_dir.mkdir()`,
  so read-only mounts work cleanly whenever writes are not needed.
- **Immutable materialized artifacts**: If `target / "meta.json"` already exists online
  with a mismatched `kind` (`"view"` vs `"rewrite"`), `storage`, `npz_sha256`,
  `subview_id`, or `source_size`, loading raises `ValueError` instead of silently
  overwriting live readers. Remove the stale directory or pass a distinct
  `subview_processed_dir`. Corrupt/partial artifacts fail fast offline and are rebuilt
  under lock online.
- **`root=None` rule**: When `root=None`, `materialize=True` requires an explicit
  `subview_processed_dir` (else `ValueError`).
- **`qDictDataset` materialization boundary**:
  - Supported for `qDictDataset` constructed with `data_list=...` or subclasses overriding
    `load_data()` (and offline reload of plain `qDictDataset` without custom `__init__`).
  - `data.pt` is a trusted local cache loaded with `torch.load(..., weights_only=False)`.
  - Calling `materialize=True` on `qLmdbDatasetBase` (not `qLmdbDataset`) or any
    `qDictDataset` subclass overriding `get()` raises `NotImplementedError`; calling it
    on a custom-`__init__` `qDictDataset` subclass that neither passes `data_list` nor
    overrides `load_data()` raises `ValueError`.
- **Leaf / ancestor directory collision**: Materializing both `foo` and `foo/train` under
  the same `processed_dir/subviews/` tree is rejected with `ValueError`.
- **Invalid `with_subview()` targets**: Calling `ds.with_subview(...)` on a dataset that
  is already indexed (`_indices is not None`), already materialized from a subview, or
  has an active full-dataset `balance_mode="rewrite"` raises `ValueError`.
- **DDP safety**: Materialization uses per-artifact `FileLock` (`_FileLockWriteGuard`)
  during `from_subview()` construction in the main process and never calls
  `torch.distributed.barrier()`.

## 6. Compatibility Impact

- **Operational level**: **L0** (additive public API and new artifact format `version: 1`;
  no changes to existing persisted formats or existing `qDictDataset` / `qLmdbDataset`
  `__init__` signatures).
- **Backward compatibility**: All existing `qDictDataset`, `qLmdbDatasetBase`,
  `qLmdbDataset`, and `_BalancedDatasetProvider` callers with `subview=None` retain
  identical behavior.
- **Planned `qDictDataset.load_data()` migration (target cleanup: `1.6.0`)**:
  - During the transition period (registered in `docs/spec/compatibility-registry.toml`
    before integration), `qDictDataset.__init__` emits a one-time `FutureWarning` per
    class when a custom `data_list`-backed subclass (`type(self) is not qDictDataset`,
    `data_list is None`, does not override `get()`) has not yet overridden `load_data()`.
  - In `1.6.0`, the warning is scheduled for removal and `qDictDataset.__init__`
    converges to a single `load_data()` template-method lifecycle.
