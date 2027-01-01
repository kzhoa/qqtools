import hashlib
import json
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

__all__ = [
    "HybridPartition",
    "collect_no_decay_params",
    "collect_no_muon_params",
    "partition_hybrid_params",
    "build_param_groups",
    "build_hybrid_param_groups",
    "unwrap_logical_model",
    "hash_param_group_names",
    "compute_optimizer_param_group_names_hash",
]

HYBRID_MUON_MIN_AUTO_DIM = 8

_AUTO_NO_MUON_MODULE_TYPES: tuple[type[nn.Module], ...] = tuple(
    cls
    for cls in (
        nn.Embedding,
        nn.EmbeddingBag,
        nn.LayerNorm,
        getattr(nn, "RMSNorm", None),
    )
    if isinstance(cls, type)
)

_HYBRID_SLOT_ROLES: tuple[tuple[bool, bool], ...] = (
    (True, False),  # slot 0: Muon + decay
    (True, True),  # slot 1: Muon + decay_exempt
    (False, False),  # slot 2: AdamW + decay
    (False, True),  # slot 3: AdamW + decay_exempt
)


def unwrap_logical_model(model: nn.Module) -> nn.Module:
    """Strip genuine DDP and torch.compile wrappers without touching user submodules."""
    try:
        from torch._dynamo.eval_frame import OptimizedModule
    except ImportError:
        OptimizedModule = None

    while True:
        if isinstance(model, nn.parallel.DistributedDataParallel):
            model = model.module
        elif OptimizedModule is not None and isinstance(model, OptimizedModule):
            model = model._orig_mod
        else:
            return model


def hash_param_group_names(group_names: Sequence[Sequence[str]]) -> str:
    """Compute canonical SHA-256 digest of ordered parameter-group names."""
    return hashlib.sha256(json.dumps(group_names, separators=(",", ":")).encode()).hexdigest()


def compute_optimizer_param_group_names_hash(model: nn.Module, optimizer: torch.optim.Optimizer) -> str | None:
    """Hash the optimizer's ordered logical parameter-group layout for a model.

    Returns None when model/optimizer are not PyTorch instances or when the optimizer
    contains parameters that do not belong to the unwrapped logical model.
    """
    if not issubclass(type(model), nn.Module) or not issubclass(type(optimizer), torch.optim.Optimizer):
        return None
    logical_model = unwrap_logical_model(model)
    id_to_name = {id(p): name for name, p in logical_model.named_parameters()}
    group_names: list[tuple[str, ...]] = []
    for group in optimizer.param_groups:
        names: list[str] = []
        for param in group.get("params", ()):
            name = id_to_name.get(id(param))
            if name is None:
                return None
            names.append(name)
        group_names.append(tuple(names))
    return hash_param_group_names(group_names)


def _iter_validated_hook_names(raw: Any, *, hook_name: str, prefix: str, strict: bool) -> list[str]:
    if not strict:
        return list(raw)
    location = f"{prefix}{hook_name}()" if prefix else f"{hook_name}()"
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, Iterable):
        raise ValueError(
            f"{location} must return an iterable of non-empty parameter name strings "
            f"(not str, bytes, or Mapping), got {type(raw).__name__}"
        )
    result: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item or not item.strip():
            raise ValueError(f"{location} item[{idx}] must be a non-empty string, got {item!r}")
        result.append(item)
    return result


def _collect_hook_params(
    module: nn.Module,
    *,
    local_hook: str,
    deep_hook: str,
    strict: bool,
    prefix: str = "",
) -> set[str]:
    names: set[str] = set()

    if hasattr(module, deep_hook):
        raw = getattr(module, deep_hook)()
        for name in _iter_validated_hook_names(raw, hook_name=deep_hook, prefix=prefix, strict=strict):
            names.add(f"{prefix}{name}" if prefix else name)
        return names

    if hasattr(module, local_hook):
        raw = getattr(module, local_hook)()
        for name in _iter_validated_hook_names(raw, hook_name=local_hook, prefix=prefix, strict=strict):
            names.add(f"{prefix}{name}" if prefix else name)

    for child_name, child in module._modules.items():
        if child is None:
            continue
        child_prefix = f"{prefix}{child_name}." if prefix else f"{child_name}."
        names |= _collect_hook_params(
            child,
            local_hook=local_hook,
            deep_hook=deep_hook,
            strict=strict,
            prefix=child_prefix,
        )

    return names


def collect_no_decay_params(model: nn.Module) -> set[str]:
    """Walk the module tree and collect fully-qualified parameter names
    that should be exempt from weight decay.

    Convention methods on nn.Module submodules:
    - no_decay_deep() -> Iterable[str]: stops recursion into subtree
    - no_decay() -> Iterable[str]: continues recursion into children
    """
    return _collect_hook_params(
        model,
        local_hook="no_decay",
        deep_hook="no_decay_deep",
        strict=False,
    )


def collect_no_muon_params(model: nn.Module) -> set[str]:
    """Walk the module tree and collect fully-qualified parameter names
    that should be excluded from Muon routing (kept on auxiliary AdamW).

    Convention methods on nn.Module submodules:
    - no_muon_deep() -> Iterable[str]: stops recursion into subtree for this walk only
    - no_muon() -> Iterable[str]: continues recursion into children
    """
    return _collect_hook_params(
        model,
        local_hook="no_muon",
        deep_hook="no_muon_deep",
        strict=True,
    )


def _collect_auto_no_muon_param_ids(logical_model: nn.Module) -> set[int]:
    """Collect parameter identities owned directly by Embedding/EmbeddingBag/LayerNorm/RMSNorm."""
    excluded_ids: set[int] = set()
    for module in logical_model.modules():
        if isinstance(module, _AUTO_NO_MUON_MODULE_TYPES):
            for param in module.parameters(recurse=False):
                excluded_ids.add(id(param))
    return excluded_ids


@dataclass(frozen=True, slots=True)
class HybridPartition:
    """Canonical 4-slot parameter partition for HybridMuon with derived compact group views."""

    slot_params: tuple[tuple[nn.Parameter, ...], ...]
    slot_names: tuple[tuple[str, ...], ...]
    hybrid_layout_hash: str

    @property
    def groups(self) -> tuple[tuple[nn.Parameter, ...], ...]:
        return tuple(params for params in self.slot_params if params)

    @property
    def group_names(self) -> tuple[tuple[str, ...], ...]:
        return tuple(names for params, names in zip(self.slot_params, self.slot_names, strict=True) if params)

    @property
    def group_use_muon(self) -> tuple[bool, ...]:
        return tuple(_HYBRID_SLOT_ROLES[i][0] for i, params in enumerate(self.slot_params) if params)

    @property
    def group_decay_exempt(self) -> tuple[bool, ...]:
        return tuple(_HYBRID_SLOT_ROLES[i][1] for i, params in enumerate(self.slot_params) if params)


def partition_hybrid_params(
    logical_model: nn.Module,
    *,
    optim_model: nn.Module | None = None,
    no_decay_names: Iterable[str] | None = None,
) -> HybridPartition:
    """Partition trainable parameters into canonical HybridMuon (Muon/AdamW x decay/exempt) slots.

    Args:
        logical_model: Unwrapped logical ``nn.Module``.
        optim_model: Optional optimization model (e.g. DDP-wrapped) whose trainable
            parameter identity and order must match ``logical_model``.
        no_decay_names: Optional pre-collected no-decay parameter names to avoid
            re-invoking one-shot ``no_decay`` hooks when callers already walked them.

    Returns:
        Frozen ``HybridPartition`` with both 4-slot canonical layout (retaining empty
        slots for ``hybrid_layout_hash``) and compact non-empty physical groups.
    """
    optim_model = logical_model if optim_model is None else optim_model
    trainable = [(name, p) for name, p in logical_model.named_parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Expected at least one trainable parameter")
    trainable_ids = [id(p) for _, p in trainable]
    if trainable_ids != [id(p) for p in optim_model.parameters() if p.requires_grad]:
        raise ValueError("optim_model trainable parameter identity or order mismatch")

    auto_no_muon_ids = _collect_auto_no_muon_param_ids(logical_model)

    raw_no_muon = collect_no_muon_params(logical_model)
    alias_params = dict(logical_model.named_parameters(remove_duplicate=False))
    hook_no_muon_ids: set[int] = set()
    unknown_no_muon: list[str] = []
    for name in sorted(raw_no_muon):
        param = alias_params.get(name)
        if param is None:
            unknown_no_muon.append(name)
        elif param.requires_grad:
            hook_no_muon_ids.add(id(param))
    for name in unknown_no_muon:
        warnings.warn(f"[qPipeline] no_muon name '{name}' does not correspond to any model parameter — skipping.")

    raw_no_decay = collect_no_decay_params(logical_model) if no_decay_names is None else set(no_decay_names)
    canonical_params = dict(logical_model.named_parameters())
    valid_no_decay_names: set[str] = set()
    unknown_no_decay: list[str] = []
    for name in sorted(raw_no_decay):
        param = canonical_params.get(name)
        if param is None:
            unknown_no_decay.append(name)
        elif param.requires_grad:
            valid_no_decay_names.add(name)
    for name in unknown_no_decay:
        warnings.warn(f"[qPipeline] no_decay name '{name}' does not correspond to any model parameter — skipping.")

    excluded_muon_ids = auto_no_muon_ids | hook_no_muon_ids
    slot_param_lists: list[list[nn.Parameter]] = [[], [], [], []]
    slot_name_lists: list[list[str]] = [[], [], [], []]

    for name, param in trainable:
        is_muon = (
            param.ndim == 2 and min(param.shape) >= HYBRID_MUON_MIN_AUTO_DIM and id(param) not in excluded_muon_ids
        )
        is_decay_exempt = name in valid_no_decay_names
        slot_idx = (0 if is_muon else 2) + (1 if is_decay_exempt else 0)
        slot_param_lists[slot_idx].append(param)
        slot_name_lists[slot_idx].append(name)

    slot_params = tuple(tuple(items) for items in slot_param_lists)
    slot_names = tuple(tuple(items) for items in slot_name_lists)
    hybrid_layout_hash = hash_param_group_names(slot_names)

    return HybridPartition(
        slot_params=slot_params,
        slot_names=slot_names,
        hybrid_layout_hash=hybrid_layout_hash,
    )


def build_hybrid_param_groups(
    partition: HybridPartition,
    optimizer_params: Mapping[str, Any],
    *,
    lr: float | None = None,
    initial_lr: float | None = None,
) -> list[dict[str, Any]]:
    """Materialize compact non-empty HybridMuon param_groups from a HybridPartition."""
    configured_decay = optimizer_params.get("weight_decay", 0.0)
    shared = {k: v for k, v in optimizer_params.items() if k != "weight_decay"}
    if lr is not None:
        shared["lr"] = lr
    if initial_lr is not None:
        shared["initial_lr"] = initial_lr

    param_groups: list[dict[str, Any]] = []
    for params, use_muon, decay_exempt in zip(
        partition.groups,
        partition.group_use_muon,
        partition.group_decay_exempt,
        strict=True,
    ):
        group: dict[str, Any] = {
            "params": list(params),
            "use_muon": use_muon,
            "decay_exempt": decay_exempt,
            "weight_decay": 0.0 if decay_exempt else configured_decay,
            **shared,
        }
        param_groups.append(group)
    return param_groups


def build_param_groups(
    model: nn.Module, optimizer_params: dict, no_decay_names: set = None, *, force_split_no_decay: bool = False
) -> list:
    """Build optimizer param groups with no-weight-decay splitting.

    Returns a list of param group dicts. Split only for trainable exemptions.
    At zero weight decay, force_split_no_decay preserves the split for later updates.

    If no_decay_names is provided, skips internal collection.
    """
    weight_decay = optimizer_params.get("weight_decay", 0.0)

    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}

    if not trainable or (not force_split_no_decay and weight_decay == 0.0):
        return [{"params": list(trainable.values()), **optimizer_params}]

    if no_decay_names is None:
        no_decay_names = collect_no_decay_params(model)

    valid_no_decay_names = set()
    all_param_names = dict(model.named_parameters())
    for name in sorted(no_decay_names):
        if name not in all_param_names:
            warnings.warn(f"[qPipeline] no_decay name '{name}' does not correspond to any model parameter — skipping.")
        elif not all_param_names[name].requires_grad:
            pass
        else:
            valid_no_decay_names.add(name)

    if not valid_no_decay_names:
        return [{"params": list(trainable.values()), **optimizer_params}]

    decay_params = []
    no_decay_params = []
    for name, param in trainable.items():
        if name in valid_no_decay_names:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    shared_params = {k: v for k, v in optimizer_params.items() if k != "weight_decay"}
    return [
        {"params": decay_params, **optimizer_params},
        {"params": no_decay_params, "weight_decay": 0.0, **shared_params},
    ]
