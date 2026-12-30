import hashlib
import json
import warnings
from collections.abc import Sequence

import torch
import torch.nn as nn

__all__ = [
    "collect_no_decay_params",
    "build_param_groups",
    "unwrap_logical_model",
    "hash_param_group_names",
    "compute_optimizer_param_group_names_hash",
]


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


def collect_no_decay_params(model: nn.Module) -> set:
    """Walk the module tree and collect fully-qualified parameter names
    that should be exempt from weight decay.

    Convention methods on nn.Module submodules:
    - no_decay_deep() -> List[str]: stops recursion into subtree
    - no_decay() -> List[str]: continues recursion into children
    """
    return _collect_no_decay(model, prefix="")


def _collect_no_decay(module: nn.Module, prefix: str) -> set:
    no_decay_names = set()

    if hasattr(module, "no_decay_deep"):
        for name in module.no_decay_deep():
            no_decay_names.add(f"{prefix}{name}" if prefix else name)
        return no_decay_names

    if hasattr(module, "no_decay"):
        for name in module.no_decay():
            no_decay_names.add(f"{prefix}{name}" if prefix else name)

    for child_name, child in module._modules.items():
        if child is None:
            continue
        child_prefix = f"{prefix}{child_name}." if prefix else f"{child_name}."
        no_decay_names |= _collect_no_decay(child, child_prefix)

    return no_decay_names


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
    for name in no_decay_names:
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
