import copy
from collections.abc import Mapping
from typing import Any

import torch

import qqtools as qt
from qqtools.torch.optim import HybridMuon
from qqtools.torch.optim.hybrid_muon import (
    HYBRID_MUON_KIND,
    HYBRID_MUON_OPTION_DEFAULTS,
    _resolve_ns_dtype,
    _validate_hybrid_muon_options,
)

from .no_decay import (
    HybridPartition,
    build_hybrid_param_groups,
    build_param_groups,
    collect_no_decay_params,
    partition_hybrid_params,
    unwrap_logical_model,
)

__all__ = [
    "CANONICAL_OPTIMIZER_NAMES",
    "HYBRID_MUON_DEFAULTS",
    "getCanonicalName",
    "log_hybrid_partition_summary",
    "normalize_hybrid_muon_params",
    "prepare_optimizer",
]

CANONICAL_OPTIMIZER_NAMES = {
    "adamw": "AdamW",
    "sgd": "SGD",
    "rmsprop": "RMSprop",
    "adagrad": "Adagrad",
    "adam": "Adam",
    "hybrid_muon": "HybridMuon",
}

HYBRID_MUON_DEFAULTS: Mapping[str, Any] = HYBRID_MUON_OPTION_DEFAULTS

_HYBRID_MUON_ALLOWED_KEYS = frozenset(HYBRID_MUON_DEFAULTS) | {"lr"}


def getCanonicalName(name):
    __name = name.lower()
    if __name in CANONICAL_OPTIMIZER_NAMES:
        return CANONICAL_OPTIMIZER_NAMES[__name]
    else:
        raise KeyError(f"not recognized optimizer: {name}")


def normalize_hybrid_muon_params(
    raw_params: Mapping[str, Any],
    *,
    path: str = "optim.optimizer_params",
    require_min_root_lr: bool = True,
) -> dict[str, Any]:
    """Validate and normalize HybridMuon configuration parameters.

    Args:
        raw_params: Raw optimizer parameter mapping (must contain ``lr``).
        path: Dotted configuration path prefix used in error messages.
        require_min_root_lr: Enforce ``lr >= 1e-8`` for root config; set ``False``
            for phase anchors that may reach ``0.0``.

    Returns:
        Normalized dict containing all HybridMuon options with tuple ``betas``.
    """
    if not isinstance(raw_params, Mapping):
        raise ValueError(f"{path} must be a mapping")
    for key in raw_params:
        if key not in _HYBRID_MUON_ALLOWED_KEYS:
            raise ValueError(f"{path}.{key} is unsupported for hybrid_muon")
    if "lr" not in raw_params:
        raise ValueError(f"{path}.lr is required")

    merged = {**HYBRID_MUON_DEFAULTS, **raw_params}
    return _validate_hybrid_muon_options(merged, prefix=path, lr_min=1e-8 if require_min_root_lr else 0.0)


def _emit_optimizer_log(msg: str, logger=None, *, level: str = "info") -> None:
    if logger is not None:
        log_fn = getattr(logger, level, None)
        if callable(log_fn):
            log_fn(msg)
        else:
            logger.info(msg)
    elif level == "info" and qt.qdist.get_rank() == 0:
        print(f"[qPipeline:0] {msg}")


def log_hybrid_partition_summary(
    partition: HybridPartition,
    normalized_params: Mapping[str, Any],
    logger=None,
) -> None:
    slot_labels = ("muon_decay", "muon_no_decay", "adamw_decay", "adamw_no_decay")
    slot_parts: list[str] = []
    muon_tensors = 0
    muon_elems = 0
    total_tensors = 0
    total_elems = 0
    resolved_ns_dtypes: set[str] = set()
    ns_policy = normalized_params["ns_dtype"]

    for slot_idx, label in enumerate(slot_labels):
        params = partition.slot_params[slot_idx]
        t_count = len(params)
        e_count = sum(p.numel() for p in params)
        total_tensors += t_count
        total_elems += e_count
        if ns_policy == "bfloat16":
            for p in params:
                _resolve_ns_dtype(p, ns_policy)
        if slot_idx < 2:
            muon_tensors += t_count
            muon_elems += e_count
            for p in params:
                resolved_ns_dtypes.add(str(_resolve_ns_dtype(p, ns_policy)).replace("torch.", ""))
        slot_parts.append(f"{label}={t_count}({e_count})")

    elem_pct = (100.0 * muon_elems / total_elems) if total_elems else 0.0
    ns_summary = ",".join(sorted(resolved_ns_dtypes)) if resolved_ns_dtypes else "none"
    summary = (
        f"[Optimizer] HybridMuon routing: {', '.join(slot_parts)}; "
        f"muon_coverage={muon_tensors}/{total_tensors} tensors ({elem_pct:.2f}% params); "
        f"ns_dtype={ns_policy} (resolved={ns_summary}); "
        f"adamw_lr_scale={normalized_params['adamw_lr_scale']:g}"
    )
    _emit_optimizer_log(summary, logger=logger, level="info")

    for slot_idx, label in enumerate(slot_labels):
        names = partition.slot_names[slot_idx]
        if names:
            _emit_optimizer_log(f"[Optimizer] HybridMuon slot {label}: {list(names)}", logger=logger, level="debug")


def prepare_optimizer(args: qt.qDict, model, logger=None, *, _partition: HybridPartition | None = None):
    args = args.copy() if hasattr(args, "copy") else copy.copy(args)
    args.allow_notexist = False
    raw_optim = args.optim
    optim_map = raw_optim.to_dict() if callable(getattr(raw_optim, "to_dict", None)) else dict(raw_optim)

    from .optim_plan import ParamGroupLayout, resolve_initial_optimizer_spec

    optimizer_name, optimizer_params = resolve_initial_optimizer_spec(optim_map)
    if optimizer_name is None:
        optimizer_name = args.optim.optimizer

    canonical_key = optimizer_name.lower() if isinstance(optimizer_name, str) else ""
    optimizer_cls_name = getCanonicalName(optimizer_name)
    logical_model = unwrap_logical_model(model)

    if canonical_key == HYBRID_MUON_KIND:
        normalized = normalize_hybrid_muon_params(
            optimizer_params,
            path="optim.optimizer_params",
            require_min_root_lr=True,
        )
        if _partition is not None:
            partition = _partition
            layout = None
        else:
            layout = ParamGroupLayout.from_model(logical_model, optim_model=model, include_hybrid=True)
            assert layout.hybrid is not None
            partition = layout.hybrid
        param_groups = build_hybrid_param_groups(
            partition, normalized, lr=normalized["lr"], initial_lr=normalized["lr"]
        )
        optimizer = HybridMuon(param_groups, **normalized)
        if layout is not None:
            optimizer._qqtools_param_group_layout = layout
        log_hybrid_partition_summary(partition, normalized, logger=logger)
        return optimizer

    optimizer_params.setdefault("weight_decay", 0.0)
    optimizer_cls = getattr(torch.optim, optimizer_cls_name)

    trainable = [p for p in logical_model.parameters() if p.requires_grad]
    if trainable:
        layout = ParamGroupLayout.from_model(logical_model, optim_model=model, include_hybrid=False)
        if len(layout.groups) > 1:
            nd_count = len(layout.groups[1])
            total = sum(len(g) for g in layout.groups)
            _emit_optimizer_log(
                f"[Optimizer] no-decay discovery: {nd_count} parameter(s) declared via convention methods",
                logger=logger,
                level="info",
            )
            _emit_optimizer_log(
                f"[Optimizer] {nd_count}/{total} trainable parameters assigned to no-weight-decay group",
                logger=logger,
                level="info",
            )
        shared_params = {k: v for k, v in optimizer_params.items() if k != "weight_decay"}
        if "lr" in shared_params:
            shared_params.setdefault("initial_lr", shared_params["lr"])
        param_groups = [
            {
                "params": list(params),
                "weight_decay": optimizer_params["weight_decay"] if idx in layout.decay_group_indices else 0.0,
                **shared_params,
            }
            for idx, params in enumerate(layout.groups)
        ]
        optimizer = optimizer_cls(param_groups, weight_decay=optimizer_params["weight_decay"])
        optimizer._qqtools_param_group_layout = layout
        return optimizer

    no_decay_names = collect_no_decay_params(logical_model)
    param_groups = build_param_groups(
        logical_model, optimizer_params, no_decay_names=no_decay_names, force_split_no_decay=True
    )
    optimizer = optimizer_cls(param_groups, weight_decay=optimizer_params["weight_decay"])
    return optimizer
