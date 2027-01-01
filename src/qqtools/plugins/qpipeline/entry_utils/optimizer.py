import copy
import dataclasses
import math
import types
from collections.abc import Mapping
from typing import Any

import torch

import qqtools as qt
from qqtools.torch.optim import HybridMuon, ScheduleFreeAdamW
from qqtools.torch.optim.hybrid_muon import (
    HYBRID_MUON_KIND,
    HYBRID_MUON_OPTION_DEFAULTS,
    _resolve_ns_dtype,
    _validate_hybrid_muon_options,
)
from qqtools.torch.optim.schedule_free_adamw import (
    SCHEDULE_FREE_ADAMW_KIND,
    SCHEDULE_FREE_ADAMW_OPTION_DEFAULTS,
    _validate_schedule_free_options,
)

from .no_decay import (
    HybridPartition,
    build_hybrid_param_groups,
    build_param_groups,
    collect_no_decay_params,
    partition_hybrid_params,
    unwrap_logical_model,
)
from .qema import resolve_ema_params

__all__ = [
    "CANONICAL_OPTIMIZER_NAMES",
    "HYBRID_MUON_DEFAULTS",
    "SCHEDULE_FREE_ADAMW_DEFAULTS",
    "getCanonicalName",
    "log_hybrid_partition_summary",
    "normalize_hybrid_muon_params",
    "normalize_schedule_free_adamw_params",
    "prepare_optimizer",
    "validate_schedule_free_optim_config",
]

CANONICAL_OPTIMIZER_NAMES = {
    "adamw": "AdamW",
    "sgd": "SGD",
    "rmsprop": "RMSprop",
    "adagrad": "Adagrad",
    "adam": "Adam",
    "hybrid_muon": "HybridMuon",
    "schedule_free_adamw": "ScheduleFreeAdamW",
}

HYBRID_MUON_DEFAULTS: Mapping[str, Any] = HYBRID_MUON_OPTION_DEFAULTS
SCHEDULE_FREE_ADAMW_DEFAULTS: Mapping[str, Any] = SCHEDULE_FREE_ADAMW_OPTION_DEFAULTS

_HYBRID_MUON_ALLOWED_KEYS = frozenset(HYBRID_MUON_DEFAULTS) | {"lr"}
_SCHEDULE_FREE_ADAMW_ALLOWED_KEYS = frozenset(SCHEDULE_FREE_ADAMW_DEFAULTS) | {"lr"}
_WARMUP_ALLOWED_KEYS = frozenset({"warmup_steps", "warmup_epochs", "warmup_factor"})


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


def normalize_schedule_free_adamw_params(
    raw_params: Mapping[str, Any],
    *,
    path: str = "optim.optimizer_params",
    require_min_root_lr: bool = True,
) -> dict[str, Any]:
    """Validate and normalize ScheduleFreeAdamW configuration parameters."""
    if not isinstance(raw_params, Mapping):
        raise ValueError(f"{path} must be a mapping")
    for key in raw_params:
        if key not in _SCHEDULE_FREE_ADAMW_ALLOWED_KEYS:
            raise ValueError(f"{path}.{key} is unsupported for schedule_free_adamw")
    if "lr" not in raw_params:
        raise ValueError(f"{path}.lr is required")

    merged = {**SCHEDULE_FREE_ADAMW_DEFAULTS, **raw_params}
    return _validate_schedule_free_options(merged, prefix=path, lr_min=1e-8 if require_min_root_lr else None)


def _to_plain_mapping(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if callable(getattr(value, "to_dict", None)):
        raw = value.to_dict()
    elif isinstance(value, Mapping):
        raw = dict(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        raw = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    elif isinstance(value, types.SimpleNamespace) or hasattr(value, "__dict__"):
        raw = {k: v for k, v in vars(value).items() if not k.startswith("_")}
    else:
        return None
    normalized: dict[str, Any] = {}
    for key, item in raw.items():
        if (
            isinstance(item, (Mapping, types.SimpleNamespace))
            or callable(getattr(item, "to_dict", None))
            or (dataclasses.is_dataclass(item) and not isinstance(item, type))
        ):
            nested = _to_plain_mapping(item)
            normalized[key] = nested if nested is not None else item
        else:
            normalized[key] = item
    return normalized


def _optim_uses_schedule_free(raw_optim: Mapping[str, Any] | None, optimizer: Any = None) -> bool:
    if isinstance(optimizer, ScheduleFreeAdamW):
        return True
    if not isinstance(raw_optim, Mapping):
        return False
    opt_name = raw_optim.get("optimizer")
    if isinstance(opt_name, str) and opt_name.lower() == SCHEDULE_FREE_ADAMW_KIND:
        return True
    raw_phases = raw_optim.get("phases")
    phases_map = _to_plain_mapping(raw_phases)
    if phases_map is not None:
        for phase_cfg in phases_map.values():
            phase_map = _to_plain_mapping(phase_cfg)
            if phase_map is not None:
                p_opt = phase_map.get("optimizer")
                if isinstance(p_opt, str) and p_opt.lower() == SCHEDULE_FREE_ADAMW_KIND:
                    return True
    return False


def validate_schedule_free_optim_config(
    raw_optim: Any,
    *,
    optimizer: Any = None,
) -> None:
    """Single upfront raw-config validator for ScheduleFreeAdamW restrictions.

    Enforces root-only configuration: no ``optim.phases``, no arrow DSL or
    active external ``scheduler`` (only ``None`` or ``""``), empty
    ``scheduler_params``, absent or zero external ``warmup_params`` (no epoch
    suffixes), and disabled ``ema_params``.
    """
    optim_map = _to_plain_mapping(raw_optim)
    if not _optim_uses_schedule_free(optim_map, optimizer=optimizer):
        return
    if optim_map is None:
        return

    raw_opt_params = optim_map.get("optimizer_params")
    if raw_opt_params is not None:
        opt_params = _to_plain_mapping(raw_opt_params)
        if opt_params is None:
            raise ValueError("optim.optimizer_params must be a mapping or null for schedule_free_adamw.")
        for key in opt_params:
            if key not in _SCHEDULE_FREE_ADAMW_ALLOWED_KEYS:
                raise ValueError(f"optim.optimizer_params.{key} is unsupported for schedule_free_adamw")
        if "lr" in opt_params:
            normalize_schedule_free_adamw_params(opt_params, require_min_root_lr=False)

    if optim_map.get("phases") is not None:
        raise ValueError("ScheduleFreeAdamW does not support optim.phases; configure it at the root only.")

    raw_scheduler = optim_map.get("scheduler")
    if raw_scheduler not in (None, ""):
        raise ValueError(
            f"ScheduleFreeAdamW does not support external schedulers (got optim.scheduler={raw_scheduler!r}); "
            "set optim.scheduler to null or ''."
        )

    raw_sched_params = optim_map.get("scheduler_params")
    if raw_sched_params is not None:
        sched_params = _to_plain_mapping(raw_sched_params)
        if sched_params is None:
            raise ValueError("optim.scheduler_params must be a mapping or null for schedule_free_adamw.")
        if len(sched_params) > 0:
            raise ValueError(f"ScheduleFreeAdamW requires empty optim.scheduler_params, got {sorted(sched_params)!r}.")

    raw_warmup = optim_map.get("warmup_params")
    if raw_warmup is not None:
        warmup = _to_plain_mapping(raw_warmup)
        if warmup is None:
            raise ValueError("optim.warmup_params must be a mapping or null for schedule_free_adamw.")
        unknown_warmup = sorted(set(warmup) - _WARMUP_ALLOWED_KEYS)
        if unknown_warmup:
            raise ValueError(f"Unsupported optim.warmup_params key(s): {unknown_warmup!r}.")
        if "warmup_steps" in warmup:
            raw_ws = warmup["warmup_steps"]
            if type(raw_ws) is not int or raw_ws != 0:
                raise ValueError(
                    "ScheduleFreeAdamW does not support active, null, or epoch-suffixed optim.warmup_params.warmup_steps "
                    f"(got {raw_ws!r}); use optim.optimizer_params.warmup_steps instead."
                )
        if "warmup_epochs" in warmup:
            raw_we = warmup["warmup_epochs"]
            if type(raw_we) is not int or raw_we != 0:
                raise ValueError(
                    "ScheduleFreeAdamW does not support active, null, or non-integer optim.warmup_params.warmup_epochs "
                    f"(got {raw_we!r}); use optim.optimizer_params.warmup_steps instead."
                )
        if "warmup_factor" in warmup:
            raw_wf = warmup["warmup_factor"]
            if (
                isinstance(raw_wf, bool)
                or not isinstance(raw_wf, (int, float))
                or not math.isfinite(float(raw_wf))
                or not 0.0 <= float(raw_wf) <= 1.0
            ):
                raise ValueError(f"optim.warmup_params.warmup_factor must be in [0, 1], got {raw_wf!r}.")

    raw_ema = optim_map.get("ema_params")
    if raw_ema is not None:
        resolved_ema = resolve_ema_params(raw_ema)
        if resolved_ema.ema:
            raise ValueError("ScheduleFreeAdamW does not support EMA; set optim.ema_params.ema=false.")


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
    if hasattr(args, "allow_notexist"):
        args.allow_notexist = False
    raw_optim = args.optim
    optim_map = _to_plain_mapping(raw_optim)
    if optim_map is None:
        raise ValueError(f"Expected optim configuration mapping, got {type(raw_optim).__name__}.")
    validate_schedule_free_optim_config(optim_map)

    from .optim_plan import ParamGroupLayout, resolve_initial_optimizer_spec

    optimizer_name, optimizer_params = resolve_initial_optimizer_spec(optim_map)
    if optimizer_name is None:
        optimizer_name = optim_map.get("optimizer")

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

    if canonical_key == SCHEDULE_FREE_ADAMW_KIND:
        normalized = normalize_schedule_free_adamw_params(
            optimizer_params,
            path="optim.optimizer_params",
            require_min_root_lr=True,
        )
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
            shared_params = {k: v for k, v in normalized.items() if k != "weight_decay"}
            shared_params["initial_lr"] = normalized["lr"]
            param_groups = [
                {
                    "params": list(params),
                    "weight_decay": normalized["weight_decay"] if idx in layout.decay_group_indices else 0.0,
                    **shared_params,
                }
                for idx, params in enumerate(layout.groups)
            ]
            optimizer = ScheduleFreeAdamW(param_groups, **normalized)
            optimizer._qqtools_param_group_layout = layout
            return optimizer
        no_decay_names = collect_no_decay_params(logical_model)
        param_groups = build_param_groups(
            logical_model, normalized, no_decay_names=no_decay_names, force_split_no_decay=True
        )
        return ScheduleFreeAdamW(param_groups, **normalized)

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
