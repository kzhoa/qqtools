import sys
import warnings
from collections.abc import Mapping
from copy import copy
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from qqtools import qdist

from .._loss_catalog import is_composite_loss_name, resolve_leaf_loss_name, validate_loss_params


class DDPMeanReducedLoss(torch.nn.Module):
    def __init__(self, loss_fn, reduction: str = "mean", *, local_mean: bool = False) -> None:
        super().__init__()
        self.loss_fn = loss_fn
        self.reduction = reduction
        self.local_mean = bool(local_mean)
        assert reduction in ["mean", "sum"]

    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        natoms: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
    ):
        """
        # assume input to be (bz*nAtoms, ...)
        """
        if natoms is not None or batch_size is not None:
            _warn_legacy_denominator()
        # zero out nans, if any
        found_nans_or_infs = not torch.all(input.isfinite())
        if found_nans_or_infs is True:
            warnings.warn("Found nans while computing loss")
            input = torch.nan_to_num(input, nan=0.0)

        if natoms is None:
            loss = self.loss_fn(input, target)
        else:  # atom-wise loss
            loss = self.loss_fn(input, target, natoms)
        if self.reduction == "mean":
            if batch_size is not None:
                num_samples = batch_size
            else:
                # (bz*nAtoms, ...)
                # qq: if it's (bz,nA), there would be a mistake
                assert input.dim() <= 2
                num_samples = input.shape[0]
            if self.local_mean:
                if num_samples == 0:
                    return loss * 0.0
                return loss / num_samples
            num_samples = qdist.all_reduce(num_samples, device=input.device, reduceOp="sum")
            # Multiply by world size since gradients are averaged
            # across DDP replicas
            return loss * qdist.get_world_size() / num_samples
        else:
            return loss


class L2MAELoss(torch.nn.Module):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction
        assert reduction in ["mean", "sum"]

    def forward(self, input: torch.Tensor, target: torch.Tensor):
        dists = torch.norm(input - target, dim=-1)
        if self.reduction == "mean":
            return torch.mean(dists)
        elif self.reduction == "sum":
            return torch.sum(dists)


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        assert reduction in ["none", "mean", "sum"]

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        if self.gamma == 0:
            focal_loss = self.alpha * ce_loss
        elif 0 < self.gamma < 1:
            q = -torch.expm1(-ce_loss)
            zero = q == 0
            # exp(gamma * log(q)) keeps backward as (ce * q^gamma * gamma) / q,
            # avoiding overflow in q^(gamma - 1) for subnormal positive q.
            modulation = torch.exp(self.gamma * torch.log(q.masked_fill(zero, 1.0))).masked_fill(zero, 0.0)
            focal_loss = self.alpha * ce_loss * modulation
        else:
            pt = torch.exp(-ce_loss)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == "none":
            return focal_loss
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss.mean()


class RMSELoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, input: torch.Tensor, target: torch.Tensor):
        return torch.sqrt(torch.mean(torch.square(input - target)))


_REDUCTION_FACTORIES: Dict[str, type[torch.nn.Module]] = {
    "l1": torch.nn.L1Loss,
    "mse": torch.nn.MSELoss,
    "l2mae": L2MAELoss,
    "bce": torch.nn.BCELoss,
    "ce": torch.nn.CrossEntropyLoss,
    "focal": FocalLoss,
    "huber": torch.nn.HuberLoss,
    "smooth_l1": torch.nn.SmoothL1Loss,
}

_SUPPORTED_REDUCTION_TYPES = frozenset(_REDUCTION_FACTORIES.values())

_RMSE_DDP_ERROR = (
    "rmse is not supported in DDP because strict global RMSE aggregation is not compatible with "
    "the current local-loss/DDP-gradient workflow."
)


def _get_field(obj, key: str, default=None):
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _build_loss(
    loss_name,
    *,
    dpp: bool = False,
    loss_params=None,
    name_path: str = "optim.loss",
    params_path: str = "optim.loss_params",
) -> torch.nn.Module:
    canonical = resolve_leaf_loss_name(loss_name, path=name_path)
    validated = validate_loss_params(canonical, loss_params, path=params_path)
    if canonical == "rmse":
        if dpp:
            raise NotImplementedError(_RMSE_DDP_ERROR)
        return RMSELoss()
    factory = _REDUCTION_FACTORIES[canonical]
    if dpp:
        return DDPMeanReducedLoss(factory(reduction="sum", **validated))
    return factory(reduction="mean", **validated)


def parse_loss_name(loss_name, dpp=False, *, loss_params=None):
    return _build_loss(loss_name, dpp=dpp, loss_params=loss_params)


# === composite (frozen & deprecated; removal in 1.6.0) ===


_INTERNAL_WARNING_MODULES = frozenset(
    {
        __name__,
        "qqtools.qimport",
        "qqtools.plugins.qpipeline.qpipeline",
        "qqtools.plugins.qpipeline.entry",
    }
)


def _warn_deprecated_comboloss(source: str) -> None:  # QQTOOLS-COMPAT-0049
    frame = sys._getframe(1)
    stacklevel = 2
    while frame is not None and frame.f_globals.get("__name__") in _INTERNAL_WARNING_MODULES:
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(
        f"{source} is deprecated and frozen, and will be removed in 1.6.0; "
        "use multi-head dict optim.loss (with per-head params if needed) and combine/weight heads in task.batch_loss.",
        FutureWarning,
        stacklevel=stacklevel,
    )


class ComboLoss(torch.nn.Module):
    def __init__(self, loss_fns: dict, loss_weights: dict, *, _emit_warning: bool = True):
        if _emit_warning:
            _warn_deprecated_comboloss("ComboLoss")  # QQTOOLS-COMPAT-0049
        super().__init__()
        assert loss_fns, "loss_fns must not be empty"
        self.loss_fns = torch.nn.ModuleDict(loss_fns)
        self.loss_weights = loss_weights

    def forward(
        self,
        input_dict: dict,
        target_dict: dict,
        **kwargs,
    ):
        if kwargs:  # QQTOOLS-COMPAT-0048
            warnings.warn(
                "ComboLoss.forward(**kwargs) is deprecated and will be removed in 1.6.0. "
                "Return a local mean and its effective count from the task.",
                FutureWarning,
                stacklevel=2,
            )
        total_loss = 0.0
        for lname, loss_fn in self.loss_fns.items():
            weight = self.loss_weights.get(lname, 1.0)
            input_tensor = input_dict[lname]
            target_tensor = target_dict[lname]
            loss = loss_fn(input_tensor, target_tensor, **kwargs)
            total_loss += weight * loss
        return total_loss


def _parse_dict_head_entry(key: str, entry, ddp: bool) -> torch.nn.Module:
    entry_path = f"optim.loss.{key}"
    if isinstance(entry, str):
        return _build_loss(entry, dpp=ddp, loss_params=None, name_path=entry_path, params_path=f"{entry_path}.params")
    if isinstance(entry, Mapping):
        if "weight" in entry:
            raise ValueError(
                f"{entry_path}.weight is not supported when optim.loss is a mapping; apply weights in task.batch_loss."
            )
        allowed = {"name", "params"}
        unknown = [k for k in entry if k not in allowed]
        if unknown:
            raise ValueError(f"Unsupported key(s) in {entry_path}: {unknown}; allowed keys: name, params.")
        if "name" not in entry:
            raise ValueError(f"{entry_path}.name is required.")
        return _build_loss(
            entry["name"],
            dpp=ddp,
            loss_params=entry.get("params", None),
            name_path=f"{entry_path}.name",
            params_path=f"{entry_path}.params",
        )
    raise TypeError(f"{entry_path} must be a loss name string or mapping, got {type(entry).__name__}.")


def parse_comboloss_params(loss_params, ddp=False, *, _emit_warning: bool = True):
    if _emit_warning:
        _warn_deprecated_comboloss("parse_comboloss_params()")  # QQTOOLS-COMPAT-0049
    loss_fns = {}
    loss_weights = {}
    for key, v in loss_params.items():
        if isinstance(v, list) and len(v) == 2:
            loss_name, weight = v
        else:
            loss_name = v
            weight = 1.0
        loss_fns[key] = parse_loss_name(loss_name, ddp)
        loss_weights[key] = weight

    return ComboLoss(loss_fns, loss_weights, _emit_warning=False)


def prepare_loss(args):
    ddp = bool(_get_field(args, "distributed", False))
    optim = _get_field(args, "optim", None)
    loss = _get_field(optim, "loss", None)
    loss_params = _get_field(optim, "loss_params", None)
    if isinstance(loss, str):
        if is_composite_loss_name(loss):
            _warn_deprecated_comboloss(f"optim.loss={loss!r}")  # QQTOOLS-COMPAT-0049
            if loss_params is None:
                raise ValueError("optim.loss_params is required when optim.loss is 'comboloss'.")
            return parse_comboloss_params(loss_params, ddp, _emit_warning=False)
        return parse_loss_name(loss, ddp, loss_params=loss_params)
    if isinstance(loss, Mapping):
        if not loss:
            raise ValueError("optim.loss must not be an empty mapping.")
        if loss_params is not None:
            if not isinstance(loss_params, Mapping):
                raise TypeError(
                    "optim.loss_params must be None or an empty mapping when optim.loss is a mapping, "
                    f"got {type(loss_params).__name__}."
                )
            if loss_params:
                raise ValueError(
                    "Top-level optim.loss_params is not supported when optim.loss is a mapping; "
                    "put per-head params inside each entry ({name: ..., params: {...}}) "
                    "or set optim.loss_params: null to clear inherited params."
                )
        return {k: _parse_dict_head_entry(k, v, ddp) for k, v in loss.items()}
    raise TypeError(f"Unknown loss type: {type(loss)}")


def _warn_legacy_denominator() -> None:  # QQTOOLS-COMPAT-0047
    warnings.warn(
        "DDPMeanReducedLoss.forward(natoms, batch_size) is deprecated and will be removed in 1.6.0. "
        "Return a local mean and its effective count from the task.",
        FutureWarning,
        stacklevel=3,
    )


def _promote_for_reduction(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.float() if tensor.dtype in (torch.float16, torch.bfloat16) else tensor


class _LocalMean(torch.nn.Module):
    def __init__(self, loss_fn: torch.nn.Module) -> None:
        super().__init__()
        self.mean = copy(loss_fn)
        self.total = copy(loss_fn)
        if not isinstance(loss_fn, RMSELoss):
            self.mean.reduction = "mean"
            self.total.reduction = "sum"

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        input = _promote_for_reduction(input)
        target = _promote_for_reduction(target)
        if isinstance(self.mean, torch.nn.CrossEntropyLoss) and not target.is_floating_point():
            total = self.total(input, target)
            count = (target != self.mean.ignore_index).sum()
            return total / count.clamp_min(1)

        # Either empty operand gives an empty broadcast result. Still evaluate the
        # native operation so incompatible shapes raise even for empty selections.
        if input.numel() == 0 or target.numel() == 0:
            if isinstance(self.mean, RMSELoss):
                return (input - target).square().sum()
            return self.total(input, target)
        return self.mean(input, target)


class _LocalFocalMean(_LocalMean):
    # Local FocalLoss accepts different keyword names from the DDP wrapper.
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return super().forward(inputs, targets)


class _LocalDDPMean(_LocalMean):
    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        natoms: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        if natoms is None and batch_size is None:
            return super().forward(input, target)
        _warn_legacy_denominator()  # QQTOOLS-COMPAT-0047
        input = _promote_for_reduction(input)
        target = _promote_for_reduction(target)
        total = self.total(input, target) if natoms is None else self.total(input, target, natoms)
        count = input.shape[0] if batch_size is None else batch_size
        return total * 0.0 if count == 0 else total / count


def bind_training_loss(loss_fn, *, distributed: bool):
    """Adapt known losses to rank-local means without changing caller-owned modules."""
    if isinstance(loss_fn, (ComboLoss, dict)):
        children = loss_fn.loss_fns if isinstance(loss_fn, ComboLoss) else loss_fn
        rebound = {key: bind_training_loss(child, distributed=distributed) for key, child in children.items()}
        if all(rebound[key] is children[key] for key in rebound):
            return loss_fn
        if isinstance(loss_fn, ComboLoss):
            # Preserve subclass forward logic while replacing only the child registry.
            bound = copy(loss_fn)
            bound._modules = loss_fn._modules.copy()
            bound.loss_fns = torch.nn.ModuleDict(rebound)
            return bound
        return rebound

    if type(loss_fn) is RMSELoss:
        if distributed:
            raise NotImplementedError(_RMSE_DDP_ERROR)
        return _LocalMean(loss_fn)

    wrapped = isinstance(loss_fn, DDPMeanReducedLoss)
    if wrapped and loss_fn.reduction == "sum":
        return loss_fn
    child = loss_fn.loss_fn if wrapped else loss_fn
    supported = type(child) in _SUPPORTED_REDUCTION_TYPES
    if type(child) is torch.nn.CrossEntropyLoss and child.weight is not None:
        supported = False
    if wrapped:
        if type(loss_fn) is not DDPMeanReducedLoss or not supported or child.reduction != "sum":
            raise ValueError(
                "Cannot adapt DDPMeanReducedLoss safely. Provide a local mean and its effective count from the task."
            )
        return _LocalDDPMean(child)
    if type(child) is FocalLoss and child.reduction == "mean":
        return _LocalFocalMean(child)
    if supported and child.reduction == "mean":
        return _LocalMean(child)
    return loss_fn
