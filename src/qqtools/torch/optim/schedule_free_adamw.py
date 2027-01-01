"""Schedule-Free AdamW optimizer (Defazio et al., 2024)."""

from __future__ import annotations

import contextlib
import math
import struct
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import torch
from torch.optim import Optimizer

from ._exceptions import NonFiniteGradientError

__all__ = ["ScheduleFreeAdamW"]

SCHEDULE_FREE_ADAMW_KIND = "schedule_free_adamw"
SCHEDULE_FREE_ADAMW_OPTION_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        "weight_decay": 0.0,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "warmup_steps": 0,
        "r": 0.0,
        "weight_lr_power": 2.0,
    }
)
SCHEDULE_FREE_ADAMW_REQUIRED_OPTION_KEYS: tuple[str, ...] = ("lr", *SCHEDULE_FREE_ADAMW_OPTION_DEFAULTS)
_SUPPORTED_PARAM_DTYPES = (torch.float32, torch.float64)
_SUPPORTED_DEVICE_TYPES = ("cpu", "cuda")
_STATE_KEYS = frozenset({"z", "exp_avg_sq"})
_MAX_BATCH_BYTES = 8 * 1024 * 1024


def _check_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _check_non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _check_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    exclusive_min: float | None = None,
    exclusive_max: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result!r}")
    if exclusive_min is not None and result <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {result!r}")
    if exclusive_max is not None and result >= exclusive_max:
        raise ValueError(f"{name} must be < {exclusive_max}, got {result!r}")
    return result


def _check_betas(value: Any, name: str = "betas") -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element sequence, got {value!r}")
    b1 = _check_finite_float(value[0], f"{name}[0]", exclusive_min=0.0, exclusive_max=1.0)
    try:
        inv_b1 = 1.0 / b1
        eval_lerp = 1.0 - inv_b1
    except OverflowError as exc:
        raise ValueError(f"{name}[0] reciprocal must be finite, got {b1!r}") from exc
    if not (math.isfinite(inv_b1) and math.isfinite(eval_lerp)):
        raise ValueError(f"{name}[0] reciprocal must be finite, got {b1!r}")
    b2 = _check_finite_float(value[1], f"{name}[1]", min_value=0.0, exclusive_max=1.0)
    return (b1, b2)


def _validate_schedule_free_options(
    options: Mapping[str, Any],
    prefix: str = "",
    *,
    lr_min: float | None = None,
) -> dict[str, Any]:
    """Validate and normalize ScheduleFreeAdamW hyperparameters."""
    p = f"{prefix}." if prefix else ""
    if not isinstance(options, Mapping):
        raise ValueError(f"{prefix or 'options'} must be a mapping")
    missing = [key for key in SCHEDULE_FREE_ADAMW_REQUIRED_OPTION_KEYS if key not in options]
    if missing:
        raise ValueError(f"{prefix or 'options'} is missing required ScheduleFreeAdamW option(s): {missing}")
    if lr_min is None:
        lr = _check_finite_float(options["lr"], f"{p}lr", exclusive_min=0.0)
    else:
        lr = _check_finite_float(options["lr"], f"{p}lr", min_value=lr_min, exclusive_min=0.0)
    weight_decay = _check_finite_float(options["weight_decay"], f"{p}weight_decay", min_value=0.0)
    betas = _check_betas(options["betas"], f"{p}betas")
    eps = _check_finite_float(options["eps"], f"{p}eps", min_value=1e-10)
    warmup_steps = _check_non_negative_int(options["warmup_steps"], f"{p}warmup_steps")
    r = _check_finite_float(options["r"], f"{p}r", min_value=0.0)
    weight_lr_power = _check_finite_float(options["weight_lr_power"], f"{p}weight_lr_power", min_value=0.0)
    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "betas": betas,
        "eps": eps,
        "warmup_steps": warmup_steps,
        "r": r,
        "weight_lr_power": weight_lr_power,
    }


def _validate_group_counters(group: Mapping[str, Any], path: str) -> tuple[int, float, float, bool]:
    """Validate per-group Schedule-Free averaging counters and mode flag."""
    if "k" not in group:
        raise ValueError(f"{path} is missing required 'k'")
    k = _check_non_negative_int(group["k"], f"{path}.k")
    if "weight_sum" not in group:
        raise ValueError(f"{path} is missing required 'weight_sum'")
    weight_sum = _check_finite_float(group["weight_sum"], f"{path}.weight_sum")
    if "lr_max" not in group:
        raise ValueError(f"{path} is missing required 'lr_max'")
    lr_max = _check_finite_float(group["lr_max"], f"{path}.lr_max")
    if "train_mode" not in group:
        raise ValueError(f"{path} is missing required 'train_mode'")
    train_mode = _check_strict_bool(group["train_mode"], f"{path}.train_mode")

    if k == 0:
        if weight_sum != 0.0:
            raise ValueError(f"{path}.weight_sum must be 0.0 when k == 0, got {weight_sum!r}")
        if lr_max != -1.0:
            raise ValueError(f"{path}.lr_max must be -1.0 when k == 0, got {lr_max!r}")
    else:
        if weight_sum <= 0.0:
            raise ValueError(f"{path}.weight_sum must be positive finite when k > 0, got {weight_sum!r}")
        if lr_max <= 0.0:
            raise ValueError(f"{path}.lr_max must be positive finite when k > 0, got {lr_max!r}")
    return k, weight_sum, lr_max, train_mode


def _validate_param_tensor(param: Any, *, path: str) -> None:
    if not isinstance(param, torch.Tensor):
        raise ValueError(f"{path} must be a torch.Tensor, got {type(param).__name__}")
    if param.is_meta:
        raise ValueError(f"{path} cannot be a meta tensor")
    if param.is_quantized:
        raise ValueError(f"{path} cannot be a quantized tensor")
    if param.is_sparse or param.layout != torch.strided:
        raise ValueError(f"{path} must be a dense strided tensor, got layout={param.layout}")
    if param.is_complex() or param.dtype not in _SUPPORTED_PARAM_DTYPES:
        raise ValueError(f"{path} must be dense float32 or float64, got dtype={param.dtype}")
    if param.device.type not in _SUPPORTED_DEVICE_TYPES:
        raise ValueError(f"{path} must be on cpu or cuda, got device={param.device}")


def _validate_grad_tensor(grad: torch.Tensor, param: torch.Tensor, *, path: str) -> None:
    if grad.is_sparse or grad.layout != torch.strided or grad.is_quantized or grad.is_meta:
        raise ValueError(f"{path}.grad must be a dense strided tensor")
    if grad.shape != param.shape or grad.dtype != param.dtype or grad.device != param.device:
        raise ValueError(
            f"{path}.grad must match parameter shape/dtype/device "
            f"(got {tuple(grad.shape)}/{grad.dtype}/{grad.device}, "
            f"expected {tuple(param.shape)}/{param.dtype}/{param.device})"
        )


def _disable_autocast(device: torch.device) -> contextlib.AbstractContextManager[None]:
    if device.type == "cuda":
        return torch.amp.autocast("cuda", enabled=False)
    if device.type == "cpu":
        return torch.amp.autocast("cpu", enabled=False)
    return contextlib.nullcontext()


def _non_finite_flag_by_device(tensors: Sequence[torch.Tensor]) -> dict[torch.device, torch.Tensor]:
    """Compute one boolean non-finite scalar tensor per device using vectorized foreach norms."""
    by_device_dtype: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    for t in tensors:
        if t.numel() > 0:
            if t.is_complex():
                by_device_dtype[(t.device, t.real.dtype)].append(torch.view_as_real(t))
            else:
                by_device_dtype[(t.device, t.dtype)].append(t)

    per_device_norms: dict[torch.device, list[torch.Tensor]] = defaultdict(list)
    for (dev, _), group in by_device_dtype.items():
        with _disable_autocast(dev):
            norms = torch._foreach_norm(group, ord=float("inf"))
            stacked = torch.stack(norms)
            per_device_norms[dev].append(~torch.isfinite(stacked).all())

    result: dict[torch.device, torch.Tensor] = {}
    for dev, flags in per_device_norms.items():
        with _disable_autocast(dev):
            result[dev] = flags[0] if len(flags) == 1 else torch.stack(flags).any()
    return result


def _any_non_finite(tensors: Sequence[torch.Tensor]) -> bool:
    flags = _non_finite_flag_by_device(tensors)
    return any(bool(flag.item()) for flag in flags.values())


def _has_negative_flag_by_device(tensors: Sequence[torch.Tensor]) -> dict[torch.device, torch.Tensor]:
    """Compute one boolean negative-value scalar tensor per device without per-tensor host syncs."""
    by_device: dict[torch.device, list[torch.Tensor]] = defaultdict(list)
    for t in tensors:
        if t.numel() > 0:
            by_device[t.device].append(t)

    result: dict[torch.device, torch.Tensor] = {}
    for dev, group in by_device.items():
        with _disable_autocast(dev):
            mins = torch.stack([t.amin() for t in group])
            result[dev] = (mins < 0).any()
    return result


def _check_batched_state_and_grads(
    state_tensors: Sequence[torch.Tensor],
    var_tensors: Sequence[torch.Tensor],
    grad_tensors: Sequence[torch.Tensor] = (),
) -> tuple[bool, bool, bool]:
    """Check non-finite state, negative variance, and non-finite grads with 1 host sync per device."""
    state_flags = _non_finite_flag_by_device(state_tensors)
    neg_var_flags = _has_negative_flag_by_device(var_tensors)
    grad_flags = _non_finite_flag_by_device(grad_tensors)
    has_nonfinite_state = False
    has_neg_var = False
    has_nonfinite_grad = False
    for dev in state_flags.keys() | neg_var_flags.keys() | grad_flags.keys():
        dev_flags: list[tuple[str, torch.Tensor]] = []
        if dev in state_flags:
            dev_flags.append(("state", state_flags[dev]))
        if dev in neg_var_flags:
            dev_flags.append(("neg_var", neg_var_flags[dev]))
        if dev in grad_flags:
            dev_flags.append(("grad", grad_flags[dev]))
        with _disable_autocast(dev):
            values = torch.stack([t for _, t in dev_flags]).tolist()
        for (tag, _), is_bad in zip(dev_flags, values, strict=True):
            if tag == "state":
                has_nonfinite_state |= bool(is_bad)
            elif tag == "neg_var":
                has_neg_var |= bool(is_bad)
            else:
                has_nonfinite_grad |= bool(is_bad)
    return has_nonfinite_state, has_neg_var, has_nonfinite_grad


def _check_work_scalar_representable(value: float, dtype: torch.dtype, *, label: str) -> float:
    if not math.isfinite(value):
        raise FloatingPointError(f"ScheduleFreeAdamW {label} is non-finite: {value!r}")
    if dtype == torch.float32:
        try:
            narrowed = struct.unpack("f", struct.pack("f", value))[0]
        except OverflowError as exc:
            raise FloatingPointError(f"ScheduleFreeAdamW {label}={value!r} overflows float32 range") from exc
        if not math.isfinite(narrowed):
            raise FloatingPointError(f"ScheduleFreeAdamW {label}={value!r} overflows float32 range")
        if value != 0.0 and narrowed == 0.0:
            raise FloatingPointError(f"ScheduleFreeAdamW {label}={value!r} underflows to zero in float32")
    return value


def _is_internally_non_overlapping(tensor: torch.Tensor) -> bool:
    """Return True iff every distinct index tuple maps to a distinct storage offset."""
    if tensor.is_contiguous() or tensor.numel() <= 1:
        return True
    dims = [(stride, size) for stride, size in zip(tensor.stride(), tensor.shape, strict=True) if size > 1]
    if any(stride <= 0 for stride, _ in dims):
        return False
    dims.sort()
    span = 1
    for stride, size in dims:
        if stride < span:
            return False
        span += (size - 1) * stride
    return True


def _storage_byte_range(tensor: torch.Tensor) -> tuple[torch.device, int, int] | None:
    if tensor.numel() == 0:
        return None
    elem_size = tensor.element_size()
    base = tensor.untyped_storage().data_ptr() + tensor.storage_offset() * elem_size
    max_offset = sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride(), strict=True) if dim > 1)
    return (tensor.device, base, base + (max_offset + 1) * elem_size)


def _has_overlapping_writable_storage(tensors: Sequence[torch.Tensor]) -> bool:
    """Return True iff any tensor is internally overlapping or shares overlapping byte spans with another."""
    by_device: dict[torch.device, list[tuple[int, int]]] = defaultdict(list)
    for t in tensors:
        if not _is_internally_non_overlapping(t):
            return True
        span = _storage_byte_range(t)
        if span is not None:
            dev, start, end = span
            by_device[dev].append((start, end))
    for spans in by_device.values():
        spans.sort()
        prev_end = -1
        for start, end in spans:
            if start < prev_end:
                return True
            prev_end = end
    return False


def validate_schedule_free_state_entry(
    entry: Any,
    param: torch.Tensor,
    *,
    path: str,
    check_device: bool = True,
    check_finite: bool = False,
    check_non_negative: bool = True,
    fresh_expected: bool = False,
) -> dict[str, torch.Tensor]:
    """Validate one parameter's ScheduleFreeAdamW state entry (paired z and exp_avg_sq)."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"{path} optimizer state entry must be a mapping, got {type(entry).__name__}")
    if len(entry) == 0:
        return {}
    if fresh_expected:
        raise ValueError(f"{path} expected empty optimizer state at k == 0")
    if set(entry) != _STATE_KEYS:
        raise ValueError(f"{path} expected state keys {sorted(_STATE_KEYS)}, got {sorted(entry)}")

    validated: dict[str, torch.Tensor] = {}
    for key in ("z", "exp_avg_sq"):
        tensor = entry[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{path}.{key} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.is_sparse or tensor.layout != torch.strided or tensor.is_quantized or tensor.is_meta:
            raise ValueError(f"{path}.{key} must be a dense strided tensor")
        if tensor.shape != param.shape:
            raise ValueError(f"{path}.{key} shape mismatch: got {tuple(tensor.shape)}, expected {tuple(param.shape)}")
        if tensor.dtype != param.dtype:
            raise ValueError(f"{path}.{key} dtype mismatch: got {tensor.dtype}, expected {param.dtype}")
        if check_device and tensor.device != param.device:
            raise ValueError(f"{path}.{key} device mismatch: got {tensor.device}, expected {param.device}")
        if check_finite and tensor.numel() > 0 and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{path}.{key} contains non-finite values")
        validated[key] = tensor

    if check_non_negative:
        exp_avg_sq = validated["exp_avg_sq"]
        if exp_avg_sq.numel() > 0 and bool((exp_avg_sq < 0).any().item()):
            raise ValueError(f"{path}.exp_avg_sq must be non-negative")
    return validated


def validate_schedule_free_checkpoint_state(
    optimizer: "ScheduleFreeAdamW",
    state_dict: Any,
    *,
    require_eval_mode: bool = True,
    expected_step: int | None = None,
    check_options_match: bool = False,
    check_lr_match: bool = False,
    require_uniform_lr: bool = False,
) -> tuple[dict[int, tuple[torch.Tensor, dict[str, Any]]], list[dict[str, Any]], dict[int, dict[str, torch.Tensor]]]:
    """Validate a ScheduleFreeAdamW state_dict without mutating the optimizer."""
    if optimizer.is_invalidated:
        raise RuntimeError("ScheduleFreeAdamW instance is invalidated; discard it and recover from a valid checkpoint.")
    if not isinstance(state_dict, Mapping):
        raise ValueError("ScheduleFreeAdamW state_dict must be a mapping")
    saved_state = state_dict.get("state")
    saved_groups = state_dict.get("param_groups")
    if not isinstance(saved_state, Mapping) or not isinstance(saved_groups, list):
        raise ValueError("ScheduleFreeAdamW state_dict['state'] must be a mapping and 'param_groups' must be a list")
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"Loaded state dict has {len(saved_groups)} param_groups, expected {len(optimizer.param_groups)}"
        )

    id_to_param: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
    new_groups: list[dict[str, Any]] = []
    expected_pid = 0
    master_lr = 0.0
    first_k: int | None = None
    first_train_mode: bool | None = None

    for g_idx, (live_group, saved_group) in enumerate(zip(optimizer.param_groups, saved_groups, strict=True)):
        path = f"param_groups[{g_idx}]"
        if not isinstance(saved_group, Mapping):
            raise ValueError(f"{path} must be a mapping")
        kind = saved_group.get("qqtools_kind")
        if kind != SCHEDULE_FREE_ADAMW_KIND:
            raise ValueError(f"{path}.qqtools_kind must be {SCHEDULE_FREE_ADAMW_KIND!r}, got {kind!r}")
        saved_pids = saved_group.get("params")
        if not isinstance(saved_pids, list) or len(saved_pids) != len(live_group["params"]):
            raise ValueError(f"{path} parameter count mismatch during load_state_dict")

        normalized = _validate_schedule_free_options(saved_group, prefix=path)
        k, weight_sum, lr_max, train_mode = _validate_group_counters(saved_group, path)
        if first_k is None:
            first_k = k
        elif k != first_k:
            raise ValueError(f"{path}.k={k} does not match param_groups[0].k={first_k}")
        if expected_step is not None and k != expected_step:
            raise ValueError(f"{path}.k={k} does not match expected global_step={expected_step}")

        if first_train_mode is None:
            first_train_mode = train_mode
        elif train_mode != first_train_mode:
            raise ValueError(
                f"{path}.train_mode={train_mode!r} does not match param_groups[0].train_mode={first_train_mode!r}"
            )
        if require_eval_mode and train_mode:
            raise ValueError(f"{path}.train_mode must be False in saved ScheduleFreeAdamW checkpoints")

        if g_idx == 0:
            master_lr = float(normalized["lr"])
        elif require_uniform_lr and not math.isclose(float(normalized["lr"]), master_lr, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"{path}.lr={normalized['lr']!r} does not match master lr={master_lr!r}")

        if check_options_match:
            live_opts = _validate_schedule_free_options(live_group, prefix=f"live.{path}")
            for key in SCHEDULE_FREE_ADAMW_OPTION_DEFAULTS:
                if normalized[key] != live_opts[key]:
                    raise ValueError(
                        f"{path}.{key}={normalized[key]!r} does not match live optimizer {key}={live_opts[key]!r}"
                    )
            if check_lr_match and float(normalized["lr"]) != float(live_opts["lr"]):
                raise ValueError(f"{path}.lr={normalized['lr']!r} does not match live optimizer lr={live_opts['lr']!r}")

        updated_group = dict(saved_group)
        updated_group.update(normalized)
        updated_group["params"] = list(live_group["params"])
        updated_group["qqtools_kind"] = SCHEDULE_FREE_ADAMW_KIND
        updated_group["k"] = k
        updated_group["weight_sum"] = weight_sum
        updated_group["lr_max"] = lr_max
        updated_group["train_mode"] = train_mode
        new_groups.append(updated_group)

        for p_idx, (pid, param) in enumerate(zip(saved_pids, live_group["params"], strict=True)):
            if type(pid) is not int or pid != expected_pid:
                raise ValueError(
                    f"{path}.params[{p_idx}] expected sequential integer parameter ID {expected_pid}, got {pid!r}"
                )
            _validate_param_tensor(param, path=f"{path}.params[{p_idx}]")
            id_to_param[pid] = (param, updated_group)
            expected_pid += 1

    for pid in saved_state:
        if type(pid) is not int or pid not in id_to_param:
            raise ValueError(f"Unknown parameter ID {pid!r} in ScheduleFreeAdamW state_dict['state']")

    fresh_expected = first_k == 0
    validated_entries: dict[int, dict[str, torch.Tensor]] = {}
    for pid, entry in saved_state.items():
        param, _ = id_to_param[pid]
        validated_entries[pid] = validate_schedule_free_state_entry(
            entry,
            param,
            path=f"state[{pid}]",
            check_device=False,
            check_finite=True,
            fresh_expected=fresh_expected,
        )

    return id_to_param, new_groups, validated_entries


class ScheduleFreeAdamW(Optimizer):
    """Schedule-Free AdamW optimizer (Defazio et al., 2024).

    Maintains training iterate ``y = beta1 * x + (1 - beta1) * z`` in live
    parameters while ``train_mode=True``, and projects live parameters in place
    to the Polyak-Ruppert iterate ``x`` on ``eval()``.

    Args:
        params: Iterable of parameters or parameter-group dicts.
        lr: Positive learning rate.
        betas: Tuple ``(beta1, beta2)`` with ``0 < beta1 < 1`` (finite
            reciprocal) and ``0 <= beta2 < 1``.
        eps: Numerical stability floor ``>= 1e-10``.
        weight_decay: Non-negative decoupled weight decay (defaults to ``0.0``).
        warmup_steps: Non-negative integer internal linear warmup updates.
        r: Non-negative polynomial weighting exponent.
        weight_lr_power: Non-negative learning-rate weighting exponent.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[Mapping[str, Any]],
        lr: float = 0.0025,
        betas: Sequence[float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        warmup_steps: int = 0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
    ) -> None:
        normalized_defaults = _validate_schedule_free_options(
            {
                "lr": lr,
                "weight_decay": weight_decay,
                "betas": betas,
                "eps": eps,
                "warmup_steps": warmup_steps,
                "r": r,
                "weight_lr_power": weight_lr_power,
            }
        )
        defaults = {
            **normalized_defaults,
            "qqtools_kind": SCHEDULE_FREE_ADAMW_KIND,
            "k": 0,
            "weight_sum": 0.0,
            "lr_max": -1.0,
            "train_mode": False,
        }
        self._invalidated: bool = False
        super().__init__(params, defaults)
        if not any(group["params"] for group in self.param_groups):
            raise ValueError("ScheduleFreeAdamW requires at least one parameter")

    @property
    def is_invalidated(self) -> bool:
        return self._invalidated

    def _mark_invalidated(self) -> None:
        self._invalidated = True

    def _require_valid(self) -> None:
        if self._invalidated:
            raise RuntimeError(
                "ScheduleFreeAdamW instance is invalidated after a partial mutation or failed transition; "
                "discard this session and recover from a valid checkpoint."
            )

    @property
    def is_training(self) -> bool:
        """Return True iff all parameter groups are uniformly in training mode."""
        if not self.param_groups:
            raise ValueError("ScheduleFreeAdamW has no parameter groups")
        modes = [
            _check_strict_bool(g.get("train_mode"), f"param_groups[{i}].train_mode")
            for i, g in enumerate(self.param_groups)
        ]
        if any(mode != modes[0] for mode in modes[1:]):
            raise ValueError(f"ScheduleFreeAdamW has mixed train_mode flags across param_groups: {modes!r}")
        return modes[0]

    @property
    def step_count(self) -> int:
        """Return the uniform completed-step counter ``k`` across all parameter groups."""
        if not self.param_groups:
            raise ValueError("ScheduleFreeAdamW has no parameter groups")
        ks = [_check_non_negative_int(g.get("k"), f"param_groups[{i}].k") for i, g in enumerate(self.param_groups)]
        if any(val != ks[0] for val in ks[1:]):
            raise ValueError(f"ScheduleFreeAdamW has inconsistent step counters k across param_groups: {ks!r}")
        return ks[0]

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if not isinstance(param_group, Mapping):
            raise ValueError("param_group must be a mapping")
        group = dict(param_group)
        raw_params = group.get("params")
        if raw_params is None:
            raise ValueError("param_group must specify 'params'")
        if isinstance(raw_params, torch.Tensor):
            params = [raw_params]
        else:
            params = list(raw_params)

        merged = {k: group.get(k, self.defaults[k]) for k in SCHEDULE_FREE_ADAMW_REQUIRED_OPTION_KEYS}
        normalized = _validate_schedule_free_options(merged)

        if "qqtools_kind" in group and group["qqtools_kind"] != SCHEDULE_FREE_ADAMW_KIND:
            raise ValueError(f"param_group.qqtools_kind must be {SCHEDULE_FREE_ADAMW_KIND!r}")
        k = group.get("k", 0)
        weight_sum = group.get("weight_sum", 0.0)
        lr_max = group.get("lr_max", -1.0)
        train_mode = group.get("train_mode", False)
        k, weight_sum, lr_max, train_mode = _validate_group_counters(
            {"k": k, "weight_sum": weight_sum, "lr_max": lr_max, "train_mode": train_mode},
            "param_group",
        )
        if self.param_groups:
            existing_k = self.param_groups[0]["k"]
            existing_mode = self.param_groups[0]["train_mode"]
            if k != existing_k:
                raise ValueError(f"Added param_group k={k} must match existing group k={existing_k}")
            if train_mode != existing_mode:
                raise ValueError(
                    f"Added param_group train_mode={train_mode!r} must match existing train_mode={existing_mode!r}"
                )

        existing_params = [p for existing in self.param_groups for p in existing["params"]]
        seen_ids = {id(p) for p in existing_params}
        for idx, p in enumerate(params):
            _validate_param_tensor(p, path=f"param_group.params[{idx}]")
            pid = id(p)
            if pid in seen_ids:
                raise ValueError("Duplicate parameter detected across ScheduleFreeAdamW param_groups")
            seen_ids.add(pid)
        if _has_overlapping_writable_storage([*existing_params, *params]):
            raise ValueError("ScheduleFreeAdamW does not support parameters with overlapping writable storage")

        group.update(normalized)
        group["params"] = params
        group["qqtools_kind"] = SCHEDULE_FREE_ADAMW_KIND
        group["k"] = k
        group["weight_sum"] = weight_sum
        group["lr_max"] = lr_max
        group["train_mode"] = train_mode
        self.param_groups.append(group)

    def _validate_live_groups_and_state(
        self,
        *,
        check_finite_state: bool = False,
        check_non_negative_state: bool = True,
        fresh_expected: bool = False,
        require_eval_mode: bool = False,
        expected_step: int | None = None,
        require_uniform_lr: bool = False,
    ) -> tuple[list[dict[str, Any]], list[tuple[int, float, float, bool]], bool]:
        """Validate all live groups, counters, param dtypes/devices, and existing state entries."""
        self._require_valid()
        if not self.param_groups:
            raise ValueError("ScheduleFreeAdamW contains no parameter groups")

        validated_opts: list[dict[str, Any]] = []
        validated_counters: list[tuple[int, float, float, bool]] = []
        seen_ids: set[int] = set()
        live_params: set[torch.Tensor] = set()
        live_param_list: list[torch.Tensor] = []
        state_tensors: list[torch.Tensor] = []
        var_tensors: list[torch.Tensor] = []
        total_params = 0
        first_k: int | None = None
        first_mode: bool | None = None
        master_lr = 0.0

        for g_idx, group in enumerate(self.param_groups):
            path = f"param_groups[{g_idx}]"
            if not isinstance(group, Mapping):
                raise ValueError(f"{path} must be a mapping")
            kind = group.get("qqtools_kind")
            if kind != SCHEDULE_FREE_ADAMW_KIND:
                raise ValueError(f"{path}.qqtools_kind must be {SCHEDULE_FREE_ADAMW_KIND!r}, got {kind!r}")
            k, weight_sum, lr_max, train_mode = _validate_group_counters(group, path)
            if first_mode is None:
                first_mode = train_mode
            elif train_mode != first_mode:
                raise ValueError(
                    f"{path}.train_mode={train_mode!r} does not match param_groups[0].train_mode={first_mode!r}"
                )
            if require_eval_mode and train_mode:
                raise ValueError(f"{path}.train_mode must be False (eval mode) for checkpoint validation")

            if first_k is None:
                first_k = k
            elif k != first_k:
                raise ValueError(f"{path}.k={k} does not match param_groups[0].k={first_k}")
            if expected_step is not None and k != expected_step:
                raise ValueError(f"{path}.k={k} does not match expected global_step={expected_step}")
            if fresh_expected and k != 0:
                raise ValueError(f"{path}.k must be 0 for a fresh ScheduleFreeAdamW optimizer, got {k}")

            opts = _validate_schedule_free_options(group, prefix=path)
            if g_idx == 0:
                master_lr = float(opts["lr"])
            elif require_uniform_lr and not math.isclose(float(opts["lr"]), master_lr, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"{path}.lr={opts['lr']!r} does not match master lr={master_lr!r}")

            params = group.get("params")
            if not isinstance(params, list):
                raise ValueError(f"{path}.params must be a list")
            for p_idx, p in enumerate(params):
                p_path = f"{path}.params[{p_idx}]"
                _validate_param_tensor(p, path=p_path)
                pid = id(p)
                if pid in seen_ids:
                    raise ValueError(f"Duplicate parameter detected at {p_path}")
                seen_ids.add(pid)
                live_params.add(p)
                live_param_list.append(p)
                existing = self.state.get(p)
                if existing is not None:
                    validated_entry = validate_schedule_free_state_entry(
                        existing,
                        p,
                        path=p_path,
                        check_device=True,
                        check_finite=False,
                        check_non_negative=False,
                        fresh_expected=(fresh_expected or k == 0),
                    )
                    if validated_entry:
                        state_tensors.append(validated_entry["z"])
                        state_tensors.append(validated_entry["exp_avg_sq"])
                        var_tensors.append(validated_entry["exp_avg_sq"])
                total_params += 1
            validated_opts.append(opts)
            validated_counters.append((k, weight_sum, lr_max, train_mode))

        if total_params == 0:
            raise ValueError("ScheduleFreeAdamW contains no parameters")
        if _has_overlapping_writable_storage([*live_param_list, *state_tensors]):
            raise ValueError(
                "ScheduleFreeAdamW does not support parameters or optimizer state with overlapping writable storage"
            )
        if check_finite_state or check_non_negative_state:
            nonfinite_inputs = [*live_param_list, *state_tensors] if check_finite_state else ()
            neg_inputs = var_tensors if check_non_negative_state else ()
            has_nonfinite, has_neg, _ = _check_batched_state_and_grads(nonfinite_inputs, neg_inputs)
            if has_nonfinite:
                raise ValueError("ScheduleFreeAdamW live parameters or optimizer state contain non-finite values")
            if has_neg:
                raise ValueError("ScheduleFreeAdamW optimizer state exp_avg_sq must be non-negative")

        orphan_keys = [key for key in self.state if key not in live_params]
        if orphan_keys:
            raise ValueError(f"ScheduleFreeAdamW live state contains {len(orphan_keys)} orphan parameter key(s)")
        assert first_mode is not None
        return validated_opts, validated_counters, first_mode

    def validate_live_integrity(
        self,
        *,
        fresh_expected: bool = False,
        require_eval_mode: bool = False,
        expected_step: int | None = None,
        require_uniform_lr: bool = False,
    ) -> None:
        """Validate live ScheduleFreeAdamW groups, counters, mode, and finite tensors."""
        self._validate_live_groups_and_state(
            check_finite_state=True,
            fresh_expected=fresh_expected,
            require_eval_mode=require_eval_mode,
            expected_step=expected_step,
            require_uniform_lr=require_uniform_lr,
        )

    def _set_mode(self, target_train_mode: bool) -> "ScheduleFreeAdamW":
        validated_opts, _, current_mode = self._validate_live_groups_and_state(
            check_finite_state=False, check_non_negative_state=False
        )
        if current_mode is target_train_mode:
            return self

        with torch.no_grad():
            # Collect initialized (p, z, weight) entries and validate projection scalars before any write.
            entries: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            pre_tensors: list[torch.Tensor] = []
            pre_var_tensors: list[torch.Tensor] = []
            checked_weight_dtypes: set[tuple[int, torch.dtype]] = set()
            for g_idx, (group, opts) in enumerate(zip(self.param_groups, validated_opts, strict=True)):
                beta1 = opts["betas"][0]
                weight = (1.0 - beta1) if target_train_mode else (1.0 - 1.0 / beta1)
                for p in group["params"]:
                    existing = self.state.get(p)
                    if existing is None or len(existing) == 0:
                        continue
                    dtype_key = (g_idx, p.dtype)
                    if dtype_key not in checked_weight_dtypes:
                        _check_work_scalar_representable(weight, p.dtype, label="projection weight")
                        checked_weight_dtypes.add(dtype_key)
                    z = existing["z"]
                    v = existing["exp_avg_sq"]
                    pre_tensors.append(p)
                    pre_tensors.append(z)
                    pre_tensors.append(v)
                    pre_var_tensors.append(v)
                    entries.append((p, z, weight))

            if pre_tensors:
                has_nonfinite, has_neg_var, _ = _check_batched_state_and_grads(pre_tensors, pre_var_tensors)
                if has_nonfinite or has_neg_var:
                    mode_label = "train" if target_train_mode else "eval"
                    raise FloatingPointError(
                        f"Non-finite parameter/state or negative variance detected before ScheduleFreeAdamW.{mode_label}()."
                    )

            if entries:
                by_group: dict[
                    tuple[torch.device, torch.dtype, float], tuple[list[torch.Tensor], list[torch.Tensor]]
                ] = defaultdict(lambda: ([], []))
                for p, z, weight in entries:
                    ps, zs = by_group[(p.device, p.dtype, weight)]
                    ps.append(p)
                    zs.append(z)

                try:
                    for (dev, _, weight), (ps, zs) in by_group.items():
                        with _disable_autocast(dev):
                            torch._foreach_lerp_(ps, zs, weight)

                    if _any_non_finite([p for p, _, _ in entries]):
                        mode_label = "train" if target_train_mode else "eval"
                        raise FloatingPointError(
                            f"Non-finite parameter detected after ScheduleFreeAdamW.{mode_label}() projection."
                        )
                except BaseException:
                    self._mark_invalidated()
                    raise

            for group in self.param_groups:
                group["train_mode"] = target_train_mode
        return self

    def train(self) -> "ScheduleFreeAdamW":
        """Project live parameters in place from evaluation weights ``x`` to training weights ``y``."""
        return self._set_mode(True)

    def eval(self) -> "ScheduleFreeAdamW":
        """Project live parameters in place from training weights ``y`` to evaluation weights ``x``."""
        return self._set_mode(False)

    @staticmethod
    def _compute_group_scalars(
        opts: Mapping[str, Any],
        k: int,
        weight_sum: float,
        lr_max: float,
        *,
        path: str,
    ) -> tuple[int, float, float, float, float, float]:
        """Compute next-step scalars (n, eta, L, S, c, inv_sqrt_bc2) and fail with FloatingPointError on overflow/underflow."""
        n = k + 1
        lr = opts["lr"]
        warmup_steps = opts["warmup_steps"]
        r = opts["r"]
        weight_lr_power = opts["weight_lr_power"]
        beta2 = opts["betas"][1]
        try:
            sched = (n / warmup_steps) if (warmup_steps > 0 and n <= warmup_steps) else 1.0
            eta = lr * sched
            new_lr_max = max(lr_max, eta)
            w = (n**r) * (new_lr_max**weight_lr_power)
            new_weight_sum = weight_sum + w
            c = w / new_weight_sum
            bc2 = 1.0 - (beta2**n)
            inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        except (OverflowError, ZeroDivisionError, ValueError) as exc:
            raise FloatingPointError(
                f"ScheduleFreeAdamW scalar computation failed at {path} (step n={n}): {exc}"
            ) from exc

        if not (
            math.isfinite(eta)
            and eta > 0.0
            and math.isfinite(new_lr_max)
            and new_lr_max > 0.0
            and math.isfinite(w)
            and w > 0.0
            and math.isfinite(new_weight_sum)
            and new_weight_sum > 0.0
            and math.isfinite(c)
            and 0.0 < c <= 1.0
            and math.isfinite(inv_sqrt_bc2)
            and inv_sqrt_bc2 > 0.0
        ):
            raise FloatingPointError(
                f"ScheduleFreeAdamW computed non-finite or non-positive scalars at {path} "
                f"(n={n}, eta={eta!r}, w={w!r}, weight_sum={new_weight_sum!r}, c={c!r})."
            )
        return n, eta, new_lr_max, new_weight_sum, c, inv_sqrt_bc2

    def _apply_updates_batch(
        self,
        items: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        eta: float,
        c: float,
        inv_sqrt_bc2: float,
        post_tensors: list[torch.Tensor],
    ) -> None:
        """Apply chunk-streamed vectorized Schedule-Free AdamW updates on one device/dtype."""
        alpha_p = eta * (beta1 * (1.0 - c) - 1.0)
        if not math.isfinite(alpha_p):
            raise FloatingPointError(f"ScheduleFreeAdamW update step size alpha_p is non-finite: {alpha_p!r}")

        chunks: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        chunk: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        chunk_bytes = 0
        for item in items:
            # Scratch: denom (1x) + direction d (1x).
            item_bytes = item[0].numel() * item[0].element_size() * 2
            if chunk and chunk_bytes + item_bytes > _MAX_BATCH_BYTES:
                chunks.append(chunk)
                chunk = [item]
                chunk_bytes = item_bytes
            else:
                chunk.append(item)
                chunk_bytes += item_bytes
        if chunk:
            chunks.append(chunk)

        for sub_items in chunks:
            ps = [item[0] for item in sub_items]
            gs = [item[1] for item in sub_items]
            zs = [item[2] for item in sub_items]
            vs = [item[3] for item in sub_items]

            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
            denoms = torch._foreach_sqrt(vs)
            torch._foreach_mul_(denoms, inv_sqrt_bc2)
            torch._foreach_add_(denoms, eps)
            ds = torch._foreach_div(gs, denoms)
            del denoms
            if weight_decay != 0.0:
                torch._foreach_add_(ds, ps, alpha=weight_decay)

            torch._foreach_lerp_(ps, zs, c)
            torch._foreach_add_(ps, ds, alpha=alpha_p)
            torch._foreach_add_(zs, ds, alpha=-eta)
            del ds

            post_tensors.extend(ps)
            post_tensors.extend(zs)
            post_tensors.extend(vs)

    def step(self, closure=None):
        """Perform a single Schedule-Free AdamW optimization step.

        Args:
            closure: Optional callable reevaluating the model and returning the
                loss. Invoked once with gradients enabled after lifecycle and
                structural validation.

        Returns:
            Loss returned by ``closure`` if provided, otherwise ``None``.

        Raises:
            RuntimeError: If the optimizer is in eval mode or invalidated.
            ValueError: On structural, option, dtype, device, or layout errors.
            NonFiniteGradientError: When participating parameters and existing
                optimizer state are finite while at least one participating
                gradient is non-finite (guaranteed zero mutation).
            FloatingPointError: On schedule scalar overflow/underflow, existing
                parameter/state corruption, or post-write arithmetic failure.
        """
        validated_opts, validated_counters, is_training = self._validate_live_groups_and_state(
            check_finite_state=False, check_non_negative_state=False
        )
        if not is_training:
            raise RuntimeError("ScheduleFreeAdamW.step() requires train mode; call optimizer.train() first.")

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
            validated_opts, validated_counters, is_training = self._validate_live_groups_and_state(
                check_finite_state=False, check_non_negative_state=False
            )
            if not is_training:
                raise RuntimeError("ScheduleFreeAdamW.step() requires train mode; call optimizer.train() first.")

        with torch.no_grad():
            # Precompute and validate all group schedule scalars before any write.
            group_scalars: list[tuple[int, float, float, float, float, float]] = []
            for g_idx, (opts, (k, weight_sum, lr_max, _)) in enumerate(
                zip(validated_opts, validated_counters, strict=True)
            ):
                group_scalars.append(
                    self._compute_group_scalars(opts, k, weight_sum, lr_max, path=f"param_groups[{g_idx}]")
                )

            # Collect all initialized state and participating gradients without mutating defaultdict.
            active_entries: list[tuple[int, torch.Tensor, torch.Tensor]] = []
            pre_state_tensors: list[torch.Tensor] = []
            pre_var_tensors: list[torch.Tensor] = []
            pre_grad_tensors: list[torch.Tensor] = []
            checked_dtype_groups: set[tuple[int, torch.dtype]] = set()
            for g_idx, group in enumerate(self.param_groups):
                opts = validated_opts[g_idx]
                _, eta, _, _, c, inv_sqrt_bc2 = group_scalars[g_idx]
                alpha_p = eta * (opts["betas"][0] * (1.0 - c) - 1.0)
                for p_idx, p in enumerate(group["params"]):
                    existing = self.state.get(p)
                    has_state = existing is not None and len(existing) > 0
                    if has_state:
                        pre_state_tensors.append(p)
                        pre_state_tensors.append(existing["z"])
                        pre_state_tensors.append(existing["exp_avg_sq"])
                        pre_var_tensors.append(existing["exp_avg_sq"])
                    g = p.grad
                    if g is None:
                        continue
                    p_path = f"param_groups[{g_idx}].params[{p_idx}]"
                    _validate_grad_tensor(g, p, path=p_path)
                    dtype_key = (g_idx, p.dtype)
                    if dtype_key not in checked_dtype_groups:
                        _check_work_scalar_representable(eta, p.dtype, label="eta")
                        _check_work_scalar_representable(c, p.dtype, label="c")
                        _check_work_scalar_representable(alpha_p, p.dtype, label="alpha_p")
                        _check_work_scalar_representable(opts["weight_decay"], p.dtype, label="weight_decay")
                        _check_work_scalar_representable(opts["eps"], p.dtype, label="eps")
                        _check_work_scalar_representable(opts["betas"][1], p.dtype, label="beta2")
                        _check_work_scalar_representable(inv_sqrt_bc2, p.dtype, label="inv_sqrt_bc2")
                        checked_dtype_groups.add(dtype_key)
                    if not has_state:
                        pre_state_tensors.append(p)
                    pre_grad_tensors.append(g)
                    active_entries.append((g_idx, p, g))

            if pre_state_tensors or pre_grad_tensors:
                # Single combined flag transfer per device before any write.
                has_nonfinite_state, has_neg_var, has_bad_grad = _check_batched_state_and_grads(
                    pre_state_tensors, pre_var_tensors, pre_grad_tensors
                )
                has_bad_param_or_state = has_nonfinite_state or has_neg_var

                # Existing parameter/state corruption (including negative variance) takes precedence over bad gradient rejection.
                if has_bad_param_or_state:
                    raise FloatingPointError(
                        "Non-finite parameter/state or negative variance detected before ScheduleFreeAdamW update."
                    )
                if has_bad_grad:
                    raise NonFiniteGradientError("Non-finite gradient detected before ScheduleFreeAdamW update.")

            if active_entries:
                # Write phase: any failure here invalidates the optimizer instance.
                try:
                    buckets: dict[
                        tuple[int, torch.device, torch.dtype],
                        list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                    ] = defaultdict(list)

                    for g_idx, p, g in active_entries:
                        state = self.state[p]
                        if len(state) == 0:
                            state["z"] = p.detach().clone()
                            state["exp_avg_sq"] = torch.zeros_like(p)
                        buckets[(g_idx, p.device, p.dtype)].append((p, g, state["z"], state["exp_avg_sq"]))

                    post_tensors: list[torch.Tensor] = []
                    for (g_idx, dev, _), items in buckets.items():
                        opts = validated_opts[g_idx]
                        _, eta, _, _, c, inv_sqrt_bc2 = group_scalars[g_idx]
                        beta1, beta2 = opts["betas"]
                        with _disable_autocast(dev):
                            self._apply_updates_batch(
                                items,
                                beta1=beta1,
                                beta2=beta2,
                                eps=opts["eps"],
                                weight_decay=opts["weight_decay"],
                                eta=eta,
                                c=c,
                                inv_sqrt_bc2=inv_sqrt_bc2,
                                post_tensors=post_tensors,
                            )

                    if _any_non_finite(post_tensors):
                        raise FloatingPointError(
                            "Non-finite parameter or optimizer state detected after ScheduleFreeAdamW update."
                        )
                except BaseException:
                    self._mark_invalidated()
                    raise

            # Advance group scalars once per successful step, even when no parameter had a gradient.
            for group, (n, _, new_lr_max, new_weight_sum, _, _) in zip(self.param_groups, group_scalars, strict=True):
                group["k"] = n
                group["weight_sum"] = new_weight_sum
                group["lr_max"] = new_lr_max

        return loss

    def state_dict(self) -> dict[str, Any]:
        """Snapshot the optimizer state in its current mode without interpolation."""
        self._require_valid()
        return super().state_dict()

    def _apply_validated_state_dict(
        self,
        validated: tuple[
            dict[int, tuple[torch.Tensor, dict[str, Any]]],
            list[dict[str, Any]],
            dict[int, dict[str, torch.Tensor]],
        ],
    ) -> None:
        id_to_param, new_groups, validated_entries = validated
        new_state: defaultdict[torch.Tensor, dict[str, Any]] = defaultdict(dict)
        for pid, validated_tensors in validated_entries.items():
            if not validated_tensors:
                continue
            param, _ = id_to_param[pid]
            new_state[param] = {
                key: raw_t.detach().to(device=param.device, dtype=param.dtype, copy=True)
                for key, raw_t in validated_tensors.items()
            }
        self.param_groups = new_groups
        self.state = new_state

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore validated state and saved mode exactly without interpolation."""
        validated = validate_schedule_free_checkpoint_state(
            self,
            state_dict,
            require_eval_mode=False,
            expected_step=None,
            check_options_match=False,
            check_lr_match=False,
            require_uniform_lr=False,
        )
        self._apply_validated_state_dict(validated)
