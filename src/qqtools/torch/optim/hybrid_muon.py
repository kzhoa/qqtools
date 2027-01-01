"""HybridMuon optimizer combining Muon (Newton-Schulz orthogonalization) and AdamW."""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import torch
from torch.optim import Optimizer

from ._exceptions import NonFiniteGradientError

__all__ = ["HybridMuon"]

HYBRID_MUON_KIND = "hybrid_muon"
VALID_NS_DTYPES = ("auto", "bfloat16", "float32")
HYBRID_MUON_OPTION_DEFAULTS: Mapping[str, Any] = MappingProxyType(
    {
        "weight_decay": 0.0,
        "momentum": 0.95,
        "nesterov": True,
        "ns_steps": 5,
        "ns_dtype": "auto",
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "amsgrad": False,
        "adamw_lr_scale": 1.0,
    }
)
HYBRID_MUON_REQUIRED_OPTION_KEYS: tuple[str, ...] = ("lr", *HYBRID_MUON_OPTION_DEFAULTS)
_SUPPORTED_PARAM_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_SUPPORTED_DEVICE_TYPES = ("cpu", "cuda")

_NS_EPS = 1e-7
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315
# Cap temporary stacked Newton-Schulz scratch per bucket chunk to keep peak VRAM below AdamW.
_MAX_NS_BUCKET_BYTES = 8 * 1024 * 1024


def _check_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean, got {value!r}")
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


def _check_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_betas(value: Any, name: str = "betas") -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element sequence of floats in [0, 1), got {value!r}")
    b1 = _check_finite_float(value[0], f"{name}[0]", min_value=0.0, exclusive_max=1.0)
    b2 = _check_finite_float(value[1], f"{name}[1]", min_value=0.0, exclusive_max=1.0)
    return (b1, b2)


def _check_ns_dtype(value: Any, name: str = "ns_dtype") -> str:
    if not isinstance(value, str) or value not in VALID_NS_DTYPES:
        raise ValueError(f"{name} must be one of {VALID_NS_DTYPES}, got {value!r}")
    return value


def _validate_hybrid_muon_options(
    options: Mapping[str, Any],
    prefix: str = "",
    *,
    lr_min: float = 0.0,
) -> dict[str, Any]:
    """Validate and normalize HybridMuon hyperparameters."""
    p = f"{prefix}." if prefix else ""
    if not isinstance(options, Mapping):
        raise ValueError(f"{prefix or 'options'} must be a mapping")
    missing = [key for key in HYBRID_MUON_REQUIRED_OPTION_KEYS if key not in options]
    if missing:
        raise ValueError(f"{prefix or 'options'} is missing required HybridMuon option(s): {missing}")
    lr = _check_finite_float(options["lr"], f"{p}lr", min_value=lr_min)
    weight_decay = _check_finite_float(options["weight_decay"], f"{p}weight_decay", min_value=0.0)
    momentum = _check_finite_float(options["momentum"], f"{p}momentum", min_value=0.0, exclusive_max=1.0)
    nesterov = _check_strict_bool(options["nesterov"], f"{p}nesterov")
    if nesterov and momentum <= 0.0:
        raise ValueError(f"{p}nesterov=True requires momentum > 0, got {momentum!r}")
    ns_steps = _check_positive_int(options["ns_steps"], f"{p}ns_steps")
    ns_dtype = _check_ns_dtype(options["ns_dtype"], f"{p}ns_dtype")
    betas = _check_betas(options["betas"], f"{p}betas")
    eps = _check_finite_float(options["eps"], f"{p}eps", min_value=1e-10)
    amsgrad = _check_strict_bool(options["amsgrad"], f"{p}amsgrad")
    adamw_lr_scale = _check_finite_float(options["adamw_lr_scale"], f"{p}adamw_lr_scale", exclusive_min=0.0)
    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "momentum": momentum,
        "nesterov": nesterov,
        "ns_steps": ns_steps,
        "ns_dtype": ns_dtype,
        "betas": betas,
        "eps": eps,
        "amsgrad": amsgrad,
        "adamw_lr_scale": adamw_lr_scale,
    }


def _check_work_scalar_representable(value: float, work_dtype: torch.dtype, *, label: str) -> float:
    finfo = torch.finfo(work_dtype)
    if not math.isfinite(value) or abs(value) > finfo.max:
        raise FloatingPointError(f"Scalar overflow in HybridMuon {label} for {work_dtype}: {value!r}")
    return value


def _work_dtype_for(param: torch.Tensor) -> torch.dtype:
    return torch.float64 if param.dtype == torch.float64 else torch.float32


def _cuda_supports_native_bf16(device: torch.device) -> bool:
    """Return True iff the target CUDA device natively supports BF16 without emulation."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    checker = getattr(torch.cuda, "is_bf16_supported", None)
    if not callable(checker):
        return False
    try:
        with torch.cuda.device(device):
            return bool(checker(including_emulation=False))
    except TypeError:
        return False


def _resolve_ns_dtype(
    param: torch.Tensor,
    ns_dtype: str,
    *,
    bf16_cache: dict[torch.device, bool] | None = None,
) -> torch.dtype:
    """Resolve Newton-Schulz polynomial scratch dtype for a Muon parameter."""
    if ns_dtype == "float32":
        return torch.float32

    def _supports_bf16(dev: torch.device) -> bool:
        if bf16_cache is None:
            return _cuda_supports_native_bf16(dev)
        cached = bf16_cache.get(dev)
        if cached is None:
            cached = _cuda_supports_native_bf16(dev)
            bf16_cache[dev] = cached
        return cached

    if ns_dtype == "bfloat16":
        if not _supports_bf16(param.device):
            raise ValueError(
                f"ns_dtype='bfloat16' requires a CUDA device with native BF16 support, got device={param.device!s}"
            )
        return torch.bfloat16
    # ns_dtype == "auto": non-narrowing for FP64/FP32 on every device.
    if param.dtype == torch.float64:
        return torch.float64
    if param.dtype == torch.float32:
        return torch.float32
    if param.device.type == "cuda" and _supports_bf16(param.device):
        return torch.bfloat16
    return torch.float32


def _validate_param_tensor(param: Any, *, use_muon: bool, path: str) -> None:
    if not isinstance(param, torch.Tensor):
        raise TypeError(f"{path} must be a torch.Tensor, got {type(param).__name__}")
    if param.is_sparse or param.layout != torch.strided:
        raise ValueError(f"{path} does not support sparse or non-strided tensors")
    if param.is_complex():
        raise ValueError(f"{path} does not support complex tensors")
    if param.dtype not in _SUPPORTED_PARAM_DTYPES:
        raise ValueError(f"{path} has unsupported dtype {param.dtype}; expected one of {_SUPPORTED_PARAM_DTYPES}")
    if param.device.type not in _SUPPORTED_DEVICE_TYPES:
        raise ValueError(f"{path} has unsupported device {param.device}; expected cpu or cuda")
    if use_muon and (param.ndim != 2 or min(param.shape) <= 1):
        raise ValueError(
            f"{path} in a use_muon=True group must be a 2D matrix with min(shape) > 1, got shape {tuple(param.shape)}"
        )


def _validate_grad_tensor(grad: torch.Tensor, param: torch.Tensor, *, path: str) -> None:
    if grad.is_sparse or grad.layout != torch.strided:
        raise ValueError(f"{path} gradient must be a dense strided tensor")
    if grad.is_complex():
        raise ValueError(f"{path} gradient cannot be complex")
    if grad.dtype != param.dtype:
        raise ValueError(f"{path} gradient dtype {grad.dtype} does not match parameter dtype {param.dtype}")
    if grad.device != param.device:
        raise ValueError(f"{path} gradient device {grad.device} does not match parameter device {param.device}")
    if grad.shape != param.shape:
        raise ValueError(
            f"{path} gradient shape {tuple(grad.shape)} does not match parameter shape {tuple(param.shape)}"
        )


def validate_hybrid_state_entry(
    entry: Any,
    param: torch.Tensor,
    *,
    use_muon: bool,
    amsgrad: bool,
    path: str,
    check_device: bool = True,
    check_finite: bool = False,
    fresh_expected: bool = False,
) -> dict[str, torch.Tensor]:
    """Validate structural (and optionally numerical) integrity of one HybridMuon state entry.

    Returns a mapping from state tensor key to validated ``Tensor`` (empty when
    ``entry`` is empty). Does not allocate, cast, or move tensors.
    """
    if not isinstance(entry, Mapping):
        raise ValueError(f"{path} optimizer state entry must be a mapping")
    if not entry:
        return {}
    if fresh_expected:
        raise ValueError("Expected empty optimizer state at initialization or rebuild")

    work_dtype = _work_dtype_for(param)
    if use_muon:
        expected_keys = {"momentum_buffer"}
        if set(entry) != expected_keys:
            raise ValueError(f"{path} Muon state keys must be {sorted(expected_keys)}, got {sorted(entry)}")
        tensor_keys: tuple[str, ...] = ("momentum_buffer",)
    else:
        expected_keys = {"step", "exp_avg", "exp_avg_sq"} | ({"max_exp_avg_sq"} if amsgrad else set())
        if set(entry) != expected_keys:
            raise ValueError(f"{path} AdamW state keys must be {sorted(expected_keys)}, got {sorted(entry)}")
        step = entry["step"]
        if type(step) is not int or step < 1:
            raise ValueError(f"{path}.step must be a positive integer, got {step!r}")
        tensor_keys = ("exp_avg", "exp_avg_sq") + (("max_exp_avg_sq",) if amsgrad else ())

    tensors: dict[str, torch.Tensor] = {}
    for key in tensor_keys:
        tensor = entry[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{path}.{key} must be a Tensor")
        if tensor.is_sparse or tensor.layout != torch.strided or tensor.is_complex():
            raise ValueError(f"{path}.{key} must be a dense real strided Tensor")
        if (
            tensor.shape != param.shape
            or tensor.dtype != work_dtype
            or (check_device and tensor.device != param.device)
        ):
            raise ValueError(
                f"{path}.{key} mismatch: expected shape={tuple(param.shape)}, "
                f"dtype={work_dtype}"
                + (f", device={param.device}" if check_device else "")
                + f", got shape={tuple(tensor.shape)}, dtype={tensor.dtype}, device={tensor.device}"
            )
        if check_finite and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{path}.{key} contains non-finite values")
        tensors[key] = tensor

    if check_finite and not use_muon:
        if bool((tensors["exp_avg_sq"] < 0).any().item()):
            raise ValueError(f"{path}.exp_avg_sq must be non-negative")
        if amsgrad:
            if bool((tensors["max_exp_avg_sq"] < 0).any().item()):
                raise ValueError(f"{path}.max_exp_avg_sq must be non-negative")
            if bool((tensors["max_exp_avg_sq"] < tensors["exp_avg_sq"]).any().item()):
                raise ValueError(f"{path}.max_exp_avg_sq must be >= exp_avg_sq")

    return tensors


def _find_storage_aliased_indices(
    active_entries: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor]],
) -> set[int]:
    """Return indices of active entries whose writable byte ranges overlap on the same device."""
    intervals_by_device: dict[torch.device, list[tuple[int, int, int]]] = defaultdict(list)
    for idx, (_, p, _) in enumerate(active_entries):
        if p.numel() == 0:
            continue
        base_ptr = p.data_ptr()
        elem_size = p.element_size()
        min_off = 0
        max_off = 0
        for size, stride in zip(p.shape, p.stride(), strict=True):
            if size > 1:
                span = (size - 1) * stride
                if span < 0:
                    min_off += span
                else:
                    max_off += span
        intervals_by_device[p.device].append(
            (base_ptr + min_off * elem_size, base_ptr + (max_off + 1) * elem_size, idx)
        )

    aliased: set[int] = set()
    for intervals in intervals_by_device.values():
        if len(intervals) < 2:
            continue
        intervals.sort()
        max_hi = intervals[0][1]
        max_hi_idx = intervals[0][2]
        for lo, hi, idx in intervals[1:]:
            if lo < max_hi:
                aliased.add(max_hi_idx)
                aliased.add(idx)
            if hi > max_hi:
                max_hi = hi
                max_hi_idx = idx
    return aliased


@contextlib.contextmanager
def _disable_autocast(device: torch.device):
    with torch.amp.autocast(device_type=device.type, enabled=False):
        yield


def _non_finite_flag_by_device(tensors: Sequence[torch.Tensor]) -> dict[torch.device, torch.Tensor]:
    """Compute one on-device boolean non-finite flag per device via fused ``_foreach_norm(inf)``.

    Using ``ord=inf`` (``max(abs(x))``) detects both NaN and +/-Inf across FP16,
    BF16, FP32, and FP64 without squaring/overflowing large finite values (e.g. 1e30).
    """
    buckets: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    for tensor in tensors:
        if tensor.numel() > 0:
            buckets[(tensor.device, tensor.dtype)].append(tensor)

    per_device_flags: dict[torch.device, list[torch.Tensor]] = defaultdict(list)
    for (dev, _dtype), bucket in buckets.items():
        with _disable_autocast(dev):
            norms = torch._foreach_norm(bucket, ord=float("inf"))
            per_device_flags[dev].append(~torch.isfinite(torch.stack(norms)).all())

    result: dict[torch.device, torch.Tensor] = {}
    for dev, flags in per_device_flags.items():
        with _disable_autocast(dev):
            result[dev] = flags[0] if len(flags) == 1 else torch.stack(flags).any()
    return result


def _newton_schulz_orthogonalize(
    grad_work: torch.Tensor,
    *,
    ns_steps: int,
    ns_dtype: torch.dtype,
    work_dtype: torch.dtype,
) -> torch.Tensor:
    """Single-matrix quintic Newton-Schulz orthogonalization with overflow-safe normalization."""
    rows, cols = grad_work.shape
    is_tall = rows > cols
    u = grad_work.T if is_tall else grad_work
    h = torch.clamp(u.abs().amax(), min=_NS_EPS)
    v = u / h
    denom = torch.maximum(torch.linalg.vector_norm(v), _NS_EPS / h)
    x = (v / denom).to(dtype=ns_dtype)
    for _ in range(ns_steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=_NS_B, alpha=_NS_C)
        x = torch.addmm(x, poly, x, beta=_NS_A, alpha=1.0)
    out = x.T if is_tall else x
    return out.to(dtype=work_dtype)


def _newton_schulz_orthogonalize_batched(
    oriented_batch: torch.Tensor,
    *,
    ns_steps: int,
    ns_dtype: torch.dtype,
    work_dtype: torch.dtype,
) -> torch.Tensor:
    """Batched quintic Newton-Schulz over shape ``(B, M, N)`` with ``M <= N``."""
    h = oriented_batch.abs().amax(dim=(1, 2), keepdim=True).clamp(min=_NS_EPS)
    v = oriented_batch / h
    denom = torch.maximum(torch.linalg.vector_norm(v, dim=(1, 2), keepdim=True), _NS_EPS / h)
    x = (v / denom).to(dtype=ns_dtype)
    for _ in range(ns_steps):
        gram = torch.bmm(x, x.transpose(1, 2))
        poly = torch.baddbmm(gram, gram, gram, beta=_NS_B, alpha=_NS_C)
        x = torch.baddbmm(x, poly, x, beta=_NS_A, alpha=1.0)
    return x.to(dtype=work_dtype)


def validate_hybrid_checkpoint_state(
    optimizer: "HybridMuon",
    state_dict: Any,
    *,
    fresh_expected: bool = False,
    check_live_roles: bool = True,
    require_uniform_lr: bool = False,
) -> tuple[dict[int, tuple[torch.Tensor, dict[str, Any]]], list[dict[str, Any]], Mapping[Any, Any]]:
    """Validate a HybridMuon checkpoint state_dict without mutating the optimizer."""
    if not isinstance(state_dict, Mapping):
        raise ValueError("HybridMuon state_dict must be a mapping")
    saved_state = state_dict.get("state")
    saved_groups = state_dict.get("param_groups")
    if not isinstance(saved_state, Mapping) or not isinstance(saved_groups, list):
        raise ValueError("HybridMuon state_dict['state'] must be a mapping and 'param_groups' must be a list")
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"Loaded state dict has {len(saved_groups)} param_groups, expected {len(optimizer.param_groups)}"
        )

    id_to_param: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
    new_groups: list[dict[str, Any]] = []
    expected_pid = 0
    master_lr = 0.0
    required_option_keys = tuple(k for k in optimizer.defaults if k != "qqtools_kind")
    for g_idx, (live_group, saved_group) in enumerate(zip(optimizer.param_groups, saved_groups, strict=True)):
        path = f"param_groups[{g_idx}]"
        if not isinstance(saved_group, Mapping):
            raise ValueError(f"{path} must be a mapping")
        kind = saved_group.get("qqtools_kind")
        if kind != HYBRID_MUON_KIND:
            raise ValueError(f"{path}.qqtools_kind must be {HYBRID_MUON_KIND!r}, got {kind!r}")
        saved_pids = saved_group.get("params")
        if not isinstance(saved_pids, list) or len(saved_pids) != len(live_group["params"]):
            raise ValueError(f"{path} parameter count mismatch during load_state_dict")
        expected_use_muon, expected_decay_exempt = optimizer._expected_group_roles[g_idx]
        if check_live_roles and (
            live_group.get("use_muon") != expected_use_muon or live_group.get("decay_exempt") != expected_decay_exempt
        ):
            raise ValueError(f"{path} live HybridMuon group role mismatch")
        if "use_muon" not in saved_group:
            raise ValueError(f"{path} is missing required 'use_muon'")
        use_muon = _check_strict_bool(saved_group["use_muon"], f"{path}.use_muon")
        if use_muon != expected_use_muon or use_muon != live_group["use_muon"]:
            raise ValueError(f"{path}.use_muon mismatch during load_state_dict")
        if "decay_exempt" not in saved_group:
            raise ValueError(f"{path} is missing required 'decay_exempt'")
        decay_exempt = _check_strict_bool(saved_group["decay_exempt"], f"{path}.decay_exempt")
        if decay_exempt != expected_decay_exempt or decay_exempt != live_group["decay_exempt"]:
            raise ValueError(f"{path}.decay_exempt mismatch during load_state_dict")

        missing_keys = [k for k in required_option_keys if k not in saved_group]
        if missing_keys:
            raise ValueError(f"{path} is missing required HybridMuon option(s): {missing_keys}")
        normalized = _validate_hybrid_muon_options({k: saved_group[k] for k in required_option_keys}, prefix=path)
        if g_idx == 0:
            master_lr = float(normalized["lr"])
        elif require_uniform_lr and not math.isclose(float(normalized["lr"]), master_lr, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"{path}.lr={normalized['lr']!r} does not match master lr={master_lr!r}")
        updated_group = dict(saved_group)
        updated_group.update(normalized)
        updated_group["params"] = list(live_group["params"])
        updated_group["use_muon"] = use_muon
        updated_group["decay_exempt"] = decay_exempt
        updated_group["qqtools_kind"] = HYBRID_MUON_KIND
        new_groups.append(updated_group)

        for p_idx, (pid, param) in enumerate(zip(saved_pids, live_group["params"], strict=True)):
            if type(pid) is not int or pid != expected_pid:
                raise ValueError(
                    f"{path}.params[{p_idx}] expected sequential integer parameter ID {expected_pid}, got {pid!r}"
                )
            id_to_param[pid] = (param, updated_group)
            expected_pid += 1

    for pid in saved_state:
        if type(pid) is not int or pid not in id_to_param:
            raise ValueError(f"Unknown parameter ID {pid!r} in HybridMuon state_dict['state']")

    validated_entries: dict[int, dict[str, torch.Tensor]] = {}
    for pid, entry in saved_state.items():
        param, group = id_to_param[pid]
        validated_entries[pid] = validate_hybrid_state_entry(
            entry,
            param,
            use_muon=group["use_muon"],
            amsgrad=group["amsgrad"],
            path=f"state[{pid}]",
            check_device=False,
            check_finite=True,
            fresh_expected=fresh_expected,
        )
    return id_to_param, new_groups, validated_entries


class HybridMuon(Optimizer):
    """Single-optimizer wrapper routing 2D matrix groups to Muon and remaining groups to AdamW.

    Muon uses quintic Newton-Schulz orthogonalization with Moonlight matched-RMS
    scaling (``0.2 * sqrt(max(A, B))``), allowing Muon and auxiliary AdamW groups
    to share a single scheduled master learning rate via ``adamw_lr_scale``.

    Args:
        param_groups: Sequence of parameter-group mappings. Each group must
            specify ``params`` and a boolean ``use_muon`` flag, optionally
            ``decay_exempt`` (defaults to ``False``), and may override any
            optimizer hyperparameter.
        lr: Master learning rate shared across groups (>= 0.0).
        weight_decay: Decoupled weight decay default for groups omitting it
            (defaults to ``0.0``).
        momentum: Muon momentum factor in ``[0, 1)``.
        nesterov: Whether Muon uses Nesterov momentum (requires ``momentum > 0``).
        ns_steps: Number of Newton-Schulz iterations (>= 1).
        ns_dtype: Newton-Schulz polynomial scratch dtype policy: ``"auto"``,
            ``"bfloat16"``, or ``"float32"``. ``"auto"`` preserves FP64/FP32 on
            every device and uses BF16 only for reduced-precision parameters on
            native-BF16 CUDA devices.
        betas: AdamW ``(beta1, beta2)`` coefficients in ``[0, 1)``.
        eps: AdamW epsilon (>= ``1e-10``).
        amsgrad: Whether auxiliary AdamW uses AMSGrad.
        adamw_lr_scale: Positive multiplier applied to ``lr`` inside AdamW updates
            (``desired_aux_lr / master_lr``).
    """

    def __init__(
        self,
        param_groups: Iterable[Mapping[str, Any]],
        *,
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_dtype: str = "auto",
        betas: Sequence[float] = (0.9, 0.999),
        eps: float = 1e-8,
        amsgrad: bool = False,
        adamw_lr_scale: float = 1.0,
    ) -> None:
        defaults = _validate_hybrid_muon_options(
            {
                "lr": lr,
                "weight_decay": weight_decay,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "ns_dtype": ns_dtype,
                "betas": betas,
                "eps": eps,
                "amsgrad": amsgrad,
                "adamw_lr_scale": adamw_lr_scale,
            }
        )
        defaults["qqtools_kind"] = HYBRID_MUON_KIND

        if isinstance(param_groups, (torch.Tensor, Mapping)):
            raise TypeError("HybridMuon requires an iterable of parameter-group dicts, each specifying 'use_muon'")
        group_list = list(param_groups)
        if not group_list:
            raise ValueError("HybridMuon received an empty parameter-group list")
        if any(not isinstance(group, Mapping) for group in group_list):
            raise TypeError("HybridMuon requires parameter-group dicts with explicit 'use_muon: bool'")

        # Track construction-time (use_muon, decay_exempt) roles per group.
        self._expected_group_roles: list[tuple[bool, bool]] = []
        # Initialize via torch.optim.Optimizer (calls add_param_group per group).
        super().__init__(group_list, defaults)

        total_params = sum(len(group["params"]) for group in self.param_groups)
        if total_params == 0:
            raise ValueError("HybridMuon received an empty parameter set")

    def add_param_group(self, param_group: Mapping[str, Any]) -> None:
        if not isinstance(param_group, Mapping):
            raise TypeError(f"param_group must be a mapping, got {type(param_group).__name__}")
        group = dict(param_group)
        if "use_muon" not in group:
            raise ValueError("Each HybridMuon param_group must specify 'use_muon: bool'")
        use_muon = _check_strict_bool(group["use_muon"], "param_group.use_muon")
        decay_exempt = _check_strict_bool(group.get("decay_exempt", False), "param_group.decay_exempt")
        kind = group.get("qqtools_kind", HYBRID_MUON_KIND)
        if kind != HYBRID_MUON_KIND:
            raise ValueError(f"param_group.qqtools_kind must be {HYBRID_MUON_KIND!r}, got {kind!r}")

        merged = {k: group.get(k, self.defaults[k]) for k in self.defaults if k != "qqtools_kind"}
        normalized = _validate_hybrid_muon_options(merged, prefix="param_group")

        if "params" not in group:
            raise ValueError("param_group must specify 'params'")
        raw_params = group["params"]
        if isinstance(raw_params, torch.Tensor):
            params = [raw_params]
        else:
            params = list(raw_params)

        seen_ids = {id(p) for existing in self.param_groups for p in existing["params"]}
        for idx, p in enumerate(params):
            _validate_param_tensor(p, use_muon=use_muon, path=f"param_group.params[{idx}]")
            pid = id(p)
            if pid in seen_ids:
                raise ValueError("Duplicate parameter detected across HybridMuon param_groups")
            seen_ids.add(pid)

        group.update(normalized)
        group["params"] = params
        group["use_muon"] = use_muon
        group["decay_exempt"] = decay_exempt
        group["qqtools_kind"] = HYBRID_MUON_KIND
        self.param_groups.append(group)
        if not hasattr(self, "_expected_group_roles"):
            self._expected_group_roles = []
        self._expected_group_roles.append((use_muon, decay_exempt))

    def _validate_groups_and_capabilities(
        self,
        *,
        check_finite_state: bool = False,
        fresh_expected: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[torch.device, bool], dict[int, list[torch.Tensor]]]:
        """Validate all group metadata, construction-time roles, params, state structure, and BF16 capability."""
        validated_groups: list[dict[str, Any]] = []
        bf16_cache: dict[torch.device, bool] = {}
        validated_state_tensors: dict[int, list[torch.Tensor]] = {}
        seen_ids: set[int] = set()
        total_params = 0
        if len(self.param_groups) != len(self._expected_group_roles):
            raise ValueError(
                f"HybridMuon param_groups count ({len(self.param_groups)}) does not match "
                f"construction roles ({len(self._expected_group_roles)})"
            )
        for g_idx, group in enumerate(self.param_groups):
            path = f"param_groups[{g_idx}]"
            if not isinstance(group, Mapping):
                raise ValueError(f"{path} must be a mapping")
            kind = group.get("qqtools_kind")
            if kind != HYBRID_MUON_KIND:
                raise ValueError(f"{path}.qqtools_kind must be {HYBRID_MUON_KIND!r}, got {kind!r}")
            if "use_muon" not in group:
                raise ValueError(f"{path} is missing required 'use_muon'")
            use_muon = _check_strict_bool(group["use_muon"], f"{path}.use_muon")
            if "decay_exempt" not in group:
                raise ValueError(f"{path} is missing required 'decay_exempt'")
            decay_exempt = _check_strict_bool(group["decay_exempt"], f"{path}.decay_exempt")
            expected_role = self._expected_group_roles[g_idx]
            if (use_muon, decay_exempt) != expected_role:
                raise ValueError(
                    f"{path} role mismatch: expected (use_muon, decay_exempt)={expected_role!r}, "
                    f"got {(use_muon, decay_exempt)!r}"
                )
            opts = _validate_hybrid_muon_options(group, prefix=path)
            opts["use_muon"] = use_muon
            params = group.get("params")
            if not isinstance(params, list):
                raise ValueError(f"{path}.params must be a list")
            for p_idx, p in enumerate(params):
                p_path = f"{path}.params[{p_idx}]"
                _validate_param_tensor(p, use_muon=use_muon, path=p_path)
                pid = id(p)
                if pid in seen_ids:
                    raise ValueError(f"Duplicate parameter detected at {p_path}")
                seen_ids.add(pid)
                if use_muon or opts["ns_dtype"] == "bfloat16":
                    _resolve_ns_dtype(p, opts["ns_dtype"], bf16_cache=bf16_cache)
                if p in self.state:
                    tensors = validate_hybrid_state_entry(
                        self.state[p],
                        p,
                        use_muon=use_muon,
                        amsgrad=opts["amsgrad"],
                        path=p_path,
                        check_device=True,
                        check_finite=check_finite_state,
                        fresh_expected=fresh_expected,
                    )
                    if tensors:
                        validated_state_tensors[pid] = list(tensors.values())
                total_params += 1
            validated_groups.append(opts)
        if total_params == 0:
            raise ValueError("HybridMuon contains no parameters")
        return validated_groups, bf16_cache, validated_state_tensors

    def validate_live_integrity(
        self,
        *,
        fresh_expected: bool = False,
        require_uniform_lr: bool = True,
    ) -> None:
        """Validate live HybridMuon param_groups, roles, uniform LR, and finite state integrity."""
        self._validate_groups_and_capabilities(check_finite_state=True, fresh_expected=fresh_expected)
        live_params: set[torch.Tensor] = set()
        master_lr = float(self.param_groups[0]["lr"])
        for g_idx, group in enumerate(self.param_groups):
            if require_uniform_lr and not math.isclose(float(group["lr"]), master_lr, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"param_groups[{g_idx}].lr does not match master lr")
            live_params.update(group["params"])
        orphan_keys = [k for k in self.state if k not in live_params]
        if orphan_keys:
            raise ValueError(f"HybridMuon live state contains {len(orphan_keys)} orphan parameter key(s)")

    def _apply_muon_updates_on_device(
        self,
        entries: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor]],
        *,
        bf16_cache: dict[torch.device, bool],
        post_tensors: list[torch.Tensor],
        post_scalar_norms: list[torch.Tensor],
    ) -> None:
        """Apply chunk-streamed Muon momentum, shape-bucketed NS, and decoupled updates with bounded VRAM."""
        # Bucket active Muon entries by oriented NS shape and shared hyperparams so each chunk
        # runs fused _foreach_* + batched bmm and immediately releases temporary tensors.
        ns_buckets: dict[
            tuple[torch.dtype, torch.dtype, torch.dtype, tuple[int, int], int, float, bool],
            list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = defaultdict(list)

        for opts, p, g in entries:
            work_dtype = _work_dtype_for(p)
            state = self.state[p]
            if len(state) == 0:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=work_dtype)
            buf = state["momentum_buffer"]
            ns_dtype = _resolve_ns_dtype(p, opts["ns_dtype"], bf16_cache=bf16_cache)
            rows, cols = p.shape
            oriented_shape = (cols, rows) if rows > cols else (rows, cols)
            key = (p.dtype, work_dtype, ns_dtype, oriented_shape, opts["ns_steps"], opts["momentum"], opts["nesterov"])
            ns_buckets[key].append((opts, p, g, buf))

        for (
            param_dtype,
            work_dtype,
            ns_dtype,
            oriented_shape,
            ns_steps,
            momentum,
            nesterov,
        ), items in ns_buckets.items():
            bytes_per_mat = oriented_shape[0] * oriented_shape[1] * work_dtype.itemsize
            chunk_size = max(1, _MAX_NS_BUCKET_BYTES // max(1, bytes_per_mat))

            for start in range(0, len(items), chunk_size):
                chunk = items[start : start + chunk_size]
                bufs = [buf for _, _, _, buf in chunk]
                g_works = (
                    [g for _, _, g, _ in chunk]
                    if param_dtype == work_dtype
                    else [g.to(dtype=work_dtype) for _, _, g, _ in chunk]
                )
                torch._foreach_mul_(bufs, momentum)
                torch._foreach_add_(bufs, g_works)
                update_ins = torch._foreach_add(g_works, bufs, alpha=momentum) if nesterov else bufs
                post_tensors.extend(bufs)

                write_buckets: dict[tuple[float, float, int], list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(
                    list
                )
                if len(chunk) == 1:
                    opts, p, _, _ = chunk[0]
                    direction = _newton_schulz_orthogonalize(
                        update_ins[0],
                        ns_steps=ns_steps,
                        ns_dtype=ns_dtype,
                        work_dtype=work_dtype,
                    )
                    # Reduce direction finiteness to a scalar norm immediately so the scratch tensor can be freed.
                    post_scalar_norms.append(direction.abs().amax())
                    if opts["lr"] != 0.0:
                        write_buckets[(opts["lr"], opts["weight_decay"], max(p.shape))].append((p, direction))
                    else:
                        post_tensors.append(p)
                else:
                    oriented = [
                        u.T if p.shape[0] > p.shape[1] else u for (_, p, _, _), u in zip(chunk, update_ins, strict=True)
                    ]
                    stacked = torch.stack(oriented, dim=0)
                    del update_ins, oriented
                    out_batch = _newton_schulz_orthogonalize_batched(
                        stacked,
                        ns_steps=ns_steps,
                        ns_dtype=ns_dtype,
                        work_dtype=work_dtype,
                    )
                    del stacked
                    post_scalar_norms.append(out_batch.abs().amax())
                    for (opts, p, _, _), out_mat in zip(chunk, out_batch.unbind(dim=0), strict=True):
                        if opts["lr"] != 0.0:
                            direction = out_mat.T if p.shape[0] > p.shape[1] else out_mat
                            write_buckets[(opts["lr"], opts["weight_decay"], max(p.shape))].append((p, direction))
                        else:
                            post_tensors.append(p)

                for (lr, weight_decay, max_dim), pairs in write_buckets.items():
                    ps = [p for p, _ in pairs]
                    dirs = [d for _, d in pairs]
                    scale = _check_work_scalar_representable(
                        lr * 0.2 * math.sqrt(max_dim), work_dtype, label="Muon update scale"
                    )
                    decay_factor = (
                        _check_work_scalar_representable(
                            1.0 - lr * weight_decay, work_dtype, label="Muon weight decay factor"
                        )
                        if weight_decay != 0.0
                        else 1.0
                    )
                    if param_dtype == work_dtype:
                        if weight_decay != 0.0:
                            torch._foreach_mul_(ps, decay_factor)
                        torch._foreach_add_(ps, dirs, alpha=-scale)
                    else:
                        p_works = [p.to(dtype=work_dtype) for p in ps]
                        if weight_decay != 0.0:
                            torch._foreach_mul_(p_works, decay_factor)
                        torch._foreach_add_(p_works, dirs, alpha=-scale)
                        torch._foreach_copy_(ps, p_works)
                        del p_works
                    post_tensors.extend(ps)
                del write_buckets

    def _apply_adamw_updates_on_device(
        self,
        entries: Sequence[tuple[dict[str, Any], torch.Tensor, torch.Tensor]],
        *,
        post_tensors: list[torch.Tensor],
    ) -> None:
        """Apply chunk-streamed vectorized auxiliary AdamW updates on one device with bounded scratch."""
        buckets: dict[
            tuple[torch.dtype, torch.dtype, float, float, float, float, float, bool, float, int],
            list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]],
        ] = defaultdict(list)

        for opts, p, g in entries:
            work_dtype = _work_dtype_for(p)
            amsgrad = opts["amsgrad"]
            state = self.state[p]
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, dtype=work_dtype)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=work_dtype)
                if amsgrad:
                    state["max_exp_avg_sq"] = torch.zeros_like(p, dtype=work_dtype)
            state["step"] += 1
            step_num = state["step"]
            beta1, beta2 = opts["betas"]
            key = (
                p.dtype,
                work_dtype,
                opts["lr"],
                opts["weight_decay"],
                beta1,
                beta2,
                opts["eps"],
                amsgrad,
                opts["adamw_lr_scale"],
                step_num,
            )
            buckets[key].append(
                (p, g, state["exp_avg"], state["exp_avg_sq"], state["max_exp_avg_sq"] if amsgrad else None)
            )

        for (
            param_dtype,
            work_dtype,
            lr,
            weight_decay,
            beta1,
            beta2,
            eps,
            amsgrad,
            adamw_lr_scale,
            step_num,
        ), items in buckets.items():
            eff_lr = lr * adamw_lr_scale
            bias_correction1 = 1.0 - beta1**step_num
            bias_correction2 = 1.0 - beta2**step_num
            # Temporary work_dtype scratch per tensor: denom (1x) + promoted grad (1x if narrowed)
            # + promoted param copy (1x if narrowed and eff_lr != 0).
            scratch_mult = 1 + (
                2 if (param_dtype != work_dtype and eff_lr != 0.0) else (1 if param_dtype != work_dtype else 0)
            )

            chunks: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]] = []
            chunk: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
            chunk_bytes = 0
            for item in items:
                item_bytes = item[0].numel() * work_dtype.itemsize * scratch_mult
                if chunk and chunk_bytes + item_bytes > _MAX_NS_BUCKET_BYTES:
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
                g_works = (
                    [item[1] for item in sub_items]
                    if param_dtype == work_dtype
                    else [item[1].to(dtype=work_dtype) for item in sub_items]
                )
                exp_avgs = [item[2] for item in sub_items]
                exp_avg_sqs = [item[3] for item in sub_items]

                torch._foreach_mul_(exp_avgs, beta1)
                torch._foreach_add_(exp_avgs, g_works, alpha=1.0 - beta1)
                torch._foreach_mul_(exp_avg_sqs, beta2)
                torch._foreach_addcmul_(exp_avg_sqs, g_works, g_works, value=1.0 - beta2)
                del g_works

                if amsgrad:
                    max_exp_avg_sqs = [item[4] for item in sub_items]
                    torch._foreach_maximum_(max_exp_avg_sqs, exp_avg_sqs)
                    denoms = torch._foreach_sqrt(max_exp_avg_sqs)
                    post_tensors.extend(max_exp_avg_sqs)
                else:
                    denoms = torch._foreach_sqrt(exp_avg_sqs)

                torch._foreach_div_(denoms, math.sqrt(bias_correction2))
                eps_scalar = _check_work_scalar_representable(eps, work_dtype, label="AdamW eps")
                torch._foreach_add_(denoms, eps_scalar)

                if eff_lr != 0.0:
                    step_size = _check_work_scalar_representable(
                        eff_lr / bias_correction1, work_dtype, label="AdamW step_size"
                    )
                    decay_factor = (
                        _check_work_scalar_representable(
                            1.0 - eff_lr * weight_decay, work_dtype, label="AdamW weight decay factor"
                        )
                        if weight_decay != 0.0
                        else 1.0
                    )
                    if param_dtype == work_dtype:
                        if weight_decay != 0.0:
                            torch._foreach_mul_(ps, decay_factor)
                        torch._foreach_addcdiv_(ps, exp_avgs, denoms, value=-step_size)
                    else:
                        p_works = [p.to(dtype=work_dtype) for p in ps]
                        if weight_decay != 0.0:
                            torch._foreach_mul_(p_works, decay_factor)
                        torch._foreach_addcdiv_(p_works, exp_avgs, denoms, value=-step_size)
                        torch._foreach_copy_(ps, p_works)
                        del p_works
                del denoms

                post_tensors.extend(exp_avgs)
                post_tensors.extend(exp_avg_sqs)
                post_tensors.extend(ps)

    def step(self, closure=None):
        """Perform a single optimization step.

        Args:
            closure: Optional callable that reevaluates the model and returns
                the loss. Executed once with gradients enabled after structural
                validation.

        Returns:
            Loss returned by ``closure`` if provided, otherwise ``None``.

        Raises:
            ValueError: On structural, shape, dtype, device, capability, or
                option contract violations (raised before any writes).
            NonFiniteGradientError: When all participating parameters and
                existing optimizer states are finite, but at least one
                participating gradient is non-finite. Guaranteed to leave all
                parameters and optimizer state untouched.
            FloatingPointError: When an existing parameter/state is non-finite
                or when post-write arithmetic/casting produces non-finite values.
        """
        validated_groups, bf16_cache, validated_state_tensors = self._validate_groups_and_capabilities()

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.no_grad():
            # Collect participating entries in deterministic (g_idx, p_idx) order and validate before any write.
            active_entries: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]] = []
            pre_state_tensors: list[torch.Tensor] = []
            pre_grad_tensors: list[torch.Tensor] = []

            for g_idx, (group, opts) in enumerate(zip(self.param_groups, validated_groups, strict=True)):
                use_muon = opts["use_muon"]
                amsgrad = opts["amsgrad"]
                for p_idx, p in enumerate(group["params"]):
                    g = p.grad
                    if g is None:
                        continue
                    p_path = f"param_groups[{g_idx}].params[{p_idx}]"
                    _validate_grad_tensor(g, p, path=p_path)
                    pre_state_tensors.append(p)
                    if closure is None:
                        pre_state_tensors.extend(validated_state_tensors.get(id(p), ()))
                    elif p in self.state:
                        pre_state_tensors.extend(
                            validate_hybrid_state_entry(
                                self.state[p], p, use_muon=use_muon, amsgrad=amsgrad, path=p_path
                            ).values()
                        )
                    pre_grad_tensors.append(g)
                    active_entries.append((opts, p, g))

            if not active_entries:
                return loss

            # Single fused finite check and combined 2-flag transfer per device before any write.
            state_flags = _non_finite_flag_by_device(pre_state_tensors)
            grad_flags = _non_finite_flag_by_device(pre_grad_tensors)
            has_bad_param_or_state = False
            has_bad_grad = False
            for dev in state_flags.keys() | grad_flags.keys():
                s_flag = state_flags.get(dev)
                g_flag = grad_flags.get(dev)
                if s_flag is not None and g_flag is not None:
                    with _disable_autocast(dev):
                        pair = torch.stack((s_flag, g_flag)).tolist()
                    has_bad_param_or_state |= bool(pair[0])
                    has_bad_grad |= bool(pair[1])
                elif s_flag is not None:
                    has_bad_param_or_state |= bool(s_flag.item())
                elif g_flag is not None:
                    has_bad_grad |= bool(g_flag.item())

            # Existing parameter/state corruption takes precedence over bad gradient rejection.
            if has_bad_param_or_state:
                raise FloatingPointError("Non-finite parameter or optimizer state detected before HybridMuon update.")
            if has_bad_grad:
                raise NonFiniteGradientError("Non-finite gradient detected before HybridMuon update.")

            # Separate parameters whose writable byte ranges overlap so aliased entries preserve sequential semantics.
            aliased_indices = _find_storage_aliased_indices(active_entries)
            muon_by_device: dict[torch.device, list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]]] = defaultdict(
                list
            )
            adamw_by_device: dict[torch.device, list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]]] = defaultdict(
                list
            )
            aliased_entries: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor]] = []
            for idx, (opts, p, g) in enumerate(active_entries):
                if idx in aliased_indices:
                    aliased_entries.append((opts, p, g))
                elif opts["use_muon"]:
                    muon_by_device[p.device].append((opts, p, g))
                else:
                    adamw_by_device[p.device].append((opts, p, g))

            # Execute batched updates per device with enclosing autocast disabled.
            post_tensors: list[torch.Tensor] = []
            post_scalar_norms: list[torch.Tensor] = []
            for dev in muon_by_device.keys() | adamw_by_device.keys():
                with _disable_autocast(dev):
                    muon_entries = muon_by_device.get(dev)
                    if muon_entries:
                        self._apply_muon_updates_on_device(
                            muon_entries,
                            bf16_cache=bf16_cache,
                            post_tensors=post_tensors,
                            post_scalar_norms=post_scalar_norms,
                        )
                    adamw_entries = adamw_by_device.get(dev)
                    if adamw_entries:
                        self._apply_adamw_updates_on_device(adamw_entries, post_tensors=post_tensors)

            # Execute storage-aliased parameters sequentially as 1-element batches in exact (g_idx, p_idx) order.
            for opts, p, g in aliased_entries:
                with _disable_autocast(p.device):
                    if opts["use_muon"]:
                        self._apply_muon_updates_on_device(
                            [(opts, p, g)],
                            bf16_cache=bf16_cache,
                            post_tensors=post_tensors,
                            post_scalar_norms=post_scalar_norms,
                        )
                    else:
                        self._apply_adamw_updates_on_device([(opts, p, g)], post_tensors=post_tensors)

            # Single fused post-write finite check per participating device.
            post_tensors.extend(post_scalar_norms)
            post_flags = _non_finite_flag_by_device(post_tensors)
            for flag in post_flags.values():
                if bool(flag.item()):
                    raise FloatingPointError(
                        "Non-finite parameter, direction, or optimizer state detected after HybridMuon update."
                    )

        return loss

    def _apply_validated_state_dict(
        self,
        state_dict: Mapping[str, Any],
        validated: tuple[dict[int, tuple[torch.Tensor, dict[str, Any]]], list[dict[str, Any]], Mapping[Any, Any]],
    ) -> None:
        id_to_param, new_groups, validated_entries = validated
        saved_state = state_dict["state"]
        new_state: defaultdict[torch.Tensor, dict[str, Any]] = defaultdict(dict)
        for pid, validated_tensors in validated_entries.items():
            if not validated_tensors:
                continue
            param, group = id_to_param[pid]
            work_dtype = _work_dtype_for(param)
            materialized: dict[str, Any] = {} if group["use_muon"] else {"step": saved_state[pid]["step"]}
            for key, raw_t in validated_tensors.items():
                materialized[key] = raw_t.detach().to(device=param.device, dtype=work_dtype, copy=True)
            new_state[param] = materialized

        self.param_groups = new_groups
        self.state = new_state

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Load validated state directly into working precision without low-precision round-trips.

        PyTorch 2.8's default ``Optimizer.load_state_dict`` casts floating-point
        state tensors to the parameter's dtype (which would downgrade promoted
        FP32 states for BF16/FP16 parameters). This override validates the
        payload up front and binds promoted tensors directly from the original
        validated copies into each parameter's working precision.
        """
        validated = validate_hybrid_checkpoint_state(
            self, state_dict, fresh_expected=False, check_live_roles=False, require_uniform_lr=False
        )
        self._apply_validated_state_dict(state_dict, validated)
