import copy
import functools
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from itertools import chain, zip_longest
from types import MappingProxyType
from typing import Any, Optional, Union

import torch
from torch.optim.swa_utils import AveragedModel

ACCUM_DTYPE_NAME_TO_TORCH = MappingProxyType({"float32": torch.float32, "float64": torch.float64})
_TORCH_TO_ACCUM_DTYPE_NAME = MappingProxyType({torch.float32: "float32", torch.float64: "float64"})
_SUPPORTED_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_LOSSLESS_FLOAT_CASTS = MappingProxyType(
    {
        torch.float16: (torch.float16, torch.float32, torch.float64),
        torch.bfloat16: (torch.bfloat16, torch.float32, torch.float64),
        torch.float32: (torch.float32, torch.float64),
        torch.float64: (torch.float64,),
    }
)
_ALLOWED_EMA_PARAM_KEYS = frozenset({"ema", "ema_decay", "auto_offload", "accum_dtype"})


@dataclass(frozen=True, slots=True)
class ResolvedEmaParams:
    """Validated EMA configuration resolved from optim.ema_params."""

    ema: bool
    ema_decay: float
    auto_offload: bool
    accum_dtype: Optional[torch.dtype]


@dataclass(slots=True)
class _PrecisionState:
    """Passive precision-mode accumulator state owned by qEMA."""

    dtype: torch.dtype
    device: torch.device
    accum: dict[str, torch.Tensor]
    alias_to_canonical: dict[str, str]
    buffer_names: frozenset[str]


def accum_dtype_to_name(dtype: Optional[torch.dtype]) -> Optional[str]:
    """Convert a supported EMA accumulation torch.dtype to its canonical string name."""
    if dtype is None:
        return None
    if type(dtype) is not torch.dtype or dtype not in _TORCH_TO_ACCUM_DTYPE_NAME:
        raise ValueError(f"accum_dtype must be None, torch.float32, or torch.float64, got {dtype!r}")
    return _TORCH_TO_ACCUM_DTYPE_NAME[dtype]


def _validate_decay(decay: Any, path: str = "EMA decay") -> float:
    if type(decay) not in (int, float) or not math.isfinite(decay) or not 0 < decay < 1:
        raise ValueError(f"{path} must be a finite number in (0, 1)")
    return float(decay)


def resolve_ema_params(
    raw_ema_params: Any,
    *,
    default_auto_offload: bool = False,
    path: str = "optim.ema_params",
) -> ResolvedEmaParams:
    """Validate and resolve optim.ema_params from None, Mapping, or dataclass."""
    if raw_ema_params is None:
        data: Mapping[str, Any] = {}
    elif isinstance(raw_ema_params, Mapping):
        data = raw_ema_params
    elif is_dataclass(raw_ema_params) and not isinstance(raw_ema_params, type):
        data = {f.name: getattr(raw_ema_params, f.name) for f in fields(raw_ema_params)}
    else:
        raise ValueError(f"{path} must be a mapping")

    for key in data:
        if key not in _ALLOWED_EMA_PARAM_KEYS:
            raise ValueError(f"{path}.{key} is unsupported")

    ema = data.get("ema", False)
    if not isinstance(ema, bool):
        raise ValueError(f"{path}.ema must be boolean")

    ema_decay = _validate_decay(data["ema_decay"] if "ema_decay" in data else 0.99, path=f"{path}.ema_decay")

    auto_offload = data.get("auto_offload", default_auto_offload)
    if not isinstance(auto_offload, bool):
        raise ValueError(f"{path}.auto_offload must be boolean")

    raw_accum = data.get("accum_dtype")
    if raw_accum is None:
        accum_dtype: Optional[torch.dtype] = None
    elif type(raw_accum) is str and raw_accum in ACCUM_DTYPE_NAME_TO_TORCH:
        accum_dtype = ACCUM_DTYPE_NAME_TO_TORCH[raw_accum]
    else:
        raise ValueError(f"{path}.accum_dtype must be None, 'float32', or 'float64', got {raw_accum!r}")

    return ResolvedEmaParams(ema, ema_decay, auto_offload, accum_dtype)


def _avg_fn(avg_params, model_params, num_averaged, decay):
    """Efficient EMA update using linear interpolation."""
    return avg_params.lerp_(model_params.detach(), 1 - decay)


def _validate_order(collection, source, shadow):
    for expected, actual in zip_longest((name for name, _ in source), (name for name, _ in shadow)):
        if expected != actual:
            raise ValueError(f"qEMA {collection} order mismatch: source {expected!r}, shadow {actual!r}")


def _resolve_device(model: torch.nn.Module, device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is not None:
        resolved = torch.device(device)
    else:
        first_tensor = next(chain(model.parameters(), model.buffers()), None)
        resolved = first_tensor.device if first_tensor is not None else torch.device("cpu")
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def _validate_precision_tensor(tensor: torch.Tensor, kind: str, name: str) -> None:
    if tensor.is_meta:
        raise ValueError(f"qEMA precision mode does not support meta {kind} {name!r}")
    if tensor.is_quantized:
        raise ValueError(f"qEMA precision mode does not support quantized {kind} {name!r}")
    if tensor.is_sparse or tensor.layout != torch.strided:
        raise ValueError(f"qEMA precision mode requires strided {kind} {name!r}, got {tensor.layout}")


def _validate_precision_param(tensor: torch.Tensor, name: str, accum_dtype: torch.dtype) -> None:
    _validate_precision_tensor(tensor, "parameter", name)
    if tensor.dtype not in _SUPPORTED_FLOAT_DTYPES:
        raise ValueError(f"qEMA precision mode only supports real float parameters; {name!r} is {tensor.dtype}")
    if accum_dtype not in _LOSSLESS_FLOAT_CASTS[tensor.dtype]:
        raise ValueError(f"qEMA accum_dtype={accum_dtype} would narrow parameter {name!r} ({tensor.dtype})")


def _group_param_aliases(module: torch.nn.Module) -> tuple[dict[str, torch.nn.Parameter], dict[str, str]]:
    params: dict[str, torch.nn.Parameter] = {}
    alias_to_canonical: dict[str, str] = {}
    id_to_canonical: dict[int, str] = {}
    for name, param in module.named_parameters(remove_duplicate=False):
        params[name] = param
        alias_to_canonical[name] = id_to_canonical.setdefault(id(param), name)
    return params, alias_to_canonical


def _inspect_topology(module: torch.nn.Module, accum_dtype: torch.dtype):
    params, alias_to_canonical = _group_param_aliases(module)
    param_specs: dict[str, tuple[torch.Size, torch.dtype]] = {}
    buffer_specs: dict[str, tuple[torch.Size, torch.dtype]] = {}
    storage_owners: dict[tuple[torch.device, int, int], str] = {}

    for name, param in params.items():
        _validate_precision_param(param, name, accum_dtype)
        if alias_to_canonical[name] != name:
            continue
        param_specs[name] = (param.shape, param.dtype)
        if param.numel() > 0:
            st = param.untyped_storage()
            key = (param.device, st.data_ptr(), st.nbytes())
            if key in storage_owners:
                raise ValueError(f"qEMA rejects distinct parameters sharing storage: {storage_owners[key]!r}, {name!r}")
            storage_owners[key] = name

    for name, buf in module.named_buffers(remove_duplicate=False):
        _validate_precision_tensor(buf, "buffer", name)
        buffer_specs[name] = (buf.shape, buf.dtype)
        if buf.numel() > 0:
            if any(sz > 1 and st == 0 for sz, st in zip(buf.shape, buf.stride())):
                raise ValueError(f"qEMA precision mode does not support expanded buffer {name!r}")
            st = buf.untyped_storage()
            key = (buf.device, st.data_ptr(), st.nbytes())
            if key in storage_owners:
                raise ValueError(f"qEMA rejects buffer {name!r} sharing storage with parameter {storage_owners[key]!r}")

    return alias_to_canonical, param_specs, buffer_specs


def _update_precision(ema: "qEMA", model: torch.nn.Module) -> None:
    state = ema._precision
    assert state is not None

    src_params, src_alias_to_canonical = _group_param_aliases(model)
    if src_alias_to_canonical != state.alias_to_canonical:
        raise ValueError("qEMA source model parameter structure or weight tying does not match initialized topology")

    src_buffers = dict(model.named_buffers(remove_duplicate=False))
    if src_buffers.keys() != state.buffer_names:
        raise ValueError("qEMA source model buffer names do not match initialized topology")

    eval_params = dict(ema.module.named_parameters(remove_duplicate=False))
    eval_buffers = dict(ema.module.named_buffers(remove_duplicate=False))
    for canonical, acc in state.accum.items():
        p_model = src_params[canonical]
        _validate_precision_param(p_model, canonical, state.dtype)
        if p_model.shape != acc.shape:
            raise ValueError(
                f"qEMA parameter {canonical!r} shape mismatch: expected {tuple(acc.shape)}, got {tuple(p_model.shape)}"
            )

    for name in state.buffer_names:
        b_model, b_eval = src_buffers[name], eval_buffers[name]
        _validate_precision_tensor(b_model, "buffer", name)
        if b_model.shape != b_eval.shape:
            raise ValueError(
                f"qEMA buffer {name!r} shape mismatch: expected {tuple(b_eval.shape)}, got {tuple(b_model.shape)}"
            )

    is_first = ema.n_averaged.item() == 0
    for canonical, acc in state.accum.items():
        p_model, p_eval = src_params[canonical], eval_params[canonical]
        promoted = p_model.detach().to(device=state.device).to(dtype=state.dtype)
        if is_first:
            acc.copy_(promoted)
        else:
            ema.avg_fn(acc, promoted, ema.n_averaged)
        p_eval.detach().copy_(acc)

    for name in state.buffer_names:
        eval_buffers[name].detach().copy_(src_buffers[name].detach())

    ema.n_averaged += 1


def _tensors_exact_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    a_cpu, b_cpu = a.detach().cpu(), b.detach().cpu()
    if a_cpu.dtype != b_cpu.dtype or a_cpu.shape != b_cpu.shape:
        return False
    if torch.equal(a_cpu, b_cpu):
        return True
    a_nan, b_nan = torch.isnan(a_cpu), torch.isnan(b_cpu)
    return bool(torch.equal(a_nan, b_nan) and torch.equal(a_cpu[~a_nan], b_cpu[~b_nan]))


def _validate_saved_tensor(saved: Any, target: torch.Tensor, kind: str, key: str) -> None:
    if not isinstance(saved, torch.Tensor) or saved.is_meta:
        raise ValueError(f"Invalid EMA {kind} {key!r}: expected a non-meta torch.Tensor")
    if saved.shape != target.shape:
        raise ValueError(f"EMA {kind} {key!r} shape mismatch: expected {tuple(target.shape)}, got {tuple(saved.shape)}")
    if saved.layout != target.layout or saved.is_quantized != target.is_quantized:
        raise ValueError(
            f"EMA {kind} {key!r} layout/quantization mismatch: expected {target.layout}, got {saved.layout}"
        )


def _validate_ema_keys(ema: "qEMA", state_dict: Any, prefix: str, *, require_complete: bool = True) -> dict[str, Any]:
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"EMA state_dict must be a mapping, got {type(state_dict).__name__}")
    non_str_keys = [k for k in state_dict if not isinstance(k, str)]
    if non_str_keys:
        raise ValueError(f"EMA state_dict keys must be strings, got {non_str_keys!r}")
    expected_module_sd = ema.module.state_dict()
    if require_complete:
        expected_keys = {f"{prefix}n_averaged"} | {f"{prefix}module.{k}" for k in expected_module_sd}
        present = {k for k in state_dict if k.startswith(prefix)}
        missing, unexpected = sorted(expected_keys - present), sorted(present - expected_keys)
        if missing or unexpected:
            detail = "; ".join(
                p for p in (missing and f"missing keys {missing}", unexpected and f"unexpected keys {unexpected}") if p
            )
            raise ValueError(f"Invalid EMA state_dict: {detail}")
        if ema._precision is not None:
            for name, _ in ema.module.named_parameters(remove_duplicate=False):
                key = f"{prefix}module.{name}"
                if key not in state_dict:
                    raise ValueError(f"qEMA requires canonical state_dict key {key!r}")
    return expected_module_sd


def validate_ema_state_dict(
    ema: "qEMA",
    state_dict: Any,
    *,
    prefix: str = "",
    require_complete: bool = True,
    assign: bool = False,
) -> None:
    """Validate an EMA state_dict before mutation for both hooks and checkpoint preflight."""
    state = ema._precision
    if assign and state is not None:
        raise ValueError("qEMA precision mode does not support assign=True in load_state_dict")
    expected_module_sd = _validate_ema_keys(
        ema, state_dict, prefix, require_complete=require_complete or state is not None
    )

    n_key = f"{prefix}n_averaged"
    if n_key in state_dict:
        n_val = state_dict[n_key]
        if (
            not isinstance(n_val, torch.Tensor)
            or n_val.is_meta
            or n_val.layout != torch.strided
            or n_val.ndim != 0
            or n_val.dtype != torch.long
            or n_val.item() < 0
        ):
            raise ValueError(f"Invalid EMA {n_key!r}: expected non-meta scalar torch.long tensor >= 0")

    module_params = dict(ema.module.named_parameters(remove_duplicate=False))
    for name, target_param in module_params.items():
        key = f"{prefix}module.{name}"
        if key not in state_dict:
            continue
        saved = state_dict[key]
        _validate_saved_tensor(saved, target_param, "parameter", key)
        target_dtype = state.dtype if state is not None else target_param.dtype
        is_lossless = (state is None and saved.dtype == target_dtype) or (
            saved.dtype in _SUPPORTED_FLOAT_DTYPES and target_dtype in _LOSSLESS_FLOAT_CASTS[saved.dtype]
        )
        if not is_lossless:
            raise ValueError(
                f"Cannot losslessly load EMA parameter {key!r} from {saved.dtype} into {target_dtype}; "
                "set matching accum_dtype or use a compatible EMA precision"
            )

    if state is not None:
        for alias, canonical in state.alias_to_canonical.items():
            if alias != canonical and not _tensors_exact_equal(
                state_dict[f"{prefix}module.{alias}"], state_dict[f"{prefix}module.{canonical}"]
            ):
                raise ValueError(f"EMA tied aliases {canonical!r} and {alias!r} disagree in dtype or value")

    for name, target_buf in ema.module.named_buffers(remove_duplicate=False):
        key = f"{prefix}module.{name}"
        if name not in expected_module_sd or key not in state_dict:
            continue
        _validate_saved_tensor(state_dict[key], target_buf, "buffer", key)


def _ema_state_dict_post_hook(module, state_dict, prefix, local_metadata) -> None:
    state = module._precision
    if state is None:
        return
    for alias, canonical in state.alias_to_canonical.items():
        key = f"{prefix}module.{alias}"
        if key not in state_dict:
            raise ValueError(f"qEMA precision mode requires canonical state_dict key {key!r}")
        state_dict[key] = state.accum[canonical].detach()


def _ema_load_state_dict_pre_hook(
    module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
) -> None:
    assign = (
        bool(local_metadata.get("assign_to_params_buffers", False)) if isinstance(local_metadata, Mapping) else False
    )
    state = module._precision
    validate_ema_state_dict(module, state_dict, prefix=prefix, require_complete=state is not None, assign=assign)
    if state is not None:
        for canonical, acc in state.accum.items():
            acc.copy_(state_dict[f"{prefix}module.{canonical}"].detach().to(device=state.device, dtype=state.dtype))


class qEMA(AveragedModel):
    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.99,
        device: Optional[Union[str, torch.device]] = None,
        use_buffers: bool = False,
        *,
        accum_dtype: Optional[torch.dtype] = None,
    ):
        super(AveragedModel, self).__init__()  # Call nn.Module.__init__
        accum_dtype_to_name(accum_dtype)
        if use_buffers and accum_dtype is not None:
            raise ValueError("qEMA does not support use_buffers=True when accum_dtype is set")

        # Store reference model outside nn.Module registration to avoid duplicate parameters.
        self._cache_dict = {"reference_model": model}
        self._precision: Optional[_PrecisionState] = None
        self.device = _resolve_device(model, device)

        source_topology = _inspect_topology(model, accum_dtype) if accum_dtype is not None else None
        self.module = self._create_safe_model_copy(model).to(self.device)
        if accum_dtype is not None:
            shadow_topology = _inspect_topology(self.module, accum_dtype)
            if shadow_topology != source_topology:
                raise ValueError("qEMA clone topology does not match source model topology")
            alias_to_canonical, param_specs, buffer_specs = shadow_topology
            shadow_params = dict(self.module.named_parameters(remove_duplicate=False))
            accum: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for canonical in param_specs:
                    p_eval = shadow_params[canonical]
                    acc = p_eval.detach().to(device=self.device, dtype=accum_dtype, copy=True)
                    accum[canonical] = acc
                    p_eval.detach().copy_(acc)
            self._precision = _PrecisionState(
                accum_dtype, self.device, accum, alias_to_canonical, frozenset(buffer_specs)
            )
            self.register_state_dict_post_hook(_ema_state_dict_post_hook)
        else:
            # AveragedModel updates tensors by position, even though state loading matches by name.
            _validate_order("parameters", model.named_parameters(), self.module.named_parameters())
            _validate_order("buffers", model.named_buffers(), self.module.named_buffers())

        self.register_load_state_dict_pre_hook(_ema_load_state_dict_pre_hook)
        self.register_buffer("n_averaged", torch.tensor(0, dtype=torch.long, device=self.device))
        self.avg_fn = functools.partial(_avg_fn, decay=decay)
        self.multi_avg_fn = None
        self.use_buffers = use_buffers

        print(f"[qEMA] initialized with decay: {decay} on device: {self.device}")

    @property
    def accum_dtype(self) -> Optional[torch.dtype]:
        """Accumulation dtype when precision mode is enabled, otherwise None."""
        return None if self._precision is None else self._precision.dtype

    @property
    def decay(self) -> Optional[float]:
        """Current EMA decay coefficient when using the standard decay avg_fn."""
        keywords = getattr(self.avg_fn, "keywords", None)
        if isinstance(keywords, Mapping) and "decay" in keywords:
            return float(keywords["decay"])
        return None

    def set_decay(self, decay: float) -> None:
        """Change the averaging coefficient for subsequent updates."""
        self.avg_fn = functools.partial(_avg_fn, decay=_validate_decay(decay))

    @torch.no_grad()
    def update_parameters(self, model: torch.nn.Module) -> None:
        """Update EMA parameters from model."""
        if self._precision is None:
            return super().update_parameters(model)
        _update_precision(self, model)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load EMA state with pre-mutation validation."""
        if assign and self._precision is not None:
            raise ValueError("qEMA precision mode does not support assign=True in load_state_dict")
        if self._precision is None and strict:
            _validate_ema_keys(self, state_dict, "")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _reject_precision_conversion(self, op_name: str) -> None:
        if self._precision is not None:
            raise ValueError(f"qEMA.{op_name}() is unsupported when accum_dtype={self._precision.dtype}")

    def half(self):
        self._reject_precision_conversion("half")
        return super().half()

    def float(self):
        self._reject_precision_conversion("float")
        return super().float()

    def double(self):
        self._reject_precision_conversion("double")
        return super().double()

    def bfloat16(self):
        self._reject_precision_conversion("bfloat16")
        return super().bfloat16()

    def type(self, dst_type):
        self._reject_precision_conversion("type")
        return super().type(dst_type)

    def to_empty(self, *, device, recurse: bool = True):
        self._reject_precision_conversion("to_empty")
        return super().to_empty(device=device, recurse=recurse)

    def to(self, *args, **kwargs):
        if self._precision is not None:
            device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
            if dtype is not None:
                raise ValueError(f"qEMA.to(dtype={dtype}) is unsupported when accum_dtype={self._precision.dtype}")
            if device is not None and device.type == "meta":
                raise ValueError("qEMA.to('meta') is unsupported when accum_dtype is set")
        return super().to(*args, **kwargs)

    def _create_safe_model_copy(self, model):
        clone_structure = getattr(model, "clone_structure", None)
        if callable(clone_structure):
            path = "clone_structure()"
            shadow = clone_structure()
        elif callable(get_init_args := getattr(model, "get_init_args", None)):  # QQTOOLS-COMPAT-0042
            path = "get_init_args()"
            warnings.warn(
                "qEMA support for get_init_args() will be removed in 1.6.0. Migrate to clone_structure().",
                FutureWarning,
                stacklevel=3,
            )
            shadow = type(model)(**get_init_args())
        else:
            path = "copy.deepcopy"
            try:
                shadow = copy.deepcopy(model)
            except Exception as exc:
                raise RuntimeError(
                    f"qEMA failed to deepcopy {type(model).__name__}. Please implement clone_structure()."
                ) from exc

        if not isinstance(shadow, torch.nn.Module):
            raise TypeError(f"qEMA {path} must produce a torch.nn.Module, got {type(shadow).__name__}")
        if shadow is model:
            raise ValueError(f"qEMA {path} must produce a fresh module, got the source model")
        if path != "copy.deepcopy":
            shadow.load_state_dict(model.state_dict(), strict=True)
        return shadow

    def forward(self, *args, **kwargs):
        """Forward pass."""
        return self.module(*args, **kwargs)

    def update(self):
        """Update EMA parameters using the reference model."""
        with torch.no_grad():
            self.update_parameters(self._cache_dict["reference_model"])
