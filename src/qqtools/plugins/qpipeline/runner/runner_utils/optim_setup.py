"""Runner-side optimization composition and distributed startup agreement."""

import copy
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import torch
import torch.distributed as dist
from torch import nn

from qqtools.torch.optim import HybridMuon
from qqtools.torch.optim.hybrid_muon import HYBRID_MUON_KIND, HYBRID_MUON_REQUIRED_OPTION_KEYS, _resolve_ns_dtype

from ...entry_utils.no_decay import (
    HybridPartition,
    compute_optimizer_param_group_names_hash,
    partition_hybrid_params,
    unwrap_logical_model,
)
from ...entry_utils.optimizer import normalize_hybrid_muon_params, prepare_optimizer
from ...entry_utils.phased_optim import OptimPhaseController, OptimPhasePlan, ParamGroupLayout, _compile_optim_phases
from ...entry_utils.qema import accum_dtype_to_name, normalize_concrete_device, qEMA, resolve_ema_params
from ...entry_utils.scheduler import (
    SCHEDULER_STEP_ON_VALID_END,
    NullOptimizer,
    _normalize_warmup_count,
    get_lambda_lr_expr,
    is_disabled_scheduler_name,
    prepare_scheduler,
    qWarmupScheduler,
)
from ...qlogger import qLogger
from ...task.qtask import qTaskBase
from ...types import OptimPhaseInfo
from ..contracts import TaskValidationContext, normalize_comparable
from .epoch_suffix import compute_steps_per_epoch, is_epoch_suffix, standardize_epoch_suffixes
from .types import RunConfig, RunMode, RunningState


class OptimUpdates(Protocol):
    @property
    def optimizer(self) -> torch.optim.Optimizer: ...
    def zero_grad(self) -> None: ...
    def step(self) -> Any: ...
    def current_lr(self) -> float: ...

    after_update: Callable[[], None] | None


def _check_uniform_hybrid_lr(optimizer: HybridMuon) -> None:
    """Enforce the single shared master LR invariant across standard-mode HybridMuon groups."""
    groups = optimizer.param_groups
    if not groups:
        raise ValueError("HybridMuon contains no param_groups.")
    lrs: list[float] = []
    for idx, group in enumerate(groups):
        if "lr" not in group:
            raise ValueError(f"param_groups[{idx}] is missing required HybridMuon option 'lr'.")
        raw_lr = group["lr"]
        if isinstance(raw_lr, bool) or not isinstance(raw_lr, (int, float)) or not math.isfinite(float(raw_lr)):
            raise ValueError(f"param_groups[{idx}].lr must be a finite number, got {raw_lr!r}.")
        lrs.append(float(raw_lr))
    master_lr = lrs[0]
    for idx, lr in enumerate(lrs[1:], start=1):
        if not math.isclose(lr, master_lr, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(
                f"Standard HybridMuon requires a single shared master lr across param_groups "
                f"(param_groups[0].lr={master_lr!r}, param_groups[{idx}].lr={lr!r})."
            )


def _resolve_ns_dtypes_for_partition(partition: HybridPartition, ns_dtype: str) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(str(_resolve_ns_dtype(p, ns_dtype)) for p in params) if (use_muon or ns_dtype == "bfloat16") else ()
        for params, use_muon in zip(partition.groups, partition.group_use_muon, strict=True)
    )


@dataclass(frozen=True, slots=True)
class StandardHybridExpectation:
    """Immutable construction-time contract for a standard-mode HybridMuon optimizer."""

    group_params: tuple[tuple[torch.Tensor, ...], ...]
    group_options: tuple[Mapping[str, Any], ...]
    initial_lrs: tuple[float, ...]
    param_group_names_hash: str | None

    @classmethod
    def from_optimizer(
        cls,
        optimizer: HybridMuon,
        *,
        model: nn.Module | None = None,
    ) -> "StandardHybridExpectation":
        group_params: list[tuple[torch.Tensor, ...]] = []
        group_options: list[Mapping[str, Any]] = []
        initial_lrs: list[float] = []
        for idx, group in enumerate(optimizer.param_groups):
            opts = normalize_hybrid_muon_params(
                {k: group[k] for k in HYBRID_MUON_REQUIRED_OPTION_KEYS if k in group},
                path=f"live.param_groups[{idx}]",
                require_min_root_lr=False,
            )
            non_lr_opts = MappingProxyType({k: v for k, v in opts.items() if k != "lr"})
            group_params.append(tuple(group["params"]))
            group_options.append(non_lr_opts)
            raw_initial = group["initial_lr"] if "initial_lr" in group else opts["lr"]
            if (
                isinstance(raw_initial, bool)
                or not isinstance(raw_initial, (int, float))
                or not math.isfinite(float(raw_initial))
                or float(raw_initial) < 0.0
            ):
                raise ValueError(f"live.param_groups[{idx}].initial_lr must be a finite non-negative number.")
            initial_lrs.append(float(raw_initial))
        names_hash = compute_optimizer_param_group_names_hash(model, optimizer) if model is not None else None
        return cls(
            group_params=tuple(group_params),
            group_options=tuple(group_options),
            initial_lrs=tuple(initial_lrs),
            param_group_names_hash=names_hash,
        )


class StandardOptimRuntime:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: qWarmupScheduler | None,
        *,
        hybrid_expectation: StandardHybridExpectation | None = None,
        model: nn.Module | None = None,
    ) -> None:
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.zero_grad = optimizer.zero_grad
        self.after_update = scheduler.step_after_optimizer_update if scheduler is not None else None
        if isinstance(optimizer, HybridMuon):
            _check_uniform_hybrid_lr(optimizer)
            self.hybrid_expectation: StandardHybridExpectation | None = (
                hybrid_expectation
                if hybrid_expectation is not None
                else StandardHybridExpectation.from_optimizer(optimizer, model=model)
            )
            self.step = self._step_hybrid
        else:
            self.hybrid_expectation = None
            self.step = optimizer.step

    def _step_hybrid(self) -> Any:
        assert isinstance(self.optimizer, HybridMuon)
        _check_uniform_hybrid_lr(self.optimizer)
        return self.optimizer.step()

    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def _is_legacy_null_scheduler(scheduler: Any) -> bool:
    return (
        isinstance(scheduler, qWarmupScheduler)
        and isinstance(scheduler.optimizer, NullOptimizer)
        and scheduler.main_scheduler is None
        and scheduler.warmup_scheduler is None
        and scheduler.warmup_steps <= 0
    )


def _validate_scheduler_optimizer_binding(scheduler: Any, optimizer: torch.optim.Optimizer, label: str) -> None:
    if getattr(scheduler, "optimizer", None) is not optimizer:
        raise ValueError(f"{label} must be bound to the provided optimizer.")
    if isinstance(scheduler, qWarmupScheduler):
        if scheduler.warmup_scheduler is not None:
            _validate_scheduler_optimizer_binding(scheduler.warmup_scheduler, optimizer, f"{label}.warmup_scheduler")
        if scheduler.main_scheduler is not None:
            _validate_scheduler_optimizer_binding(scheduler.main_scheduler, optimizer, f"{label}.main_scheduler")
    children = getattr(scheduler, "_schedulers", None)
    if isinstance(children, (list, tuple)):
        for idx, child in enumerate(children):
            _validate_scheduler_optimizer_binding(child, optimizer, f"{label}._schedulers[{idx}]")


def _freeze_primitive_state(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return normalize_comparable(value)
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _freeze_primitive_state(item))
            for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
            if not callable(item)
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_primitive_state(item) for item in value if not callable(item))
    return type(value).__name__


def build_standard_optimizer_descriptor(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[Any, ...]:
    """Build a DDP agreement descriptor for a live standard-mode optimizer."""
    if not isinstance(optimizer, HybridMuon):
        return (type(optimizer).__name__,)
    logical_model = unwrap_logical_model(model)
    id_to_name = {id(p): name for name, p in logical_model.named_parameters()}
    groups_desc: list[tuple[Any, ...]] = []
    for group in optimizer.param_groups:
        names = tuple(id_to_name.get(id(p)) for p in group["params"])
        resolved_ns = (
            tuple(str(_resolve_ns_dtype(p, group["ns_dtype"])) for p in group["params"]) if group["use_muon"] else ()
        )
        groups_desc.append(
            (
                names,
                group["use_muon"],
                group["decay_exempt"],
                normalize_comparable(float(group["lr"])),
                normalize_comparable(float(group["weight_decay"])),
                normalize_comparable(float(group["momentum"])),
                group["nesterov"],
                group["ns_steps"],
                group["ns_dtype"],
                tuple(normalize_comparable(float(b)) for b in group["betas"]),
                normalize_comparable(float(group["eps"])),
                group["amsgrad"],
                normalize_comparable(float(group["adamw_lr_scale"])),
                resolved_ns,
            )
        )
    return (HYBRID_MUON_KIND, tuple(groups_desc))


def build_standard_restore_scheduler_descriptor(scheduler: qWarmupScheduler | None) -> tuple[Any, ...]:
    return (
        scheduler is not None,
        None if scheduler is None or scheduler.main_scheduler is None else type(scheduler.main_scheduler).__name__,
        None if scheduler is None else scheduler.warmup_steps,
        None if scheduler is None else scheduler.current_step,
        None if scheduler is None or scheduler.warmup_scheduler is None else scheduler.warmup_scheduler.last_epoch,
        None
        if scheduler is None or scheduler.main_scheduler is None
        else getattr(scheduler.main_scheduler, "last_epoch", None),
        None if scheduler is None else scheduler.step_on,
        None if scheduler is None else float(scheduler.warmup_factor),
        None
        if scheduler is None or scheduler.main_scheduler is None
        else _freeze_primitive_state(scheduler.main_scheduler.state_dict()),
        None if scheduler is None or scheduler.main_scheduler is None else get_lambda_lr_expr(scheduler.main_scheduler),
        None if scheduler is None else tuple(normalize_comparable(float(lr)) for lr in scheduler.get_lr()),
    )


def validate_checkpoint_restore(ckp_file: str | Path | None, save_dir: str | Path | None, resume_mode: str) -> None:
    if ckp_file is None:
        if resume_mode == "fork":
            raise FileNotFoundError("Fork requires an existing ckp_file: None")
        return
    is_valid_file = isinstance(ckp_file, (str, Path)) and bool(str(ckp_file)) and Path(ckp_file).is_file()
    if not is_valid_file:
        if resume_mode == "fork":
            raise FileNotFoundError(f"Fork requires an existing ckp_file: {ckp_file}")
        raise FileNotFoundError(f"Checkpoint file not found: {ckp_file!r}")
    if resume_mode == "fork":
        if not save_dir or not isinstance(save_dir, (str, Path)):
            raise ValueError("Fork requires a valid save_dir")
        if Path(ckp_file).resolve().parent == Path(save_dir).resolve():
            raise ValueError("Fork requires a different save directory from the parent checkpoint")


def leftover_root_warning(optim: Mapping[str, Any]) -> str | None:
    warmup = optim.get("warmup_params") or {}
    if optim.get("scheduler_params") or warmup.get("warmup_steps") or warmup.get("warmup_epochs"):
        return "Phased optimization ignores root optim.scheduler_params and optim.warmup_params."
    return None


def _validate_and_classify_ema_placement(
    ema_model: qEMA | None,
    *,
    train_device: torch.device | str,
    resolved_device: str,
    auto_offload: bool,
    distributed: bool,
) -> tuple[str, str | None] | None:
    if resolved_device == "model" and auto_offload:
        raise ValueError(
            "optim.ema_params.device='model' cannot be combined with auto_offload=True; "
            "set auto_offload=False when keeping EMA on the model device, or use device='cpu'."
        )
    if ema_model is None or not isinstance(ema_model, nn.Module):
        return None

    target_device = normalize_concrete_device(train_device)
    proj = getattr(ema_model, "module", ema_model)
    param_devices = {p.device for p in proj.parameters()} if isinstance(proj, nn.Module) else set()
    buffer_devices = {b.device for b in proj.buffers()} if isinstance(proj, nn.Module) else set()
    proj_devices = param_devices | buffer_devices
    precision_state = getattr(ema_model, "_precision", None)
    accum_device = None if precision_state is None else precision_state.device
    n_averaged = getattr(ema_model, "n_averaged", None)
    counter_device = n_averaged.device if isinstance(n_averaged, torch.Tensor) else None

    if distributed:
        checked_devices: list[tuple[str, torch.device]] = [("EMA module tensor", d) for d in proj_devices]
        if accum_device is not None:
            checked_devices.append(("EMA accumulator", accum_device))
        if counter_device is not None:
            checked_devices.append(("EMA n_averaged buffer", counter_device))
        for label, dev in checked_devices:
            if dev.type == "cuda" and dev != target_device:
                raise ValueError(
                    f"Distributed training requires local CUDA EMA placement: "
                    f"{label} is on {dev}, expected {target_device} or cpu."
                )

    if auto_offload and proj_devices and proj_devices != {torch.device("cpu")}:
        raise ValueError(
            f"Cannot use auto_offload=True with non-CPU EMA weights ({sorted(str(d) for d in proj_devices)}). "
            "Use auto_offload=False or place EMA on CPU."
        )

    cpu_device = torch.device("cpu")

    def _logical_device(dev: torch.device) -> str:
        if dev.type == "cpu":
            return "cpu"
        if dev == target_device:
            return "model"
        return str(dev)

    if not proj_devices:
        proj_placement = "empty"
    elif proj_devices == {cpu_device}:
        proj_placement = "cpu"
    elif proj_devices == {target_device}:
        proj_placement = "model"
    elif param_devices == {target_device} and buffer_devices <= {target_device, cpu_device}:
        proj_placement = "model_host_buffers"
    elif len(proj_devices) == 1:
        proj_placement = _logical_device(next(iter(proj_devices)))
    else:
        if distributed:
            raise ValueError(
                f"Distributed training does not support mixed-device EMA module placement "
                f"({sorted(str(d) for d in proj_devices)})."
            )
        proj_placement = "mixed"

    has_accum = precision_state is not None and bool(precision_state.accum)
    accum_placement = None if not has_accum else _logical_device(accum_device)

    if resolved_device == "model":
        valid_proj = ("empty", "cpu") if target_device.type == "cpu" else ("empty", "model", "model_host_buffers")
        valid_accum = (None, "cpu") if target_device.type == "cpu" else (None, "model")
        if proj_placement not in valid_proj or accum_placement not in valid_accum:
            detail = f"EMA module tensors on {sorted(str(d) for d in proj_devices)}"
            if accum_device is not None:
                detail += f", accumulator on {accum_device}"
            raise ValueError(
                f"Configured optim.ema_params.device='model' requires EMA on {target_device}, got {detail}."
            )

    return (proj_placement, accum_placement)


@dataclass
class OptimSetup:
    args: Any
    optimizer: torch.optim.Optimizer | None = None
    scheduler: qWarmupScheduler | torch.optim.lr_scheduler.LRScheduler | None = None
    resolved_args: Any = None
    plan: OptimPhasePlan | None = None
    groups: ParamGroupLayout | None = None
    restore_requested: bool = False
    restore_effective: bool = False
    scheduler_target: str = "val_metric"
    _legacy_warmup: tuple[int, int] | None = None
    _standard_hybrid_partition: HybridPartition | None = None

    @property
    def phased(self) -> bool:
        optim = _field(self.args, "optim")
        scheduler = _field(optim, "scheduler")
        return _field(optim, "phases") is not None or (isinstance(scheduler, str) and "->" in scheduler)

    def resolve_intervals(
        self,
        task: qTaskBase,
        run_mode: RunMode | str,
        eval_interval: int | str | None,
        save_interval: int | str | None,
        accum_grad: int | None,
    ) -> tuple[int | None, int | None, list[str]]:
        optim = _field(self.args, "optim")
        scheduler = _field(optim, "scheduler")
        self._legacy_warmup = None
        if _field(optim, "phases") is not None and isinstance(scheduler, str) and "->" in scheduler:
            raise ValueError("Combining optim.scheduler with -> and optim.phases is unsupported")
        if self.phased:
            if self.optimizer is not None or self.scheduler is not None:
                raise ValueError("Phased optimization cannot use a pre-built optimizer or scheduler")
        else:
            if self.scheduler is not None:
                if self.optimizer is None:
                    raise ValueError(
                        "Cannot pass scheduler without optimizer. A scheduler must be bound to the optimizer it was created with."
                    )
                if not _is_legacy_null_scheduler(self.scheduler):
                    _validate_scheduler_optimizer_binding(self.scheduler, self.optimizer, "Injected scheduler")
            if self.scheduler is None and not is_disabled_scheduler_name(scheduler) and not isinstance(scheduler, str):
                raise ValueError(f"Unsupported scheduler: {scheduler!r}.")
            self.resolved_args = copy.deepcopy(self.args)
            self.scheduler_target = _field(_field(optim, "scheduler_params"), "target") or "val_metric"
        resolved_eval, resolved_save, logs = standardize_epoch_suffixes(
            args=self.resolved_args,
            task=task,
            run_mode=run_mode,
            eval_interval=eval_interval,
            save_interval=save_interval,
            accum_grad=accum_grad,
            distributed=False,
        )
        if not self.phased and self.scheduler is None and not is_disabled_scheduler_name(scheduler):
            warmup_params = _field(_field(self.resolved_args, "optim"), "warmup_params")
            if warmup_params is not None:
                raw_steps = _field(warmup_params, "warmup_steps")
                raw_epochs = _field(warmup_params, "warmup_epochs")
                if isinstance(raw_steps, str):
                    if is_epoch_suffix(raw_steps):
                        raise ValueError(
                            f"warmup_params.warmup_steps={raw_steps!r} could not be resolved because "
                            "len(task.train_loader) is unavailable or non-positive."
                        )
                    raise ValueError(
                        f"Invalid warmup_params.warmup_steps={raw_steps!r}. Expected a non-negative integer "
                        "or positive lowercase epoch-suffix string such as '2epoch'."
                    )
                steps_val = _normalize_warmup_count(0 if raw_steps is None else raw_steps, "warmup_steps")
                epochs_val = _normalize_warmup_count(0 if raw_epochs is None else raw_epochs, "warmup_epochs")
                if steps_val <= 0 and epochs_val > 0:
                    try:
                        train_loader_length = len(task.train_loader)
                    except (AttributeError, TypeError):
                        train_loader_length = None
                    if (
                        isinstance(train_loader_length, bool)
                        or not isinstance(train_loader_length, int)
                        or train_loader_length <= 0
                    ):
                        raise ValueError("warmup_epochs requires len(task.train_loader) to be a positive integer.")
                    steps_per_epoch = compute_steps_per_epoch(train_loader_length, accum_grad)
                    self._legacy_warmup = (steps_per_epoch, epochs_val * steps_per_epoch)
        return resolved_eval, resolved_save, logs

    def commit_suffixes(self) -> None:
        if self.resolved_args is None:
            return
        original = _field(self.args, "optim")
        resolved = _field(self.resolved_args, "optim")
        fields = {"scheduler_params": ("T_max", "step_size", "T_0", "milestones"), "warmup_params": ("warmup_steps",)}
        for section, keys in fields.items():
            target, source = _field(original, section), _field(resolved, section)
            if source is None:
                continue
            for key in keys:
                before, after = _field(target, key), _field(source, key)
                if isinstance(before, (str, list, tuple)) and before != after:
                    if isinstance(target, dict):
                        target[key] = after
                    else:
                        setattr(target, key, after)
        self.resolved_args = None

    def startup_descriptor(
        self,
        *,
        config: RunConfig,
        task: qTaskBase,
        model: nn.Module,
        restore_path: str | None,
        save_interval: int,
        completion_save: bool,
        uses_epoch_suffix: bool,
        inferred_steps: bool,
        resume_mode: str = "resume",
        early_stop_enabled: bool = True,
        ema_model: qEMA | None = None,
        auto_offload: bool = False,
    ) -> tuple[Any, ...]:
        self.restore_requested = restore_path is not None
        self.restore_effective = self.restore_requested
        raw_optim = _field(self.args, "optim")
        raw_ema_params = _field(raw_optim, "ema_params") if raw_optim is not None else None
        resolved_ema = resolve_ema_params(raw_ema_params, default_auto_offload=False)
        effective_accum_dtype = None if ema_model is None else getattr(ema_model, "accum_dtype", None)
        effective_accum_dtype_name = accum_dtype_to_name(effective_accum_dtype)
        if (
            ema_model is not None
            and resolved_ema.accum_dtype is not None
            and resolved_ema.accum_dtype != effective_accum_dtype
        ):
            raise ValueError(
                f"Configured optim.ema_params.accum_dtype={accum_dtype_to_name(resolved_ema.accum_dtype)!r} "
                f"does not match injected ema_model.accum_dtype={effective_accum_dtype_name!r}."
            )
        effective_ema_placement = _validate_and_classify_ema_placement(
            ema_model,
            train_device=config.device,
            resolved_device=resolved_ema.device,
            auto_offload=auto_offload,
            distributed=config.distributed,
        )
        phased = self.phased
        uses_phase_epoch_suffix = False
        length = (
            len(task.train_loader)
            if config.distributed or phased or uses_epoch_suffix or inferred_steps or self._legacy_warmup is not None
            else None
        )
        accumulation = config.accum_grad or 1
        if phased:
            if length is None or length <= 0:
                raise ValueError("Phased optimization requires a non-empty train_loader")
            steps_per_epoch = compute_steps_per_epoch(length, accumulation)
            limits = []
            if config.max_steps is not None:
                limits.append(config.max_steps)
            if config.max_epochs is not None:
                limits.append(config.max_epochs * steps_per_epoch)
            optim = _field(self.args, "optim")
            mapping = optim.to_dict() if callable(getattr(optim, "to_dict", None)) else optim
            try:
                compilation = _compile_optim_phases(
                    mapping, effective_budget=min(limits), steps_per_epoch=steps_per_epoch
                )
            except ValueError as error:
                if mapping.get("phases") is not None:
                    raise
                raise ValueError(f"Invalid or unsupported optim.scheduler pipeline: {error}") from error
            self.plan = compilation.plan
            uses_phase_epoch_suffix = compilation.uses_phase_epoch_suffix
            uses_epoch_suffix = uses_epoch_suffix or uses_phase_epoch_suffix
            if config.use_ema != (self.plan.phases[0].ema_decay is not None):
                raise ValueError("EMA model presence must match optim.ema_params.ema")
            self.groups = ParamGroupLayout.from_model(
                unwrap_logical_model(model),
                optim_model=model,
                include_hybrid=self.plan.has_hybrid_muon,
            )
        hybrid_descriptor: tuple[Any, ...] | None = None
        self._standard_hybrid_partition = None
        if not phased:
            if isinstance(self.optimizer, HybridMuon):
                hybrid_descriptor = build_standard_optimizer_descriptor(model, self.optimizer)
            elif self.optimizer is None:
                opt_name = _field(raw_optim, "optimizer") if raw_optim is not None else None
                if isinstance(opt_name, str) and opt_name.lower() == HYBRID_MUON_KIND:
                    raw_opt_params = _field(raw_optim, "optimizer_params")
                    opt_map = (
                        raw_opt_params.to_dict()
                        if callable(getattr(raw_opt_params, "to_dict", None))
                        else (dict(raw_opt_params) if isinstance(raw_opt_params, Mapping) else raw_opt_params)
                    )
                    normalized = normalize_hybrid_muon_params(
                        opt_map, path="optim.optimizer_params", require_min_root_lr=True
                    )
                    partition = partition_hybrid_params(unwrap_logical_model(model), optim_model=model)
                    self._standard_hybrid_partition = partition
                    resolved_ns = _resolve_ns_dtypes_for_partition(partition, normalized["ns_dtype"])
                    hybrid_descriptor = (
                        HYBRID_MUON_KIND,
                        partition.hybrid_layout_hash,
                        partition.group_names,
                        partition.group_use_muon,
                        partition.group_decay_exempt,
                        _freeze_primitive_state(normalized),
                        resolved_ns,
                    )
        effective_ema_decay = None
        if ema_model is not None and not phased:
            raw_decay = getattr(ema_model, "decay", None)
            if raw_decay is None and resolved_ema.ema:
                raw_decay = resolved_ema.ema_decay
            if raw_decay is not None:
                effective_ema_decay = normalize_comparable(float(raw_decay))
        if phased and self.plan is not None and self.groups is not None and self.plan.has_hybrid_muon:
            assert self.groups.hybrid is not None
            resolved_ns_policies = tuple(
                (
                    idx,
                    phase.optimizer_params["ns_dtype"],
                    _resolve_ns_dtypes_for_partition(self.groups.hybrid, phase.optimizer_params["ns_dtype"]),
                )
                for idx, phase in enumerate(self.plan.phases)
                if phase.optimizer == HYBRID_MUON_KIND
            )
            hybrid_descriptor = (
                self.groups.hybrid_layout_hash,
                self.groups.hybrid.group_names,
                self.groups.hybrid.group_use_muon,
                self.groups.hybrid.group_decay_exempt,
                resolved_ns_policies,
            )
        base_descriptor: tuple[Any, ...] = (
            "phased" if phased else "standard",
            self.restore_requested,
            self.restore_effective,
            resume_mode,
            config.run_mode.value,
            config.max_steps,
            config.max_epochs,
            accumulation,
            uses_epoch_suffix,
            length,
            config.eval_interval,
            save_interval,
            config.completion_eval,
            completion_save,
            (
                config.use_ema,
                effective_accum_dtype_name,
                config.use_ema and auto_offload,
                effective_ema_decay,
                effective_ema_placement,
            ),
            early_stop_enabled,
            self.plan.plan_digest if self.plan else None,
            self.groups.param_group_names_hash if self.groups else None,
        )
        tail_descriptor = (
            uses_phase_epoch_suffix if phased else None,
            self._legacy_warmup[1] if self._legacy_warmup is not None else None,
        )
        if hybrid_descriptor is not None:
            return (*base_descriptor, hybrid_descriptor, *tail_descriptor)
        return (*base_descriptor, *tail_descriptor)

    def build_standard(self, model: nn.Module, logger: qLogger) -> tuple[torch.optim.Optimizer, qWarmupScheduler]:
        effective_args = self.resolved_args if self.resolved_args is not None else self.args
        optimizer = self.optimizer
        if optimizer is None:
            optimizer = prepare_optimizer(
                effective_args, model, logger=logger, _partition=self._standard_hybrid_partition
            )
            self._standard_hybrid_partition = None
        scheduler = self.scheduler
        if _is_legacy_null_scheduler(scheduler):
            scheduler = None
        elif isinstance(scheduler, qWarmupScheduler):
            return optimizer, scheduler
        elif scheduler is None:
            scheduler_name = _field(_field(effective_args, "optim"), "scheduler")
            if not is_disabled_scheduler_name(scheduler_name):
                return optimizer, prepare_scheduler(
                    effective_args,
                    optimizer,
                    batches_per_epoch=self._legacy_warmup[0] if self._legacy_warmup is not None else 0,
                )
            logger.info("[Scheduler] Learning rate scheduler is disabled")
        return optimizer, qWarmupScheduler(
            optimizer=optimizer, warmup_steps=0, warmup_factor=1.0, main_scheduler=scheduler
        )


def _verify_agreement(name: str, descriptor: tuple[Any, ...], distributed: bool) -> None:
    if distributed and dist.is_available() and dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, descriptor)
        if any(item != gathered[0] for item in gathered[1:]):
            details = "; ".join(f"rank {i}: {item!r}" for i, item in enumerate(gathered))
            raise RuntimeError(f"DDP {name} mismatch across ranks: {details}")


def verify_ddp_fork_env_agreement(args, distributed: bool) -> None:
    mode = (args.get("runner") or {}).get("resume_mode", "resume")
    parent = str(Path(args.ckp_file).resolve()) if mode == "fork" else None
    directory = str(Path(args.log_dir).resolve()) if mode == "fork" else None
    _verify_agreement("fork environment", (mode, parent, directory), distributed)


def verify_ddp_startup_agreement(
    descriptor: tuple[Any, ...],
    distributed: bool,
    *,
    fork_parent_path=None,
    use_profiler=False,
    batch_ctx_agreement: tuple[tuple[bool, bool], tuple[str, ...]] | None = None,
) -> None:
    if fork_parent_path is not None or use_profiler or batch_ctx_agreement is not None:
        parts: list[Any] = [descriptor, fork_parent_path, use_profiler]
        if batch_ctx_agreement is not None:
            parts.append(batch_ctx_agreement)
        descriptor = tuple(parts)
    _verify_agreement("startup_descriptor", descriptor, distributed)


def verify_ddp_standard_scheduler_agreement(
    scheduler_descriptor: tuple[Any, ...],
    scheduler_target: str,
    distributed: bool,
    optimizer_descriptor: tuple[Any, ...] | None = None,
) -> None:
    payload: tuple[Any, ...] = (scheduler_descriptor, scheduler_target)
    if optimizer_descriptor is not None:
        payload = (scheduler_descriptor, scheduler_target, optimizer_descriptor)
    _verify_agreement("standard_scheduler", payload, distributed)


def verify_ddp_standard_restore_agreement(
    resume_mode,
    state,
    best_model_state,
    distributed,
    scheduler_descriptor: tuple[Any, ...] | None = None,
    optimizer_param_group_names_hash: str | None = None,
    optimizer_descriptor: tuple[Any, ...] | None = None,
) -> None:
    progress: tuple[Any, ...] = (
        resume_mode,
        state.epoch,
        state.global_step,
        state.batch_idx_in_epoch,
        normalize_comparable(best_model_state),
        scheduler_descriptor,
        optimizer_param_group_names_hash,
    )
    if optimizer_descriptor is not None:
        progress = (*progress, optimizer_descriptor)
    _verify_agreement("standard_restore", progress, distributed)


def verify_ddp_restore_agreement(
    setup: OptimSetup,
    state: RunningState,
    controller: OptimPhaseController,
    saved_plan_digest: str | None,
    distributed: bool,
    best_model_state: Mapping[str, Any] | None = None,
    resume_mode: str = "resume",
) -> None:
    plan, groups = setup.plan, setup.groups
    if plan is None or groups is None:
        raise ValueError("Phased restore requires a plan and parameter groups")
    descriptor: tuple[Any, ...] = (
        resume_mode if setup.restore_requested else "fresh",
        saved_plan_digest,
        plan.plan_digest,
        state.epoch,
        state.global_step,
        state.batch_idx_in_epoch,
        controller.phase_index,
        plan.phases[controller.phase_index].optimizer,
        plan.action_at(state.global_step),
        controller.current_lr(),
        groups.param_group_names_hash,
    )
    if plan.has_hybrid_muon:
        descriptor = (*descriptor, groups.hybrid_layout_hash)
    _verify_agreement("restore_descriptor", (descriptor, normalize_comparable(best_model_state)), distributed)


def validate_optim_runtime_step(runtime: OptimUpdates | None, *, state: RunningState) -> None:
    if isinstance(runtime, OptimPhaseController) and runtime.completed_steps != state.global_step:
        raise ValueError(
            "OptimPhaseController.completed_steps must match RunningState.global_step at initialization "
            f"(completed_steps={runtime.completed_steps}, global_step={state.global_step})."
        )


def current_optim_phase_info(runtime: OptimUpdates | None) -> OptimPhaseInfo | None:
    if isinstance(runtime, OptimPhaseController):
        return OptimPhaseInfo(index=runtime.phase_index, name=runtime.phase_name)
    return None


def build_validation_scheduler_step(
    runtime: StandardOptimRuntime | OptimPhaseController,
    scheduler_target: str,
    logger: qLogger,
) -> Callable[[TaskValidationContext], tuple[Any, ...]] | None:
    if isinstance(runtime, OptimPhaseController):
        return None
    effective_scheduler = runtime.scheduler
    if effective_scheduler is None or effective_scheduler.step_on != SCHEDULER_STEP_ON_VALID_END:
        return None

    def _step_validation_scheduler(context: TaskValidationContext) -> tuple[Any, ...]:
        can_step = (
            effective_scheduler.current_step >= effective_scheduler.warmup_steps
            and effective_scheduler.main_scheduler is not None
        )
        if effective_scheduler.is_plateau:
            metric = context.evaluation.target_value(scheduler_target)
            if metric is None:
                logger.debug(
                    "Plateau scheduler skipped: target=%r default=skip_metric_step epoch=%s step=%s.",
                    scheduler_target,
                    context.epoch,
                    context.global_step,
                )
                return ("skip",)
            effective_scheduler.step_main(metrics=metric)
            return ("plateau", scheduler_target, float(metric)) if can_step else ("skip",)
        effective_scheduler.step_main()
        return ("step",) if can_step else ("skip",)

    return _step_validation_scheduler


def validate_phased_restore(
    checkpoint: Mapping[str, Any],
    *,
    total_batches: int,
    accum_grad: int,
    max_epochs: int | None = None,
    max_steps: int | None = None,
    plan_budget: int | None = None,
) -> int:
    if "optim_phase_state" not in checkpoint:
        raise ValueError("Cannot restore a standard checkpoint in phased optimization mode.")
    if "scheduler_state_dict" not in checkpoint or checkpoint["scheduler_state_dict"] is not None:
        raise ValueError("Phased checkpoints require scheduler_state_dict=None")
    if checkpoint.get("optimizer_state_dict") is None:
        raise ValueError("Missing optimizer_state_dict in phased checkpoint")
    for key in ("model_state_dict", "state", "optim_phase_state"):
        if not isinstance(checkpoint.get(key), Mapping):
            raise ValueError(f"Checkpoint {key} must be a mapping")
    state = checkpoint["state"]
    step = checkpoint.get("global_step")
    steps = (step, state.get("global_step"), checkpoint["optim_phase_state"].get("completed_steps"))
    if any(type(s) is not int or s < 0 or s != step for s in steps):
        raise ValueError(
            "Checkpoint global_step, state.global_step and completed_steps must match as non-negative integers"
        )
    epoch = state.get("epoch")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Checkpoint state.epoch must be a non-negative integer")
    cursor = state.get("batch_idx_in_epoch")
    if type(cursor) is not int or not 0 <= cursor <= total_batches or (cursor != total_batches and cursor % accum_grad):
        raise ValueError(f"Checkpoint batch_idx_in_epoch={cursor!r} is not on an accumulation boundary")
    if max_epochs is not None and plan_budget is not None:
        epoch, cursor = (epoch + 1, 0) if cursor == total_batches else (epoch, cursor)
        if epoch < max_epochs:
            steps_per_epoch = compute_steps_per_epoch(total_batches, accum_grad)
            remaining = math.ceil((total_batches - cursor) / accum_grad) + (max_epochs - epoch - 1) * steps_per_epoch
            projected = step + remaining
            if max_steps is not None:
                projected = min(projected, max_steps)
            if projected > plan_budget:
                raise ValueError("Restored epoch progress requires more updates than optim.phases budget")
    return step
