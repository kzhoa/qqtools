from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union


@dataclass
class OptimizerParamsConfig:
    """Optimizer parameters. Union of all possible fields for native PyTorch optimizers."""

    lr: float
    weight_decay: float = 0.0
    eps: float = 1e-8
    # Adam / AdamW specific
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    amsgrad: bool = False
    # SGD specific
    momentum: float = 0.0
    # RMSprop specific
    alpha: float = 0.99
    centered: bool = False


@dataclass
class HybridMuonParamsConfig:
    """HybridMuon optimizer parameters."""

    lr: float
    weight_decay: float = 0.0
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    ns_dtype: Literal["auto", "bfloat16", "float32"] = "auto"
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    amsgrad: bool = False
    adamw_lr_scale: float = 1.0


@dataclass
class ScheduleFreeAdamWParamsConfig:
    """ScheduleFreeAdamW optimizer parameters."""

    lr: float
    weight_decay: float = 0.0
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    warmup_steps: int = 0
    r: float = 0.0
    weight_lr_power: float = 2.0


@dataclass
class SchedulerParamsConfig:
    """Learning rate scheduler parameters. Union of all possible fields for supported schedulers."""

    # Linear / Cosine Annealing
    start_factor: float = 1.0
    end_factor: Optional[float] = None
    T_max: Optional[Union[int, str]] = None
    eta_min: float = 0.0

    # Step LR
    step_size: Union[int, str] = 30
    gamma: float = 0.1

    # MultiStep LR
    milestones: Optional[List[Union[int, str]]] = None

    # ReduceLROnPlateau
    mode: str = "min"
    factor: float = 0.1
    patience: int = 10
    threshold: float = 1e-4
    threshold_mode: str = "rel"
    cooldown: int = 0
    min_lr: float = 0.0
    eps: float = 1e-8
    target: Optional[str] = None

    # Declarative Expr LR
    expr: Optional[str] = None

    # Scheduler stepping policy
    step_on: Optional[str] = None


@dataclass
class WarmupParamsConfig:
    """Warmup parameters."""

    warmup_steps: Union[int, str] = 0
    warmup_epochs: int = 0
    warmup_factor: float = 0.1


@dataclass
class EmaParamsConfig:
    """Exponential Moving Average parameters."""

    ema: bool = False
    ema_decay: float = 0.99
    auto_offload: bool = False
    accum_dtype: Optional[Literal["float32", "float64"]] = None
    device: Literal["cpu", "model"] = "cpu"


@dataclass
class OptimPhaseConfig:
    """Phase overrides preserve the distinction between omitted parameters and zero."""

    scheduler: str
    steps: Optional[Union[int, str]] = None
    until: Optional[Union[int, str]] = None
    optimizer: Optional[str] = None
    optimizer_params: Optional[Dict[str, Any]] = None
    scheduler_params: Optional[Dict[str, Any]] = None
    reset_optimizer: Optional[bool] = None
    ema_decay: Optional[float] = None


@dataclass
class OptimConfig:
    """Optimizer, loss function, and learning rate schedule configuration."""

    loss: Union[str, Dict[str, Any]]
    optimizer: str
    optimizer_params: Union[OptimizerParamsConfig, HybridMuonParamsConfig, ScheduleFreeAdamWParamsConfig]
    loss_params: Optional[Dict[str, Any]] = None
    scheduler: Optional[str] = None
    scheduler_params: Optional[SchedulerParamsConfig] = None
    warmup_params: Optional[WarmupParamsConfig] = None
    ema_params: Optional[EmaParamsConfig] = None
    phases: Optional[Dict[str, OptimPhaseConfig]] = None


@dataclass
class EarlyStopConfig:
    """Early stopping configuration."""

    patience: Optional[int] = None
    target: str = "val_metric"
    mode: str = "min"
    min_delta: float = 0.0
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("runner.early_stop.enabled must be a boolean")
        if self.enabled and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("runner.early_stop.patience must be a positive integer")


@dataclass
class CheckpointConfig:
    """Best checkpoint configuration."""

    target: str = "val_metric"
    mode: str = "min"
    min_delta: float = 0.0
    regular_latest_only: bool = True


@dataclass
class CompletionConfig:
    """Actions requested after a successfully completed training boundary."""

    eval: bool = False
    save: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.eval, bool) or not isinstance(self.save, bool):
            raise ValueError("runner.completion.eval and runner.completion.save must be booleans")


@dataclass
class RunnerConfig:
    """Training runner configuration."""

    early_stop: EarlyStopConfig
    run_mode: str = "epoch"
    max_epochs: Optional[int] = None
    max_steps: Optional[int] = None
    eval_interval: int = 1
    save_interval: Optional[int] = None
    completion: CompletionConfig = field(default_factory=CompletionConfig)
    clip_grad: Optional[float] = None
    accum_grad: Optional[int] = None
    checkpoint: Optional[CheckpointConfig] = None
    ddp_eval_dedup: bool = True
    resume_mode: Literal["resume", "fork"] = "resume"

    def __post_init__(self) -> None:
        if self.accum_grad is not None:
            if isinstance(self.accum_grad, bool) or not isinstance(self.accum_grad, int):
                raise ValueError("runner.accum_grad must be an integer when specified")
            if self.accum_grad < 1:
                raise ValueError("runner.accum_grad must be a positive integer (>= 1) when specified")


@dataclass
class DataLoaderConfig:
    """Data loading configuration."""

    batch_size: int
    eval_batch_size: Optional[int] = None
    num_workers: int = 0
    pin_memory: bool = True


@dataclass
class TaskConfig:
    """Task configuration including dataset and data loading."""

    dataset: str
    dataloader: DataLoaderConfig
    target: Optional[str] = None
    node_aligned_output_keys: List[str] = field(default_factory=list)


@dataclass
class qConfig:
    """Root configuration class for qConfig."""

    # Required user-specified fields
    seed: int
    log_dir: str
    optim: OptimConfig
    runner: RunnerConfig
    task: TaskConfig

    # Optional fields
    print_freq: int = 10
    ckp_file: Optional[str] = None
    init_file: Optional[str] = None
    render_type: str = "auto"
    model: Optional[Dict[str, Any]] = None

    # Framework-reserved fields (Automatically Set)
    device: Optional[str] = None
    rank: Optional[int] = None
    distributed: Optional[bool] = None
