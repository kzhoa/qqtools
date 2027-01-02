import warnings
from abc import abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Optional

import torch
import yaml

import qqtools as qt

from . import entry_utils
from .entry_utils.optimizer import validate_schedule_free_optim_config
from .entry_utils.qema import _copy_sanitized_state_metadata, _load_ema_weights_into_model, qEMA, resolve_ema_params
from .qlogger import ConsoleLogger, qLogger
from .runner.contracts import dispatch_protected_boundary
from .runner.eval_runner import evaluate_runner, infer_runner
from .runner.runner import train_runner
from .runner.runner_utils.ckp_manager import _validate_resume_mode
from .runner.runner_utils.evaluation import validate_eval_stage
from .runner.runner_utils.optim_runtime import validate_checkpoint_restore, verify_ddp_fork_env_agreement
from .task.qtask import qTaskBase
from .types import Stage

_ALLOWED_CHECKPOINT_WEIGHTS = ("model", "ema")


def _unwrap_ddp_model(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model


def _load_checkpoint_source(checkpoint: str | Path | Mapping[str, Any]) -> Any:
    if isinstance(checkpoint, (str, Path)):
        return torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, Mapping):
        return checkpoint
    raise TypeError(f"checkpoint must be a path or mapping, got {type(checkpoint).__name__}")


def _prepare_model_state_dict_for_load(
    target_model: torch.nn.Module, state: Mapping[str, Any]
) -> OrderedDict[str, Any]:
    target_keys = set(target_model.state_dict().keys())
    prefix = "module."
    prefix_len = len(prefix)
    should_strip = False
    if set(state.keys()) != target_keys:
        stripped_keys = {(k[prefix_len:] if isinstance(k, str) and k.startswith(prefix) else k) for k in state}
        should_strip = len(stripped_keys) == len(state) and stripped_keys == target_keys

    if should_strip:
        prepared: OrderedDict[str, Any] = OrderedDict(
            (k[prefix_len:] if isinstance(k, str) and k.startswith(prefix) else k, v) for k, v in state.items()
        )
        sanitized_meta = _copy_sanitized_state_metadata(
            getattr(state, "_metadata", None),
            strip_prefix=prefix,
            preserve_root_fallback=True,
        )
    else:
        prepared = OrderedDict(state.items())
        sanitized_meta = _copy_sanitized_state_metadata(
            getattr(state, "_metadata", None),
            strip_prefix=None,
        )
    if sanitized_meta is not None:
        prepared._metadata = sanitized_meta
    return prepared


def _resolve_ckp_weights_arg(args: Mapping[str, Any], *, mode: str) -> Optional[Literal["model", "ema"]]:
    raw = args.get("ckp_weights", None)
    if raw is None:
        return None
    if type(raw) is not str or raw not in _ALLOWED_CHECKPOINT_WEIGHTS:
        raise ValueError(f"Unsupported ckp_weights={raw!r}. Allowed values: 'model', 'ema'.")
    if mode != "test":
        raise ValueError("args.ckp_weights is only supported in test mode.")
    if not getattr(args, "ckp_file", None):
        raise ValueError("args.ckp_weights requires args.ckp_file in test mode.")
    return raw  # type: ignore[return-value]


def _install_checkpoint_weights(
    model: torch.nn.Module,
    payload: Any,
    *,
    weights: Literal["model", "ema"] = "model",
) -> None:
    target_model = _unwrap_ddp_model(model)

    if weights == "ema":
        if not isinstance(payload, Mapping) or payload.get("ema_state_dict") is None:
            raise ValueError("Checkpoint does not contain 'ema_state_dict' for weights='ema'.")
        _load_ema_weights_into_model(target_model, payload["ema_state_dict"])
        return

    state = payload["model_state_dict"] if isinstance(payload, Mapping) and "model_state_dict" in payload else payload
    if isinstance(state, Mapping):
        state = _prepare_model_state_dict_for_load(target_model, state)
    target_model.load_state_dict(state, strict=True)


def load_checkpoint_weights(
    model: torch.nn.Module,
    checkpoint: str | Path | Mapping[str, Any],
    *,
    weights: Literal["model", "ema"] = "model",
) -> None:
    """Install model or EMA weights from a qpipeline checkpoint into a model in place.

    Args:
        model: Target ``nn.Module`` (or DDP-wrapped module) receiving weights in place.
        checkpoint: Path to a checkpoint file (loaded on CPU with ``weights_only=True``)
            or an already-loaded read-only mapping.
        weights: Checkpoint weight member to load: ``"model"`` (default) or ``"ema"``.

    Raises:
        TypeError: If ``model`` is not an ``nn.Module`` or ``checkpoint`` is neither a path nor mapping.
        ValueError: If ``weights`` is invalid, EMA weights are missing, or EMA projection validation fails.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    if type(weights) is not str or weights not in _ALLOWED_CHECKPOINT_WEIGHTS:
        raise ValueError(f"Unsupported weights={weights!r}. Allowed values: 'model', 'ema'.")
    payload = _load_checkpoint_source(checkpoint)
    _install_checkpoint_weights(model, payload, weights=weights)


def _snapshot_args_for_logdir(args) -> dict[str, Any]:
    dump_payload = args.to_dict()
    dump_payload.pop("ckp_weights", None)
    return dump_payload


@qt.qdist.ddp_safe
def prepare_logdir(args):
    # ensure log dir exists
    if args["log_dir"]:
        Path(args["log_dir"]).mkdir(parents=True, exist_ok=True)

    optim = args.get("optim")
    is_phased_mapping = isinstance(optim, Mapping) and isinstance(optim.get("phases"), Mapping)
    dump_options = {"sort_keys": False} if is_phased_mapping else {}
    if args.config_file is None and args.ckp_file is None:
        assert args.log_dir is not None
        args.config_file = str(Path(args["log_dir"], "config.yaml"))
        with open(args.config_file, "w") as f:
            yaml.dump(_snapshot_args_for_logdir(args), f, **dump_options)

    elif args.ckp_file is not None:
        assert args.log_dir is not None
        args.config_file = str(Path(args["log_dir"], "config_ckprecover.yaml"))
        with open(args.config_file, "w") as f:
            yaml.dump(_snapshot_args_for_logdir(args), f, **dump_options)


class qPipeline:
    """
    accept args,
    the format of args must follow `qargs-convention`
    need implement:
        - prepare_task(args),
        - prepare_model(args),
    run:
        - fit (train)
        - infer_only (infer)
    """

    def __init__(
        self,
        args: qt.qDict,
        mode: Optional[Literal["train", "test"]] = None,
        task: Optional[qTaskBase] = None,
        model: Optional[torch.nn.Module] = None,
    ):
        self.args = args
        if mode is None:
            mode = "test" if getattr(args, "test", False) else "train"
        self.mode = mode
        self.task = task
        self.model = model
        self.loss_fn = None
        self.ema_model = None
        self._runtime_ready = False
        self.logger: Optional[qLogger] = None

        if self.mode == "train":
            self.init_for_train()
        else:
            self.init_for_test()

    def _ensure_runtime_ready(self) -> None:
        if self._runtime_ready:
            return

        args = self.args
        self.prepare_env(args)

        # Logger creation — log_dir is now known
        rank = qt.qdist.get_rank()
        if args.log_dir:
            self.logger = qLogger(args.log_dir, console=True)
        else:
            self.logger = ConsoleLogger(rank=rank)

        self.logger.info(f"[qPipeline] use args:\n {args}")

        if self.task is None:
            self.task = self.prepare_task(args)

        if self.model is None:
            self.model = self.prepare_model(args)

        self.model = self._place_model(self.model)

        if self.task.has_implemented("to"):
            self.task.to(args.device)

        self._runtime_ready = True

    def _load_state_dict_file(
        self,
        state_file: str,
        *,
        description: str,
        weights: Literal["model", "ema"] = "model",
    ) -> None:
        payload = _load_checkpoint_source(state_file)
        _install_checkpoint_weights(self.model, payload, weights=weights)
        if weights == "ema":
            self.logger.info(f"[qPipeline] loaded {description} ema_state_dict from {state_file}")
        elif (
            isinstance(payload, Mapping) and "model_state_dict" in payload and payload.get("ema_state_dict") is not None
        ):
            self.logger.info(
                f"[qPipeline] loaded {description} model_state_dict from {state_file} (ema_state_dict also available)"
            )
        else:
            self.logger.info(f"[qPipeline] loaded {description} weights from {state_file}")

    def _place_model(self, model: torch.nn.Module) -> torch.nn.Module:
        args = self.args
        if not args.distributed:
            placed_model = model.to(args.device)
            self.logger.info(f"model moved to {args.device}")
            return placed_model
        if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model.to(args.local_rank)
            placed_model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[args.local_rank],
                find_unused_parameters=False,
            )
            self.logger.info(f"model with DDP wrapped to {args.local_rank}")
            return placed_model

        self.logger.info(f"model with DDP already wrapped on {next(model.parameters()).device}")
        return model

    def init_for_train(self):
        args = self.args
        self._ensure_runtime_ready()

        if self.task.has_implemented("init_train_model"):
            target_model = (
                self.model.module if isinstance(self.model, torch.nn.parallel.DistributedDataParallel) else self.model
            )
            self.task.init_train_model(target_model, args)
            self.logger.info("[qPipeline] `init_train_model` hook applied.")
        elif getattr(args, "init_file", None):
            self._load_state_dict_file(args.init_file, description="init")

        if getattr(args, "init_file", None) and getattr(args, "ckp_file", None):
            self.logger.warning(
                "[qPipeline] WARNING: args.init_file and args.ckp_file are both set. "
                "Checkpoint resume in runner will override the init weights."
            )

        ema_source_model = (
            self.model.module if isinstance(self.model, torch.nn.parallel.DistributedDataParallel) else self.model
        )

        def init_ema() -> None:
            _resolve_ckp_weights_arg(args, mode="train")
            optim_cfg = args.get("optim") or {}
            validate_schedule_free_optim_config(optim_cfg)
            ema_params = resolve_ema_params(optim_cfg.get("ema_params"))
            ema_device = torch.device("cpu") if ema_params.device == "cpu" else None
            self.ema_model = (
                qEMA(
                    ema_source_model,
                    ema_params.ema_decay,
                    ema_device,
                    accum_dtype=ema_params.accum_dtype,
                )
                if ema_params.ema
                else None
            )

        dispatch_protected_boundary(
            init_ema,
            distributed=bool(args.distributed),
            requires_settlement=bool(args.distributed),
            boundary_name="EMA initialization",
        )

        self.loss_fn = self.prepare_loss(args)

    def init_for_test(self):
        args = self.args
        self._ensure_runtime_ready()

        def load_test_weights() -> tuple[str, Optional[str]]:
            requested = _resolve_ckp_weights_arg(args, mode="test")
            if getattr(args, "ckp_file", None):
                resolved: Literal["model", "ema"] = "model" if requested is None else requested
                self._load_state_dict_file(args.ckp_file, description="checkpoint", weights=resolved)
                return ("checkpoint", resolved)
            if getattr(args, "init_file", None):
                self._load_state_dict_file(args.init_file, description="init", weights="model")
                return ("init", "model")
            return ("none", None)

        dispatch_protected_boundary(
            load_test_weights,
            distributed=bool(args.distributed),
            requires_settlement=bool(args.distributed),
            boundary_name="test weight loading",
        )

    @staticmethod
    @abstractmethod
    def prepare_task(args) -> qTaskBase:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def prepare_model(args):
        raise NotImplementedError

    @staticmethod
    def prepare_loss(args):
        loss_fn = entry_utils.prepare_loss(args)
        return loss_fn

    def regist_middleware(self, middleware):
        if not isinstance(middleware, (list, tuple)):
            middleware = [middleware]

        for m in middleware:
            m(self)

    @staticmethod
    def prepare_env(args):
        if args.ddp_detect:
            qt.qdist.init_distributed_mode(args)
        else:
            args.distributed = False
            args.rank = 0
            args.local_rank = 0

        qt.freeze_rand(args.seed)

        def check_restore():
            mode = (args.get("runner") or {}).get("resume_mode", "resume")
            _validate_resume_mode(mode)
            validate_checkpoint_restore(args.get("ckp_file"), args.get("log_dir"), mode)

        dispatch_protected_boundary(
            check_restore,
            distributed=bool(args.distributed),
            requires_settlement=bool(args.distributed),
            boundary_name="checkpoint restore validation",
        )
        verify_ddp_fork_env_agreement(args, bool(args.distributed))
        prepare_logdir(args)

        args.device = qt.parse_device(args.local_rank)
        if args.device.type == "cuda":
            torch.cuda.set_device(args.device)

    def fit(self, use_profiler=False):
        if self.mode != "train":
            raise RuntimeError("qPipeline.fit() is only available in train mode")

        args = self.args
        max_epochs = args.runner.max_epochs
        max_steps = args.runner.max_steps
        clip_grad = args.runner.clip_grad
        accum_grad = args.runner.get("accum_grad", None)
        distributed = args.distributed
        log_dir = args.log_dir
        print_freq = args.print_freq or 100

        run_mode = args.runner.get("run_mode", "epoch")
        eval_interval = args.runner.get("eval_interval", 1)
        save_interval = args.runner.get("save_interval", None)
        auto_offload = False

        def resolve_auto_offload() -> None:
            nonlocal auto_offload
            ema_params = resolve_ema_params((args.get("optim") or {}).get("ema_params"))
            auto_offload = ema_params.auto_offload

        dispatch_protected_boundary(
            resolve_auto_offload,
            distributed=bool(distributed),
            requires_settlement=bool(distributed),
            boundary_name="EMA configuration",
        )

        return train_runner(
            model=self.model,
            task=self.task,
            loss_fn=self.loss_fn,
            args=args,
            logger=self.logger,
            max_epochs=max_epochs,
            max_steps=max_steps,
            clip_grad=clip_grad,
            distributed=distributed,
            save_dir=log_dir,
            print_freq=print_freq,
            use_profiler=use_profiler,
            ema_model=self.ema_model,
            auto_offload=auto_offload,
            run_mode=run_mode,
            eval_interval=eval_interval,
            save_interval=save_interval,
            accum_grad=accum_grad,
        )

    def infer(self, dataloader=None):
        if dataloader is None:
            warnings.warn(Warning("[qPipeline]No dataloader provided, use task.test_loader"))
            dataloader = self.task.test_loader
            if isinstance(dataloader, dict):
                raise ValueError(
                    "qPipeline.infer() requires an explicit dataloader when task.test_loader contains "
                    "multiple named loaders."
                )
        return self.infer_only(dataloader)

    def infer_only(self, dataloader):
        assert dataloader is not None
        model, task = self.model, self.task
        args = self.args

        distributed = args.distributed

        return infer_runner(
            model=model,
            task=task,
            dataloader=dataloader,
            args=args,
            distributed=distributed,
            logger=self.logger,
        )

    def evaluate_once(
        self,
        dataloader=None,
        return_outputs: bool = False,
        *,
        stage: Stage | str = Stage.TEST,
    ):
        stage = validate_eval_stage(stage)
        if dataloader is None:
            if stage is Stage.VAL:
                raise ValueError(
                    "qPipeline.evaluate_once(stage='val') requires an explicit dataloader. "
                    "Pass task.val_loader or a selected validation loader."
                )
            warnings.warn(Warning("[qPipeline]No dataloader provided, use task.test_loader"))
            dataloader = self.task.test_loader
            if isinstance(dataloader, dict):
                raise ValueError(
                    "qPipeline.evaluate_once() requires an explicit dataloader when task.test_loader "
                    "contains multiple named loaders."
                )
            if dataloader is None:
                raise ValueError("qPipeline.evaluate_once() requires a dataloader when task.test_loader is None.")

        return evaluate_runner(
            model=self.model,
            task=self.task,
            dataloader=dataloader,
            args=self.args,
            return_outputs=return_outputs,
            logger=self.logger,
            stage=stage,
        )
