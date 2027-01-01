"""
Design Philosophy:
1. Trust the listener caller: Do not over-validate event types or callbacks.
2. Trust the task implementer: Do not over-validate return types or data formats.
3. Trust the config user: Do not over-validate configuration values unless they break critical paths.
4. Trust qt.ensure_scala: Assume it can handle various input types and raise if it cannot convert to a scalar.
"""

import gc
import itertools
import math
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.utils.data import DataLoader, IterableDataset, Sampler

import qqtools as qt

from ..entry_utils.loss import bind_training_loss
from ..entry_utils.no_decay import unwrap_logical_model
from ..entry_utils.qema import qEMA
from ..entry_utils.scheduler import SCHEDULER_STEP_ON_OPTIMIZER_STEP, SCHEDULER_STEP_ON_VALID_END
from ..qlogger import ConsoleLogger, qLogger
from ..task.qtask import qTaskBase
from ..types import BatchContext, Stage
from .contracts import (
    EarlyStopDecision,
    EpochCommittedFact,
    EpochStartedFact,
    EvaluationBatchCommittedFact,
    EvaluationCommittedFact,
    EvaluationStartedFact,
    EventListenerBindings,
    ObserverBindings,
    ProgressTickFact,
    StopCommittedFact,
    TaskEpochEndContext,
    TaskEpochStartContext,
    TaskTrainBoundaryContext,
    TaskValidationContext,
    TrainBoundaryCommittedFact,
    dispatch_protected_boundary,
    freeze_scalar_metrics,
)
from .hooks import OptimizerStepEndContext, RunnerBoundaryContext, RunnerHooks, ValidationHookContext
from .runner_utils.avgbank import AvgBank
from .runner_utils.best_model import BestMetricSnapshot, BestModelTracker
from .runner_utils.common import _is_periodic_trigger, _loader_runtime_kwargs, forward_batch, move_batch_to_device
from .runner_utils.ddpdeduper import EvalDedupRuntime, prepare_eval_loader_for_ddp, unwrap_eval_batch
from .runner_utils.earlystop import EarlyStopController
from .runner_utils.ema_context import EMAOffloadContext, preserve_module_modes
from .runner_utils.evaluation import (
    EvaluationResult,
    LoaderEvaluation,
    ModelEvaluation,
    StageEvaluation,
    TrainingResult,
    resolve_loader_group,
    validate_eval_stage,
)
from .runner_utils.hook_binding import BatchContextUsage, bind_post_metrics_to_value, resolve_batch_context_usage
from .runner_utils.optim_runtime import BoundRuntime, OptimRuntime
from .runner_utils.tensorbank import TensorBank
from .runner_utils.training_loss import prepare_training_loss
from .runner_utils.types import RunConfig, RunMode, RunningState


def _extract_metric_entries(
    batch_metrics: Dict[str, Any],
    *,
    exclude_keys: Tuple[str, ...] = (),
) -> list[tuple[str, float, Any]]:
    """Extract scalar metric values once while keeping raw counts until aggregation."""
    entries: list[tuple[str, float, Any]] = []
    for key, item in batch_metrics.items():
        if key in exclude_keys:
            continue
        if isinstance(item, (tuple, list)):
            raw_value = item[0]
            raw_count = item[1] if len(item) >= 2 else 1.0
        else:
            raw_value = item
            raw_count = 1.0
        entries.append((key, qt.ensure_scala(raw_value), raw_count))
    return entries


class NaNDetectedError(RuntimeError):
    """Raised when a periodic boundary detects that training loss became NaN."""


BoundaryStop = Literal["run_limit", "early_stop"]


class _SkipIndicesSampler(Sampler[Any]):
    """Re-iterable index sampler wrapper that drops the first ``skip`` entries."""

    def __init__(self, base: Any, skip: int) -> None:
        self._base = base
        self._skip = skip

    def __iter__(self) -> Iterator[Any]:
        return itertools.islice(iter(self._base), self._skip, None)

    def __len__(self) -> int:
        return max(len(self._base) - self._skip, 0)


def _can_skip_indices(loader: Any) -> bool:
    return (
        isinstance(loader, DataLoader)
        and type(loader).__iter__ is DataLoader.__iter__
        and type(loader)._get_iterator is DataLoader._get_iterator
        and type(loader)._index_sampler is DataLoader._index_sampler
        and not isinstance(loader.dataset, IterableDataset)
        and (loader.num_workers == 0 or getattr(loader, "in_order", True) is True)
        and (loader.batch_sampler is not None or loader.sampler is not None)
    )


def _validate_training_cursor(start_batch_idx: Any, total_batches: int) -> None:
    if (
        isinstance(start_batch_idx, bool)
        or not isinstance(start_batch_idx, int)
        or not 0 <= start_batch_idx < total_batches
    ):
        raise ValueError(
            "Invalid training batch cursor for epoch start: "
            f"batch_idx_in_epoch={start_batch_idx!r}, len(train_loader)={total_batches}."
        )


def _make_resume_loader(loader: DataLoader, start_batch_idx: int) -> DataLoader:
    kwargs = _loader_runtime_kwargs(loader, include_in_order=False)
    if loader.batch_sampler is not None:
        kwargs["batch_sampler"] = _SkipIndicesSampler(loader.batch_sampler, start_batch_idx)
    else:
        kwargs["batch_size"] = None
        kwargs["sampler"] = _SkipIndicesSampler(loader.sampler, start_batch_idx)
    return DataLoader(
        dataset=loader.dataset,
        collate_fn=loader.collate_fn,
        persistent_workers=False,
        **kwargs,
    )


def _iter_training_batches(loader: Any, start_batch_idx: int) -> Iterator[tuple[int, Any]]:
    if start_batch_idx == 0:
        return enumerate(loader)
    if not _can_skip_indices(loader):
        return itertools.islice(enumerate(loader), start_batch_idx, None)
    return enumerate(_make_resume_loader(loader, start_batch_idx), start=start_batch_idx)


class RunningAgent:
    def __init__(
        self,
        model: nn.Module,
        task: qTaskBase,
        loss_fn: Optional[Callable],
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        config: RunConfig = None,
        device: torch.device = None,
        ema_model: Optional[qEMA] = None,
        auto_offload: bool = False,
        logger: Optional[qLogger] = None,
        state: Optional[RunningState] = None,
        avg_bank: Optional[AvgBank] = None,
        best_model_tracker: Optional[BestModelTracker] = None,
        hooks: Optional[RunnerHooks] = None,
        event_listeners: Optional[EventListenerBindings] = None,
        observers: Optional[ObserverBindings] = None,
        early_stop_controller: Optional[EarlyStopController] = None,
        node_aligned_output_keys: Optional[Tuple[str, ...]] = None,
        *,
        optim_runtime: Optional[OptimRuntime] = None,
        batch_context_usage: Optional[BatchContextUsage] = None,
        warmup_reset_step: Optional[int] = None,
    ):
        self.model = model
        self.task = task
        self._post_metrics_to_value = bind_post_metrics_to_value(task)
        self.loss_fn = loss_fn
        self._batch_ctx_usage = (
            batch_context_usage
            if batch_context_usage is not None
            else resolve_batch_context_usage(task, include_loss=loss_fn is not None)
        )
        if optim_runtime is not None and (optimizer is not None or scheduler is not None):
            raise ValueError("optim_runtime cannot be combined with optimizer or scheduler")
        if optimizer is not None:
            if scheduler is None:
                inferred_step_on = None
            elif isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                inferred_step_on = SCHEDULER_STEP_ON_VALID_END
            else:
                inferred_step_on = getattr(scheduler, "step_on", None) or SCHEDULER_STEP_ON_OPTIMIZER_STEP
            optim_runtime = BoundRuntime(
                optimizer,
                scheduler,
                step_on=inferred_step_on,
                distributed=bool(config.distributed) if config is not None else False,
                logger=logger,
            )
        self._optim_runtime = optim_runtime
        if optim_runtime is None:
            self.scheduler = scheduler
            self._zero_grad = None
            self._optimizer_step = None
            self._get_current_lr = self._return_no_lr
        else:
            self.scheduler = optim_runtime.scheduler
            self._zero_grad = optim_runtime.zero_grad
            self._optimizer_step = optim_runtime.step
            self._get_current_lr = optim_runtime.current_lr

        self.config = config if config is not None else RunConfig()

        self.device = device or self.config.device
        self.ema_model = ema_model
        if self._optim_runtime is not None and self._optim_runtime.uses_schedule_free and self.ema_model is not None:
            raise ValueError("ScheduleFreeAdamW does not support EMA; pass ema_model=None.")
        self.logger = logger or ConsoleLogger()

        self.state = state or RunningState()
        if self._optim_runtime is not None:
            self._optim_runtime.validate_initial_step(self.state, model=self.model)
        self.best_model_tracker = best_model_tracker or BestModelTracker()
        self.hooks = hooks or RunnerHooks()
        if hooks is None:
            self.hooks.freeze()
        self.event_listeners = event_listeners or EventListenerBindings()
        self.observers = observers or ObserverBindings(logger=self.logger)
        if event_listeners is None:
            self.event_listeners.freeze()
        if observers is None:
            self.observers.freeze()
        self.early_stop_controller = early_stop_controller
        self._node_aligned_output_key_names = node_aligned_output_keys

        self.train_loader = task.train_loader
        self.train_avg_bank = avg_bank or AvgBank()

        has_batch_cache = self.task.has_implemented("batch_cache")
        has_epoch_metric = self.task.has_implemented("epoch_metric")
        self.use_tensor_bank = has_batch_cache and has_epoch_metric
        if self.logger and has_batch_cache != has_epoch_metric:
            self.logger.warning(
                "Task should implement both 'batch_cache' and 'epoch_metric' to enable tensor cache metrics."
            )

        self.train_tensor_bank = TensorBank(logger=logger) if self.use_tensor_bank else None

        self.interval_avg_bank = AvgBank()

        self._ema_offload_ctx = EMAOffloadContext(
            main_model=self.model,
            ema_model=self.ema_model,
            device=self.device,
            logger=self.logger,
            auto_offload=auto_offload,
        )
        config_accum_grad = self.config.accum_grad
        self.accum_grad = 1 if config_accum_grad in (None, 1) else int(config_accum_grad)
        self.has_accum_grad = self.accum_grad > 1
        self.loss_fn = bind_training_loss(self.loss_fn, distributed=self.config.distributed)
        self._loss_schema: tuple[str, ...] | None = None
        self._current_accum_loss_count = 0.0
        self._has_invalid_accum_count = False

        resolved_warmup_reset_step = (
            warmup_reset_step
            if warmup_reset_step is not None
            else (self._optim_runtime.warmup_reset_step if self._optim_runtime is not None else None)
        )
        self._warmup_reset_step = resolved_warmup_reset_step
        self._should_reset_avg_after_warmup = (
            resolved_warmup_reset_step is not None and self.state.global_step < resolved_warmup_reset_step
        )

    def _reset_avg_after_warmup(self) -> None:
        if self._warmup_reset_step is not None and self.state.global_step >= self._warmup_reset_step:
            self.train_avg_bank.reset()
            self.logger.info(f"Warmup completed at step {self._warmup_reset_step}. Training metrics have been reset.")
            self._should_reset_avg_after_warmup = False

    def _check_run_period(self, interval: Optional[int], is_epoch_end: bool) -> bool:
        return _is_periodic_trigger(
            run_mode=self.config.run_mode,
            interval=interval,
            global_step=self.state.global_step,
            epoch=self.state.epoch,
            is_epoch_end=is_epoch_end,
        )

    def _prepare_batch(self, batch_data):
        batch_data = move_batch_to_device(batch_data, self.device)
        return batch_data

    def _start_new_epoch(self):
        seen_sampler_ids = set()
        for sampler in (
            getattr(self.train_loader, "sampler", None),
            getattr(self.train_loader, "batch_sampler", None),
        ):
            set_epoch = getattr(sampler, "set_epoch", None)
            if callable(set_epoch) and id(sampler) not in seen_sampler_ids:
                set_epoch(self.state.epoch)
                seen_sampler_ids.add(id(sampler))

        total_batches = len(self.train_loader)
        _validate_training_cursor(self.state.batch_idx_in_epoch, total_batches)

        if self.train_tensor_bank:
            self.train_tensor_bank.reset()

        self.state.mark_epoch_end_eval_trigger(eval_triggered=False)
        self.event_listeners.dispatch(
            "epoch_start",
            TaskEpochStartContext(
                epoch=self.state.epoch,
                global_step=self.state.global_step,
                total_batches=total_batches,
            ),
        )
        self.observers.dispatch(
            "epoch_started",
            EpochStartedFact(
                epoch=self.state.epoch,
                global_step=self.state.global_step,
                total_batches=total_batches,
                max_epochs=self.config.max_epochs,
                max_steps=self.config.max_steps,
            ),
        )

    def _gather_train_metrics(self, bank: AvgBank) -> dict[str, float]:
        metrics = bank.gather_average(self.config.distributed, self.device)
        if self._loss_schema and self._loss_schema != ("loss",) and self._loss_schema[0] in metrics:
            metrics["loss"] = sum(metrics[key] for key in self._loss_schema)
        return metrics

    def _finalize_epoch(self) -> Mapping[str, Any]:
        """Finalize epoch state without advancing the persisted progress cursor."""
        raw_epoch_metrics = self._gather_train_metrics(self.train_avg_bank)
        if self.use_tensor_bank and self.train_tensor_bank:
            gathered_cache = self.train_tensor_bank.gather(self.config.distributed, self.device)
            task_epoch_metrics = self.task.epoch_metric(gathered_cache)
            if task_epoch_metrics:
                reserved = ("loss", "batch_time", *(self._loss_schema or ()))
                raw_epoch_metrics.update({k: v for k, v in task_epoch_metrics.items() if k not in reserved})
        epoch_results = {f"train_{k}": v for k, v in raw_epoch_metrics.items()}
        if raw_epoch_metrics:
            epoch_results["train_metric"] = self._post_metrics_to_value(
                result=raw_epoch_metrics,
                stage=Stage.TRAIN,
            )
        if "train_metric" in epoch_results:
            self.state.update_current_metrics({"train_metric": epoch_results["train_metric"]})
        self.state.refresh_epoch_result_metric_sources()
        completed_epoch = self.state.epoch
        task_metrics = freeze_scalar_metrics(epoch_results)
        self.event_listeners.dispatch(
            "epoch_end",
            TaskEpochEndContext(
                completed_epoch=completed_epoch,
                global_step=self.state.global_step,
                epoch_metrics=task_metrics,
            ),
        )
        self.train_avg_bank.reset()
        return freeze_scalar_metrics(
            {
                **epoch_results,
                "train_loss": epoch_results.get("train_loss", self.state.current_train_loss),
                "val_metric": self.state.current_val_metric,
                "test_metric": self.state.current_test_metric,
                "val_metric_source": self.state.epoch_result_val_metric_source,
                "test_metric_source": self.state.epoch_result_test_metric_source,
            }
        )

    def _resolve_evaluation_loaders(
        self,
    ) -> Tuple[list[tuple[Optional[str], DataLoader]], list[tuple[Optional[str], DataLoader]]]:
        return (
            resolve_loader_group(self.task.val_loader, group_name="validation"),
            resolve_loader_group(self.task.test_loader, group_name="test"),
        )

    def _node_aligned_output_keys(self) -> tuple[str, ...]:
        keys = getattr(self.task, "node_aligned_output_keys", None)
        if keys is None:
            keys = self._node_aligned_output_key_names
        return tuple(keys or ())

    def _prepare_evaluation_loader_snapshot(
        self,
        val_loaders: list[tuple[Optional[str], DataLoader]],
        test_loaders: list[tuple[Optional[str], DataLoader]],
    ) -> tuple[list[tuple[Optional[str], DataLoader]], list[tuple[Optional[str], DataLoader]]]:
        """Resolve one synchronized, pass-local evaluation loader snapshot."""
        groups = ((Stage.VAL, val_loaders), (Stage.TEST, test_loaders))
        manifest = [(stage.value, loader_name) for stage, loaders in groups for loader_name, _ in loaders]
        if self.config.distributed and dist.is_available() and dist.is_initialized():
            gathered_manifests = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered_manifests, manifest)
            if any(item != gathered_manifests[0] for item in gathered_manifests[1:]):
                raise RuntimeError(
                    "DDP evaluation loader manifest mismatch across ranks: "
                    f"manifests={gathered_manifests}. Resolve the same val/test loader topology on every rank."
                )

        node_aligned_keys = self._node_aligned_output_keys()
        prepared_groups = []
        for stage, loaders in groups:
            prepared = [
                (
                    loader_name,
                    prepare_eval_loader_for_ddp(
                        data_loader,
                        enabled=self.config.ddp_eval_dedup,
                        stage=stage.value,
                        loader_name=loader_name,
                        distributed=self.config.distributed,
                        node_aligned_output_keys=node_aligned_keys,
                    ),
                )
                for loader_name, data_loader in loaders
            ]
            prepared_groups.append(prepared)
        return prepared_groups[0], prepared_groups[1]

    def _evaluate_loader_group(
        self,
        model: nn.Module,
        loaders: list[tuple[Optional[str], DataLoader]],
        stage: Stage,
        model_variant: Literal["standard", "ema"] = "standard",
    ) -> Optional[StageEvaluation]:
        loader_results: list[LoaderEvaluation] = []
        grouped_metrics: Dict[str, Dict[str, Any]] = {}
        for loader_index, (loader_name, data_loader) in enumerate(loaders):
            total_batches = len(data_loader)
            self.observers.dispatch(
                "evaluation_started",
                EvaluationStartedFact(
                    epoch=self.state.epoch,
                    global_step=self.state.global_step,
                    total_batches=total_batches,
                    evaluation_stage=stage.value,
                    loader_name=loader_name,
                    loader_index=(None if len(loaders) == 1 and loader_name is None else loader_index),
                    model_variant=model_variant,
                ),
            )
            metrics = self._evaluate_loader(
                model=model,
                data_loader=data_loader,
                stage=stage,
                total_batches=total_batches,
            )
            loader_results.append(LoaderEvaluation(name=loader_name, metrics=metrics))
            if loader_name is not None:
                grouped_metrics[loader_name] = metrics

        if not loader_results:
            return None
        result: Dict[str, Any]
        if len(loader_results) == 1 and loader_results[0].name is None:
            result = dict(loader_results[0].metrics)
        else:
            result = grouped_metrics
        score = self._post_metrics_to_value(result=result, stage=stage)
        return StageEvaluation(stage=stage, loaders=tuple(loader_results), score=score)

    def _evaluate_model(
        self,
        model: nn.Module,
        val_loaders: list[tuple[Optional[str], DataLoader]],
        test_loaders: list[tuple[Optional[str], DataLoader]],
        model_variant: str,
    ) -> ModelEvaluation:
        stages = []
        for loaders, stage in ((val_loaders, Stage.VAL), (test_loaders, Stage.TEST)):
            stage_result = self._evaluate_loader_group(model, loaders, stage, model_variant)
            if stage_result is not None:
                stages.append(stage_result)
        return ModelEvaluation(variant=model_variant, stages=tuple(stages))

    @contextmanager
    def _evaluation_model(self, model: nn.Module, use_ema: bool) -> Iterator[nn.Module]:
        uses_sf = bool(self._optim_runtime is not None and self._optim_runtime.uses_schedule_free)
        is_logical_model = unwrap_logical_model(model) is unwrap_logical_model(self.model) if uses_sf else False
        if uses_sf:

            def _validate_sf_eval() -> tuple[str, bool]:
                if use_ema:
                    raise ValueError("EMA evaluation (use_ema=True) is unsupported for ScheduleFreeAdamW.")
                return ("schedule_free_adamw", is_logical_model)

            active_dist = self.config.distributed and dist.is_available() and dist.is_initialized()
            dispatch_protected_boundary(
                _validate_sf_eval,
                distributed=active_dist,
                requires_settlement=active_dist,
                boundary_name="evaluation model selection",
            )

        sf_cm = (
            self._optim_runtime.eval_mode()
            if (uses_sf and is_logical_model and self._optim_runtime is not None)
            else nullcontext()
        )
        ctx = self._ema_offload_ctx
        with sf_cm:
            if not self.config.distributed or not ctx.uses_swap(model, use_ema):
                with ctx(model, use_ema) as active:
                    yield active
                return

            # Keep the model local. Only report success or failure to the other ranks.
            with ExitStack() as stack:
                active = model

                def install() -> None:
                    nonlocal active
                    active = stack.enter_context(ctx(model, use_ema))

                dispatch_protected_boundary(
                    install, distributed=True, requires_settlement=True, boundary_name="EMA installation"
                )
                yield active
                # On entry or loader failure the stack unwinds locally. Only a normal
                # return can safely coordinate restoration with the other ranks.
                try:
                    dispatch_protected_boundary(
                        stack.close, distributed=True, requires_settlement=True, boundary_name="EMA restoration"
                    )
                except BaseException:
                    ctx.invalidate()
                    raise

    def evaluate(self, model: nn.Module = None, use_ema: bool = False) -> EvaluationResult:
        self._ema_offload_ctx.check_ready()
        base_model = self.model if model is None else model
        val_loaders, test_loaders = self._resolve_evaluation_loaders()
        val_loaders, test_loaders = self._prepare_evaluation_loader_snapshot(val_loaders, test_loaders)
        with self._evaluation_model(model=base_model, use_ema=use_ema) as eval_model:
            model_result = self._evaluate_model(
                eval_model,
                val_loaders,
                test_loaders,
                "ema" if use_ema else "standard",
            )
            return EvaluationResult(models=(model_result,))

    def evaluate_all_models(
        self,
        val_loaders: Optional[list[tuple[Optional[str], DataLoader]]] = None,
        test_loaders: Optional[list[tuple[Optional[str], DataLoader]]] = None,
    ) -> EvaluationResult:
        self._ema_offload_ctx.check_ready()
        if val_loaders is None or test_loaders is None:
            val_loaders, test_loaders = self._resolve_evaluation_loaders()
            val_loaders, test_loaders = self._prepare_evaluation_loader_snapshot(val_loaders, test_loaders)

        with self._evaluation_model(model=self.model, use_ema=False) as eval_model:
            standard_result = self._evaluate_model(eval_model, val_loaders, test_loaders, "standard")
        model_results = [standard_result]
        if self.ema_model is not None:
            with self._evaluation_model(model=self.model, use_ema=True) as eval_model:
                ema_result = self._evaluate_model(eval_model, val_loaders, test_loaders, "ema")
            model_results.append(ema_result)
        return EvaluationResult(models=tuple(model_results))

    def evaluate_loader(
        self,
        data_loader: DataLoader,
        stage: Stage | str = Stage.VAL,
        model: Optional[nn.Module] = None,
        use_ema: bool = False,
        loader_name: Optional[str] = None,
    ) -> EvaluationResult:
        stage = validate_eval_stage(stage)
        self._ema_offload_ctx.check_ready()
        base_model = self.model if model is None else model
        prepared_loader = prepare_eval_loader_for_ddp(
            data_loader,
            enabled=self.config.ddp_eval_dedup,
            stage=stage.value,
            loader_name=loader_name,
            distributed=self.config.distributed,
            node_aligned_output_keys=self._node_aligned_output_keys(),
        )

        with self._evaluation_model(model=base_model, use_ema=use_ema) as eval_model:
            stage_result = self._evaluate_loader_group(
                eval_model,
                [(loader_name, prepared_loader)],
                stage,
                "ema" if use_ema else "standard",
            )
            assert stage_result is not None
            return EvaluationResult(
                models=(ModelEvaluation(variant="ema" if use_ema else "standard", stages=(stage_result,)),)
            )

    def _evaluate_loader(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        stage: Stage | str = Stage.VAL,
        *,
        total_batches: Optional[int] = None,
    ) -> Dict[str, Any]:
        stage = validate_eval_stage(stage)
        total_batches = len(data_loader) if total_batches is None else total_batches

        eval_avg_bank = AvgBank()
        has_batch_cache = self.task.has_implemented("batch_cache")
        has_epoch_metric = self.task.has_implemented("epoch_metric")
        use_tensor_bank_for_eval = has_batch_cache and has_epoch_metric
        eval_tensor_bank = TensorBank(logger=self.logger) if use_tensor_bank_for_eval else None
        eval_runtime = getattr(data_loader, "dedup_runtime", None) or EvalDedupRuntime(enabled=False)

        has_progress_tick = self.observers.has("progress_tick")
        has_table_update = self.observers.has("table_update")
        has_eval_batch_committed = self.observers.has("evaluation_batch_committed")
        raw_print_freq = getattr(self.config, "print_freq", 10)
        print_freq = raw_print_freq if isinstance(raw_print_freq, int) and raw_print_freq > 0 else 10
        last_table_avg_metrics: Optional[Dict[str, Any]] = None
        last_table_batch_idx = -1
        last_processed_batch_idx = -1

        with preserve_module_modes(model):
            model.eval()
            with torch.no_grad():
                for batch_idx, batch_data in enumerate(data_loader):
                    last_processed_batch_idx = batch_idx
                    batch_data, control = unwrap_eval_batch(batch_data)
                    batch_data = self._prepare_batch(batch_data)
                    eval_ctx = (
                        BatchContext(stage=stage, batch_index=batch_idx, total_batches=total_batches)
                        if self._batch_ctx_usage.forward
                        else None
                    )
                    out, batch_data = forward_batch(self.task, model, batch_data, eval_ctx)

                    if control.all_duplicate:
                        metric_entries: list[tuple[str, float, Any]] = []
                    else:
                        raw_batch_metrics = self.task.batch_metric(out, batch_data)
                        metric_entries = _extract_metric_entries(raw_batch_metrics)
                        for key, value, raw_count in metric_entries:
                            eval_avg_bank.add(key, value, raw_count)
                        if eval_tensor_bank:
                            eval_tensor_bank.add(self.task.batch_cache(out, batch_data))

                    if has_eval_batch_committed:
                        self.observers.dispatch(
                            "evaluation_batch_committed",
                            EvaluationBatchCommittedFact(
                                stage=stage,
                                epoch=self.state.epoch,
                                global_step=self.state.global_step,
                                batch_index=batch_idx,
                                total_batches=total_batches,
                            ),
                        )

                    completed_batch = batch_idx + 1
                    is_eval_update_tick = (
                        has_table_update
                        and total_batches > 0
                        and (completed_batch % print_freq == 0 or completed_batch == total_batches)
                    )
                    if has_progress_tick or is_eval_update_tick:
                        scalar_batch_metrics = {key: value for key, value, _ in metric_entries}
                        avg_metrics = (
                            eval_runtime.gather_avg_bank(eval_avg_bank, self.config.distributed, self.device)
                            if is_eval_update_tick
                            else None
                        )
                        if avg_metrics is not None:
                            last_table_avg_metrics = avg_metrics
                            last_table_batch_idx = batch_idx
                        tick_fact = ProgressTickFact(
                            stage=stage,
                            epoch=self.state.epoch,
                            global_step=self.state.global_step,
                            batch_index=batch_idx,
                            total_batches=total_batches,
                            batch_metrics=freeze_scalar_metrics(scalar_batch_metrics),
                            average_metrics=(freeze_scalar_metrics(avg_metrics) if avg_metrics is not None else None),
                            lr=None,
                        )
                        if has_progress_tick:
                            self.observers.dispatch("progress_tick", tick_fact)
                        if is_eval_update_tick:
                            self.observers.dispatch("table_update", tick_fact)

            if last_table_avg_metrics is not None and last_table_batch_idx == last_processed_batch_idx:
                avg_metrics = last_table_avg_metrics
            else:
                avg_metrics = eval_runtime.gather_avg_bank(eval_avg_bank, self.config.distributed, self.device)
            if use_tensor_bank_for_eval and eval_tensor_bank:
                gathered_cache = eval_runtime.gather_tensor_bank(eval_tensor_bank, self.config.distributed, self.device)
                task_epoch_metrics = self.task.epoch_metric(gathered_cache)
                if task_epoch_metrics:
                    avg_metrics.update(task_epoch_metrics)

            return avg_metrics

    def _update_best_model_state(self, evaluation: EvaluationResult) -> Tuple[bool, Optional[Dict[str, Any]]]:
        tracker = self.best_model_tracker
        if not tracker:
            return False, None

        previous_best = BestMetricSnapshot(
            metric=getattr(tracker, "best_metric", None),
            epoch=getattr(tracker, "best_epoch", 0),
            step=getattr(tracker, "best_step", 0),
        )

        target_key = getattr(tracker, "target", None)
        if not target_key:
            return False, previous_best
        current_val = evaluation.target_value(target_key)
        if current_val is None:
            self.logger.debug(
                "BestModelTracker skipped: target=%r default=skip_compare_and_checkpoint epoch=%s step=%s.",
                target_key,
                self.state.epoch,
                self.state.global_step,
            )
            return False, previous_best

        monitored_metric = qt.ensure_scala(current_val)
        if not tracker.update(monitored_metric, self.state.epoch, self.state.global_step):
            return False, previous_best

        # It's a new best model, update the state
        self.state.project_best(tracker)
        self.state.best_model_metrics_snapshot = evaluation.to_dict()
        return True, previous_best

    def _run_evaluation_and_update(self) -> EarlyStopDecision:
        val_loaders, test_loaders = self._resolve_evaluation_loaders()
        val_loaders, test_loaders = self._prepare_evaluation_loader_snapshot(val_loaders, test_loaders)

        interval_metrics = self._gather_train_metrics(self.interval_avg_bank)
        self.interval_avg_bank.reset()

        evaluation = self.evaluate_all_models(val_loaders, test_loaders)
        training = None
        if interval_metrics:
            training = TrainingResult(
                metrics=dict(interval_metrics),
                score=self._post_metrics_to_value(result=interval_metrics, stage=Stage.TRAIN),
            )
            evaluation = EvaluationResult(models=evaluation.models, training=training)

        state_metrics: Dict[str, Any] = {}
        if training is not None:
            state_metrics["train_metric"] = training.score
        for target, key in (("val_metric", "val_metric"), ("test_metric", "test_metric")):
            value = evaluation.target_value(target)
            if value is not None:
                state_metrics[key] = value
        self.state.update_current_metrics(state_metrics, is_evaluation_boundary=True)

        is_best = False
        previous_best = None
        context: Optional[TaskValidationContext] = None

        def _run_pre_control_phase() -> tuple[Any, ...]:
            nonlocal is_best, previous_best, context
            is_best, previous_best = self._update_best_model_state(evaluation)
            context = TaskValidationContext(
                epoch=self.state.epoch,
                global_step=self.state.global_step,
                evaluation=evaluation,
                is_best=is_best,
                previous_best=previous_best,
                lr=self._get_current_lr(),
            )
            self.event_listeners.dispatch("validation", context)
            scheduler_action = (
                self._optim_runtime.on_validation_end(context) if self._optim_runtime is not None else None
            )
            tracker = self.best_model_tracker
            target_key = getattr(tracker, "target", None) if tracker is not None else None
            current_val = evaluation.target_value(target_key) if target_key else None
            current_scalar = qt.ensure_scala(current_val) if current_val is not None else None
            best_metric = getattr(tracker, "best_metric", None) if tracker is not None else None
            return (target_key, current_scalar, is_best, best_metric, scheduler_action)

        requires_settlement = (
            self.early_stop_controller is not None or self.hooks.has_collective_capable_validation_hook
        )
        dispatch_protected_boundary(
            _run_pre_control_phase,
            distributed=self.config.distributed,
            requires_settlement=requires_settlement,
            boundary_name="validation listener/scheduler dispatch",
        )
        assert context is not None
        decision = EarlyStopDecision()
        if self.early_stop_controller is not None:
            decision = self.early_stop_controller.decide(context, distributed=self.config.distributed)
        self.hooks.dispatch_after_validation(
            ValidationHookContext(
                epoch=self.state.epoch,
                global_step=self.state.global_step,
                evaluation=evaluation,
                is_best=is_best,
                previous_best=previous_best,
                latest_train_loss=self.state.current_train_loss,
            )
        )
        self.observers.dispatch(
            "evaluation_committed",
            EvaluationCommittedFact(
                epoch=self.state.epoch,
                global_step=self.state.global_step,
                evaluation=evaluation,
                is_best=is_best,
                previous_best=previous_best,
                lr=self._get_current_lr(),
            ),
        )
        return decision

    def _finalize_training_boundary(
        self,
        *,
        did_optimizer_step: bool,
        is_epoch_end: bool,
    ) -> Optional[BoundaryStop]:
        """Finalize one processed training boundary in temporal order."""
        periodic_boundary = is_epoch_end if self.config.run_mode == RunMode.EPOCH else did_optimizer_step
        periodic_eval = self._check_run_period(self.config.eval_interval, is_epoch_end) if periodic_boundary else False

        reached_max_steps = self.config.max_steps is not None and self.state.global_step >= self.config.max_steps
        reaches_max_epochs = (
            is_epoch_end and self.config.max_epochs is not None and self.state.epoch + 1 >= self.config.max_epochs
        )
        hard_limit_reached = reached_max_steps or reaches_max_epochs
        should_eval = periodic_eval or (hard_limit_reached and self.config.completion_eval)

        if should_eval:
            has_nan_failure = self.state.current_train_loss is not None and math.isnan(self.state.current_train_loss)
            if self.config.distributed:
                local_nan = torch.tensor([int(has_nan_failure)], dtype=torch.int64, device=self.device)
                gathered_nan = [torch.empty_like(local_nan) for _ in range(dist.get_world_size())]
                dist.all_gather(gathered_nan, local_nan)
                nan_source_ranks = [rank for rank, flag in enumerate(gathered_nan) if int(flag.item())]
                has_nan_failure = bool(nan_source_ranks)
            else:
                nan_source_ranks = [0] if has_nan_failure else []
            if has_nan_failure:
                self.logger.error(
                    f"NaN detected before evaluation on ranks={nan_source_ranks} "
                    f"at epoch={self.state.epoch}, step={self.state.global_step}."
                )
                raise NaNDetectedError("NaN detected before periodic evaluation/checkpoint boundary.")

        if is_epoch_end:
            self.state.mark_epoch_end_eval_trigger(eval_triggered=should_eval)

        keep_eval = False
        use_boundary_eval = bool(
            (should_eval or hard_limit_reached)
            and self._optim_runtime is not None
            and self._optim_runtime.uses_schedule_free
        )
        boundary_eval_cm = (
            self._optim_runtime.eval_mode(restore_predicate=lambda: not keep_eval)
            if use_boundary_eval and self._optim_runtime is not None
            else nullcontext()
        )

        with boundary_eval_cm:
            if should_eval:
                if periodic_eval:
                    self.logger.debug(
                        f"eval trigger: run_mode={self.config.run_mode}, global_step={self.state.global_step}, epoch={self.state.epoch}, is_epoch_end={is_epoch_end}"
                        f"\n eval_interval={self.config.eval_interval}"
                    )
                eval_decision = self._run_evaluation_and_update()
            else:
                eval_decision = EarlyStopDecision()

            periodic_early_stop = eval_decision.should_stop
            terminal_candidate = hard_limit_reached or periodic_early_stop
            keep_eval = terminal_candidate

            boundary_context = RunnerBoundaryContext(
                epoch=self.state.epoch,
                global_step=self.state.global_step,
                run_mode=self.config.run_mode,
                did_optimizer_step=did_optimizer_step,
                is_epoch_end=is_epoch_end,
                terminal_candidate=terminal_candidate,
                latest_train_loss=self.state.current_train_loss,
            )
            epoch_metrics = None
            if is_epoch_end:

                def finalize_epoch() -> None:
                    nonlocal epoch_metrics
                    epoch_metrics = self._finalize_epoch()

                # Settle rank-local task failures before checkpoint collectives.
                dispatch_protected_boundary(
                    finalize_epoch,
                    distributed=self.config.distributed,
                    requires_settlement=self.config.distributed,
                    boundary_name="epoch finalization",
                )

            self.hooks.dispatch_at_boundary_cursor(boundary_context)

        if is_epoch_end:
            self.state.epoch += 1
            self.state.batch_idx_in_epoch = 0
            epoch_fact = EpochCommittedFact(
                completed_epoch=boundary_context.epoch,
                next_epoch=self.state.epoch,
                global_step=self.state.global_step,
                epoch_metrics=epoch_metrics,
            )
            self.hooks.dispatch_after_epoch_commit(boundary_context)
            self.observers.dispatch("epoch_committed", epoch_fact)

        if self._reached_run_limits():
            return "run_limit"

        if periodic_early_stop:
            source = eval_decision.source or "early_stop"
            message = eval_decision.message or "Early stopping triggered."
            self.logger.debug("[%s] %s", source, message)
            self.observers.dispatch_terminal(
                StopCommittedFact(
                    source=source,
                    message=message,
                    epoch=self.state.epoch,
                    global_step=self.state.global_step,
                ),
                distributed=self.config.distributed,
            )
            return "early_stop"

        return None

    def _reached_run_limits(self) -> bool:
        max_steps_limit = self.config.max_steps if self.config.max_steps is not None else float("inf")
        max_epochs_limit = self.config.max_epochs if self.config.max_epochs is not None else float("inf")

        is_reached = self.state.global_step >= max_steps_limit or self.state.epoch >= max_epochs_limit
        if is_reached:
            self.logger.debug(f"Training loop stopping at epoch {self.state.epoch}, step {self.state.global_step}.")

        return is_reached

    @property
    def optimizer(self) -> Optional[torch.optim.Optimizer]:
        return None if self._optim_runtime is None else self._optim_runtime.optimizer

    @staticmethod
    def _return_no_lr() -> None:
        return None

    def _handle_post_optimizer_step(self) -> None:
        if self._optim_runtime is not None:
            self._optim_runtime.after_update(self.state.global_step)

        gc_freq = self.config.gc_freq
        if gc_freq is None or gc_freq <= 0:
            return

        completed_step = self.state.global_step
        if completed_step % gc_freq != 0:
            return

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _finalize_optimizer_step(self) -> bool:
        self.state.global_step += 1

        if self.ema_model is not None:
            self.ema_model.update()

        self._handle_post_optimizer_step()
        return True

    def _is_accum_window_start(self) -> bool:
        batch_idx_zero = self.state.batch_idx_in_epoch - 1
        return batch_idx_zero % self.accum_grad == 0

    def _should_step_optimizer(self, total_batches: int) -> bool:
        batch_idx_zero = self.state.batch_idx_in_epoch - 1
        is_accum_boundary = (batch_idx_zero + 1) % self.accum_grad == 0
        is_epoch_end = self.state.batch_idx_in_epoch >= total_batches
        return is_accum_boundary or is_epoch_end

    def _accum_grad_divisor(self) -> tuple[float, bool]:
        count = float(self._current_accum_loss_count)
        if not self.config.distributed:
            return count, self._has_invalid_accum_count
        packed = torch.tensor(
            [count, float(self._has_invalid_accum_count)],
            device=self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        total, invalid = packed.tolist()
        return total / dist.get_world_size(), bool(invalid)

    def _apply_train_step(
        self,
        backward_loss: torch.Tensor,
        terms: dict[str, tuple[torch.Tensor, float]],
        invalid_count: bool,
        total_batches: int,
    ) -> bool:
        if not self.has_accum_grad or self._is_accum_window_start():
            self._zero_grad()
            if self.has_accum_grad:
                self._current_accum_loss_count = 0.0
                self._has_invalid_accum_count = False
        backward_loss.backward()

        if self.has_accum_grad:
            self._current_accum_loss_count += terms["loss"][1]
            self._has_invalid_accum_count |= invalid_count
            if not self._should_step_optimizer(total_batches):
                return False
            divisor, has_invalid_count = self._accum_grad_divisor()
            self._current_accum_loss_count = 0.0
            self._has_invalid_accum_count = False
            if has_invalid_count or not math.isfinite(divisor) or divisor <= 0:
                raise ValueError(
                    "task.batch_loss['loss'] must provide a finite non-negative sample count with a positive "
                    "accumulation window total during training "
                    f"(epoch={self.state.epoch + 1}, batch_idx={self.state.batch_idx_in_epoch})."
                )

            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.div_(divisor)

        if self.config.clip_grad is not None:
            clip_grad_norm_(self.model.parameters(), self.config.clip_grad)
        self._optimizer_step()
        return self._finalize_optimizer_step()

    def _train_one_batch(
        self, batch_data: Any, total_batches: int, emit_events: bool = True
    ) -> Tuple[Dict[str, float], bool]:
        state = self.state
        batch_idx = state.batch_idx_in_epoch - 1
        batch_start_time = time.time()

        usage = self._batch_ctx_usage
        batch_ctx = None
        if usage.forward or usage.loss:
            batch_ctx = BatchContext(
                stage=Stage.TRAIN,
                epoch=state.epoch,
                global_step=state.global_step,
                batch_index=batch_idx,
                total_batches=total_batches,
                optim_phase=None if self._optim_runtime is None else self._optim_runtime.phase_info(),
            )
        batch_data = self._prepare_batch(batch_data)
        out, batch_data = forward_batch(self.task, self.model, batch_data, batch_ctx if usage.forward else None)

        raw_batch_metrics = self.task.batch_metric(out, batch_data)
        if self.train_tensor_bank:
            self.train_tensor_bank.add(self.task.batch_cache(out, batch_data))

        if usage.loss:
            losses = self.task.batch_loss(out, batch_data, self.loss_fn, ctx=batch_ctx)
        else:
            losses = self.task.batch_loss(out, batch_data, self.loss_fn)
        try:
            terms, backward_loss, invalid_count = prepare_training_loss(
                losses,
                schema=self._loss_schema,
                distributed=self.config.distributed,
                device=self.device,
                accumulating=self.has_accum_grad,
            )
        except ValueError as exc:
            raise ValueError(f"{exc} (epoch={state.epoch + 1}, batch_idx={state.batch_idx_in_epoch}).") from exc
        if self._loss_schema is None:
            self._loss_schema = tuple(terms)
        local_values = {key: value.item() for key, (value, _) in terms.items()}
        excluded_keys = ("loss", "batch_time") if emit_events else ("loss",)
        metric_entries = _extract_metric_entries(raw_batch_metrics, exclude_keys=(*excluded_keys, *terms))
        batch_metrics = {key: value for key, value, _ in metric_entries}
        batch_metrics.update(local_values)
        batch_metrics["loss"] = sum(local_values.values())
        did_optimizer_step = self._apply_train_step(backward_loss, terms, invalid_count, total_batches)
        self.state.current_train_loss = batch_metrics["loss"]

        if not emit_events:
            return batch_metrics, did_optimizer_step

        batch_time = time.time() - batch_start_time
        state.total_train_time += batch_time
        batch_metrics["batch_time"] = batch_time

        for key, value, raw_count in metric_entries:
            count = qt.ensure_scala(raw_count)
            self.train_avg_bank.add(key, value, count)
            self.interval_avg_bank.add(key, value, count)
        for key, (_, count) in terms.items():
            self.train_avg_bank.add(key, local_values[key], count)
            self.interval_avg_bank.add(key, local_values[key], count)
        self.train_avg_bank.add("batch_time", batch_time, 1.0)
        self.interval_avg_bank.add("batch_time", batch_time, 1.0)

        current_lr = self._get_current_lr()

        has_task_train_boundary = self.event_listeners.has("train_boundary")
        has_obs_train_boundary = self.observers.has("train_boundary")
        has_progress_tick = self.observers.has("progress_tick")
        is_update_tick = (
            state.batch_idx_in_epoch % self.config.print_freq == 0 or state.batch_idx_in_epoch == total_batches
        )
        is_table_due = is_update_tick and self.observers.has("table_update")

        frozen_batch_metrics = (
            freeze_scalar_metrics(batch_metrics)
            if (has_task_train_boundary or has_obs_train_boundary or has_progress_tick or is_table_due)
            else None
        )

        if has_task_train_boundary:
            self.event_listeners.dispatch(
                "train_boundary",
                TaskTrainBoundaryContext(
                    epoch=self.state.epoch,
                    global_step=self.state.global_step,
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    did_optimizer_step=did_optimizer_step,
                    lr=current_lr,
                    batch_metrics=frozen_batch_metrics,
                ),
            )

        if has_obs_train_boundary:
            self.observers.dispatch(
                "train_boundary",
                TrainBoundaryCommittedFact(
                    epoch=self.state.epoch,
                    global_step=self.state.global_step,
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    did_optimizer_step=did_optimizer_step,
                    batch_metrics=frozen_batch_metrics,
                    lr=current_lr,
                ),
            )

        if has_progress_tick or is_table_due:
            progress_avg_metrics = self._gather_train_metrics(self.train_avg_bank) if is_table_due else None
            tick_fact = ProgressTickFact(
                stage=Stage.TRAIN,
                epoch=self.state.epoch,
                global_step=self.state.global_step,
                batch_index=batch_idx,
                total_batches=total_batches,
                batch_metrics=frozen_batch_metrics,
                average_metrics=(
                    freeze_scalar_metrics(progress_avg_metrics) if progress_avg_metrics is not None else None
                ),
                lr=current_lr,
            )
            if has_progress_tick:
                self.observers.dispatch("progress_tick", tick_fact)
            if is_table_due:
                self.observers.dispatch("table_update", tick_fact)
        if self._should_reset_avg_after_warmup:
            self._reset_avg_after_warmup()

        return batch_metrics, did_optimizer_step

    def _training_loop(self) -> Optional[BoundaryStop]:
        _validate_training_cursor(self.state.batch_idx_in_epoch, len(self.train_loader))
        if self._reached_run_limits():
            return None
        if self._optim_runtime is not None:
            self._optim_runtime.enter_train_mode(self.model)
        while True:
            if self._reached_run_limits():
                return None

            self._start_new_epoch()
            total_batches = len(self.train_loader)
            start_batch_idx = self.state.batch_idx_in_epoch

            for batch_idx, batch_data in _iter_training_batches(self.train_loader, start_batch_idx):
                self.state.batch_idx_in_epoch = batch_idx + 1
                _, did_optimizer_step = self._train_one_batch(batch_data, total_batches, emit_events=True)

                is_natural_epoch_end = self.state.batch_idx_in_epoch >= total_batches
                end_epoch_requested = False
                if did_optimizer_step and self.hooks.has_optimizer_step_end_hook:

                    def _dispatch_step_end() -> bool:
                        directive = self.hooks.dispatch_optimizer_step_end(
                            OptimizerStepEndContext(
                                epoch=self.state.epoch,
                                global_step=self.state.global_step,
                                is_natural_epoch_end=is_natural_epoch_end,
                            )
                        )
                        return directive.end_epoch

                    end_epoch_requested = bool(
                        dispatch_protected_boundary(
                            _dispatch_step_end,
                            distributed=self.config.distributed,
                            requires_settlement=self.config.distributed,
                            boundary_name="optimizer_step_end hook dispatch",
                        )
                    )
                is_epoch_end = is_natural_epoch_end or end_epoch_requested
                if did_optimizer_step or is_epoch_end:
                    boundary_stop = self._finalize_training_boundary(
                        did_optimizer_step=did_optimizer_step,
                        is_epoch_end=is_epoch_end,
                    )
                    if boundary_stop is not None:
                        return boundary_stop
                    if end_epoch_requested and not is_natural_epoch_end:
                        break

    def run(self) -> Optional[BoundaryStop]:
        self._ema_offload_ctx.check_ready()
        if self.loss_fn is None:
            raise ValueError("RunningAgent.run() requires a non-null loss_fn for training mode")
        if self._optim_runtime is None:
            raise ValueError("RunningAgent.run() requires a non-null optimizer for training mode")

        max_epochs_limit = self.config.max_epochs if self.config.max_epochs is not None else float("inf")
        max_steps_limit = self.config.max_steps if self.config.max_steps is not None else float("inf")
        self.logger.info(
            f"Starting training (mode={self.config.run_mode.value}, "
            f"eval_interval={self.config.eval_interval}, "
            f"accum_grad={self.config.accum_grad}, "
            f"max_epochs={max_epochs_limit}, "
            f"max_steps={max_steps_limit})"
        )

        boundary_stop = self._training_loop()
        self._optim_runtime.enter_eval_mode()

        if boundary_stop != "early_stop":
            if self.state.global_step >= max_steps_limit:
                self.logger.debug(f"Reached max_steps={max_steps_limit}")
            elif self.state.epoch >= max_epochs_limit:
                self.logger.debug(f"Reached max_epochs={max_epochs_limit}")

        return boundary_stop
