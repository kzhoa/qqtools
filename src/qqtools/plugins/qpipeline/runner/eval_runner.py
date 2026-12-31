from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import qqtools as qt

from ..entry_utils.type_qconfig import qConfig
from ..qlogger import ConsoleLogger
from ..task.qtask import qTaskBase
from ..types import BatchContext, Stage
from .runner_utils.avgbank import AvgBank
from .runner_utils.common import _getattr_or_default, forward_batch, move_batch_to_device
from .runner_utils.ddpdeduper import (
    EvalDedupRuntime,
    prepare_eval_loader_for_ddp,
    resolve_loader_is_graph,
    unwrap_eval_batch,
)
from .runner_utils.evaluation import (
    EvaluationResult,
    LoaderEvaluation,
    ModelEvaluation,
    StageEvaluation,
    validate_eval_stage,
)
from .runner_utils.hook_binding import bind_post_metrics_to_value, resolve_batch_forward_accepts_ctx
from .runner_utils.tensorbank import TensorBank

__all__ = ["evaluate_runner", "infer_runner"]


def normalize_output_dict(out: Any) -> Dict[str, Any]:
    if isinstance(out, dict):
        return dict(out)
    return {"preds": out}


def extract_auxiliary_output_fields(batch_data: Any) -> Dict[str, Any]:
    labels = None
    if isinstance(batch_data, dict) and "y" in batch_data:
        labels = batch_data["y"]
    elif hasattr(batch_data, "y"):
        labels = batch_data.y

    return {"labels": labels} if labels is not None else {}


def _resolve_eval_dedup_meta(args: Any, dataloader: DataLoader) -> tuple[bool, bool, tuple[str, ...]]:
    runner_cfg = _getattr_or_default(args, "runner")
    task_cfg = _getattr_or_default(args, "task")
    enabled = bool(_getattr_or_default(runner_cfg, "ddp_eval_dedup", True))
    is_graph = resolve_loader_is_graph(dataloader)
    node_aligned_output_keys = tuple(_getattr_or_default(task_cfg, "node_aligned_output_keys", tuple()))
    return enabled, is_graph, node_aligned_output_keys


def _prepare_eval_loader(dataloader: DataLoader, args: Any, *, distributed: Optional[bool] = None):
    if distributed is None:
        distributed = bool(_getattr_or_default(args, "distributed", False))
    else:
        distributed = bool(distributed)
    enabled, _, node_aligned_output_keys = _resolve_eval_dedup_meta(args, dataloader)
    return prepare_eval_loader_for_ddp(
        dataloader,
        enabled=enabled,
        stage="eval",
        loader_name=None,
        distributed=distributed,
        node_aligned_output_keys=node_aligned_output_keys,
    )


def _build_output_bank_result(
    *,
    output_bank: TensorBank,
    distributed: bool,
    device: torch.device,
    runtime: Optional[EvalDedupRuntime],
) -> Optional[Dict[str, Any]]:
    if runtime is not None:
        return runtime.gather_output_bank(output_bank, distributed, device)

    gathered_outputs = output_bank.gather(distributed, device)
    if distributed and qt.qdist.get_rank() != 0:
        return None
    return gathered_outputs


def _get_runtime(loader: DataLoader) -> Optional[EvalDedupRuntime]:
    return getattr(loader, "dedup_runtime", None)


def _build_logger(rank: int, logger):
    if logger is not None:
        return logger
    return ConsoleLogger(rank=rank) if rank == 0 else None


def _try_len(dataloader: DataLoader) -> Optional[int]:
    try:
        return len(dataloader)
    except TypeError:
        return None


def evaluate_runner(
    model: nn.Module,
    task: qTaskBase,
    dataloader: DataLoader,
    args: Optional[qConfig] = None,
    return_outputs: bool = False,
    logger=None,
    *,
    stage: Stage | str = Stage.TEST,
) -> Optional[EvaluationResult]:
    if args is None:
        raise ValueError("The 'args' parameter is required to configure the runner.")
    stage = validate_eval_stage(stage)
    post_metrics_to_value = bind_post_metrics_to_value(task)
    forward_accepts_ctx = resolve_batch_forward_accepts_ctx(task)

    dataloader = _prepare_eval_loader(dataloader, args)
    total_batches = _try_len(dataloader) if forward_accepts_ctx else None
    runtime = _get_runtime(dataloader)
    device = _getattr_or_default(args, "device", lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    rank = _getattr_or_default(args, "rank", 0)
    distributed = _getattr_or_default(args, "distributed", False)
    logger = _build_logger(rank, logger)

    model.to(device)
    was_training = model.training

    eval_avg_bank = AvgBank()
    has_batch_cache = task.has_implemented("batch_cache")
    has_epoch_metric = task.has_implemented("epoch_metric")
    use_tensor_bank_for_eval = has_batch_cache and has_epoch_metric
    eval_tensor_bank = TensorBank(logger=logger) if use_tensor_bank_for_eval else None
    eval_output_bank = TensorBank(logger=logger) if return_outputs else None

    try:
        model.eval()
        with torch.no_grad():
            for batch_idx, raw_batch in enumerate(dataloader):
                batch_data, control = unwrap_eval_batch(raw_batch)
                batch_data = move_batch_to_device(batch_data, device)
                eval_ctx = (
                    BatchContext(stage=stage, batch_index=batch_idx, total_batches=total_batches)
                    if forward_accepts_ctx
                    else None
                )
                out, batch_data = forward_batch(task, model, batch_data, eval_ctx)

                if control.all_duplicate:
                    continue

                raw_batch_metrics = task.batch_metric(out, batch_data)
                eval_avg_bank.update_from_dict(raw_batch_metrics)
                if eval_tensor_bank:
                    eval_tensor_bank.add(task.batch_cache(out, batch_data))
                if eval_output_bank is not None:
                    batch_outputs = normalize_output_dict(out)
                    batch_outputs.update(extract_auxiliary_output_fields(batch_data))
                    eval_output_bank.add(batch_outputs)

                if logger and (batch_idx + 1) % max(_getattr_or_default(args, "print_freq", 10), 1) == 0:
                    logger.info(f"Evaluation progress ({stage.value}): {batch_idx + 1} batches processed")

        if runtime is not None:
            avg_metrics = runtime.gather_avg_bank(eval_avg_bank, distributed, device)
        else:
            avg_metrics = eval_avg_bank.gather_average(distributed, device)
        if use_tensor_bank_for_eval and eval_tensor_bank:
            if runtime is not None:
                gathered_cache = runtime.gather_tensor_bank(eval_tensor_bank, distributed, device)
            else:
                gathered_cache = eval_tensor_bank.gather(distributed, device)
            task_epoch_metrics = task.epoch_metric(gathered_cache)
            if task_epoch_metrics:
                avg_metrics.update(task_epoch_metrics)

        score = post_metrics_to_value(result=avg_metrics, stage=stage)

        outputs = None
        if eval_output_bank is not None:
            outputs = _build_output_bank_result(
                output_bank=eval_output_bank,
                distributed=distributed,
                device=device,
                runtime=runtime,
            )
            if outputs is None:
                return None
        loader = LoaderEvaluation(name=None, metrics=avg_metrics, outputs=outputs)
        stage_result = StageEvaluation(stage=stage, loaders=(loader,), score=score)
        return EvaluationResult(models=(ModelEvaluation(variant="standard", stages=(stage_result,)),))
    finally:
        model.train(was_training)


def infer_runner(
    model: nn.Module,
    task: qTaskBase,
    dataloader: DataLoader,
    args: Optional[Any] = None,
    distributed: bool = False,
    logger=None,
) -> Optional[Dict[str, Any]]:
    if args is None:
        raise ValueError("The 'args' parameter is required to configure the runner.")
    forward_accepts_ctx = resolve_batch_forward_accepts_ctx(task)

    distributed = bool(distributed or _getattr_or_default(args, "distributed", False))
    dataloader = _prepare_eval_loader(dataloader, args, distributed=distributed)
    total_batches = _try_len(dataloader) if forward_accepts_ctx else None
    runtime = _get_runtime(dataloader)
    device = _getattr_or_default(args, "device", lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    rank = _getattr_or_default(args, "rank", 0)
    render_type = _getattr_or_default(args, "render_type", "auto")
    logger = _build_logger(rank, logger)

    model.to(device)
    output_bank = TensorBank(logger=logger)

    try:
        from tqdm import tqdm

        has_tqdm = True
    except ImportError:
        has_tqdm = False

    use_tqdm = has_tqdm and render_type != "plain"
    use_simple_logging = render_type != "plain" and not use_tqdm
    tqdm_total = float("inf") if (forward_accepts_ctx and total_batches is None) else total_batches
    progress_iter = tqdm(dataloader, desc="Inference", dynamic_ncols=True, total=tqdm_total) if use_tqdm else dataloader

    was_training = model.training
    try:
        model.eval()
        try:
            with torch.no_grad():
                for batch_idx, raw_batch in enumerate(progress_iter):
                    batch_data, control = unwrap_eval_batch(raw_batch)
                    batch_data = move_batch_to_device(batch_data, device)
                    infer_ctx = (
                        BatchContext(stage=Stage.INFER, batch_index=batch_idx, total_batches=total_batches)
                        if forward_accepts_ctx
                        else None
                    )
                    out, batch_data = forward_batch(task, model, batch_data, infer_ctx)

                    if control.all_duplicate:
                        continue

                    batch_results = normalize_output_dict(out)
                    batch_results.update(extract_auxiliary_output_fields(batch_data))
                    output_bank.add(batch_results)

                    if use_simple_logging and (batch_idx + 1) % 10 == 0 and logger:
                        logger.info(f"Inference progress: {batch_idx + 1} batches processed")
        except Exception as e:
            if logger:
                logger.error(f"Error during inference: {e}")
            raise

        return _build_output_bank_result(
            output_bank=output_bank,
            distributed=distributed,
            device=device,
            runtime=runtime,
        )
    finally:
        model.train(was_training)
