"""Validate local training means and prepare one scalar for backward."""

import math
import operator
from collections.abc import Mapping
from functools import reduce
from typing import Any

import torch
import torch.distributed as dist

import qqtools as qt

from ...entry_utils.loss import _promote_for_reduction

_Terms = dict[str, tuple[torch.Tensor, float]]


def _parse_terms(losses: Mapping[str, Any]) -> tuple[_Terms, bool]:
    if not isinstance(losses, Mapping) or losses.get("loss") is None:
        raise ValueError("task.batch_loss must return a 'loss' entry during training")
    entry = losses["loss"]
    named = isinstance(entry, Mapping)
    if named:
        if not entry or not all(isinstance(key, str) and key for key in entry):
            raise ValueError("Named loss requires a nonempty mapping with nonempty string keys")
        entries = {f"loss.{key}": entry[key] for key in sorted(entry)}
    else:
        entries = {"loss": entry}

    terms: _Terms = {}
    invalid_count = False
    for key, item in entries.items():
        paired = isinstance(item, (tuple, list))
        if named and (not paired or len(item) != 2):
            raise ValueError(f"{key} must be a (value, count) pair")
        if paired and not item:
            raise ValueError("Training loss cannot be an empty sequence")
        value = item[0] if paired else item
        if not isinstance(value, torch.Tensor):
            raise ValueError("task.batch_loss['loss'] must contain a torch.Tensor during training")
        if value.ndim or not value.is_floating_point() or not value.requires_grad:
            raise ValueError(f"{key} must be a differentiable floating-point scalar tensor")

        raw_count = item[1] if paired and len(item) >= 2 else 1.0
        if getattr(raw_count, "ndim", 0) or getattr(raw_count, "requires_grad", False):
            raise ValueError(f"{key} requires a scalar count independent of gradients")
        count = float(qt.ensure_scala(raw_count))
        if not math.isfinite(count) or count < 0:
            invalid_count = True
            count = 0.0
        terms[key] = value, count
    return terms, invalid_count


def prepare_training_loss(
    losses: Mapping[str, Any],
    *,
    schema: tuple[str, ...] | None,
    distributed: bool,
    device: torch.device,
    accumulating: bool,
) -> tuple[_Terms, torch.Tensor, bool]:
    """Coordinate validation before backward, deferring accumulated counts to window flush."""
    error = ""
    try:
        terms, invalid_count = _parse_terms(losses)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        terms, invalid_count = {}, False
        error = f"{exc}. "

    keys = tuple(terms)
    if accumulating:
        # A streaming window only supports one mean. Agree on structure before
        # each backward, leaving numeric count validation to the window flush.
        malformed = keys != ("loss",)
        if distributed:
            status = torch.tensor(int(malformed), device=device)
            dist.all_reduce(status, op=dist.ReduceOp.SUM)
            malformed = bool(status.item())
        if malformed:
            raise ValueError(
                error + "With gradient accumulation, return one (value, count) pair with a common count "
                "or disable accumulation for independently normalized named losses."
            )
        value, count = terms["loss"]
        return terms, _promote_for_reduction(value) * count, invalid_count

    world_size = dist.get_world_size() if distributed else 1
    if schema is None:
        schemas = [keys] * world_size
        if distributed:
            dist.all_gather_object(schemas, keys)
        if not keys or any(other != keys for other in schemas):
            raise ValueError(error + "Training loss schema must be valid and match across ranks")
        schema = keys

    malformed = keys != schema
    # A later schema error must still participate using the previously agreed shape.
    totals = [0.0] * len(schema) if malformed else [count for _, count in terms.values()]
    invalid = malformed or invalid_count
    if distributed:
        packed = torch.tensor([*totals, float(invalid)], device=device, dtype=torch.float64)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        *totals, invalid = packed.tolist()
    if invalid or not all(map(math.isfinite, totals)) or not any(totals):
        raise ValueError(
            error + "Training loss requires a stable schema, a finite non-negative sample count per term "
            "and finite global totals with at least one positive count."
        )

    if not distributed and keys == ("loss",):
        return terms, terms["loss"][0], False
    contributions = (
        _promote_for_reduction(value) * (count / total * world_size if total else 0.0)
        for (value, count), total in zip(terms.values(), totals)
    )
    return terms, reduce(operator.add, contributions), False
