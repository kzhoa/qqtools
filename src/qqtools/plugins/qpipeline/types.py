from dataclasses import dataclass
from enum import Enum

__all__ = ["Stage", "OptimPhaseInfo", "TrainBatchContext"]


class Stage(str, Enum):
    """Execution stage supplied by qpipeline runtime callers."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


@dataclass(kw_only=True, frozen=True, slots=True)
class OptimPhaseInfo:
    """Read-only optimization phase identity for the current training update."""

    index: int
    name: str


@dataclass(kw_only=True, frozen=True, slots=True)
class TrainBatchContext:
    """Read-only loop coordinates optionally injected into qTask.batch_loss."""

    epoch: int
    global_step: int
    batch_index: int
    total_batches: int
    optim_phase: OptimPhaseInfo | None = None
