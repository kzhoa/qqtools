from dataclasses import dataclass
from enum import Enum

__all__ = ["Stage", "OptimPhaseInfo", "BatchContext"]


class Stage(str, Enum):
    """Execution stage supplied by qpipeline runtime callers."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    INFER = "infer"


@dataclass(kw_only=True, frozen=True, slots=True)
class OptimPhaseInfo:
    """Read-only optimization phase identity for the current training update."""

    index: int
    name: str


@dataclass(kw_only=True, frozen=True, slots=True)
class BatchContext:
    """Read-only execution context optionally injected into batch_forward and batch_loss."""

    stage: Stage
    batch_index: int
    total_batches: int | None
    epoch: int | None = None
    global_step: int | None = None
    optim_phase: OptimPhaseInfo | None = None
