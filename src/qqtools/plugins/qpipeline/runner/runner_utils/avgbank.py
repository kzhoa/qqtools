import warnings
from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist

import qqtools as qt


def reduce_weighted_averages(
    meters: Mapping[str, "AverageMeter"],
    keys: Sequence[str],
    device: torch.device | None = None,
) -> dict[str, float]:
    """All-reduce weighted sums and counts across ranks in one (K, 2) float64 SUM."""
    if not keys:
        return {}
    if device is None:
        device = (
            torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
        )
    rows = [(float(meters[key].sum), float(meters[key].count)) if key in meters else (0.0, 0.0) for key in keys]
    packed = torch.tensor(rows, dtype=torch.float64, device=device)
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    reduced_rows = packed.tolist()
    return {key: (total / count if count > 0 else 0.0) for key, (total, count) in zip(keys, reduced_rows)}


class AverageMeter:
    """Computes and stores the average value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        val = qt.ensure_scala(val)
        n = qt.ensure_scala(n)
        if n <= 0:
            return
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def get_average(self, ddp=False, device=None):
        if ddp:
            return self.ddp_average(device)
        else:
            return self.avg

    def ddp_average(self, device=None):
        return reduce_weighted_averages({"_": self}, ("_",), device)["_"]


class AvgBank(object):
    """proxy avgmeters"""

    def __init__(self, sep=", ", verbose=False):
        self.sep = str(sep)
        self.verbose = verbose
        self.avgMeters = dict()
        self.key_order = None
        self._default_key_order = []

    def reset(self):
        """Clear all tracked averages and ordering state."""
        self.avgMeters = dict()
        self.key_order = None
        self._default_key_order = []

    def add(self, key, value, num=1):
        if key not in self.avgMeters:
            self.avgMeters[key] = AverageMeter()
            self._default_key_order.append(key)  # default: FCFS
        self.avgMeters[key].update(value, num)

    def update_from_dict(self, metrics: dict):
        """Update metrics from a dict, supporting scalar or (val, count) format."""
        for k, v in metrics.items():
            if isinstance(v, (tuple, list)) and len(v) >= 2:
                self.add(k, v[0], v[1])
            else:
                self.add(k, v, 1.0)

    def keys(self):
        return list(self.avgMeters.keys())

    def set_order(self, key_order):
        """allow passing non-existing keys, which would be ignored and not shown in print"""
        if self.verbose:
            for k in key_order:
                if k not in self.avgMeters:
                    warnings.warn(f"[AvgBank] key: {k} not found in avgMeters, would be ignored upon printing.")
        self.key_order = key_order

    def gather_average(self, ddp: bool, device: torch.device | None = None):
        """Return per-key averages; under DDP all ranks must hold identical keys (use count=0 when absent)."""
        if not ddp:
            return {k: meter.avg for k, meter in self.avgMeters.items()}
        return reduce_weighted_averages(self.avgMeters, sorted(self.avgMeters), device)

    def __str__(self):
        ss = ""
        key_order = self.key_order if self.key_order else self._default_key_order
        for key in key_order:
            if key in self.avgMeters:
                ss += f"{key}: {self.avgMeters[key].avg:.5f}{self.sep}"
        return ss

    def to_string(self) -> str:
        return self.__str__()

    def to_dict(self, ddp) -> dict:
        return self.gather_average(ddp)

    def toString(self) -> str:
        """For compatibility"""
        return self.to_string()

    def toDict(self, ddp) -> dict:
        """For compatibility"""
        return self.to_dict(ddp)
