""" """

from collections import OrderedDict
from copy import deepcopy
from typing import Any, Dict, Mapping, Optional, Tuple

import torch.distributed as dist

from ..contracts import EarlyStopDecision, TaskValidationContext, normalize_comparable


class EarlyStopper:
    """
    Early stop conditions

    Two stopping conditions:
    1.  Value hasn't improved (min/max) for x epochs within delta range
    2.  Value crosses lower/upper bounds

    Args:
        patiences (dict): defined the x epochs for condition 1
        min_delta (dict): defined the delta range for condition 1. defaults are 0.0
        mode (dict):  "min" or "max" (default "min")
        lower_bounds (dict): define the key and lower bound for condition 2
        upper_bounds (dict): define the key and lower bound for condition 2

    Example:
        >>> stopper = EarlyStopper(
        ...             patiences = {'val_mae': 10},
        ...             mode = {'val_mae': 'min' },
        ...             min_delta = {'val_mae': 1e-6},
        ... )
        >>> stop, stop_args, debug_args = stopper.step({"val_mae": 0.02})
        >>> if stop:
        ...     print(stop_args)

        >>> # we also provide a small helper function `singleTargetEarlyStopper` for convenience
        >>> singleTargetEarlyStopper
    """

    def __init__(
        self,
        patiences: dict = {},
        mode: dict = {},
        min_delta: dict = {},
        lower_bounds: dict = {},
        upper_bounds: dict = {},
    ):

        self.patiences = deepcopy(patiences)
        self.modes = deepcopy(mode)
        self.min_delta = deepcopy(min_delta)
        self.lower_bounds = deepcopy(lower_bounds)
        self.upper_bounds = deepcopy(upper_bounds)

        self.counters = {}
        self.extremums = {}
        for key, pat in self.patiences.items():
            if key not in self.modes:
                self.modes[key] = "min"
            if self.modes[key] not in ["min", "max"]:
                raise ValueError(f"Invalid mode for {key}, must be 'min' or 'max'")
            if pat < 1:
                raise ValueError(f"Patience for {key} must be positive integer")
            if self.min_delta[key] < 0:
                raise ValueError("Delta must be non-negative")

            self.patiences[key] = int(pat)
            self.counters[key] = 0
            self.extremums[key] = None
            self.min_delta[key] = min_delta.get(key, 0.0)

        for key in self.min_delta:
            if key not in self.patiences:
                raise ValueError(f"patience for {key} should be defined")

    def step(self, metrics):
        return self.__call__(metrics)

    def __call__(self, metrics) -> Tuple[bool, str, str]:

        stop = False
        stop_args = "Early stopping:"
        debug_args = None

        # check whether key in metrics hasn't reduced for x epochs
        for key, pat in self.patiences.items():
            if key not in metrics:
                continue

            value = metrics[key]
            extremum = self.extremums[key]
            min_delta = self.min_delta[key]
            mode = self.modes[key]

            if extremum is None:
                self.extremums[key] = value
                continue

            if mode == "min":
                # is_better = value < extremum
                is_improved = value < (extremum - min_delta)
            else:  # max
                # is_better = value > extremum
                is_improved = value > (extremum + min_delta)

            if not is_improved:
                self.counters[key] += 1
                debug_args = f"EarlyStopping: {self.counters[key]}/{pat}"
                if self.counters[key] >= pat:
                    stop_args += f" {key} no improvement for {pat} epochs (mode={mode})"
                    stop = True
            else:
                self.extremums[key] = value
                self.counters[key] = 0

        for key, bound in self.lower_bounds.items():
            if key in metrics and metrics[key] < bound:
                stop_args += f" {key} is smaller than {bound}"
                stop = True

        for key, bound in self.upper_bounds.items():
            if key in metrics and metrics[key] > bound:
                stop_args += f" {key} is larger than {bound}"
                stop = True

        return stop, stop_args, debug_args

    def is_better(self, target, current_val, history_val):
        if history_val is None:
            return True

        mode = self.modes[target]
        if mode == "min":
            return current_val < history_val
        else:
            return current_val > history_val

    def state_dict(self) -> "OrderedDict[dict, dict]":
        return OrderedDict([("counters", self.counters), ("extremums", self.extremums)])

    def load_state_dict(self, state_dict: Mapping) -> None:
        self.counters = state_dict["counters"]
        self.extremums = state_dict["extremums"]

    @classmethod
    def from_config(cls, early_stop_config: Dict[str, Any]) -> "EarlyStopper":
        """
        Create a single-target EarlyStopper instance from a configuration dictionary.

        Args:
            early_stop_config (dict): Configuration dictionary containing:
                - target (str): The name of the metric to monitor.
                - patience (int): Number of epochs with no improvement.
                - mode (str): 'min' or 'max'.
                - min_delta (float): Minimum change to qualify as improvement.
                - lower_bound (float, optional): Lower bound for early stopping.
                - upper_bound (float, optional): Upper bound for early stopping.

        Returns:
            EarlyStopper: Configured instance.
        """
        target = early_stop_config.get("target", "val_metric")
        patience = early_stop_config.get("patience", 10)
        mode = early_stop_config.get("mode", "min")
        min_delta = early_stop_config.get("min_delta", 0.0)
        lower_bound = early_stop_config.get("lower_bound", None)
        upper_bound = early_stop_config.get("upper_bound", None)

        return singleTargetEarlyStopper(
            target=target,
            patience=patience,
            mode=mode,
            min_delta=min_delta,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )


def singleTargetEarlyStopper(
    target: str,
    patience: int,
    mode: str = "min",
    min_delta: float = 0.0,
    lower_bound: float = None,
    upper_bound: float = None,
) -> "EarlyStopper":
    """
    Helper to create an EarlyStopping instance for a single target metric.

    Args:
        target (str): The name of the metric to monitor.
        patience (int): Number of epochs with no improvement after which training will be stopped.
        mode (str): One of {'min', 'max'}. In 'min' mode, training will stop if the metric stops decreasing.
                    In 'max' mode, training will stop if the metric stops increasing. Default is 'min'.
        min_delta (float): Minimum change in the monitored quantity to qualify as an improvement. Default is 0.0.
        lower_bound (float, optional): If provided, training will stop if the metric goes below this value.
        upper_bound (float, optional): If provided, training will stop if the metric goes above this value.

    Returns:
        EarlyStopping: A configured EarlyStopping instance.

    Example:
        >>> stopper = singleTargetEarlyStopper(
        ...     target='fmae',
        ...     patience=10,
        ...     mode='min',
        ...     min_delta=1e-6,
        ... )
        >>>
    """
    patiences = {target: patience}
    modes = {target: mode}
    min_deltas = {target: min_delta}
    lower_bounds = {}
    upper_bounds = {}

    if lower_bound is not None:
        lower_bounds[target] = lower_bound
    if upper_bound is not None:
        upper_bounds[target] = upper_bound

    return EarlyStopper(
        patiences=patiences,
        mode=modes,
        min_delta=min_deltas,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )


class EarlyStopController:
    """Validation control operation with rank-consistent stop decisions."""

    def __init__(
        self,
        early_stopper: Optional[EarlyStopper],
        target: str = "val_metric",
        logger: Optional[Any] = None,
    ) -> None:
        self.early_stopper = early_stopper
        self.target = target
        self.logger = logger

    def decide(self, context: TaskValidationContext, *, distributed: bool) -> EarlyStopDecision:
        local_error: Optional[BaseException] = None
        local_decision = EarlyStopDecision()
        current_metric: Any = None
        try:
            if self.early_stopper is not None:
                current_metric = context.evaluation.target_value(self.target)
                if current_metric is None:
                    if self.logger is not None:
                        self.logger.debug(
                            "EarlyStopper skipped: target=%r default=skip_patience_update epoch=%s step=%s.",
                            self.target,
                            context.epoch,
                            context.global_step,
                        )
                else:
                    should_stop, stop_msg, debug_msg = self.early_stopper({self.target: current_metric})
                    if debug_msg is not None and self.logger is not None:
                        self.logger.info(debug_msg)
                    if should_stop:
                        local_decision = EarlyStopDecision(
                            should_stop=True,
                            source="early_stop",
                            message=stop_msg,
                        )
        except BaseException as error:
            local_error = error

        if not distributed:
            if local_error is not None:
                raise local_error
            return local_decision

        rank = dist.get_rank()
        state_snapshot = (
            None
            if self.early_stopper is None
            else (
                tuple(sorted(self.early_stopper.counters.items())),
                tuple(sorted(self.early_stopper.extremums.items())),
            )
        )
        local_wire = {
            "rank": rank,
            "error_type": type(local_error).__name__ if local_error is not None else None,
            "error_message": str(local_error) if local_error is not None else None,
            "metric": None if local_error is not None else normalize_comparable(current_metric),
            "decision": local_decision,
            "state": None if local_error is not None else normalize_comparable(state_snapshot),
        }
        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, local_wire)
        errors = [item for item in gathered if item["error_type"] is not None]
        if errors:
            first = min(errors, key=lambda item: item["rank"])
            message = (
                f"early-stop control failed on rank {first['rank']}: {first['error_type']}: {first['error_message']}"
            )
            if local_error is not None:
                raise RuntimeError(message) from local_error
            raise RuntimeError(message)
        first_control = (gathered[0]["metric"], gathered[0]["decision"], gathered[0]["state"])
        if any((item["metric"], item["decision"], item["state"]) != first_control for item in gathered[1:]):
            details = "; ".join(
                f"rank {item['rank']}: metric={item['metric']!r}, decision={item['decision']!r}, state={item['state']!r}"
                for item in gathered
            )
            raise RuntimeError(f"early-stop control diverged across ranks: {details}")
        return local_decision
