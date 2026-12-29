import copy
import functools
import math
import warnings
from itertools import zip_longest
from typing import Optional, Union

import torch
from torch.optim.swa_utils import AveragedModel


def _avg_fn(avg_params, model_params, num_averaged, decay):
    """Efficient EMA update using linear interpolation."""
    return avg_params.lerp_(model_params.detach(), 1 - decay)


def _validate_order(collection, source, shadow):
    source_names = (name for name, _ in source)
    shadow_names = (name for name, _ in shadow)
    for expected, actual in zip_longest(source_names, shadow_names):
        if expected != actual:
            raise ValueError(f"qEMA {collection} order mismatch: source {expected!r}, shadow {actual!r}")


class qEMA(AveragedModel):
    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.99,
        device: Optional[Union[str, torch.device]] = None,
        use_buffers: bool = False,
    ):
        super(AveragedModel, self).__init__()  # Call nn.Module.__init__

        # qq: Use a dictionary to store the reference model.
        # Assigning it directly as an attribute (e.g., self.model = model)
        # would cause nn.Module to automatically register it as a submodule,
        # resulting in duplicated parameters when calling .parameters().
        self._cache_dict = {"reference_model": model}

        # Determine and normalize device
        self.device = torch.device(device) if device else next(model.parameters()).device

        # Initialize core AveragedModel attributes manually to avoid redundant deepcopy
        self.module = self._create_safe_model_copy(model).to(self.device)
        # AveragedModel updates tensors by position, even though state loading matches by name.
        _validate_order("parameters", model.named_parameters(), self.module.named_parameters())
        _validate_order("buffers", model.named_buffers(), self.module.named_buffers())
        self.register_buffer("n_averaged", torch.tensor(0, dtype=torch.long, device=self.device))
        self.avg_fn = functools.partial(_avg_fn, decay=decay)
        self.multi_avg_fn = None
        self.use_buffers = use_buffers

        print(f"[qEMA] initialized with decay: {decay} on device: {self.device}")

    def set_decay(self, decay: float) -> None:
        """Change the averaging coefficient for subsequent updates."""
        if type(decay) not in (int, float) or not 0 < decay < 1 or not math.isfinite(decay):
            raise ValueError("EMA decay must be finite and in (0, 1)")
        self.avg_fn = functools.partial(_avg_fn, decay=float(decay))

    def _create_safe_model_copy(self, model):
        clone_structure = getattr(model, "clone_structure", None)
        if callable(clone_structure):
            path = "clone_structure()"
            shadow = clone_structure()
        elif callable(get_init_args := getattr(model, "get_init_args", None)):  # QQTOOLS-COMPAT-0042
            path = "get_init_args()"
            warnings.warn(
                "qEMA support for get_init_args() will be removed in 1.6.0. Migrate to clone_structure().",
                FutureWarning,
                stacklevel=3,
            )
            shadow = type(model)(**get_init_args())
        else:
            path = "copy.deepcopy"
            try:
                shadow = copy.deepcopy(model)
            except Exception as exc:
                raise RuntimeError(
                    f"qEMA failed to deepcopy {type(model).__name__}. Please implement clone_structure()."
                ) from exc

        if not isinstance(shadow, torch.nn.Module):
            raise TypeError(f"qEMA {path} must produce a torch.nn.Module, got {type(shadow).__name__}")
        if shadow is model:
            raise ValueError(f"qEMA {path} must produce a fresh module, got the source model")
        if path != "copy.deepcopy":
            shadow.load_state_dict(model.state_dict(), strict=True)
        return shadow

    def forward(self, *args, **kwargs):
        """Forward pass."""
        return self.module(*args, **kwargs)

    def update(self):
        """Update EMA parameters using the reference model."""
        with torch.no_grad():
            self.update_parameters(self._cache_dict["reference_model"])
