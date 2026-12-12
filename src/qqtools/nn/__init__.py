# QQTOOLS-COMPAT-0036
import warnings

from qqtools.torch.nn import DoNothing, Donothing, donothing, get_nonlinear, qMLP
from qqtools.torch.qscatter import scatter, scatter_mean, scatter_sum

__all__ = [
    "DoNothing",
    "Donothing",
    "donothing",
    "get_nonlinear",
    "qMLP",
    "scatter",
    "scatter_mean",
    "scatter_sum",
]

warnings.warn(
    "`qqtools.nn` is deprecated and will be removed in qqtools 1.5.0. "
    "Import from `qqtools.torch.nn` (and `qqtools.torch.qscatter` for scatter utilities) instead.",
    FutureWarning,
    stacklevel=2,
)
