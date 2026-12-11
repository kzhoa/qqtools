# QQTOOLS-COMPAT-0033
import warnings

from .qdataset.qbalanceddataset import _BalancedDatasetProvider

warnings.warn(
    "`qqtools.torch.qbalanceddataset` is deprecated and will be removed in qqtools 1.6.0. "
    "Import from `qqtools.torch.qdataset.qbalanceddataset` instead.",
    FutureWarning,
    stacklevel=2,
)

__all__ = ["_BalancedDatasetProvider"]
