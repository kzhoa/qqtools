# QQTOOLS-COMPAT-0033
import warnings

from .qdataset.qlmdbdataset import *  # noqa: F401, F403
from .qdataset.qlmdbdataset import __all__

warnings.warn(
    "`qqtools.torch.qlmdbdataset` is deprecated and will be removed in qqtools 1.6.0. "
    "Import from `qqtools.torch.qdataset` (or `qqtools`) instead.",
    FutureWarning,
    stacklevel=2,
)
