"""Layer 2: modern channel-last (..., (lmax + 1)**2, C) equivariant neural operators."""

from . import functional
from .dropout import Dropout
from .linear import Linear
from .norm import DegreeMagnitude, DegreeNorm, JointNorm, SeparableNorm
from .s2grid import S2Grid
from .tensor_product import CGTP

__all__ = [
    "Linear",
    "Dropout",
    "DegreeMagnitude",
    "JointNorm",
    "SeparableNorm",
    "DegreeNorm",
    "S2Grid",
    "CGTP",
    "functional",
]
