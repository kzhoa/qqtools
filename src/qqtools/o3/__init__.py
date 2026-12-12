"""Standalone, PyTorch-native O(3) / SO(3) equivariant geometry & neural operator library."""

from . import nn
from .core import layout, rotations, s2grid
from .core.harmonics import solid_harmonics
from .core.irreps import Irrep, IrrepBlock, Irreps, coupling_paths
from .core.wigner import wigner_3j, wigner_6j, wigner_D, wigner_D_yxy

__all__ = [
    # Representations
    "Irrep",
    "IrrepBlock",
    "Irreps",
    "coupling_paths",
    # Harmonics
    "solid_harmonics",
    # Wigner & Coupling
    "wigner_D",
    "wigner_D_yxy",
    "wigner_3j",
    "wigner_6j",
    # Geometry, Layout & Grid Namespaces
    "layout",
    "rotations",
    "s2grid",
    # Neural Operators
    "nn",
]
