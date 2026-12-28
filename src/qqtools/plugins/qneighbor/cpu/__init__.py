"""CPU neighbor functions; SciPy is required, ASE and CUDA backends are not."""

from qqtools.plugins.qneighbor._boundary import make_knn as _make_knn
from qqtools.plugins.qneighbor._boundary import make_neighbor_csr as _make_neighbor_csr
from qqtools.plugins.qneighbor._boundary import make_neighbor_list as _make_neighbor_list
from qqtools.plugins.qneighbor._boundary import make_neighbor_matrix as _make_neighbor_matrix

from .knn_obc import knn_list_obc, knn_matrix_obc
from .knn_pbc import knn_list_pbc, knn_matrix_pbc
from .obc import neighbor_csr_obc, neighbor_list_obc, neighbor_matrix_obc
from .pbc import neighbor_csr_pbc, neighbor_list_pbc, neighbor_matrix_pbc

__all__ = [
    "knn_list",
    "knn_list_obc",
    "knn_list_pbc",
    "knn_matrix",
    "knn_matrix_obc",
    "knn_matrix_pbc",
    "neighbor_csr",
    "neighbor_csr_obc",
    "neighbor_csr_pbc",
    "neighbor_list",
    "neighbor_list_obc",
    "neighbor_list_pbc",
    "neighbor_matrix",
    "neighbor_matrix_obc",
    "neighbor_matrix_pbc",
]

knn_list, knn_matrix = _make_knn(knn_list_obc, knn_matrix_obc, knn_list_pbc, knn_matrix_pbc)
neighbor_csr = _make_neighbor_csr(neighbor_csr_obc, neighbor_csr_pbc)
neighbor_list = _make_neighbor_list(neighbor_list_obc, neighbor_list_pbc)
neighbor_matrix = _make_neighbor_matrix(neighbor_matrix_obc, neighbor_matrix_pbc)
