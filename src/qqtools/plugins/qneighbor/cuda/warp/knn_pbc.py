"""Batched expanding-shell spatial-grid periodic kNN for the Warp backend."""

from .._knn_pbc import cuda_periodic_api
from .knn_obc import _select


def _search(prep, k):
    from ._pbc_knn import warp_search_periodic

    return warp_search_periodic(prep, k)


knn_list_pbc, knn_matrix_pbc = cuda_periodic_api(_select, _search)
