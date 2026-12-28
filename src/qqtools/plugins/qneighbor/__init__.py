"""CUDA neighbor search with one-time lazy Warp/Triton backend binding."""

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


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import cuda

    value = getattr(cuda, name)
    globals()[name] = value
    return value
