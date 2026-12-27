"""Open kNN on the current PyTorch CUDA stream."""

from ..._knn import open_api
from .._knn import cuda_select


def _launch(*args):
    from ._knn_kernels import launch

    launch(*args)


def _pack(indices, counts, ends, edges):
    import torch
    import warp as wp

    from ._knn_kernels import _pack_counts

    wp.launch(
        _pack_counts,
        dim=tuple(indices.shape),
        inputs=[wp.from_torch(x, return_ctype=True) for x in (indices, counts, ends, edges)],
        stream=wp.stream_from_torch(torch.cuda.current_stream(indices.device)),
    )


_select = cuda_select(_launch, _pack)
knn_list_obc, knn_matrix_obc = open_api(_select)
