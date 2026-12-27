import qqtools.data as qdata
from qqtools.data import qbalance


def test_qbalance_package_exports_resolve_to_canonical_functions():
    assert qdata.assign_window_to_ranks is qbalance.assign_window_to_ranks
    assert qdata.compute_balanced_batch_indices is qbalance.compute_balanced_batch_indices
    assert qdata.compute_global_even_sort_order is qbalance.compute_global_even_sort_order
    assert qdata.validate_balance_strategy is qbalance.validate_balance_strategy
