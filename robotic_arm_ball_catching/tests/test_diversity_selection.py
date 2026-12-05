"""Checks for diversity-aware selection."""
import numpy as np

from scenario_selection.selection import diversity_index


def test_boundaries():
    edges = [1., 2., 3.]
    assert np.searchsorted(edges, [0., 1., 2., 3.], side='right').tolist() == [0, 1, 2, 3]


def test_missing_quartiles_and_equal_counts():
    chosen, eligible = diversity_index([1, 3, 1, 3], [1., 5., 5., 5.], [0, 2, 0, 2])
    assert eligible == [0, 1, 2, 3]
    assert chosen == 1
    chosen, eligible = diversity_index([1, 3, 1], [1., 10., 2.], [0, 1, 0, 2])
    assert eligible == [0, 2]
    assert chosen == 2
