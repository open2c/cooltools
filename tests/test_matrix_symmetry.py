import numpy as np

from cooltools.lib.numutils import is_symmetric


def test_symmetry_shapes_and_masks():
    assert not is_symmetric(np.ones((1, 4)))
    assert not is_symmetric(np.ones((2, 3)))
    mask = np.eye(3, dtype=bool)
    assert is_symmetric(mask)
    mask[0, 1] = True
    assert not is_symmetric(mask)
