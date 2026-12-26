import numpy as np

from cooltools.lib.numutils import coarsen


def test_coarsen_axes():
    axes = {0: 2}
    result = coarsen(np.sum, np.arange(8).reshape(4, 2), axes)
    np.testing.assert_array_equal(result, [[2, 4], [10, 12]])
    assert axes == {0: 2}
