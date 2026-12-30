import numpy as np

from cooltools.lib.numutils import robust_gauss_filter


def test_preserve_gaussian_input():
    signal = np.array([3., np.nan, 3., np.inf, 3.])
    original = signal.copy()
    result = robust_gauss_filter(signal)
    np.testing.assert_array_equal(signal, original)
    np.testing.assert_allclose(result, 3.)
    signal.setflags(write=False)
    np.testing.assert_allclose(robust_gauss_filter(signal), result)
