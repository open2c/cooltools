import numpy as np

from cooltools.lib.numutils import MAD


def test_mad_rows():
    data = np.array([[1, 2, 3], [10, 30, 50]], dtype=float)
    np.testing.assert_allclose(MAD(data, axis=1), [1, 20])

    data[0, 1] = np.nan
    np.testing.assert_allclose(MAD(data, axis=-1, has_nans=True), [1, 20])


def test_mad_square():
    data = np.array([[1, 3], [10, 20]])
    np.testing.assert_allclose(MAD(data, axis=1), [1, 5])
