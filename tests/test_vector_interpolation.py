import numpy as np

from cooltools.lib.numutils import interp_nan


def test_vector_interpolation_preserves_shape():
    for shape in ((1, 3), (3, 1)):
        vector = np.array([1.0, np.nan, 3.0]).reshape(shape)
        for pad in (True, False):
            result = interp_nan(vector, pad_zeros=pad)
            np.testing.assert_allclose(result, np.arange(1, 4).reshape(shape))
        assert np.isnan(vector.ravel()[1])
