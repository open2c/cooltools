import numpy as np

from cooltools.lib.numutils import normalize_score


def test_normalize_integer_counts():
    counts = np.array([[1, 2, 3], [4, 6, 8]])
    for norm in ("z", "mad"):
        expected = normalize_score(counts.astype(float), norm=norm, axis=1)
        np.testing.assert_allclose(normalize_score(counts, norm=norm, axis=1), expected)
    np.testing.assert_array_equal(counts, [[1, 2, 3], [4, 6, 8]])
