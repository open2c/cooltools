import numpy as np

from cooltools.lib.numutils import MAD, normalize_score


def test_mad_rows():
    data = np.array([[1, 2, 3], [10, 30, 50]], dtype=float)
    np.testing.assert_allclose(MAD(data, axis=1), [1, 20])

    data[0, 1] = np.nan
    np.testing.assert_allclose(MAD(data, axis=-1, has_nans=True), [1, 20])


def test_mad_square():
    data = np.array([[1, 3], [10, 20]])
    np.testing.assert_allclose(MAD(data, axis=1), [1, 5])


def test_normalize_score_rows():
    data = np.array([[1, 2, 3], [10, 30, 50]], dtype=float)
    for norm in ("z", "mad", "madz"):
        expected = np.array([normalize_score(row, norm) for row in data])
        actual = normalize_score(data, norm, axis=1, has_nans=False)
        np.testing.assert_allclose(actual, expected)

    data[0, 1] = np.nan
    for norm in ("z", "mad", "madz"):
        expected = np.array([normalize_score(row, norm) for row in data])
        np.testing.assert_allclose(normalize_score(data, norm, axis=-1), expected)


def test_normalize_score_integer_input():
    counts = np.array([[1, 2, 3], [10, 30, 50]])
    for norm in ("z", "mad", "madz"):
        expected = normalize_score(counts.astype(float), norm, axis=1)
        np.testing.assert_allclose(normalize_score(counts, norm, axis=1), expected)
