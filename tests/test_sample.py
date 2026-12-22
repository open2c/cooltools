import os.path as op
import cooler

import cooltools
import cooltools.api
import numpy as np
import pandas as pd
from cooltools.api.sample import _sort_pixel_chunks
from numpy import testing


def test_sample(request):
    # perform test:
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.1000kb.cool"))

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool"),
        frac=0.2,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool")
    )
    # Test that deviation from expected total is very small
    testing.assert_allclose(clr_result.info["sum"], clr.info["sum"] / 5, rtol=1e-3)

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool"),
        count=20000000,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.1000kb.test_sampled.cool")
    )
    # Test that deviation from expected total is very small
    testing.assert_allclose(clr_result.info["sum"], 20000000, rtol=1e-2)


def test_sample_exact(request):
    # Exact sampling is very slow! So commented out
    clr = cooler.Cooler(op.join(request.fspath.dirname, "data/CN.mm9.10000kb.cool"))

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool"),
        frac=0.2,
        exact=True,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool")
    )
    # Test that result matches expectation exactly
    testing.assert_equal(clr_result.info["sum"], round(clr.info["sum"] * 0.2))

    cooltools.api.sample.sample(
        clr,
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool"),
        count=2000000,
        exact=True,
        nproc=3
    )
    clr_result = cooler.Cooler(
        op.join(request.fspath.dirname, "data/CN.mm9.10000kb.test_sampled.cool")
    )
    # Test that result matches expectation exactly
    testing.assert_equal(clr_result.info["sum"], 2000000)


def test_sort_pixel_chunks():
    # rows 0 and 2 aren't sorted by bin2_id, and row 2 spans several chunks
    pixels = pd.DataFrame(
        {
            "bin1_id": [0, 0, 1, 2, 2, 2, 2, 3],
            "bin2_id": [5, 2, 3, 9, 4, 7, 2, 3],
            "count": np.arange(8),
        }
    )
    expected = pixels.sort_values(["bin1_id", "bin2_id"], ignore_index=True)
    for size in range(1, 10):
        chunks = [
            {k: v.to_numpy()[i : i + size] for k, v in pixels.items()}
            for i in range(0, len(pixels), size)
        ]
        # sampling can leave a chunk empty
        chunks.insert(1, {k: v.to_numpy()[:0] for k, v in pixels.items()})
        result = pd.concat(_sort_pixel_chunks(chunks), ignore_index=True)
        pd.testing.assert_frame_equal(result, expected)
