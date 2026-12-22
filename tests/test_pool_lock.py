import multiprocessing

import cooler.parallel
import pytest

from cooltools.lib import common


def _try_lock(_):
    return cooler.parallel.lock.acquire(block=False)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
def test_pool_workers_share_cooler_lock(monkeypatch):
    # cooler >= 0.12 creates its lock lazily: start as if it wasn't used yet
    monkeypatch.setattr(cooler.parallel, "_lock", None, raising=False)
    monkeypatch.setattr(common, "Pool", multiprocessing.get_context("fork").Pool)

    @common.pool_decorator
    def try_lock_in_workers(nproc=1, map_functor=map):
        with cooler.parallel.lock:
            return list(map_functor(_try_lock, range(4)))

    assert try_lock_in_workers(nproc=2) == [False] * 4
