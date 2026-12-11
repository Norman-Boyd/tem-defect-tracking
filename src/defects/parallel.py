"""Ordered process-pool map shared by the frame-wise stages.

Workers are forked, so a stack set as a module global before the pool starts is inherited (memory-mapped, not
pickled). Results come back in job order.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os


def default_workers() -> int:
    return max(1, min(os.cpu_count() or 1, 12))


def pmap(fn, jobs, workers, chunksize=4, window=None):
    """Map `fn` over jobs in a forked pool (serially for workers == 1), yielding results in order.

    `window` caps how many results can be in flight, so a slow consumer (disk writer) cannot let
    workers pile up gigabytes of finished frames.
    """
    if workers <= 1:
        yield from map(fn, jobs)
        return
    with mp.get_context("fork").Pool(workers) as pool:
        if window is None:
            yield from pool.imap(fn, jobs, chunksize=chunksize)
            return
        it = iter(jobs)
        while batch := list(itertools.islice(it, window)):
            yield from pool.map(fn, batch, chunksize=chunksize)
