"""Bounded process pools. Each worker loads numba, the simulator and audio,
so an unbounded Pool (one per core) can exhaust memory on big fits. Workers
are capped and recycled."""
import os
from multiprocessing import Pool

MAX_WORKERS = int(os.environ.get("NLSF_WORKERS", "4"))


# one thread per worker: numpy's OpenBLAS otherwise starts a thread per core
# in every worker (2 workers ran at load ~12 just before a lockup)
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def pool(n_jobs=None):
    for v in THREAD_VARS:            # inherited by the (forkserver) workers
        os.environ.setdefault(v, "1")
    n = max(1, min(MAX_WORKERS, os.cpu_count() or 2, n_jobs or MAX_WORKERS))
    return Pool(n, maxtasksperchild=20)
