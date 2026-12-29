"""parallel.py -- small helper for parallel computation (fork).

`pmap(func, items, n_jobs)` applies `func` to every element of `items` and
returns the results in the same order. With n_jobs <= 1 (or a single
element, or a system without `fork`) it is a plain serial loop.

Parallelism uses processes created with `fork`: the workers inherit the
current state (model, travel-time tables, ...) copy-on-write, without
copying or serializing it; `func` can therefore be a closure/local
function that reads that state. Only the arguments (`items`) and the
results travel via pickle, so they must be small. Each worker only
modifies its own copy: the main process never sees the side effects of
`func`.

No nesting: inside a worker `pmap` is always serial (avoids
oversubscribing the CPUs when one parallel level calls another).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import warnings
from typing import Callable, List, Optional, Sequence

_IN_WORKER = False
_FUNC = None
_WARNED = False


def _fork_allowed() -> bool:
    """`fork` is not safe on macOS: after the process has used
    Accelerate/BLAS multi-threading (numpy, scipy: RBFInterpolator, etc.)
    the child processes can hang forever without any error (and Apple
    discourages it: Python itself uses 'spawn' by default there).
    For this reason on macOS parallelism is DISABLED by default (the
    computation stays serial: correct but not accelerated). It can be
    forced with the environment variable NIGHT_FORK=1, at your own risk."""
    global _WARNED
    if "fork" not in mp.get_all_start_methods():
        return False
    if sys.platform == "darwin" and os.environ.get("NIGHT_FORK", "") != "1":
        if not _WARNED:
            _WARNED = True
            warnings.warn(
                "n_jobs > 1 ignored on macOS (fork is not safe with BLAS/Accelerate "
                "and can hang without errors): serial computation. To force "
                "parallelism at your own risk: export NIGHT_FORK=1",
                RuntimeWarning, stacklevel=3)
        return False
    return True


def resolve_n_jobs(n_jobs: int) -> int:
    """n_jobs >= 1: that number; 0 or negative: all available CPUs."""
    n_jobs = int(n_jobs)
    if n_jobs >= 1:
        return n_jobs
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def effective_n_jobs(n_jobs: int, n_items: int = 10 ** 9) -> int:
    """Number of processes `pmap` will actually use (1 = serial)."""
    if _IN_WORKER or not _fork_allowed():
        return 1
    return max(1, min(resolve_n_jobs(n_jobs), n_items))


def _init_worker():
    global _IN_WORKER
    _IN_WORKER = True


def _call(arg):
    idx, item = arg
    return idx, _FUNC(item)


def pmap(func: Callable, items: Sequence, n_jobs: int = 1, chunksize: int = 1,
         progress: Optional[Callable[[int, int, int], None]] = None) -> List:
    """Like `[func(x) for x in items]`, in parallel if possible.
    `progress(k, n, idx)` (optional) is called in the main process
    after each completed element (k-th out of n; idx = index of the
    element): useful for printing progress."""
    global _FUNC
    items = list(items)
    n = effective_n_jobs(n_jobs, len(items))
    if n <= 1:
        out = []
        for i, it in enumerate(items):
            out.append(func(it))
            if progress is not None:
                progress(i + 1, len(items), i)
        return out
    _FUNC = func  # visible to the workers because it is set BEFORE the fork
    try:
        ctx = mp.get_context("fork")
        res = [None] * len(items)
        with ctx.Pool(n, initializer=_init_worker) as pool:
            for k, (idx, r) in enumerate(
                    pool.imap_unordered(_call, list(enumerate(items)), chunksize=chunksize)):
                res[idx] = r
                if progress is not None:
                    progress(k + 1, len(items), idx)
        return res
    finally:
        _FUNC = None
