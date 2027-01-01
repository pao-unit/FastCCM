"""
CPU simplex correlation scores through the compiled kernel in `_fused.c`.

Everything around the kernel is NumPy on purpose. PyTorch hands even small
operations to its whole thread pool, and those threads keep spinning afterwards.
On machines with many cores they then hold up the kernel's threads, and the
other way round, for far longer than the work itself takes.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .centre import column_shift

try:
    from .. import _fused
except ImportError:  # no compiler at install time: callers keep the torch path
    _fused = None

# Multiply-adds that keep a thread busy long enough to be worth starting, and
# what one neighbor list costs on top of its distances and predictions.
_WORK_PER_THREAD = 4_000_000  # about 1 ms
_LIST_WORK = 100


def available():
    return _fused is not None


def _float32(block):
    return np.ascontiguousarray(block, dtype=np.float32)


def _blocks(total, parts):
    edges = np.linspace(0, total, min(total, parts) + 1).astype(int)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def correlations(a, aa, ab, truth):
    """
    Correlations from each prediction's sum, sum of squares and sum of products
    with the targets `truth`, shaped (queries, targets). The same formula as in
    `stream_metric_state_finalize`, constant channels included.
    """
    n_query, truth = len(truth), truth.astype(np.float64)
    b, bb = truth.sum(axis=0), np.einsum("ij,ij->j", truth, truth)
    with np.errstate(invalid="ignore", over="ignore"):
        var_a = np.maximum(aa - a * a / n_query, 0.0)
        var_b = np.maximum(bb - b * b / n_query, 0.0)
        r = np.clip((ab - a * b / n_query) / np.sqrt(var_a * var_b + 1e-12), -1.0, 1.0)
        r[(var_a <= 0) | (var_b <= 0)] = np.nan
    return r


def corr_scores(X_lib, X_sample, Y_lib, Y_sample, lib_idx, sample_idx,
                x_dims, nbrs_num, library_sizes, exclusion_rad):
    """
    Correlation scores with shape (n_sizes, E_y, n_Y, n_X), or None if some
    query has no usable neighbor.

    Inputs are CPU tensors shaped (series, time, width), as sampled: every
    column's mean is removed here, while it still has the input's precision.
    Each entry of `library_sizes` scores the library made of that many leading
    rows of `X_lib`/`Y_lib`, so all sizes share one scan.
    """
    n_x, n_lib, e_max = X_lib.shape
    n_ts_y, _, e_y = Y_lib.shape
    n_query, n_y = X_sample.shape[1], n_ts_y * e_y

    # Distances ignore a shift of the source. The weights sum to one, so a shift
    # of the target moves its predictions alike and leaves the correlation.
    x_lib = X_lib.numpy().transpose(0, 2, 1)
    x_shift = column_shift(x_lib, axis=2)
    x_lib = _float32(x_lib - x_shift)
    x_query = _float32(X_sample.numpy() - x_shift.transpose(0, 2, 1))
    y_lib = Y_lib.numpy()
    y_shift = column_shift(y_lib, axis=1)
    y_lib, y_query = (_float32((block - y_shift).transpose(1, 0, 2)).reshape(-1, n_y)
                      for block in (y_lib, Y_sample.numpy()))

    order = np.argsort(np.asarray(library_sizes), kind="stable")
    sizes = np.asarray(library_sizes, dtype=np.int64)[order]
    n_sizes = len(sizes)
    nbrs = np.asarray(nbrs_num, dtype=np.int64)
    arrays = (
        x_lib, x_query, y_lib, y_query,
        np.asarray(x_dims, dtype=np.int64), nbrs, sizes,
        *(np.ascontiguousarray(idx.numpy(), dtype=np.int64) for idx in (lib_idx, sample_idx)),
    )
    exclusion = -1 if exclusion_rad is None else max(-1, int(exclusion_rad))
    shape = (n_x, e_max, n_lib, n_query, n_y, n_sizes, exclusion)

    work = n_query * (n_lib * int(np.sum(x_dims)) + n_sizes * (n_y * int(nbrs.sum()) + n_x * _LIST_WORK))
    threads = max(1, min(torch.get_num_threads(), work // _WORK_PER_THREAD))
    if n_x >= 2 * threads:
        # Whole sources per task: outputs are disjoint, so one set is shared.
        tasks = [(x0, x1, 0, n_query) for x0, x1 in _blocks(n_x, 4 * threads)]
        shared = [np.zeros((n_sizes, n_x, n_y)) for _ in range(3)]
        outputs = [shared] * len(tasks)
    else:
        # Too few sources to go around: split the queries and add up the parts.
        tasks = [(0, n_x, q0, q1) for q0, q1 in _blocks(n_query, threads)]
        outputs = [[np.zeros((n_sizes, n_x, n_y)) for _ in range(3)] for _ in tasks]

    def run(task, sums):
        return _fused.run(*arrays, *sums, shape, task)

    if threads == 1:
        usable = all([run(t, o) for t, o in zip(tasks, outputs)])
    else:
        with ThreadPoolExecutor(threads) as pool:
            usable = all(list(pool.map(run, tasks, outputs)))
    if not usable:
        return None
    sums = outputs[0] if n_x >= 2 * threads else [sum(part) for part in zip(*outputs)]

    r = correlations(*sums, y_query)
    out = np.empty((n_sizes, e_y, n_ts_y, n_x), dtype=np.float32)
    out[order] = r.reshape(n_sizes, n_x, n_ts_y, e_y).transpose(0, 3, 2, 1)
    return torch.from_numpy(out)
