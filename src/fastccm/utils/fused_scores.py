"""
What the CPU kernels share: splitting the work over threads, and turning what
the kernels keep of their predictions into scores or into `predict_matrix`'s
result.

Everything around the kernels is NumPy on purpose. PyTorch hands even small
operations to its whole thread pool, and those threads keep spinning afterwards.
On machines with many cores they then hold up the kernel's threads, and the
other way round, for far longer than the work itself takes.
"""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .metrics import KERNEL_KEEPS

try:
    from .. import _dcorr
except ImportError:  # no compiler at install time: callers keep the torch path
    _dcorr = None

_inside = threading.local()  # what the threads of `side_by_side` know about themselves

# Multiply-adds that keep a thread busy long enough to be worth starting.
_WORK_PER_THREAD = 4_000_000  # about 1 ms
_KEPT_BYTES = 1 << 28  # predictions held at once for a metric that needs all of them
_TILE_BYTES = 1 << 21  # predictions a thread collects before it lays them out in the result
_LINE = 16  # floats in a cache line

PREDICTIONS = 3  # what kernels keep for "dcorr" and to return predictions: every one of them


def available(metric):
    return metric in KERNEL_KEEPS and (metric != "dcorr" or _dcorr is not None)


def float32(block):
    return np.ascontiguousarray(block, dtype=np.float32)


def _blocks(total, parts):
    edges = np.linspace(0, total, min(total, parts) + 1).astype(int)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def _thread_count(work):
    if getattr(_inside, "side_by_side", False):
        return 1
    return max(1, min(torch.get_num_threads(), work // _WORK_PER_THREAD))


def side_by_side(compute, values):
    """[compute(value) for value in values], in threads that each run their kernels alone."""
    def one(value):
        _inside.side_by_side = True
        return compute(value)

    with ThreadPoolExecutor(min(torch.get_num_threads(), len(values))) as pool:
        return list(pool.map(one, values))


def _in_threads(threads, compute):
    """`compute(each)`, where `each` is a `map` over this many threads that returns a list."""
    if threads == 1:
        return compute(lambda f, *args: list(map(f, *args)))
    with ThreadPoolExecutor(threads) as pool:
        return compute(lambda f, *args: list(pool.map(f, *args)))


def _scores_from_sums(metric, sums, truth, n, *, eps=1e-12, neg_nrmse_T=0.5):
    """
    Scores from the kernels' float64 sums over `n` queries, with the formulas of
    `stream_metric_state_finalize`.

    `sums` has shape [sums, ..., Y, D]. For "corr" these are the sums of the
    predictions, of their squares and of their products with the targets;
    otherwise it is the sum of squared or absolute errors. `truth` holds the sums
    of the targets and of their squares, [2, Y, D]. The result has the shape of
    one sum, with a single D for "neg_nrmse".
    """
    if metric == "corr":
        (a, aa, ab), (b, bb) = sums, truth
        varA = np.clip(aa - a * a / n, 0.0, None)
        varB = np.clip(bb - b * b / n, 0.0, None)
        r = np.clip((ab - a * b / n) / np.sqrt(varA * varB + eps), -1.0, 1.0)
        r[(varA <= 0) | (varB <= 0)] = float("nan")
        return r
    error = sums[0] / n
    if metric == "rmse":
        return np.sqrt(error + eps)
    if metric == "neg_nrmse":
        b, bb = truth
        varB = np.clip(bb - b * b / n, 0.0, None) / n
        rmse = np.sqrt(error.mean(-1, keepdims=True) + eps)
        rmse_base = np.sqrt(varB.mean(-1, keepdims=True) + eps)
        return np.exp(-(rmse / (rmse_base + eps)) ** 2 / neg_nrmse_T)
    return error


def score(run, metric, n_sizes, n_x, y_query, e_y, work, share=None):
    """
    Scores as an array with shape (n_sizes, E_y, n_Y, n_X), or None if some query
    has no usable neighbor. "neg_nrmse" has one score for all of E_y.

    `run(sources, queries, task, keep, out)` runs a kernel for these slices of the
    sources and the queries, on a `task` of (first, last) source and (first, last)
    query among them. It adds to or fills `out` as `keep` says, and returns False
    if a query has no usable neighbor. `y_query` holds the targets,
    [query][series * E_y], and `work` estimates the multiply-adds of all tasks.
    `share(each, x0, x1)`, if given, prepares what tasks on different queries of
    the same sources [x0, x1) can share.
    """
    n_query, n_y = y_query.shape
    keep, n_sums = KERNEL_KEEPS[metric]
    if metric == "dcorr":
        work += 2 * n_sizes * n_x * n_y * n_query ** 2
    threads = _thread_count(work)
    everything = slice(None)

    def split(each, first, last):  # sources, or too few of them to go around: queries
        count = last - first
        if count >= 2 * threads:
            return [(x0, x1, 0, n_query) for x0, x1 in _blocks(count, 4 * threads)]
        if share is not None:
            share(each, first, last)
        return [(0, count, q0, q1) for q0, q1 in _blocks(n_query, threads)]

    def sums(each):
        tasks = split(each, 0, n_x)
        shape = (n_sums, n_sizes, n_x, n_y)
        if n_x >= 2 * threads:  # the tasks write to disjoint parts
            outputs = [np.zeros(shape)] * len(tasks)
        else:
            outputs = [np.zeros(shape) for _ in tasks]
        if not all(each(lambda task, out: run(everything, everything, task, keep, out), tasks, outputs)):
            return None
        total = outputs[0] if n_x >= 2 * threads else sum(outputs)
        truth = None
        if metric in ("corr", "neg_nrmse"):
            wide = y_query.astype(np.float64)
            truth = np.stack([wide.sum(axis=0), np.einsum("ij,ij->j", wide, wide)]).reshape(2, -1, e_y)
        with np.errstate(invalid="ignore", over="ignore"):
            return _scores_from_sums(metric, total.reshape(n_sums, n_sizes, n_x, -1, e_y), truth, n_query)

    def distance_correlations(each):
        out = np.empty((n_sizes, n_x, n_y // e_y, e_y), dtype=np.float32)
        step = max(1, _KEPT_BYTES // (4 * n_sizes * n_query * n_y))
        for x0 in range(0, n_x, step):
            x1 = min(n_x, x0 + step)
            kept = np.empty((n_sizes, x1 - x0, n_query, n_y), dtype=np.float32)
            if not all(each(lambda task: run(slice(x0, x1), everything, task, keep, kept), split(each, x0, x1))):
                return None
            rows = n_sizes * (x1 - x0)
            part = np.empty((n_y // e_y, rows), dtype=np.float32)
            shape = (rows, n_query, n_y // e_y, e_y)
            each(lambda pairs: _dcorr.run(kept, y_query, part, shape, pairs), _blocks(part.size, 4 * threads))
            out[:, x0:x1] = part.T.reshape(n_sizes, x1 - x0, -1, 1)  # the same score for every dimension
        return out

    out = _in_threads(threads, distance_correlations if metric == "dcorr" else sums)
    if out is None:
        return None
    return out.transpose(0, 3, 2, 1).astype(np.float32, order="C")


def predict(run, n_x, n_query, y_shift, e_y, work, share=None, shared_bytes=0):
    """
    Predictions as an array with shape (1, n_query, E_y, n_Y, n_X), or None if
    some query has no usable neighbor.

    `run`, `work` and `share` are as in `score`, and `shared_bytes` is what the
    latter keeps per source. `y_shift` is what the targets were moved by, one
    value per column, and is added to the predictions again.
    """
    n_y = y_shift.size
    threads = _thread_count(work)
    out = np.empty((1, n_query, e_y, n_y // e_y, n_x), dtype=np.float32)
    y_shift = float32(y_shift).reshape(-1, e_y).T[:, :, None]

    # Kernels predict source by source, and the result has neighboring sources
    # next to each other. Tiles of a cache line of sources fill it line by line.
    sources = _blocks(n_x, -(-n_x // _LINE))
    wanted = threads if n_x < 2 * threads else 4 * threads
    tiles = -(-4 * min(n_x, _LINE) * n_query * n_y // _TILE_BYTES)
    queries = _blocks(n_query, max(tiles, -(-wanted // len(sources))))

    def fill(tile):
        (x0, x1), (q0, q1) = tile
        kept = np.empty((x1 - x0, q1 - q0, n_y), dtype=np.float32)
        usable = run(slice(x0, x1), slice(q0, q1), (0, x1 - x0, 0, q1 - q0), PREDICTIONS, kept)
        kept = kept.reshape(x1 - x0, q1 - q0, -1, e_y).transpose(1, 3, 2, 0)
        np.add(kept, y_shift, out=out[0, q0:q1, :, :, x0:x1])
        return usable

    def compute(each):
        if share is None or len(queries) == 1:
            return all(each(fill, [(x, q) for q in queries for x in sources]))
        step = max(1, _KEPT_BYTES // max(1, _LINE * shared_bytes))
        for first in range(0, len(sources), step):
            some = sources[first:first + step]
            share(each, some[0][0], some[-1][1])
            if not all(each(fill, [(x, q) for q in queries for x in some])):
                return False
        return True

    return out if _in_threads(threads, compute) else None
