"""
What the CPU kernels share: splitting the work over threads, and turning what
the kernels keep of their predictions into scores.

Everything around the kernels is NumPy on purpose. PyTorch hands even small
operations to its whole thread pool, and those threads keep spinning afterwards.
On machines with many cores they then hold up the kernel's threads, and the
other way round, for far longer than the work itself takes.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .metrics import KERNEL_KEEPS

try:
    from .. import _dcorr
except ImportError:  # no compiler at install time: callers keep the torch path
    _dcorr = None

# Multiply-adds that keep a thread busy long enough to be worth starting.
_WORK_PER_THREAD = 4_000_000  # about 1 ms
_KEPT_BYTES = 1 << 28  # predictions held at once for a metric that needs all of them


def available(metric):
    return metric in KERNEL_KEEPS and (metric != "dcorr" or _dcorr is not None)


def float32(block):
    return np.ascontiguousarray(block, dtype=np.float32)


def _blocks(total, parts):
    edges = np.linspace(0, total, min(total, parts) + 1).astype(int)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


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


def score(run, metric, n_sizes, n_x, y_query, e_y, work):
    """
    Scores as an array with shape (n_sizes, E_y, n_Y, n_X), or None if some query
    has no usable neighbor. "neg_nrmse" has one score for all of E_y.

    `run(x0, x1, task, keep, out)` runs a kernel for the sources [x0, x1), on a
    `task` of (first, last) source among them and (first, last) query. It adds to
    or fills `out` as `keep` says, and returns False if a query has no usable
    neighbor. `y_query` holds the targets, [query][series * E_y], and `work`
    estimates the multiply-adds of all tasks.
    """
    n_query, n_y = y_query.shape
    keep, n_sums = KERNEL_KEEPS[metric]
    if metric == "dcorr":
        work += 2 * n_sizes * n_x * n_y * n_query ** 2
    threads = max(1, min(torch.get_num_threads(), work // _WORK_PER_THREAD))

    def split(count):  # sources, or too few of them to go around: queries
        if count >= 2 * threads:
            return [(x0, x1, 0, n_query) for x0, x1 in _blocks(count, 4 * threads)]
        return [(0, count, q0, q1) for q0, q1 in _blocks(n_query, threads)]

    def sums(each):
        tasks = split(n_x)
        shape = (n_sums, n_sizes, n_x, n_y)
        if n_x >= 2 * threads:  # the tasks write to disjoint parts
            outputs = [np.zeros(shape)] * len(tasks)
        else:
            outputs = [np.zeros(shape) for _ in tasks]
        if not all(each(lambda task, out: run(0, n_x, task, keep, out), tasks, outputs)):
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
            if not all(each(lambda task: run(x0, x1, task, keep, kept), split(x1 - x0))):
                return None
            rows = n_sizes * (x1 - x0)
            part = np.empty((n_y // e_y, rows), dtype=np.float32)
            shape = (rows, n_query, n_y // e_y, e_y)
            each(lambda pairs: _dcorr.run(kept, y_query, part, shape, pairs), _blocks(part.size, 4 * threads))
            out[:, x0:x1] = part.T.reshape(n_sizes, x1 - x0, -1, 1)  # the same score for every dimension
        return out

    compute = distance_correlations if metric == "dcorr" else sums
    if threads == 1:
        out = compute(lambda f, *args: list(map(f, *args)))
    else:
        with ThreadPoolExecutor(threads) as pool:
            out = compute(lambda f, *args: list(pool.map(f, *args)))
    if out is None:
        return None
    return out.transpose(0, 3, 2, 1).astype(np.float32, order="C")
