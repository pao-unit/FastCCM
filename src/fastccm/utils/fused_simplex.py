"""CPU simplex scores through the compiled kernel in `_fused.c`."""
import numpy as np
import torch

from .centre import column_shift
from .fused_scores import PREDICTIONS, float32, predict, score

try:
    from .. import _fused
except ImportError:  # no compiler at install time: callers keep the torch path
    _fused = None

# What one neighbor list costs on top of its distances and predictions, in multiply-adds.
_LIST_WORK = 100

NEIGHBOR_SEARCHES = {"scan": 0, "auto": 1, "tree": 2}  # as in _neighbors.h
# "auto" grows no trees for fewer queries, or if no library size adds this many points.
_MIN_QUERIES, _MIN_TREE = 64, 512


def available():
    return _fused is not None


def scores(X_lib, X_sample, Y_lib, Y_sample, lib_idx, sample_idx,
           x_dims, nbrs_num, library_sizes, exclusion_rad, metric, neighbor_search="auto"):
    """
    Scores with shape (n_sizes, E_y, n_Y, n_X), or None if some query has no
    usable neighbor. If `Y_sample` is None, these are the predictions for a single
    library size instead, with shape (1, n_query, E_y, n_Y, n_X).

    Inputs are CPU tensors shaped (series, time, width), as sampled: every
    column's mean is removed here, while it still has the input's precision.
    Each entry of `library_sizes` scores the library made of that many leading
    rows of `X_lib`/`Y_lib`, so all sizes share one scan.

    `neighbor_search` only affects speed: "scan" compares queries with the whole
    library, "tree" uses k-d trees, and "auto" trees while they pay off.
    """
    n_x, n_lib, e_max = X_lib.shape
    n_ts_y, _, e_y = Y_lib.shape
    n_query, n_y = X_sample.shape[1], n_ts_y * e_y

    # Distances ignore a shift of the source. The weights sum to one, so a shift
    # of the target moves its predictions alike and leaves every metric.
    x_lib = X_lib.numpy().transpose(0, 2, 1)
    x_shift = column_shift(x_lib, axis=2)
    x_lib = float32(x_lib - x_shift)
    x_query = float32(X_sample.numpy() - x_shift.transpose(0, 2, 1))
    y_lib = Y_lib.numpy()
    y_shift = column_shift(y_lib, axis=1)
    y_lib, y_query = (None if block is None else float32((block - y_shift).transpose(1, 0, 2)).reshape(-1, n_y)
                      for block in (y_lib, None if Y_sample is None else Y_sample.numpy()))

    order = np.argsort(np.asarray(library_sizes), kind="stable")
    sizes = np.asarray(library_sizes, dtype=np.int64)[order]
    n_sizes = len(sizes)
    dims, nbrs = (np.asarray(values, dtype=np.int64) for values in (x_dims, nbrs_num))
    lib_time, query_time = (np.ascontiguousarray(idx.numpy(), dtype=np.int64) for idx in (lib_idx, sample_idx))
    exclusion = -1 if exclusion_rad is None else max(-1, int(exclusion_rad))

    search = NEIGHBOR_SEARCHES[neighbor_search]
    if neighbor_search == "auto" and (n_query < _MIN_QUERIES or np.diff(sizes, prepend=0).max() < _MIN_TREE):
        search = NEIGHBOR_SEARCHES["scan"]
    trees = {}  # of the sources whose queries are split between tasks; other runs grow their own

    def share(each, x0, x1):
        trees.clear()
        shape = (n_x, e_max, n_lib, n_sizes)
        grown = each(lambda x: _fused.plant(x_lib, dims, sizes, lib_time, shape, x, search), range(x0, x1))
        trees.update(zip(range(x0, x1), grown))

    def run(sources, queries, task, keep, out):
        rows = float32(x_query[sources, queries])
        shape = (len(rows), e_max, n_lib, rows.shape[1], n_y, n_sizes, exclusion)
        return _fused.run(x_lib[sources], rows, y_lib, b"" if keep == PREDICTIONS else y_query, dims[sources],
                          nbrs[sources], sizes, lib_time, query_time[queries], out, shape, task, keep,
                          search, [trees[x] for x in range(n_x)[sources]] if trees else None)

    work = n_query * (n_lib * int(np.sum(x_dims)) + n_sizes * (n_y * int(nbrs.sum()) + n_x * _LIST_WORK))
    if Y_sample is None:
        tree_bytes = n_lib * 4 * (e_max + 4)
        found = predict(run, n_x, n_query, y_shift, e_y, work, share if search else None, tree_bytes)
        return None if found is None else torch.from_numpy(found)
    found = score(run, metric, n_sizes, n_x, y_query, e_y, work, share if search else None)
    return None if found is None else torch.from_numpy(found[np.argsort(order)])
