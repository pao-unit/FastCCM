"""
CPU S-Map correlation scores through the compiled kernel in `_smap.c`.

NumPy and a thread pool only, for the reason given in `fused_simplex`.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .centre import column_shift
from .fused_simplex import _WORK_PER_THREAD, _blocks, _float32, correlations

try:
    from .. import _smap
except ImportError:  # no suitable compiler at install time: callers keep the torch path
    _smap = None

_WIDE = 16  # targets, and library times, come in groups of this size


def available():
    return _smap is not None


def corr_scores(X_lib, X_sample, Y_lib, Y_sample, lib_idx, sample_idx, x_dims, exclusion_rad, theta, ridge):
    """
    Correlation scores with shape (1, E_y, n_Y, n_X), or None if some query has
    no usable library point.

    Inputs are CPU tensors shaped (series, time, width), as sampled. Column means
    are removed here, while the columns still have the input's precision, except
    with a ridge penalty: that also shrinks the intercept, so there the result
    depends on where the series are centred.
    """
    n_x, n_lib, e_max = X_lib.shape
    n_ts_y, _, e_y = Y_lib.shape
    n_query, n_y = X_sample.shape[1], n_ts_y * e_y

    x_lib, x_query = X_lib.numpy().transpose(0, 2, 1), X_sample.numpy()
    y_lib, y_query = Y_lib.numpy(), Y_sample.numpy()
    if not ridge > 0:
        x_shift, y_shift = column_shift(x_lib, axis=2), column_shift(y_lib, axis=1)
        x_lib, x_query = x_lib - x_shift, x_query - x_shift.transpose(0, 2, 1)
        y_lib, y_query = y_lib - y_shift, y_query - y_shift
    y_query = y_query.transpose(1, 0, 2).reshape(-1, n_y)
    y_mean = column_shift(y_query, axis=0)  # correlations are summed around it
    y_query = _float32(y_query - y_mean)
    groups, by_target = -(-n_y // _WIDE), y_lib.transpose(1, 0, 2).reshape(n_lib, n_y)
    targets = np.zeros((n_lib, groups * _WIDE) if _smap.BY_ROW else (groups, n_lib, _WIDE), dtype=np.float32)
    if _smap.BY_ROW:
        targets[:, :n_y] = by_target
    else:
        for group, first in zip(targets, range(0, n_y, _WIDE)):
            group[:, :min(_WIDE, n_y - first)] = by_target[:, first:first + _WIDE]
    lib_time = np.zeros(-(-n_lib // _WIDE) * _WIDE, dtype=np.int32)
    lib_time[:n_lib] = lib_idx.numpy()
    arrays = (
        _float32(x_lib), _float32(x_query), targets, y_query, _float32(y_mean),
        np.asarray(x_dims, dtype=np.int64), lib_time, np.ascontiguousarray(sample_idx.numpy(), dtype=np.int32),
    )
    exclusion = -1 if exclusion_rad is None else max(-1, min(int(np.floor(exclusion_rad)), 2**31 - 1))
    shape = (n_x, e_max, n_lib, n_query, n_y, exclusion)
    model = (-1.0 if theta is None else float(theta), float(ridge))

    pairs = [(e + 1) * (e + 2) // 2 + e + 30 + n_y for e in x_dims]
    threads = max(1, min(torch.get_num_threads(), n_query * n_lib * sum(pairs) // _WORK_PER_THREAD))
    if n_x >= 2 * threads:
        # Whole sources per task: outputs are disjoint, so one set is shared.
        tasks = [(x0, x1, 0, n_query) for x0, x1 in _blocks(n_x, 4 * threads)]
        shared = [np.zeros((n_x, n_y)) for _ in range(3)]
        outputs = [shared] * len(tasks)
    else:
        # Too few sources to go around: split the queries and add up the parts.
        tasks = [(0, n_x, q0, q1) for q0, q1 in _blocks(n_query, threads)]
        outputs = [[np.zeros((n_x, n_y)) for _ in range(3)] for _ in tasks]

    def run(task, sums):
        return _smap.run(*arrays, *sums, shape, model, task)

    if threads == 1:
        usable = all([run(t, o) for t, o in zip(tasks, outputs)])
    else:
        with ThreadPoolExecutor(threads) as pool:
            usable = all(list(pool.map(run, tasks, outputs)))
    if not usable:
        return None
    sums = outputs[0] if n_x >= 2 * threads else [sum(part) for part in zip(*outputs)]
    r = correlations(*sums, y_query).astype(np.float32)
    return torch.from_numpy(r.reshape(1, n_x, n_ts_y, e_y).transpose(0, 3, 2, 1).copy())
