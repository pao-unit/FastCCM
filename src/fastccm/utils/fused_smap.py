"""CPU S-Map scores through the compiled kernel in `_smap.c`."""
import numpy as np
import torch

from .centre import column_shift
from .fused_scores import PREDICTIONS, float32, predict, score

try:
    from .. import _smap
except ImportError:  # no suitable compiler at install time: callers keep the torch path
    _smap = None

_WIDE = 16  # targets, and library times, come in groups of this size


def available():
    return _smap is not None


def scores(X_lib, X_sample, Y_lib, Y_sample, lib_idx, sample_idx, x_dims, exclusion_rad, theta, ridge, metric):
    """
    Scores with shape (1, E_y, n_Y, n_X), or None if some query has no usable
    library point. If `Y_sample` is None, these are the predictions instead, with
    shape (1, n_query, E_y, n_Y, n_X).

    Inputs are CPU tensors shaped (series, time, width), as sampled. Column means
    are removed here, while the columns still have the input's precision, except
    with a ridge penalty: that also shrinks the intercept, so there the result
    depends on where the series are centred.
    """
    n_x, n_lib, e_max = X_lib.shape
    n_ts_y, _, e_y = Y_lib.shape
    n_query, n_y = X_sample.shape[1], n_ts_y * e_y

    x_lib, x_query = X_lib.numpy().transpose(0, 2, 1), X_sample.numpy()
    y_lib, y_shift = Y_lib.numpy(), np.zeros((n_ts_y, 1, e_y), dtype=np.float32)
    if not ridge > 0:
        x_shift, y_shift = column_shift(x_lib, axis=2), column_shift(y_lib, axis=1)
        x_lib, x_query = x_lib - x_shift, x_query - x_shift.transpose(0, 2, 1)
        y_lib = y_lib - y_shift
    y_query, y_mean = None, np.zeros(n_y)
    if Y_sample is not None:
        y_query = (Y_sample.numpy() - y_shift).transpose(1, 0, 2).reshape(-1, n_y)
        y_mean = column_shift(y_query, axis=0)  # the metric's sums are taken around it
        y_query = float32(y_query - y_mean)
    groups, by_target = -(-n_y // _WIDE), y_lib.transpose(1, 0, 2).reshape(n_lib, n_y)
    targets = np.zeros((n_lib, groups * _WIDE) if _smap.BY_ROW else (groups, n_lib, _WIDE), dtype=np.float32)
    if _smap.BY_ROW:
        targets[:, :n_y] = by_target
    else:
        for group, first in zip(targets, range(0, n_y, _WIDE)):
            group[:, :min(_WIDE, n_y - first)] = by_target[:, first:first + _WIDE]
    lib_time = np.zeros(-(-n_lib // _WIDE) * _WIDE, dtype=np.int32)
    lib_time[:n_lib] = lib_idx.numpy()
    x_lib, x_query, y_mean = float32(x_lib), float32(x_query), float32(y_mean)
    dims = np.asarray(x_dims, dtype=np.int64)
    query_time = np.ascontiguousarray(sample_idx.numpy(), dtype=np.int32)
    exclusion = -1 if exclusion_rad is None else max(-1, min(int(np.floor(exclusion_rad)), 2**31 - 1))
    model = (-1.0 if theta is None else float(theta), float(ridge))

    def run(sources, queries, task, keep, out):
        rows = float32(x_query[sources, queries])
        shape = (len(rows), e_max, n_lib, rows.shape[1], n_y, exclusion)
        return _smap.run(x_lib[sources], rows, targets, b"" if keep == PREDICTIONS else y_query, y_mean,
                         dims[sources], lib_time, query_time[queries], out, shape, model, task, keep)

    per_pair = sum((e + 1) * (e + 2) // 2 + e + 30 + n_y for e in dims.tolist())
    work = n_query * n_lib * per_pair
    if Y_sample is None:
        found = predict(run, n_x, n_query, y_shift, e_y, work)
    else:
        found = score(run, metric, 1, n_x, y_query, e_y, work)
    return None if found is None else torch.from_numpy(found)
