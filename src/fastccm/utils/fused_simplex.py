"""CPU simplex correlation scores through the compiled kernel in `_fused.c`."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .metrics import stream_metric_state_finalize

try:
    from .. import _fused
except ImportError:  # no compiler at install time: callers keep the torch path
    _fused = None

# Multiply-adds below which starting threads costs more than it saves.
_SERIAL_WORK = 2_000_000


def available():
    return _fused is not None


def _blocks(total, parts):
    edges = np.linspace(0, total, min(total, parts) + 1).astype(int)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def corr_scores(X_lib, X_sample, Y_lib, Y_sample, lib_idx, sample_idx,
                x_dims, nbrs_num, library_sizes, exclusion_rad):
    """
    Correlation scores with shape (n_sizes, E_y, n_Y, n_X), or None if some
    query has no usable neighbor.

    Inputs are float32 CPU tensors shaped (series, time, width). Each entry of
    `library_sizes` scores the library made of that many leading columns of
    `X_lib`/`Y_lib`, so all sizes share one scan.
    """
    n_x, n_lib, e_max = X_lib.shape
    n_ts_y, _, e_y = Y_lib.shape
    n_query, n_y = X_sample.shape[1], n_ts_y * e_y

    # The weights sum to one, so shifting a target shifts its predictions alike
    # and leaves the correlation unchanged; near zero, float32 sums are safe.
    centre = Y_lib.nanmean(dim=1, keepdim=True).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    y_lib = (Y_lib - centre).permute(1, 0, 2).reshape(n_lib, n_y).contiguous().numpy()
    y_query = (Y_sample - centre).permute(1, 0, 2).reshape(n_query, n_y).contiguous().numpy()

    order = np.argsort(np.asarray(library_sizes), kind="stable")
    sizes = np.asarray(library_sizes, dtype=np.int64)[order]
    n_sizes = len(sizes)
    nbrs = np.asarray(nbrs_num, dtype=np.int64)
    arrays = (
        X_lib.permute(0, 2, 1).contiguous().numpy(), X_sample.contiguous().numpy(),
        y_lib, y_query,
        np.asarray(x_dims, dtype=np.int64), nbrs, sizes,
        lib_idx.to(torch.int64).contiguous().numpy(), sample_idx.to(torch.int64).contiguous().numpy(),
    )
    exclusion = -1 if exclusion_rad is None else max(-1, int(exclusion_rad))
    shape = (n_x, e_max, n_lib, n_query, n_y, n_sizes, exclusion)

    work = n_query * (n_lib * sum(x_dims) + n_sizes * n_y * int(nbrs.sum()))
    threads = 1 if work < _SERIAL_WORK else torch.get_num_threads()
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

    def layout(a):  # (..., n_y) -> (E_y, n_Y, ...)
        a = torch.from_numpy(a)
        return a.reshape(*a.shape[:-1], n_ts_y, e_y).movedim((-1, -2), (0, 1))

    truth = y_query.astype(np.float64)
    state = {
        "n": n_query, "D": e_y, "dtype": torch.float32, "acc_dtype": torch.float64, "device": "cpu",
        "sumA": layout(sums[0]), "sumAA": layout(sums[1]), "sumAB": layout(sums[2]),
        "sumB": layout(truth.sum(0))[..., None, None],
        "sumBB": layout(np.einsum("ij,ij->j", truth, truth))[..., None, None],
    }
    scores = stream_metric_state_finalize("corr", state)  # (E_y, n_Y, n_sizes, n_X)
    out = torch.empty((n_sizes, e_y, n_ts_y, n_x), dtype=torch.float32)
    out[torch.from_numpy(order)] = scores.permute(2, 0, 1, 3).contiguous()
    return out
