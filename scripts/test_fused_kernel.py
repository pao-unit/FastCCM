#!/usr/bin/env python3
"""
Checks for the compiled simplex kernel and for source centring.

Run with `python scripts/test_fused_kernel.py`, or through pytest. The reference
is the PyTorch path in float64, plus a plain NumPy implementation.
"""
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastccm import Functions, PairwiseCCM  # noqa: E402
from fastccm.utils import fused_scores, fused_simplex  # noqa: E402

DIMS = [1, 2, 3, 5, 7, 10]


def make(T=400, dims=DIMS, targets=9, width=2, offset=0.0, seed=0):
    """Noisy oscillators: distances are tie-free, so every backend must agree."""
    rng = np.random.default_rng(seed)
    t = np.arange(T + 20)
    n = max(len(dims), targets) + width
    base = np.stack([np.sin(t / (3 + i)) + 0.5 * np.sin(t / (1.7 + 0.6 * i))
                     + 0.3 * rng.standard_normal(T + 20) for i in range(n)], 1) + offset
    X = [np.stack([base[20 - m:20 - m + T, i] for m in range(E)], 1) for i, E in enumerate(dims)]
    return X, [base[20:, i:i + width] for i in range(targets)]


def score(X, Y, backend="fused", dtype="float32", **kw):
    kw = {"exclusion_window": 3, "seed": 0, **kw}
    return PairwiseCCM("cpu", dtype=dtype).score_matrix(X, Y, backend=backend, **kw)


def close(a, b, tol=1e-5):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN pattern differs"
    worst = np.nanmax(np.abs(a - b)) if a.size and not np.isnan(a).all() else 0.0
    assert worst <= tol, f"max difference {worst:.2e} > {tol:.0e}"


def raises(kind, call):
    try:
        call()
    except kind:
        return
    raise AssertionError(f"expected {kind.__name__}")


def test_kernel_is_built():
    assert fused_simplex.available(), "build it with `python setup.py build_ext --inplace`"


def test_matches_float64():
    X, Y = make()
    for kw in ({}, {"exclusion_window": None}, {"exclusion_window": 0}, {"exclusion_window": 60},
               {"tp": 4}, {"library_size": 150, "sample_size": 90}, {"library_size": "auto", "sample_size": "auto"},
               {"nbrs_num": 4}, {"nbrs_num": [2, 9, 4, 1, 30, 5]}, {"subtract_global": True}):
        # A self match (distance 0) is only approximately 0 on the matmul path.
        tol = 2e-3 if kw.get("exclusion_window", 3) is None else 1e-5
        close(score(X, Y, **kw), score(X, Y, "torch", "float64", **kw), tol)


def test_matches_plain_numpy():
    X, Y = make(T=250, width=1)
    T, want = 250, np.empty((1, len(Y), len(X)))
    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None])
    for i, x in enumerate(X):
        D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        D[lag <= 3] = np.inf
        idx = np.argsort(D, 1)[:, :x.shape[1] + 1]
        d = np.take_along_axis(D, idx, 1)
        w = np.exp(-d / d[:, :1])
        w /= w.sum(1, keepdims=True)
        for j, y in enumerate(Y):
            want[0, j, i] = np.corrcoef((w * y[idx, 0]).sum(1), y[:, 0])[0, 1]
    close(score(X, Y), want)


def test_target_widths_and_input_types():
    X, Y = make()
    ragged = [y[-(400 - 7 * i):, :1 + i % 2] for i, y in enumerate(Y)]
    close(score(X, ragged), score(X, ragged, "torch", "float64"))
    same, _ = make(dims=[4] * 6)
    want = score(same, Y)
    for block in (np.stack(same), torch.tensor(np.stack(same)), [torch.tensor(x) for x in same],
                  [np.asarray(x, np.float32) for x in same]):
        close(score(block, Y), want)


def test_thread_count_does_not_matter():
    before, work = torch.get_num_threads(), fused_scores._WORK_PER_THREAD
    try:
        fused_scores._WORK_PER_THREAD = 1  # these inputs are too small to be split otherwise
        for dims, targets in (([5], 1), ([5, 3], 700), (DIMS * 8, 3)):
            X, Y = make(T=700, dims=dims, targets=targets, width=1)
            torch.set_num_threads(1)
            one = score(X, Y)
            for threads in (2, 4, 9):
                torch.set_num_threads(threads)
                close(score(X, Y), one, 1e-6)
    finally:
        fused_scores._WORK_PER_THREAD = work
        torch.set_num_threads(before)


def test_small_calls_use_few_threads():
    """Threads follow the work, however many PyTorch may use."""
    before, pool, started = torch.get_num_threads(), fused_scores.ThreadPoolExecutor, []

    def counting(threads):
        started.append(threads)
        return pool(threads)

    fused_scores.ThreadPoolExecutor = counting
    try:
        torch.set_num_threads(64)
        X, Y = make(dims=[3], targets=1, width=1)
        score(X, Y)
        assert not started, started
        X, Y = make(T=1000, dims=[5] * 20, targets=20)
        score(X, Y)
        assert 2 <= started[0] <= 40, started
    finally:
        fused_scores.ThreadPoolExecutor = pool
        torch.set_num_threads(before)


def test_sweep_equals_separate_calls():
    X, Y = make()
    ccm = PairwiseCCM("cpu")
    sizes = [300, 40, 120, 40, 5000]
    for kw in ({}, {"tp": 3}, {"sample_size": 77}, {"nbrs_num": 6}):
        kw = {"exclusion_window": 3, "seed": 5, **kw}
        swept = ccm._score_library_sizes(X, Y, sizes, **kw)
        # Not to the last bit: each call centres on its own library.
        close(swept, np.stack([ccm.score_matrix(X, Y, library_size=s, backend="fused", **kw) for s in sizes]), 5e-6)
    args = dict(library_sizes=[30, 100, 250], trials=3, exclusion_window=3, seed=1)
    f = Functions(device="cpu")
    reference = Functions(device="cpu", dtype="float64", compute_dtype="float64")
    a, b = f.convergence_test(X, Y, **args), reference.convergence_test(X, Y, **args)
    for key in ("X_to_Y", "Y_to_X"):
        close(a[key], b[key])


def test_missing_constant_and_infinite_values():
    X, Y = make(width=1)
    X = [x.copy() for x in X]
    Y = [y.copy() for y in Y]
    X[2][50:60] = np.nan
    Y[1][5] = np.nan
    Y[2][:] = 7.25
    Y[3][:] = np.nan
    X[4][100] = np.inf
    # Queries with NaN have no neighbours, so keep them out of the library only.
    raises(RuntimeError, lambda: score(X, Y))
    raises(RuntimeError, lambda: score(X, Y, "torch"))
    clean, _ = make(width=1)
    close(score(clean, Y), score(clean, Y, "torch", "float64"))
    clean[3] = np.full_like(clean[3], 400.0)
    assert np.isfinite(score(clean, Y)[0, 0, [0, 1, 2, 4, 5]]).all()


def test_errors_and_fallback():
    X, Y = make()
    for backend in ("torch", "fused"):
        raises(RuntimeError, lambda: score(X, Y, backend, exclusion_window=1000))
        raises(ValueError, lambda: score(X, Y, backend, batch_size=0))
    raises(ValueError, lambda: score(X, Y, "other"))
    raises(ValueError, lambda: score(X, Y, "fused", "float64"))
    raises(RuntimeError, lambda: score(X, Y, "auto", library_size=5, exclusion_window=None))
    for metric in ("mse", "rmse", "mae", "neg_nrmse", "dcorr"):
        close(score(X, Y, "fused", metric=metric), score(X, Y, "torch", metric=metric), 1e-4)
    kernel, fused_simplex._fused = fused_simplex._fused, None
    try:
        close(score(X, Y, "auto"), score(X, Y, "torch"), 0)
        got = Functions(device="cpu").convergence_test(X, Y, library_sizes=[50, 200], trials=2, exclusion_window=3, seed=0)
    finally:
        fused_simplex._fused = kernel
    want = Functions(device="cpu").convergence_test(X, Y, library_sizes=[50, 200], trials=2, exclusion_window=3, seed=0)
    close(got["X_to_Y"], want["X_to_Y"], 2e-3)  # E=1 has near-ties in float32 matmul distances


def test_series_mean_does_not_matter():
    """float32 stays close to float64 however far a series sits from zero."""
    grid = dict(E_range=np.arange(1, 6), tau_range=np.arange(1, 4), tp_range=np.array([1]),
                sample_size=200, library_size=200, exclusion_window=3, seed=0)
    for offset in (0.0, 400.0):
        X, Y = make(dims=[4] * 6, offset=offset)
        call = dict(exclusion_window=3, seed=0)
        paths = {
            "torch simplex": (1e-4, lambda c: c.score_matrix(X, Y, backend="torch", **call)),
            "fused simplex": (1e-4, lambda c: c.score_matrix(X, Y, **call)),
            "simplex - global": (1e-3, lambda c: c.score_matrix(X, Y, subtract_global=True, **call)),
            "moran": (1e-4, lambda c: c.moran_matrix(X, Y, **call)["I"]),
            "smap": (5e-3, lambda c: c.score_matrix(X, Y, method="smap", theta=2.0, **call)),
            "predict": (5e-3, lambda c: c.predict_matrix(X, Y, [x[:80] for x in X], **call) - offset),
        }
        for name, (tol, run) in paths.items():
            try:
                close(run(PairwiseCCM("cpu")), run(PairwiseCCM("cpu", dtype="float64")), tol)
            except AssertionError as e:
                raise AssertionError(f"{name} at mean {offset}: {e}") from None
        series = Y[0][:, 0]
        for sg in (False, True):
            a, b = (Functions(device="cpu", dtype=d, compute_dtype=d).find_optimal_embedding_params(
                series, subtract_global=sg, **grid)["result"] for d in ("float32", "float64"))
            close(a, b, 1e-4)


def main():
    warnings.filterwarnings("ignore")
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print("ok    ", name)
            except Exception:
                failed += 1
                print("FAILED", name)
                traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
