# ccm_utils.py
import logging
import math
import sys
import warnings
import torch
import numpy as np
from fastccm import PairwiseCCM
from fastccm.utils.metrics import KERNEL_KEEPS
from fastccm.utils.surrogates import columns_by_length
from fastccm.utils.utils import get_td_embedding_np
import matplotlib.pyplot as plt
from matplotlib import cm
import os

try:
    from fastccm.utils.runtime import tqdm
except Exception:  # pragma: no cover
    tqdm = None


class Functions:
    def __init__(
        self,
        device="cpu",
        dtype="float32",
        compute_dtype="float32",
        memory_budget_gb=1.0,
        verbose=0,
        log_file=None,
    ):
        """
        Initializes the CCMFunction with a PairwiseCCM instance.

        Parameters:
            device (str): The computation device ('cpu' or 'cuda') to use for all calculations.
        """
        self.ccm = PairwiseCCM(
            device=device,
            dtype=dtype,
            compute_dtype=compute_dtype,
            memory_budget_gb=memory_budget_gb,
            verbose=verbose,
            log_file=log_file,
        )

    def _common_length(self, *series_groups):
        return min(arr.shape[0] for group in series_groups for arr in group)

    def _suffix_aligned(self, series_group, length):
        return [arr[-length:] for arr in series_group]

    def _make_out_array(self, shape, dtype=np.float32, out_path=None, fill_value=np.nan, order="C"):
        """
        """
        if out_path is None:
            arr = np.full(shape, fill_value, dtype=dtype, order=order)
            return arr

        out_path = os.fspath(out_path)
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        mm = np.memmap(out_path, mode="w+", dtype=dtype, shape=shape, order=order)

        # Fill (NaN fill requires float dtype)
        if fill_value is not None:
            mm[...] = fill_value
            mm.flush()

        return mm

    def _make_total_block_progress(self, total_blocks, desc, unit="block"):
        logger = getattr(self.ccm, "logger", None)
        if total_blocks <= 1 or logger is None:
            return None
        if not logger.isEnabledFor(logging.INFO) or tqdm is None:
            return None
        return tqdm(
            total=total_blocks,
            desc=desc,
            unit=unit,
            unit_scale=unit != "block",
            file=sys.stderr,
            leave=False,
            dynamic_ncols=True,
        )

    def _resolve_sizes_compute_(self, X_emb, Y_emb, library_size, sample_size, tp):
        # Mirror PairwiseCCM.__ccm_core 'compute' defaults using GLOBAL min_len
        min_len = min(min(arr.shape[0] for arr in X_emb),
                      min(arr.shape[0] for arr in Y_emb))
        if library_size is None:
            L = min_len
        elif library_size == "auto":
            L = min(min_len // 2, 700)
        else:
            L = int(library_size)

        if sample_size is None:
            S = min_len
        elif sample_size == "auto":
            S = min(min_len // 6, 250)
        else:
            S = int(sample_size)
        return L, S

    def _resolve_sizes_predict_(self, X_lib_emb, Y_lib_emb, X_pred_emb, library_size, tp):
        # Mirror PairwiseCCM.__ccm_core 'predict' defaults using GLOBAL minima
        min_len_lib = min(min(arr.shape[0] for arr in X_lib_emb),
                          min(arr.shape[0] for arr in Y_lib_emb))
        if X_pred_emb is None:
            min_len_pred = min(arr.shape[0] for arr in X_lib_emb)
        else:
            min_len_pred = min(arr.shape[0] for arr in X_pred_emb)

        if library_size is None:
            L = min_len_lib
        elif library_size == "auto":
            L = min(min_len_lib // 2, 700)
        else:
            L = int(library_size)
        return L, min_len_pred

    def compute_blocked(self, *args, **kwargs):
        warnings.warn("Functions.compute_blocked → Functions.score_matrix_blocked", DeprecationWarning)
        return self.score_matrix_blocked(*args, **kwargs)

    def predict_blocked(self, *args, **kwargs):
        warnings.warn("Functions.predict_blocked → Functions.predict_matrix_blocked", DeprecationWarning)
        return self.predict_matrix_blocked(*args, **kwargs)

    def score_matrix_blocked(
        self,
        X_emb,
        Y_emb=None,
        *,
        x_block=64,
        y_block=64,
        library_size=None,
        sample_size=None,
        exclusion_window=0,
        tp=0,
        method="simplex",
        seed=None,
        metric="corr",
        out_path=None,         
        out_dtype=np.float32,  
        **kwargs
    ):
        """
        Compute CCM in (n_X x n_Y) blocks to reduce peak memory.

        Returns
        -------
        np.ndarray  with shape (E_y_max, n_Y, n_X)
        """
        import numpy as np

        if Y_emb is None:
            Y_emb = X_emb

        min_len = self._common_length(X_emb, Y_emb)
        X_emb_aligned = self._suffix_aligned(X_emb, min_len)
        Y_emb_aligned = self._suffix_aligned(Y_emb, min_len)

        nX, nY = len(X_emb), len(Y_emb)
        E_y_max = max(y.shape[-1] for y in Y_emb)

        # Preallocate and fill with NaN (in case some Y have smaller E)
        #out = np.full((E_y_max, nY, nX), np.nan, dtype=np.float32)

        # Resolve sizes globally so each block uses identical sampling defaults
        L_res, S_res = self._resolve_sizes_compute_(X_emb_aligned, Y_emb_aligned, library_size, sample_size, tp)

        out = self._make_out_array((E_y_max, nY, nX), dtype=out_dtype, out_path=out_path, fill_value=np.nan)
        total_blocks = math.ceil(nY / y_block) * math.ceil(nX / x_block)
        progress = self._make_total_block_progress(total_blocks, "score blocks")

        try:
            for y0 in range(0, nY, y_block):
                y1 = min(y0 + y_block, nY)
                for x0 in range(0, nX, x_block):
                    x1 = min(x0 + x_block, nX)

                    r_blk = self.ccm.score_matrix(
                        X_emb_aligned[x0:x1],
                        Y_emb_aligned[y0:y1],
                        library_size=L_res,
                        sample_size=S_res,
                        exclusion_window=exclusion_window,
                        tp=tp,
                        method=method,
                        seed=seed,
                        metric=metric,
                        clean_after=False,
                        **kwargs
                    )  # shape: (E_y_blk, y_len, x_len)

                    Ey_blk = r_blk.shape[0]
                    out[:Ey_blk, y0:y1, x0:x1] = r_blk

                    if isinstance(out, np.memmap):
                        out.flush()
                    if progress is not None:
                        progress.update(1)
        finally:
            if progress is not None:
                progress.close()

        return out

    def predict_matrix_blocked(
        self,
        X_lib_emb,
        Y_lib_emb=None,
        X_pred_emb=None,
        *,
        x_block=64,
        y_block=64,
        library_size=None,
        exclusion_window=0,
        tp=0,
        method="simplex",
        seed=None,
        metric="corr",
        out_path=None,          
        out_dtype=np.float32,   
        **kwargs
    ):
        """
        Predict in (n_X x n_Y) blocks. Forces a GLOBAL S_pred so output is a single tensor.

        Returns
        -------
        np.ndarray with shape (S_pred_global, E_y_max, n_Y, n_X)
        """
        import numpy as np

        if Y_lib_emb is None:
            Y_lib_emb = X_lib_emb

        min_len_lib = self._common_length(X_lib_emb, Y_lib_emb)
        X_lib_aligned = self._suffix_aligned(X_lib_emb, min_len_lib)
        Y_lib_aligned = self._suffix_aligned(Y_lib_emb, min_len_lib)

        nX, nY = len(X_lib_emb), len(Y_lib_emb)
        E_y_max = max(y.shape[-1] for y in Y_lib_emb)

        # Resolve global library size and a global S_pred
        L_res, S_pred = self._resolve_sizes_predict_(X_lib_aligned, Y_lib_aligned, X_pred_emb, library_size, tp)

        # Build a trimmed X_pred view so every block uses the same S_pred
        if X_pred_emb is None:
            X_pred_trimmed = [x[-S_pred:] for x in X_lib_emb]
        else:
            X_pred_trimmed = [x[-S_pred:] for x in X_pred_emb]

        #out = np.full((S_pred, E_y_max, nY, nX), np.nan, dtype=np.float32)
        out = self._make_out_array((S_pred, E_y_max, nY, nX), dtype=out_dtype, out_path=out_path, fill_value=np.nan)
        total_blocks = math.ceil(nY / y_block) * math.ceil(nX / x_block)
        progress = self._make_total_block_progress(total_blocks, "predict blocks")

        try:
            for y0 in range(0, nY, y_block):
                y1 = min(y0 + y_block, nY)
                for x0 in range(0, nX, x_block):
                    x1 = min(x0 + x_block, nX)

                    A_blk = self.ccm.predict_matrix(
                        X_lib_aligned[x0:x1],
                        Y_lib_aligned[y0:y1],
                        X_pred_trimmed[x0:x1],
                        library_size=L_res,
                        exclusion_window=exclusion_window,
                        tp=tp,
                        method=method,
                        seed=seed,
                        metric=metric,
                        clean_after=False,
                        **kwargs
                    )  # shape: (S_pred, E_y_blk, y_len, x_len)

                    Ey_blk = A_blk.shape[1]
                    out[:, :Ey_blk, y0:y1, x0:x1] = A_blk

                    if isinstance(out, np.memmap):
                        out.flush()
                    if progress is not None:
                        progress.update(1)
        finally:
            if progress is not None:
                progress.close()

        return out

    def convergence_test(
            self, 
            X_emb, 
            Y_emb=None, 
            library_sizes="auto", 
            sample_size=None, 
            exclusion_window=0, 
            tp=0, 
            method="simplex",
            trials=3, 
            seed=None, 
            metric="corr",
            **kwargs
    ):
        """
        Run a CCM convergence test by sweeping the library size.

        Parameters:
            X_emb : list[np.ndarray]
                List of input time series data embeddings.
            Y_emb : list[np.ndarray] or None, optional
                List of target time series data embeddings. If None, defaults to X.
            library_sizes : list[int] | np.ndarray | "auto", optional
                List of subset sizes to test for convergence.
                If "auto", set as logarithmically spaced values between max(max common length//100, 10) and max common length.
            sample_size : int | "auto" | None, optional
                Number of random samples of embeddings to estimate prediction quality. 
                If None, set to max common length. If "auto", set to max common length//6.
            exclusion_window : int, optional
                Minimum temporal gap (in samples) around each query index. Neighbors with
                |t_neighbor − t_query| ≤ exclusion_window are excluded (self-match excluded
                when 0).
            tp : int, optional
                Prediction horizon. Predicts Y[t + tp] from X[t]. Default: 0.
            method : {"simplex", "smap"}, optional
                Local regressor: k-NN weighted average ("simplex") or locally weighted
                linear ("smap"). Default: "simplex".
            trials : int, optional
                Number of independent trials per library size. Default: 10.
            seed : int or None, optional
                Base seed for reproducible random sampling. For trial t, the seed passed
                to X→Y is (seed + t) and to Y→X is (seed + t + 10000). If None, sampling
                is non-deterministic. For "simplex", tests with a seed are faster: the
                libraries of a trial are then parts of each other and searched together.
            metric : {"corr","mse","rmse","neg_nrmse","dcorr"} or Callable, optional
                Scoring function applied to (prediction, target). If a string, one of the
                built-ins. If a callable, it must accept (A, B) with shapes
                [S, E_y, n_Y, n_X] and return [E_y, n_Y, n_X].
                Default: "corr".
            **kwargs: Additional parameters for CCM, including:
                - nbrs_num : int or list[int]
                    Number of neighbors for "simplex". Defaults to E + 1 internally.
                - theta : float (for "smap") 
                    Local weighting parameter for "smap". Defaults to 5 internally.

        Returns
        -------
        dict
            {
            "library_sizes": np.ndarray,     # same values as `library_sizes`
            "X_to_Y": np.ndarray,            # shape: (n_sizes, trials, E_y, n_Y, n_X)
            "Y_to_X": np.ndarray,            # shape: (n_sizes, trials, E_x, n_X, n_Y)
            }
        """
        if Y_emb is None:
            Y_emb = X_emb  # Default Y to X if not provided

        num_ts_X = len(X_emb)
        num_ts_Y = len(Y_emb)

        min_len = min(
            min(y.shape[0] for y in Y_emb),
            min(x.shape[0] for x in X_emb)
        )

        # Handle library_sizes
        if isinstance(library_sizes, str) and library_sizes == "auto":
            lo = max(min_len // 100, 10)
            hi = max(min_len, lo + 1)
            library_sizes = np.unique(
                np.logspace(np.log10(lo), np.log10(hi), num=10, dtype=int)
            ).tolist()
        elif not isinstance(library_sizes, (list, np.ndarray)):
            raise ValueError("library_sizes must be either 'auto', a list, or a numpy array.")

            
        res_X_to_Y = []
        res_Y_to_X = []

        # Where a fused kernel applies, trials run together and sizes share a scan.
        swept = None
        if method == "simplex":
            swept = self._swept_convergence(
                X_emb, Y_emb, library_sizes, trials, None if seed is None else int(seed),
                sample_size=sample_size, exclusion_window=exclusion_window, tp=tp,
                method=method, metric=metric, **kwargs
            )
        if swept is not None:
            return {"library_sizes": np.array(library_sizes), "X_to_Y": swept[0], "Y_to_X": swept[1]}

        # Running convergence test for each subset size
        for size in library_sizes:
            res_X_to_Y_size = []
            res_Y_to_X_size = []

            for t in range(trials):
                trial_seed_xy = None if seed is None else int(seed) + t
                trial_seed_yx = None if seed is None else int(seed) + t + 10000
                # Calculate CCM for X -> Y
                res_X_to_Y_size.append(self.ccm.score_matrix(
                    X_emb, Y_emb,
                    library_size=size, sample_size=sample_size,
                    exclusion_window=exclusion_window, tp=tp,
                    method=method,
                    seed=trial_seed_xy, metric=metric, clean_after=False, **kwargs
                ))

                # Calculate CCM for Y -> X
                res_Y_to_X_size.append(self.ccm.score_matrix(
                    Y_emb, X_emb,
                    library_size=size, sample_size=sample_size,
                    exclusion_window=exclusion_window, tp=tp,
                    method=method,
                    seed=trial_seed_yx, metric=metric, clean_after=False, **kwargs
                ))
                
            # Store results for current subset size
            res_X_to_Y.append(res_X_to_Y_size)
            res_Y_to_X.append(res_Y_to_X_size)

        # Convert lists to numpy arrays for easier analysis and visualization
        return {
            "library_sizes": np.array(library_sizes),
            "X_to_Y": np.array(res_X_to_Y),
            "Y_to_X": np.array(res_Y_to_X)
        }

    def _swept_convergence(self, X_emb, Y_emb, library_sizes, trials, seed, **kwargs):
        """
        Both directions as (n_sizes, trials, ...), or None to make a call for
        each size and trial. Without a seed every size draws its own libraries.
        """
        both = []
        for source, target, offset in ((X_emb, Y_emb, 0), (Y_emb, X_emb, 10000)):
            if seed is not None:
                runs = [(library_sizes, range(seed + offset, seed + offset + trials))]
            else:
                runs = [([size], torch.randint(2**31 - 1, (trials,)).tolist()) for size in library_sizes]
            parts = []
            for sizes, seeds in runs:
                parts.append(self.ccm._score_trials(source, target, sizes, seeds=seeds, **kwargs))
                if parts[-1] is None:
                    return None
            if not parts:
                return None
            both.append(np.concatenate(parts))
        return both

    def surrogate_test(
            self,
            X_emb,
            Y_emb=None,
            n_surrogates=1000,
            library_size=None,
            conv_library_size=None,
            conv_draws=4,
            exclusion_window=0,
            tp=0,
            method="simplex",
            seed=None,
            metric="corr",
            **kwargs
    ):
        """
        Test cross-map scores, and optionally their convergence, against surrogates.

        Every column of the targets is replaced by random-phase (Ebisuzaki)
        surrogates: series with the same power spectrum, and so with the same
        autocorrelation, but with random phases. The p-value of a score is the
        share of surrogates that the same source maps at least as well. Sources,
        libraries and neighbors stay as they are. For float32 simplex on CUDA,
        surrogates are made, scored and counted on the GPU.

        Parameters:
            X_emb : list[np.ndarray]
                Source embeddings, each with shape (T, E).
            Y_emb : list[np.ndarray] or None, optional
                Targets, each with shape (T, E_y). Every column is tested on its own.
                If None, defaults to X_emb. Surrogates are made from the whole series,
                also where sources are shorter and only its end is scored.
            n_surrogates : int, optional
                Number of surrogates of every target. No p-value is below
                1 / (n_surrogates + 1). Default: 1000.
            library_size : int | "auto" | None, optional
                Number of library points for the score. If None, all points; if "auto",
                half of them (at most 700). Every point is a query.
            conv_library_size : int or None, optional
                If given, convergence is tested too: the score less the mean score
                with `conv_draws` random libraries of this size. Default: None.
            conv_draws : int, optional
                Number of these small libraries. Default: 4.
            exclusion_window : int or None, optional
                Neighbors with |t_neighbor - t_query| <= exclusion_window are excluded.
            tp : int, optional
                Prediction horizon. Predicts Y[t + tp] from X[t]. Default: 0.
            method : {"simplex", "smap"}, optional
                Local regressor. Default: "simplex".
            seed : int or None, optional
                Seed for the surrogates and libraries. The score is the one of
                `score_matrix` with this seed, and small library i is drawn with
                seed + i. The same seed gives other surrogates on CUDA than elsewhere.
            metric : {"corr","mse","mae","rmse","neg_nrmse","dcorr"}, optional
                Scoring function. Default: "corr".
            **kwargs
                Options for PairwiseCCM.score_matrix, such as nbrs_num or theta.

        Returns
        -------
        dict
            {
            "n_surrogates": int,
            "score": np.ndarray,             # shape: (E_y, n_Y, n_X)
            "p": np.ndarray,                 # (1 + surrogates at least as good) / (1 + n_surrogates)
            "null_mean": np.ndarray,         # mean score of the surrogates
            "null_std": np.ndarray,          # and its standard deviation
            }
            With `conv_library_size` also "conv", "p_conv", "null_mean_conv" and
            "null_std_conv", the same for the convergence. Targets with missing
            values, which have no spectrum, and scores that are NaN get NaN.
        """
        if Y_emb is None:
            Y_emb = X_emb
        if len(X_emb) == 0 or len(Y_emb) == 0:
            raise ValueError("X_emb and Y_emb must be non-empty.")
        length = self._common_length(X_emb, Y_emb)
        points = length - int(tp)
        if not 0 < points <= length:
            raise ValueError("tp must be at least 0 and shorter than the series.")
        if int(n_surrogates) < 1:
            raise ValueError("n_surrogates must be positive.")
        library_size = min(points, self._resolve_sizes_compute_(X_emb, Y_emb, library_size, None, tp)[0])
        library_sizes = [library_size]
        if conv_library_size is not None:
            if not 0 < int(conv_library_size) < library_size:
                raise ValueError("conv_library_size must be positive and smaller than the library for the score.")
            if int(conv_draws) < 1:
                raise ValueError("conv_draws must be positive.")
            library_sizes += [int(conv_library_size)] * int(conv_draws)
        seed = int(torch.randint(2**31 - 1, ())) if seed is None else int(seed)
        if seed < 0:
            raise ValueError("seed must not be negative.")

        names = ("", "_conv")[:min(2, len(library_sizes))]
        shape = (max(series.shape[-1] for series in Y_emb), len(Y_emb), len(X_emb))
        result = {"n_surrogates": int(n_surrogates)}
        for name in names:
            for key in ("conv" if name else "score", f"p{name}", f"null_mean{name}", f"null_std{name}"):
                result[key] = np.full(shape, np.nan, dtype=np.float64 if key[0] == "p" else np.float32)

        groups = columns_by_length(Y_emb)
        scores = int(n_surrogates) * len(X_emb) * sum(len(series) for series, _, _ in groups)
        progress = self._make_total_block_progress(scores, "surrogates", unit="score")
        try:
            for series, dims, columns in groups:
                usable = np.isfinite(columns).all(axis=0)
                series, dims, columns = series[usable], dims[usable], columns[:, usable]
                if not len(series):
                    continue
                observed, totals = self.ccm._surrogate_totals(
                    X_emb, columns - columns.mean(axis=0), length=length, library_sizes=library_sizes, tp=int(tp),
                    seed=seed, n_surrogates=int(n_surrogates), metric=metric, exclusion_window=exclusion_window,
                    method=method, advance=progress.update if progress is not None else lambda scores: None, **kwargs
                )
                values = [observed[0]]
                if len(names) == 2:
                    values.append(observed[0] - observed[1:].mean(axis=0))
                for name, value, (count, total, squares) in zip(names, values, totals):
                    missing = np.isnan(value)
                    mean = total / n_surrogates
                    spread = np.sqrt(np.maximum(squares / n_surrogates - mean ** 2, 0))
                    for key, found in (("conv" if name else "score", value),
                                       (f"p{name}", (1 + count) / (1 + n_surrogates)),
                                       (f"null_mean{name}", mean), (f"null_std{name}", spread)):
                        result[key][dims, series] = np.where(missing, np.nan, found)
        finally:
            if progress is not None:
                progress.close()
        return result

    def prediction_interval_test(
            self, 
            x_emb, 
            y_emb, 
            library_size="auto", 
            sample_size="auto", 
            max_tp=1, 
            exclusion_window=0, 
            method="simplex", 
            seed=None, 
            metric="corr",
            **kwargs
    ):
        """
        Calculates CCM for different prediction intervals (tp).

        Parameters:
            x_emb : np.ndarray
                Input time series data embedding (source).
            y_emb : np.ndarray 
                Target time series data embedding (target).
            library_size : int | "auto" | None, optional 
                Number of library points. If None, uses max common length; if "auto",
                uses max_common_len // 2 (capped at 700 internally).
            sample_size : int | "auto" | None, optional
                Number of random samples of embeddings used to estimate prediction quality.
            max_tp : int, optional
                Maximum prediction interval. Evaluates tp in [0, max_tp]. Default: 1.
            exclusion_window : int, optional
                Theiler window (minimum temporal gap). Default: 0.
            method : {"simplex", "smap"}, optional 
                Local regressor to use. Default: "simplex".
            seed : int or None, optional
                Base seed for reproducible random sampling. For trial t, the seed passed
                to X→Y is (seed + t) and to Y→X is (seed + t + 10000). If None, sampling
                is non-deterministic.
            metric : {"corr","mse","rmse","neg_nrmse","dcorr"} or Callable, optional
                Scoring function applied to (prediction, target). If a string, one of the
                built-ins. If a callable, it must accept (A, B) with shapes
                [S, E_y, n_Y, n_X] and return [E_y, n_Y, n_X].
                Default: "corr".
            **kwargs :
                Passed through to PairwiseCCM.score_matrix. Useful keys:
                - nbrs_num : int or list[int]
                - theta    : float (for "smap")

        Returns
        -------
        dict
            {
            "tp_list": np.ndarray,           # shape: (max_tp + 1,)
            "X_to_Y": np.ndarray,            # output of PairwiseCCM.score_matrix for stacked targets
            }
        """

        X_ = x_emb[:-(max_tp)][None]
        Y_ = np.transpose(get_td_embedding_np(y_emb,max_tp+1,1),axes=(1,0,2))
        
        res = self.ccm.score_matrix(X_,Y_,library_size=library_size, sample_size=sample_size,
                    exclusion_window=exclusion_window, tp=0,
                    method=method, seed=seed, metric=metric, **kwargs
                )


        # Convert lists to numpy arrays for easier analysis and visualization
        return {
            "tp_list": np.arange(max_tp+1),
            "X_to_Y": np.array(res),
        }

    def find_optimal_embedding_params(
            self,
            x,
            y=None,
            library_size="auto",
            sample_size="auto",
            exclusion_window=0,
            E_range=np.arange(1, 10),
            tau_range=np.arange(1, 10),
            tp_range=np.arange(1, 2),
            method="simplex",
            trials=3,
            seed=None,
            metric="corr",
            series_batch_size="auto",
            **kwargs
    ):
        """Search embedding parameters independently for one or more series.

        Parameters
        ----------
        x : array-like, shape (time,) or (time, series)
            Scalar source series, or columns of independent source series.
        y : array-like or None
            Corresponding targets. None uses x; a 1D target is shared by all
            sources, and a 2D target must have the same number of columns as x.
            Different source/target lengths use the existing suffix alignment.
        library_size, sample_size : int, "auto", or None
            Sampled library/query sizes. None uses the common length. "auto"
            uses min(length // 2, 700) / min(length // 6, 250), respectively.
        exclusion_window : int or None
            Temporal exclusion radius; None permits self-neighbors.
        E_range, tau_range, tp_range : 1D array-like of positive integers
            Candidate dimensions, delays, and prediction horizons. The legacy
            tp_max keyword expands horizons to np.arange(1, tp_max + 1).
        method : {"simplex", "smap"}
            Local regressor. Default is simplex.
        trials : int
            Number of random samples to average. Default is 3.
        seed : int or None
            Trial t uses seed + t. Every column uses the same sampling seeds,
            matching separate 1D calls with this seed, regardless of batching.
            None draws fresh random samples shared across columns on the fast
            path.
        metric : str
            Any metric supported by PairwiseCCM.score_matrix. Selection keeps
            the existing rule: maximize the mean score across horizons.
        series_batch_size : positive int, "auto", or None
            Number of series processed together where PyTorch scores float32
            simplex correlations. "auto" estimates a size from memory_budget_gb;
            None batches all series. Query batch_size can also be passed in
            kwargs. The compiled kernels choose their own batches.
        **kwargs
            Options for PairwiseCCM.score_matrix, including nbrs_num, theta,
            subtract_global, batch_size, and clean_after. The fast path supports
            global subtraction and nbrs_num as either an integer or one count
            per candidate (tau-major, E-minor order), reused for each series.
            Options outside the optimized simplex/corr path use the original
            per-series backend.

        Returns
        -------
        dict or list[dict]
            A 1D input returns the existing dictionary: E_range, tau_range,
            tp_range, result (horizon, tau, E), optimal_tau, optimal_E, and
            values (scores at the optimum for each horizon). A 2D input returns
            one such dictionary per column, in input order. No cross-series
            predictions are computed. Float32 simplex scores on CPU and CUDA use
            the compiled kernels; other devices, dtypes, and methods use the
            original backend.
        """
        x = np.asarray(x)
        scalar_input = x.ndim == 1
        if scalar_input:
            x = x[:, None]
        if x.ndim != 2 or not all(x.shape):
            raise ValueError("x must have shape (time,) or (time, series), with nonempty axes.")
        if y is None:
            y = x
        else:
            y = np.asarray(y)
            if y.ndim == 1:
                y = np.broadcast_to(y[:, None], (len(y), x.shape[1]))
            if y.ndim != 2 or not all(y.shape) or y.shape[1] != x.shape[1]:
                raise ValueError("y must be 1D or have the same number of series as x.")

        legacy_tp_max = kwargs.pop("tp_max", None)
        if legacy_tp_max is not None:
            tp_range = np.arange(1, int(legacy_tp_max) + 1)

        def positive_grid(value, name):
            arr = np.asarray(value)
            if arr.ndim == 0:
                arr = arr[None]
            if (arr.ndim != 1 or not arr.size or arr.dtype.kind not in "iu"
                    or np.any(arr <= 0)):
                raise ValueError(f"{name} must contain positive integers in a nonempty 1D array.")
            return arr.astype(int, copy=False)

        E_range = positive_grid(E_range, "E_range")
        tau_range = positive_grid(tau_range, "tau_range")
        tp_range = positive_grid(tp_range, "tp_range")
        if not isinstance(trials, (int, np.integer)) or trials < 1:
            raise ValueError("trials must be a positive integer.")
        if series_batch_size not in (None, "auto"):
            if not isinstance(series_batch_size, (int, np.integer)) or series_batch_size < 1:
                raise ValueError("series_batch_size must be positive, 'auto', or None.")
        batch_size = kwargs.get("batch_size", "auto")
        if batch_size not in (None, "auto"):
            if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
                raise ValueError("batch_size must be positive, 'auto', or None.")
        tp_max = int(tp_range.max())
        min_len = min(len(x) - tp_max - (int(E_range.max()) - 1) * int(tau_range.max()),
                      len(y) - tp_max + int(tp_range.min()))
        if min_len < 1:
            raise ValueError("Time series is too short for the embedding grid and prediction horizons.")

        def resolve_size(value, divisor, cap, name):
            if value is None:
                return min_len
            if value == "auto":
                size = min(min_len // divisor, cap)
            elif isinstance(value, (int, np.integer)):
                size = min(int(value), min_len)
            else:
                raise ValueError(f"{name} must be a positive integer, 'auto', or None.")
            if size < 1:
                raise ValueError(f"{name} resolves to zero or is not positive.")
            return size

        L = resolve_size(library_size, 2, 700, "library_size")
        S = resolve_size(sample_size, 6, 250, "sample_size")
        fast = (
            method == "simplex" and metric in KERNEL_KEEPS and len(x) == len(y)
            and self.ccm.device.startswith(("cpu", "cuda"))
            and self.ccm.dtype == torch.float32 and self.ccm.compute_dtype == torch.float32
            and set(kwargs) <= {"batch_size", "clean_after", "subtract_global", "nbrs_num"}
        )
        scores = None
        if fast:
            from fastccm.utils.embedding_search import paired_embedding_scores
            scores = paired_embedding_scores(
                self.ccm, x, y, E_range=E_range, tau_range=tau_range, tp_range=tp_range,
                library_size=L, sample_size=S, exclusion_window=exclusion_window,
                trials=trials, seed=seed, series_batch_size=series_batch_size,
                batch_size=batch_size,
                nbrs_num=kwargs.get("nbrs_num"),
                subtract_global=kwargs.get("subtract_global", False),
                metric=metric,
            )
            if scores is not None and kwargs.get("clean_after", False):
                from fastccm.utils.runtime import soft_clear
                self.ccm._release_nbr_workspace()
                soft_clear(self.ccm.logger, self.ccm.device)
        if scores is None:
            # Retain the full public backend for S-map, other metrics/dtypes,
            # other options, and unequal lengths.
            results = []
            for i in range(x.shape[1]):
                X_emb = [get_td_embedding_np(x[:-tp_max, i:i + 1], e, tau)[:, :, 0]
                         for tau in tau_range for e in E_range]
                Y_emb = [y[:len(y) - tp_max + tp, i:i + 1] for tp in tp_range]
                results.append(np.mean([
                    self.ccm.score_matrix(
                        X_emb, Y_emb, library_size=library_size, sample_size=sample_size,
                        exclusion_window=exclusion_window, tp=0, method=method,
                        seed=None if seed is None else int(seed) + trial,
                        metric=metric, **kwargs,
                    )[0].reshape(len(tp_range), len(tau_range), len(E_range))
                    for trial in range(trials)
                ], axis=0))
            scores = np.stack(results)

        results = []
        for res in scores:
            best = np.unravel_index(np.argmax(res.mean(axis=0)), res.shape[1:])
            results.append({
                "E_range": E_range,
                "tau_range": tau_range,
                "tp_range": tp_range,
                "result": res,
                "optimal_tau": tau_range[best[0]],
                "optimal_E": E_range[best[1]],
                "values": res[:, best[0], best[1]],
            })
        return results[0] if scalar_input else results

class Visualizer:
    def __init__(self):
        """
        Initializes the Visualizer class.
        """
        pass

    def _palette(self, cmap, count):
        if count <= 0:
            return []
        if count == 1:
            return [cmap(0.5)]
        return [cmap(0.2 + 0.6 * (i / (count - 1))) for i in range(count)]

    def plot_convergence_test(self, conv_test_res, X_idx=0, Y_idx=0, xscale="log", plot_means_only=False, ax=None):
        """
        Plots the results of a convergence test with error bars representing trial variability.
        Allows customization of the X-axis scale and an option to plot only mean lines.

        Parameters:
            conv_test_res (dict): Results from the Functions.convergence_test method.
            X_idx (int): Index of the embedding in X to visualize.
            Y_idx (int): Index of the embedding in Y to visualize.
            xscale (str): Scale of the X-axis, either "log" or "linear".
            plot_means_only (bool): If True, plots only the mean lines without individual dimension plots.
        """
        subset_sizes = conv_test_res["library_sizes"]
        X_to_Y_results = conv_test_res["X_to_Y"][:, :, :, Y_idx, X_idx]
        Y_to_X_results = conv_test_res["Y_to_X"][:, :, :, X_idx, Y_idx]

        # Number of dimensions for Y and X
        num_dimensions_Y = (np.isnan(X_to_Y_results).sum(axis=(0,1)) == 0).sum()
        num_dimensions_X = (np.isnan(Y_to_X_results).sum(axis=(0,1)) == 0).sum()

        # Generate color palettes dynamically based on the number of dimensions, avoiding light colors
        colors_X_to_Y = self._palette(cm.gray, num_dimensions_Y)
        colors_Y_to_X = self._palette(cm.Reds, num_dimensions_X)
        
        if ax == None:  
            fig, ax = plt.subplots(figsize=(10, 6))

        if not plot_means_only:
            # Plot results for (x1, x2, x3) -> y1, y2, y3 with dynamically generated colors and error bars
            for dim in range(num_dimensions_Y):
                mean_values = X_to_Y_results.mean(axis=1)[:, dim]
                std_errors = X_to_Y_results.std(axis=1)[:, dim] / np.sqrt(X_to_Y_results.shape[1])  # Standard error of the mean
                ax.errorbar(subset_sizes, mean_values, yerr=std_errors, linestyle="--", label=f"X -> y{dim + 1}", color=colors_X_to_Y[dim])

            # Plot results for (y1, y2, y3) -> x1, x2, x3 with dynamically generated colors and error bars
            for dim in range(num_dimensions_X):
                mean_values = Y_to_X_results.mean(axis=1)[:, dim]
                std_errors = Y_to_X_results.std(axis=1)[:, dim] / np.sqrt(Y_to_X_results.shape[1])  # Standard error of the mean
                ax.errorbar(subset_sizes, mean_values, yerr=std_errors, linestyle="--", label=f"Y -> x{dim + 1}", color=colors_Y_to_X[dim])

        # Plot mean lines for emphasis with error bars for overall mean
        mean_X_to_Y = np.nanmean(X_to_Y_results,axis=(1, 2))
        std_X_to_Y = np.nanmean(X_to_Y_results,axis=2).std(axis=1) / np.sqrt(X_to_Y_results.shape[1])
        ax.errorbar(subset_sizes, mean_X_to_Y, yerr=std_X_to_Y, label="$Y|M_{X}$ (mean)", lw=2.5, color="black")

        mean_Y_to_X = np.nanmean(Y_to_X_results,axis=(1, 2))
        std_Y_to_X = np.nanmean(Y_to_X_results, axis=2).std(axis=1) / np.sqrt(Y_to_X_results.shape[1])
        ax.errorbar(subset_sizes, mean_Y_to_X, yerr=std_Y_to_X, label="$X|M_{Y}$ (mean)", lw=2.5, color="red")

        
        ax.set_xscale(xscale)  # Set the X-axis scale to "log" or "linear"
        ax.set_xlabel("Library Size")
        ax.set_ylabel("Metric Value")
        ax.set_title("Convergence Test Visualization" if not plot_means_only else "Convergence Test: Mean Only")
        ax.grid(True)
        ax.legend()

        return ax


    def visualize_optimal_e_tau(self, optimal_E_tau_res):
        """
        Visualizes the optimal embedding dimension (E) and time delay (tau) results.

        Args:
            optimal_E_tau_res (dict): Dictionary containing the results of the optimal embedding analysis.
                                    Expected keys are 'result', 'E_range', and 'tau_range'.
        """
        # Extract data from the dictionary
        result = optimal_E_tau_res["result"].mean(axis=0)
        E_range = optimal_E_tau_res["E_range"]
        tau_range = optimal_E_tau_res["tau_range"]

        # Create the plot using imshow for more flexibility
        plt.figure(figsize=(10, 8))
        plt.imshow(result, aspect='auto', extent=[E_range[0], E_range[-1], tau_range[0], tau_range[-1]], origin='lower')

        # Set axis labels and title
        plt.colorbar(label='Mean CCM Value')
        plt.xlabel('Embedding Dimension (E)')
        plt.ylabel('Time Delay (tau)')
        plt.title('Optimal E and Tau Analysis')

        # Set ticks for better visualization
        plt.xticks(E_range, labels=E_range)
        plt.yticks(tau_range, labels=tau_range)

        # Display the plot
        plt.show()

    def plot_interval_prediction_test(self, interval_test_res):
        """
        Plots the results of an interval prediction test.

        Parameters:
            interval_test_res (dict): Results from the Functions.prediction_interval_test method.
        """
        tp_list = interval_test_res["tp_list"]
        X_to_Y_results = interval_test_res["X_to_Y"]

        plt.figure(figsize=(10, 6))

        # Plot each dimension of the results with labels
        num_dimensions = X_to_Y_results.shape[0]

        for dim in range(num_dimensions):
            plt.plot(tp_list, X_to_Y_results[dim, :, 0].T, label=f"y{dim + 1}")

        # Plot properties
        plt.legend()
        plt.xlabel("Prediction Interval")
        plt.ylabel("Metric Value")
        plt.title("Prediction Interval Test")
        plt.grid(True)
        plt.show()
