# ccm.py
import warnings
import os
import numpy as np
import torch
from .utils.metrics import (
    get_metric,
    get_streaming_metric_kind,
    stream_metric_state_init,
    stream_metric_state_update,
    stream_metric_state_finalize,
)
from .utils.runtime import (
    is_oom_error,
    soft_clear,
    hard_clear,
    format_bytes,
    tic,
    toc_ms,
    time_block,
    timings_summary,
    auto_batch_size_smap,
    auto_batch_size_simplex,
    smap_xtwx_precompute_bytes,
    smap_xtwy_precompute_bytes,
    batch_starts,
    knn_dist_row_width,
    resolve_simplex_target_batch_size,
)
from .utils.logger import setup_logger
from .cuda import simplex as cuda_simplex, smap as cuda_smap, surrogates as cuda_surrogates
from .cuda.batches import KernelUnavailable, free_bytes
from .utils import fused_scores, fused_simplex, fused_smap, surrogates
import math
import logging
import numbers
import platform
import sys
#torch.set_num_threads(os.cpu_count())  
#torch.set_num_interop_threads(1)
def _resolve_dtype(x):
    if isinstance(x, torch.dtype):
        return x
    if x is None:
        return None
    key = str(x).strip().lower()
    key = {
        "float": "float32", "double": "float64", "half": "float16",
        "bf16": "bfloat16", "f16": "float16", "f32": "float32", "f64": "float64",
        "fp16": "float16", "fp32": "float32", "fp64": "float64",
    }.get(key, key)
    dt = getattr(torch, key, None)
    if isinstance(dt, torch.dtype):
        return dt
    raise ValueError(f"Unknown dtype: {x!r}")


_MATRIX_UNIT = sys.platform == "darwin" and platform.machine() == "arm64"

_NO_NEIGHBORS = (
    "No usable neighbors for some queries. Every candidate was "
    "either excluded by `exclusion_window` or non-finite. Reduce "
    "`exclusion_window`, increase `library_size`, or check the "
    "embeddings for NaN/inf values."
)


class _NeighborLibrary:
    """
    The library side of `torch.cdist(..., "use_mm_for_euclid_dist")`, hoisted out
    of the query-batch loop.

    That mode evaluates ||q-p|| as a single matmul of augmented operands,
    [-2q, ||q||^2, 1] . [p, 1, ||p||^2]. The right-hand operand depends only on
    the library, so it is built once per call instead of once per batch.

    `one_column` lists the sources that vary in their first column only (E = 1,
    the rest being padding), or is None when there are none.
    """

    __slots__ = ("augmented", "num_points", "one_column")

    def __init__(self, augmented, num_points, one_column=None):
        self.augmented = augmented
        self.num_points = int(num_points)
        self.one_column = one_column

class PairwiseCCM:
    """
    Pairwise Convergent Cross Mapping (CCM) in PyTorch.

    Public API
    ----------
    • score_matrix(...)   -> CCM scores for all target/source pairs.
    • predict_matrix(...) -> Predicted target embeddings for all pairs.
    • moran_matrix(...)   -> Moran's I of target vectors over source k-NN graphs.

    Notes
    -----
    • Inputs are Python lists of array-like 2D objects (NumPy arrays or Torch
      tensors), one per time series, with shape (T, E) = (time, embedding_dim).
    • When series in the input lists have different lengths, the implementation 
      **left-truncates** each series to the common minimum length and 
      **end-aligns** them. The **last time point is assumed to match at time t**, 
      and earlier samples are dropped.
    • When running on CPU with compute_dtype=float16, distances are promoted to
      float32 to maintain numerical stability.
    """

    def __init__(self,device = "cpu", dtype="float32", compute_dtype=None,
                 verbose = 0, log_file = None, memory_budget_gb=1.0):
        """
        Create a PairwiseCCM instance.

        Parameters
        ----------
        device : {"cpu", "cuda", "cuda:0", ...}, default "cpu"
            Device on which tensors will be allocated and computations performed.
            Use a specific CUDA device string to select a GPU.
        dtype : torch.dtype or str, default "float32"
            Storage dtype for internal tensors and outputs. Accepts torch dtypes or
            common strings like {"float16","float32","float64","bfloat16"} and aliases
            {"f16","f32","f64","fp16","fp32","fp64","bf16"}.
        compute_dtype : torch.dtype or str or None, default None
            Math-ops dtype used for heavy linear algebra (e.g., distances, solves).
            If None, uses the same value as `dtype`. 
        memory_budget_gb : float, default 1.0
            Memory budget (GB) used by automatic batching (`batch_size="auto"`)
            and by the CUDA kernels.
            Larger values increase batch size and speed, but use more memory.
        """
        self.device = device
        self.dtype = _resolve_dtype(dtype) or torch.float32
        self.compute_dtype = _resolve_dtype(compute_dtype) or self.dtype
        self.memory_budget_gb = float(memory_budget_gb)

        # (Optional) sanity: ensure float type
        if not (self.dtype.is_floating_point and self.compute_dtype.is_floating_point):
            raise ValueError("dtype and compute_dtype must be floating dtypes.")
        if self.memory_budget_gb <= 0:
            raise ValueError("memory_budget_gb must be positive.")
        
        self.logger = setup_logger(__name__, verbose=verbose, log_file=log_file)

        # Reusable flat buffers for the k-NN search, released by `clean_after`.
        # `cdist` has no `out=`, so it allocates its (n_X, S, L) result every
        # batch; on CPU the first-touch page faults on that block cost more than
        # the matmul that fills it.
        self._nbr_workspace = {}

    def _predict_warning_threshold_bytes(self) -> int:
        budget_bytes = max(1, int(self.memory_budget_gb * (1024 ** 3)))
        return max(1, min(64 * 1024 * 1024, budget_bytes // 8))

    def _log_predict_output_allocation(self, pred_shape, pred_bytes: int) -> None:
        level = (
            logging.WARNING
            if int(pred_bytes) >= self._predict_warning_threshold_bytes()
            else logging.INFO
        )
        self.logger.log(
            level,
            "Predict final tensor allocation shape=%s dtype=%s approx=%s on device=%s (before CPU/NumPy transfer).",
            str(pred_shape),
            str(self.dtype),
            format_bytes(pred_bytes),
            str(self.device),
        )

    def _log_base_over_budget(self, batch_auto_meta) -> None:
        """
        Say so when the budget was unreachable before batching began.

        The base is the sampled libraries and the copies taken of them: it is
        resident for the whole call whatever batch size is chosen, so the policy
        keeps a working batch and overshoots rather than serialising for memory
        it cannot save.
        """
        if not batch_auto_meta.get("base_over_budget"):
            return
        self.logger.warning(
            "Resident tensors (%s) already exceed memory_budget_gb=%s (%s); "
            "batching cannot reclaim them, so the run will overshoot the budget. "
            "Raise memory_budget_gb, or split the target axis across calls.",
            format_bytes(batch_auto_meta["base_bytes"]),
            str(self.memory_budget_gb),
            format_bytes(batch_auto_meta["budget_bytes"]),
        )

    def compute(self, *args, **kwargs):
        """
        DEPRECATED: Use `score_matrix(...)` instead.

        This method forwards all arguments to `score_matrix(...)` and emits a
        DeprecationWarning. See `score_matrix` for full parameter and return details.
        """
        warnings.warn("PairwiseCCM.compute → PairwiseCCM.score_matrix", DeprecationWarning)
        return self.score_matrix(*args, **kwargs)
    
    def predict(self, *args, **kwargs):
        """
        DEPRECATED: Use `predict_matrix(...)` instead.

        This method forwards all arguments to `predict_matrix(...)` and emits a
        DeprecationWarning. See `predict_matrix` for full parameter and return details.
        """
        warnings.warn("PairwiseCCM.predict → PairwiseCCM.predict_matrix", DeprecationWarning)
        return self.predict_matrix(*args, **kwargs)

    def score_matrix(
            self, 
            X_emb, 
            Y_emb = None, 
            library_size = None, 
            sample_size = None, 
            exclusion_window = 0, 
            tp = 0, 
            method = "simplex", 
            seed = None, 
            metric = "corr",
            subtract_global = False,
            batch_size="auto",
            clean_after=False,
            **kwargs
    ):
        """
        Compute pairwise CCM scores for all embedding pairs.
        
        Parameters
        ----------
        X_emb : list[array-like]
            Source embeddings, one per series. Each item is 2D with shape (T_x, E_x),
            where T_x is time steps and E_x is the embedding dimension for that series.
            Accepts NumPy arrays or torch.Tensors; data are copied to `device`.
        Y_emb : list[array-like] or None, default None
            Target embeddings, same structure as X_emb. If None, uses X_emb (i.e.,
            computes all-against-all within one set).
        library_size : int or {"auto", None}, default None
            Number of library points drawn from each series:
            • None  -> use the maximum common length across series.
            • "auto"-> min(max_common_len // 2, 700).
            • int   -> use the provided count (clipped internally to valid range).
            Library indices are sampled uniformly at random (reproducible with `seed`).
        sample_size : int or {"auto", None}, default None
            Number of query (evaluation) points drawn from each series:
            • None  -> use the maximum common length across series.
            • "auto"-> min(max_common_len // 6, 250).
            • int   -> use the provided count (clipped internally to valid range).
            Sample indices are drawn uniformly at random (reproducible with `seed`).
        exclusion_window : int or None, default 0
            Temporal exclusion radius (in samples). When an integer r is provided,
            neighbors with |t_neighbor − t_query| ≤ r are excluded (including self when r>=0).
            Use None to disable temporal exclusion entirely (self-neighbor allowed).
        tp : int, optional
            Prediction horizon. Predict Y[t + tp] from X[t]. Default: 0.
        method : {"simplex", "smap"}, default "simplex"
            Local model used for neighbor-based prediction at each query point:
            • "simplex": k-NN exponential weights (Sugihara's simplex method).
            `nbrs_num` may be provided in `kwargs`; default is E_x + 1 per source series.
            • "smap"   : Locally weighted linear regression with parameter `theta`
            (default 1.0) and optional `ridge` (default 0.0) in `kwargs`.
        seed : int or None, default None
            Seed for deterministic sampling of library and sample indices.
        metric : {"corr","mse","mae","rmse","neg_nrmse","dcorr"} or Callable, default "corr"
            Scoring applied to (prediction, target).
        subtract_global : bool, default False
            If True, fit a global linear model for each source/target pair using the
            sampled library points and subtract its metric score from the local CCM
            score. The returned tensor is therefore `local_score - global_score`.
        batch_size : int or {"auto", None}, default "auto"
            Number of query points processed per chunk. If "auto", a heuristic estimates
            a safe chunk size using `memory_budget_gb` from the class constructor.
            If None,
            processes all at once (may be memory heavy).
        clean_after : bool, default False
            If True, run a cleanup after returning (calls Python GC and clears
            PyTorch/CUDA caching allocators). Keep False inside loops for
            performance.

        Other Parameters
        ----------------
        nbrs_num : int or list[int], optional (simplex only)
            Number of neighbors per source series. If int, the same k is used for all.
            Default is E_x + 1 for each source series.
        target_batch_size : {int, None, "auto"}, optional (simplex only)
            Number of target series (`n_Y`) processed per simplex reduction chunk.
            `None` keeps the original all-targets-at-once path, while
            `"auto"` applies a device-aware policy: unsplit on CUDA, calibrated
            chunking on CPU.
            When this argument is omitted, the auto policy is used by default.
        backend : {"auto", "torch", "fused"}, optional
            "fused" scores float32 series in a compiled kernel, for every metric: one
            written in C on the CPU, and one compiled on first use on CUDA. Neither
            needs the batch sizes or the `xtwx_precompute` and `xtwy_precompute`
            options. The CUDA kernels split their work to fit `memory_budget_gb`
            and the free GPU memory. "auto" uses a kernel where it applies and is
            faster, and PyTorch otherwise; "fused" raises if it cannot run.
        neighbor_search : {"auto", "tree", "scan"}, optional
            How the kernels for simplex find neighbors. All give the same
            result. "scan" compares every query with the whole library, and "tree"
            skips most of it with a k-d tree, which is much faster for long series
            unless their embeddings are wide and noisy. "auto" uses trees where they
            are likely faster: on the CPU from 512 library points and 64 queries on,
            on CUDA for large enough jobs, and in both cases only if a tree rules out
            enough of the library. On CUDA, a library whose tree does not fit the
            memory is scanned. Everything else compares all points: there, "tree"
            raises.
        theta : float, optional (smap only)
            Local weighting strength; larger values induce steeper locality.
            Default is 1.0.
        ridge : float, optional (smap only)
            Non-negative ridge penalty added to the local linear regression. Default 0.0.
        xtwx_precompute : bool, optional (smap only)
            Whether to precompute the per-library outer-product features used to form
            SMAP normal matrices (`X^T W X`). Default is True.
        xtwy_precompute : bool, optional (smap only)
            Whether to precompute the per-library cross terms used to form SMAP
            right-hand sides (`X^T W y`). This is usually most beneficial for
            single time series or small source/target matrices. Default is False.

        Returns
        -------
        np.ndarray
            CCM scores with shape (E_y, n_Y, n_X), where:
            • E_y : maximum embedding dimension across targets,
            • n_Y : number of target series,
            • n_X : number of source series.

        Raises
        ------
        ValueError
            If `method` is invalid or there are not enough points after applying `tp`.
        RuntimeError
            If all neighbors are excluded by `exclusion_window` for some queries.
            Out-of-memory errors are surfaced after internal cache clearing.
        """
        if Y_emb is None:
            Y_emb = X_emb

        self.logger.info(
            "score_matrix started (n_x=%d, n_y=%d, method=%s, tp=%d, metric=%s)",
            len(X_emb), len(Y_emb), method, tp, metric
        )
        r_AB = self.__score(
            X_emb, Y_emb,
            library_size=library_size,
            sample_size=sample_size,
            exclusion_window=exclusion_window,
            tp=tp,
            method=method,
            seed=seed,
            metric=metric,
            subtract_global=subtract_global,
            batch_size=batch_size,
            **kwargs
        )

        r_AB = r_AB.to("cpu").numpy()
        self.logger.info("score_matrix completed with output shape %s", r_AB.shape)
        if clean_after:
            self._release_nbr_workspace()
            soft_clear(self.logger, self.device)
        return r_AB

    def _score_library_sizes(self, X_emb, Y_emb, library_sizes, *, seed, **kwargs):
        """
        `score_matrix` for several library sizes in one library scan, stacked on
        a leading size axis, or None when no fused kernel applies.

        With a fixed seed the libraries are `randperm(n)[:size]`: prefixes of one
        permutation, scored on the same queries. Each entry therefore equals the
        separate call. Without a seed the calls would draw independent
        libraries, so callers must not use this. A list of seeds adds an axis
        after the sizes, or gives None where they do not fit the GPU together.
        """
        sizes = [int(size) for size in library_sizes]
        if seed is None or not sizes or min(sizes) < 1:
            return None
        out = self.__score(X_emb, Y_emb, library_size=max(sizes), library_sizes=sizes, seed=seed, **kwargs)
        return None if out is None else out.to("cpu").numpy()

    def _score_trials(self, X_emb, Y_emb, library_sizes, *, seeds, **kwargs):
        """`_score_library_sizes` for each of these seeds, stacked on a second axis."""
        seeds = [int(seed) for seed in seeds]
        if len(seeds) > 1 and self.device.startswith("cuda"):
            full = False
            try:
                out = self._score_library_sizes(X_emb, Y_emb, library_sizes, seed=seeds, **kwargs)
            except RuntimeError as error:
                if not is_oom_error(error):
                    raise
                out, full = None, True
            if out is not None:
                return out
            if full:  # out of the handler, where the tensors of the failed call are gone
                soft_clear(self.logger, self.device)

        def run(seed):
            return self._score_library_sizes(X_emb, Y_emb, library_sizes, seed=seed, **kwargs)

        if len(seeds) > 1 and self.__trials_fit_cores(X_emb, Y_emb, kwargs.get("metric", "corr")):
            runs = fused_scores.side_by_side(run, seeds)
        else:
            runs = []
            for seed in seeds:
                runs.append(run(seed))
                if runs[-1] is None:
                    break
        return None if not runs or runs[-1] is None else np.stack(runs, axis=1)

    def __trials_fit_cores(self, X_emb, Y_emb, metric):
        """
        Whether the CPU kernel is faster with one seed per thread than with
        threads that share out each seed: for few sources, or little data.
        """
        if not self.device.startswith("cpu") or metric == "dcorr":
            return False
        threads = torch.get_num_threads()
        length = min(series.shape[0] for group in (X_emb, Y_emb) for series in group)
        drawn = 8 * length * sum(series.shape[-1] for group in (X_emb, Y_emb) for series in group)
        return ((len(X_emb) < 2 * threads or drawn <= 1 << 22)  # which fits a core's own cache
                and drawn * threads <= self.memory_budget_gb * 1024 ** 3 / 4)

    def __score(self, X_emb, Y_emb, *, seed, **kwargs):
        """
        `__ccm_core` in "score" mode. Where the CUDA kernels apply, inputs too
        large to load at once are scored in groups of sources and of targets.
        """
        def core(seed):
            return self.__ccm_core(mode="score", X_lib_list=X_emb, Y_lib_list=Y_emb,
                                   X_sample_list=X_emb, seed=seed, **kwargs)

        if not self.device.startswith("cuda") or not self.__fused_kernel_applies(
                kwargs.get("backend", "auto"), kwargs.get("method", "simplex"), kwargs.get("metric", "corr")):
            return core(seed)

        length = min(series.shape[0] for group in (X_emb, Y_emb) for series in group)

        def load_bytes(group):  # the series, a library and the queries drawn from them
            single = all(str(dtype).endswith(("float32", "float16")) for dtype in {series.dtype for series in group})
            return 3 * len(group) * length * max(series.shape[-1] for series in group) * (4 if single else 8)

        loads = [load_bytes(group) for group in (X_emb, Y_emb)]
        limit = max(1, free_bytes(self.device, 4 * max(loads)) // 4)
        steps = [max(1, len(group) // -(-load // limit)) for group, load in zip((X_emb, Y_emb), loads)]
        if steps == [len(X_emb), len(Y_emb)]:
            try:
                return core(seed)
            except RuntimeError as error:
                if not is_oom_error(error) or isinstance(seed, list) or len(X_emb) + len(Y_emb) == 2:
                    raise
            # Out of the handler, where the tensors of the failed call are gone.
            soft_clear(self.logger, self.device)
            steps = [-(-len(group) // 2) for group in (X_emb, Y_emb)]

        if isinstance(seed, list):
            return None
        self.logger.info("Inputs do not fit on the GPU at once: scoring groups of %d sources and %d targets", *steps)
        if seed is None:  # every group must draw the same library and queries
            seed = int(torch.randint(2**31, ()))
        nbrs_num = kwargs.pop("nbrs_num", None)
        kwargs.setdefault("y_width", max(series.shape[-1] for series in Y_emb))  # the same padding in every group
        Y_cut = [series[-length:] for series in Y_emb]
        out = None
        for x0 in range(0, len(X_emb), steps[0]):
            x1 = min(len(X_emb), x0 + steps[0])
            X_cut = [series[-length:] for series in X_emb[x0:x1]]
            if nbrs_num is not None:
                kwargs["nbrs_num"] = nbrs_num if isinstance(nbrs_num, int) else nbrs_num[x0:x1]
            for y0 in range(0, len(Y_emb), steps[1]):
                y1 = min(len(Y_emb), y0 + steps[1])
                part = self.__score(X_cut, Y_cut[y0:y1], seed=seed, **kwargs)
                if part is None:
                    return None
                if out is None:
                    out = torch.empty((*part.shape[:-2], len(Y_emb), len(X_emb)), dtype=part.dtype)
                out[..., y0:y1, x0:x1] = part
        return out

    def _surrogate_totals(self, X_emb, columns, *, length, library_sizes, tp, seed, n_surrogates, metric,
                          exclusion_window, method, advance, **kwargs):
        """
        Scores of these target columns, [time][target], and the counts and moments
        of their surrogates' scores: see `totals` in cuda/surrogates.py.

        The first of `library_sizes` is for the score, the others are for the
        convergence. They are drawn with `seed`, and with `seed`, `seed` + 1, ...
        Sources and targets are aligned at their ends, over `length` steps.
        """
        get_metric(metric)  # raises if unknown
        spectrum = np.fft.rfft(columns, axis=0)
        spectrum[0] = 0
        lower_is_better = metric in surrogates.LOWER_IS_BETTER
        seeds = [seed, *range(seed, seed + len(library_sizes) - 1)]
        points, n_x = length - tp, len(X_emb)
        x_dims = [int(series.shape[-1]) for series in X_emb]

        only_speed = {"backend", "neighbor_search", "batch_size", "target_batch_size"}
        if (self.device.startswith("cuda") and method == "simplex" and metric != "dcorr"
                and set(kwargs) <= {"nbrs_num", *only_speed}):
            nbrs_num = kwargs.get("nbrs_num")
            if nbrs_num is None or isinstance(nbrs_num, numbers.Integral):
                nbrs_num = [d + 1 if nbrs_num is None else int(nbrs_num) for d in x_dims]
            nbrs_num = torch.as_tensor(nbrs_num, device=self.device)
            backend = kwargs.get("backend", "auto")
            if len(nbrs_num) == n_x and self.__use_fused_kernel(
                    backend, method=method, metric=metric, library_sizes=library_sizes, sample_size=points,
                    neighbor_search=kwargs.get("neighbor_search", "auto"), x_dims=x_dims, nbrs_num=nbrs_num):
                generator = torch.Generator(device=self.device)
                libraries = [self.__get_random_indices(points, size, generator.manual_seed(each))
                             for size, each in zip(library_sizes, seeds)]
                times = torch.arange(points, device=self.device)

                def load(x0, x1):
                    return self.__centred(self.__load_rows(X_emb[x0:x1], length, [times], x1 - x0, max(x_dims)))[0]

                self._release_nbr_workspace()
                try:
                    found = cuda_surrogates.totals(
                        load, n_x, max(x_dims), columns, spectrum, points, len(columns) - length + tp, libraries,
                        nbrs_num, exclusion_window, metric, lower_is_better, n_surrogates, seed,
                        budget_bytes=int(self.memory_budget_gb * 1024 ** 3), device=times.device,
                        logger=self.logger, advance=advance)
                    if found is None:
                        raise RuntimeError(_NO_NEIGHBORS)
                    return found
                except KernelUnavailable as error:
                    if backend == "fused":
                        raise
                    warnings.warn(f"The CUDA kernels are unavailable, so PyTorch operations are used: {error}",
                                  RuntimeWarning)

        sources = [series[-length:] for series in X_emb]
        # The kernels are faster with the columns of one target than with as many targets.
        wide = metric not in ("neg_nrmse", "dcorr") and self.__fused_kernel_applies(
            kwargs.get("backend", "auto"), method, metric)

        def score(targets):
            targets = targets[:, -length:].astype(np.float64 if self.dtype == torch.float64 else np.float32)
            targets = [np.ascontiguousarray(targets.T)] if wide else targets[:, :, None]
            scores = np.stack([self.score_matrix(
                sources, targets, library_size=size, sample_size=None, exclusion_window=exclusion_window, tp=tp,
                method=method, seed=each, metric=metric, clean_after=False, **kwargs)
                for size, each in zip(library_sizes, seeds)])
            return scores[:, :, 0] if wide else scores[:, 0]

        # Surrogates whose values and scores take a part of the memory budget.
        each = 8 * columns.shape[1] * (4 * len(columns) + len(library_sizes) * n_x)
        together = int(max(1, min(4096, self.memory_budget_gb * 1024 ** 3 / 4 // each)))
        return surrogates.totals(score, columns, spectrum, n_x, min(2, len(library_sizes)), lower_is_better,
                                 n_surrogates, seed, together, advance)

    def predict_matrix(
            self, 
            X_lib_emb, 
            Y_lib_emb = None, 
            X_pred_emb = None, 
            library_size = None, 
            exclusion_window = 0, 
            tp = 0, 
            method = "simplex", 
            seed = None,
            metric = "corr",
            subtract_global = False,
            batch_size="auto",
            clean_after=False,
            **kwargs
    ):
        """
        Predict target embeddings at given query points for all (target, source) pairs.

        Parameters
        ----------
        X_lib_emb : list[array-like]
            Source library embeddings, one per series. Each item is 2D with shape
            (T_lib, E_x). Accepts NumPy arrays or torch.Tensors.
        Y_lib_emb : list[array-like] or None, default None
            Target library embeddings, same structure as X_lib_emb. If None, uses X_lib_emb.
            Targets are aligned using Y[t + tp] so ensure `tp` leaves enough points.
        X_pred_emb : list[array-like] or None, default None
            Source query embeddings at which to evaluate predictions, one per series,
            shaped (T_pred, E_x). If None, uses X_lib_emb (predict-on-library).
        library_size : int or {"auto", None}, default None
            Number of library points drawn from each series:
            • None  -> use the maximum common library length across series.
            • "auto"-> min(max_lib_len // 2, 700).
            • int   -> use the provided count (clipped internally to valid range).
            Library indices are sampled uniformly at random (reproducible with `seed`).
        exclusion_window : int or None, default 0
            Temporal exclusion radius (in samples). When an integer r is provided,
            neighbors with |t_neighbor − t_query| ≤ r are excluded (including self when r>=0).
            Use None to disable temporal exclusion entirely (self-neighbor allowed).
        tp : int, optional
            Prediction horizon. Predict Y[t + tp] from X[t]. Default: 0.
        method : {"simplex", "smap"}, default "simplex"
            Local model used for neighbor-based prediction at each query point:
            • "simplex": k-NN exponential weights (Sugihara's simplex method).
            `nbrs_num` may be provided in `kwargs`; default is E_x + 1 per source series.
            • "smap"   : Locally weighted linear regression with parameter `theta`
            (default 1.0) and optional `ridge` (default 0.0) in `kwargs`.
        seed : int or None, default None
            Seed for deterministic sampling of library and sample indices.
        metric : {"corr","mse","mae","rmse","neg_nrmse","dcorr"} or Callable, default "corr"
            Scoring applied to (prediction, target).
        subtract_global : bool, default False
            If True, fit a global linear model for each source/target pair using the
            sampled library points and subtract its raw prediction from the local CCM
            prediction. The returned tensor is therefore
            `local_prediction - global_prediction`.
        batch_size : int or {"auto", None}, default "auto"
            Number of query points processed per chunk. If "auto", a heuristic estimates
            a safe chunk size using `memory_budget_gb` from the class constructor.
            If None,
            processes all at once (may be memory heavy).
        clean_after : bool, default False
            If True, run a cleanup after returning (calls Python GC and clears
            PyTorch/CUDA caching allocators). Keep False inside loops for
            performance.

        Other Parameters
        ----------------
        nbrs_num : int or list[int], optional (simplex only)
            Number of neighbors per source series. If int, the same k is used for all.
            Default is E_x + 1 for each source series.
        target_batch_size : {int, None, "auto"}, optional (simplex only)
            Number of target series (`n_Y`) processed per simplex reduction chunk.
            `None` keeps the original all-targets-at-once path, while
            `"auto"` applies a device-aware policy: unsplit on CUDA, calibrated
            chunking on CPU.
            When this argument is omitted, the auto policy is used by default.
        backend : {"auto", "torch", "fused"}, optional
            "fused" predicts float32 series in the compiled kernels that
            `score_matrix` uses, without the batch sizes or the `xtwx_precompute`
            and `xtwy_precompute` options. On CUDA, results too large for
            `memory_budget_gb` or the free GPU memory are put together on the CPU.
            "auto" uses a kernel where it applies and is faster, and PyTorch
            otherwise; "fused" raises if it cannot run.
        neighbor_search : {"auto", "tree", "scan"}, optional
            How the kernels for simplex find neighbors, as in `score_matrix`.
        theta : float, optional (smap only)
            Local weighting strength; larger values induce steeper locality.
            Default is 1.0.
        ridge : float, optional (smap only)
            Non-negative ridge penalty added to the local linear regression. Default 0.0.
        xtwx_precompute : bool, optional (smap only)
            Whether to precompute the per-library outer-product features used to form
            SMAP normal matrices (`X^T W X`). Default is True.
        xtwy_precompute : bool, optional (smap only)
            Whether to precompute the per-library cross terms used to form SMAP
            right-hand sides (`X^T W y`). This is usually most beneficial for
            single time series or small source/target matrices. Default is False.

        Returns
        -------
        np.ndarray
            Predicted target embeddings with shape (T_pred, E_y, n_Y, n_X), where:
            • T_pred : number of query points per source series,
            • E_y    : maximum embedding dimension across targets,
            • n_Y    : number of target series,
            • n_X    : number of source series.

        Raises
        ------
        ValueError
            If `method` is invalid or there are not enough points after applying `tp`.
        RuntimeError
            If all neighbors are excluded by `exclusion_window` for some queries.
            Out-of-memory errors are surfaced after internal cache clearing.
        """
        if Y_lib_emb is None:
            Y_lib_emb = X_lib_emb
        if X_pred_emb is None:
            X_pred_emb = X_lib_emb

        self.logger.info(
            "predict_matrix started (n_x=%d, n_y=%d, n_pred=%d, method=%s, tp=%d)",
            len(X_lib_emb), len(Y_lib_emb), len(X_pred_emb), method, tp
        )
        A = self.__ccm_core(
            mode="predict",
            X_lib_list=X_lib_emb,
            Y_lib_list=Y_lib_emb,
            X_sample_list=X_pred_emb,
            library_size=library_size,
            sample_size=None, 
            exclusion_window=exclusion_window,
            tp=tp,
            method=method,
            seed=seed,
            metric=metric,
            subtract_global=subtract_global,
            batch_size=batch_size,
            **kwargs
        )

        A = A.to("cpu").numpy()
        self.logger.info("predict_matrix completed with output shape %s", A.shape)
        if clean_after:
            self._release_nbr_workspace()
            soft_clear(self.logger, self.device)
        return A

    def moran_matrix(
            self,
            X_emb,
            Y_emb=None,
            library_size=None,
            sample_size=None,
            exclusion_window=0,
            tp=0,
            seed=None,
            nbrs_num=None,
            sparse="auto",
            batch_size="auto",
            clean_after=True,
    ):
        """
        Compute Moran's I for target embeddings over source simplex-neighbor graphs.

        For each source embedding in `X_emb`, this builds a square graph on one
        sampled node set using the same indices for the simplex library and
        sample. The graph weights are the usual simplex exponential k-NN weights.
        Each target vector in `Y_emb` is then evaluated directly on that graph:

            I = (n / W.sum()) * (y_c.T @ W @ y_c) / (y_c.T @ y_c)

        Parameters
        ----------
        X_emb : list[array-like]
            Source embeddings, one per series, each with shape (T_x, E_x).
        Y_emb : list[array-like] or None, default None
            Target embeddings. If None, uses `X_emb`. If a target has multiple
            columns, Moran's I is computed independently for each column.
        library_size : int or {"auto", None}, default None
            Number of nodes in each square graph. Uses the same defaults as
            `score_matrix` over the valid `tp` window: None uses all valid
            points, and "auto" uses min(valid_points // 2, 700).
        sample_size : int or {"auto", None}, default None
            Alias for `library_size` for callers mirroring `score_matrix`.
            Because the Moran graph is square, both sizes must match when both
            are supplied.
        exclusion_window : int or None, default 0
            Temporal exclusion radius passed through to the simplex neighbor
            search. The default excludes self-neighbors.
        tp : int, default 0
            Optional target shift: graph nodes are built from X[t], while target
            values are drawn from Y[t + tp].
        seed : int or None, default None
            Seed for deterministic node sampling.
        nbrs_num : int or list[int], optional
            Number of simplex neighbors per source series. Defaults to E_x + 1.
        sparse : {bool, "auto"}, default "auto"
            Whether to build each graph as a sparse COO tensor. "auto" uses a
            dense graph for modest node counts and sparse storage for larger
            graphs.
        batch_size : int or {"auto", None}, default "auto"
            Number of graph rows processed per neighbor-search chunk.
        clean_after : bool, default True
            If True, run a light memory cleanup after returning.

        Returns
        -------
        dict[str, np.ndarray]
            Arrays with shape (E_y, n_Y, n_X): "I", "z", "p", "expected",
            and "var". The p-value is the upper-tail normal approximation
            `0.5 * erfc(z / sqrt(2))` using the standard Moran randomization
            variance with S0, S1, S2, and b2.
        """
        if Y_emb is None:
            Y_emb = X_emb
        size_spec = library_size
        if sample_size is not None:
            if library_size is None:
                size_spec = sample_size
            elif sample_size != library_size:
                raise ValueError(
                    "moran_matrix uses one square node set; sample_size must "
                    "match library_size or be None."
                )

        self.logger.info(
            "moran_matrix started (n_x=%d, n_y=%d, tp=%d, sparse=%s)",
            len(X_emb), len(Y_emb), int(tp), str(sparse)
        )

        result = self.__moran_core(
            X_emb,
            Y_emb,
            library_size=size_spec,
            exclusion_window=exclusion_window,
            tp=tp,
            seed=seed,
            nbrs_num=nbrs_num,
            sparse=sparse,
            batch_size=batch_size,
        )

        result_np = {key: value.to("cpu").numpy() for key, value in result.items()}
        self.logger.info("moran_matrix completed with output shape %s", result_np["I"].shape)
        if clean_after:
            self._release_nbr_workspace()
            soft_clear(self.logger, self.device)
        return result_np

    @torch.inference_mode()
    def __moran_core(
        self,
        X_emb,
        Y_emb,
        *,
        library_size=None,
        exclusion_window=0,
        tp=0,
        seed=None,
        nbrs_num=None,
        sparse="auto",
        batch_size="auto",
    ):
        # ---------- 1) dims / lengths ----------
        num_ts_X = len(X_emb)
        num_ts_Y = len(Y_emb)
        if num_ts_X == 0 or num_ts_Y == 0:
            raise ValueError("X_emb and Y_emb must be non-empty.")

        x_dims = tuple(int(X_emb[i].shape[-1]) for i in range(num_ts_X))
        y_dims = tuple(int(Y_emb[i].shape[-1]) for i in range(num_ts_Y))
        max_E_X = max(x_dims)
        max_E_Y = max(y_dims)
        min_len = min(
            min(y.shape[0] for y in Y_emb),
            min(x.shape[0] for x in X_emb)
        )
        tp = int(tp)
        if tp >= 0:
            valid_points = int(min_len - tp)
            x_offset = 0
            y_offset = tp
        else:
            valid_points = int(min_len + tp)
            x_offset = -tp
            y_offset = 0
        if valid_points <= 0:
            raise ValueError("Not enough points after applying tp.")

        # ---------- 2) graph size / node indices ----------
        library_size_mode = "explicit"
        if library_size is None:
            graph_size_res = int(valid_points)
            library_size_mode = "none->valid_points"
        elif library_size == "auto":
            graph_size_res = int(min(valid_points // 2, 700))
            library_size_mode = "auto"
        else:
            graph_size_res = int(library_size)
        graph_size_res = min(graph_size_res, int(valid_points))
        if graph_size_res <= 0:
            raise ValueError("library_size must resolve to a positive graph size.")

        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
        base_indices = self.__get_random_indices(valid_points, graph_size_res, gen)
        graph_size = int(base_indices.numel())
        if graph_size < 4:
            raise ValueError("Moran randomization variance requires at least 4 sampled nodes.")

        x_indices = base_indices + int(x_offset)
        y_indices = base_indices + int(y_offset)
        self.logger.info(
            "Moran graph_size=%d (%s, input=%s) common_len=%d valid_points=%d tp=%d",
            int(graph_size), library_size_mode, str(library_size),
            int(min_len), int(valid_points), int(tp)
        )

        # ---------- 3) simplex neighbor params ----------
        if nbrs_num is None:
            nbrs_num = torch.tensor(
                [dim + 1 for dim in x_dims],
                device=self.device,
                dtype=torch.long,
            )
        elif isinstance(nbrs_num, int):
            nbrs_num = torch.tensor(
                [nbrs_num] * num_ts_X,
                device=self.device,
                dtype=torch.long,
            )
        else:
            if len(nbrs_num) != num_ts_X:
                raise ValueError("nbrs_num must be an int or have one entry per source series.")
            nbrs_num = torch.tensor(nbrs_num, device=self.device, dtype=torch.long)
        if (nbrs_num <= 0).any():
            raise ValueError("nbrs_num values must be positive.")
        nbrs_num_max = int(nbrs_num.max().item())
        if exclusion_window is not None and nbrs_num_max >= graph_size:
            raise ValueError(
                "nbrs_num must be smaller than graph_size when temporal "
                "exclusion is enabled."
            )
        if nbrs_num_max > graph_size:
            raise ValueError(
                "nbrs_num cannot exceed the number of sampled graph nodes. "
                f"Got nbrs_num max {nbrs_num_max} and graph_size {graph_size}."
            )

        # ---------- 4) sampling ----------
        X_nodes, = self.__centred(self.__load_rows(X_emb, min_len, [x_indices], num_ts_X, max_E_X))
        Y_nodes, = self.__uncentred(self.__load_rows(Y_emb, min_len, [y_indices], num_ts_Y, max_E_Y))

        sample_batch_size = self.__resolve_moran_batch_size(
            X_nodes,
            graph_size=graph_size,
            nbrs_num_max=nbrs_num_max,
            batch_size=batch_size,
        )
        use_sparse = self.__resolve_moran_sparse(sparse, graph_size)
        self.logger.info(
            "Moran neighbor graph storage=%s batch_size=%d num_batches=%d nbrs_max=%d exclusion=%s",
            "sparse" if use_sparse else "dense",
            int(sample_batch_size),
            max(1, int(math.ceil(graph_size / max(sample_batch_size, 1)))),
            int(nbrs_num_max),
            str(exclusion_window),
        )

        # ---------- 5) neighbors ----------
        neighbor_indices = torch.empty(
            (num_ts_X, graph_size, nbrs_num_max),
            device=self.device,
            dtype=torch.long,
        )
        neighbor_weights = torch.empty(
            (num_ts_X, graph_size, nbrs_num_max),
            device=self.device,
            dtype=self.dtype,
        )
        lib_index = self._prepare_nbr_library(X_nodes)
        for s0 in batch_starts(self.logger, graph_size, sample_batch_size, "moran graph batches"):
            s1 = min(graph_size, s0 + sample_batch_size)
            weights, indices = self.__get_nbrs_indices_with_weights(
                X_nodes,
                X_nodes[:, s0:s1, :],
                nbrs_num,
                nbrs_num_max,
                x_indices,
                x_indices[s0:s1],
                exclusion_window,
                lib_index=lib_index,
            )
            neighbor_indices[:, s0:s1, :] = indices
            neighbor_weights[:, s0:s1, :] = weights

        # ---------- 6) Moran statistics ----------
        stat_dtype = self.__moran_compute_dtype()
        out_shape = (int(max_E_Y), int(num_ts_Y), int(num_ts_X))
        result = {
            "I": torch.full(out_shape, float("nan"), device=self.device, dtype=stat_dtype),
            "z": torch.full(out_shape, float("nan"), device=self.device, dtype=stat_dtype),
            "p": torch.full(out_shape, float("nan"), device=self.device, dtype=stat_dtype),
            "expected": torch.full(out_shape, float("nan"), device=self.device, dtype=stat_dtype),
            "var": torch.full(out_shape, float("nan"), device=self.device, dtype=stat_dtype),
        }
        Y_matrix = Y_nodes.to(dtype=stat_dtype).permute(1, 0, 2).reshape(
            graph_size, num_ts_Y * max_E_Y
        ).contiguous()

        for x_idx in range(num_ts_X):
            W = self.__build_moran_weight_matrix(
                neighbor_indices[x_idx],
                neighbor_weights[x_idx],
                dtype=stat_dtype,
                sparse=use_sparse,
            )
            stats = self.__moran_statistics_from_W(W, Y_matrix, sparse=use_sparse)
            for key, values in stats.items():
                result[key][:, :, x_idx] = values.reshape(num_ts_Y, max_E_Y).permute(1, 0)
            del W

        valid_target_dims = torch.zeros(
            (max_E_Y, num_ts_Y),
            device=self.device,
            dtype=torch.bool,
        )
        for y_idx, dim in enumerate(y_dims):
            valid_target_dims[:dim, y_idx] = True
        invalid = ~valid_target_dims[:, :, None]
        for key in result:
            result[key] = result[key].masked_fill(invalid, float("nan"))

        return result

    def __resolve_moran_batch_size(self, X_nodes, *, graph_size, nbrs_num_max, batch_size):
        if batch_size == "auto":
            Y_dummy = torch.empty((1, graph_size, 1), device=self.device, dtype=self.dtype)
            edge_bytes = int(
                X_nodes.shape[0] * graph_size * nbrs_num_max *
                (torch.tensor([], dtype=self.dtype).element_size() + 8)
            )
            resolved, _ = auto_batch_size_simplex(
                X_nodes,
                X_nodes,
                Y_dummy,
                nbrs_num_max,
                dtype=self.dtype,
                compute_dtype=self.compute_dtype,
                budget_gb=self.memory_budget_gb,
                target_batch_size=1,
                extra_base_bytes=edge_bytes,
            )
            return max(1, int(resolved))
        if batch_size is None:
            return int(graph_size)
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive, 'auto', or None.")
        return min(int(graph_size), batch_size)

    def __resolve_moran_sparse(self, sparse, graph_size):
        if sparse == "auto":
            stat_dtype = self.__moran_compute_dtype()
            dense_bytes = int(
                graph_size * graph_size *
                torch.tensor([], dtype=stat_dtype).element_size()
            )
            budget_bytes = int(self.memory_budget_gb * (1024 ** 3))
            threshold = max(16 * 1024 * 1024, budget_bytes // 4)
            return dense_bytes > threshold
        if isinstance(sparse, bool):
            return sparse
        raise ValueError("sparse must be True, False, or 'auto'.")

    def __moran_compute_dtype(self):
        if str(self.device).startswith("mps"):
            return torch.float32
        return torch.float64

    def __build_moran_weight_matrix(self, indices, weights, *, dtype, sparse):
        n = int(indices.shape[0])
        weights = weights.to(dtype=dtype)
        if sparse:
            rows = torch.arange(
                n,
                device=self.device,
                dtype=torch.long,
            ).repeat_interleave(indices.shape[1])
            cols = indices.reshape(-1).to(dtype=torch.long)
            vals = weights.reshape(-1)
            keep = torch.isfinite(vals) & (vals != 0)
            return torch.sparse_coo_tensor(
                torch.stack((rows[keep], cols[keep]), dim=0),
                vals[keep],
                size=(n, n),
                device=self.device,
                dtype=dtype,
            ).coalesce()

        W = torch.zeros((n, n), device=self.device, dtype=dtype)
        W.scatter_add_(1, indices.to(dtype=torch.long), weights)
        return W

    def __moran_statistics_from_W(self, W, Y_matrix, *, sparse):
        n = int(Y_matrix.shape[0])
        dtype = Y_matrix.dtype
        n_t = torch.tensor(float(n), device=self.device, dtype=dtype)
        y_c = Y_matrix - Y_matrix.mean(dim=0, keepdim=True)

        if sparse:
            W = W.coalesce()
            edge_idx = W.indices()
            edge_vals = W.values()
            S0 = edge_vals.sum()
            row_sum = torch.zeros(n, device=self.device, dtype=dtype)
            col_sum = torch.zeros(n, device=self.device, dtype=dtype)
            if edge_vals.numel() > 0:
                row_sum.scatter_add_(0, edge_idx[0], edge_vals)
                col_sum.scatter_add_(0, edge_idx[1], edge_vals)
            sym = (W + W.transpose(0, 1)).coalesce()
            S1 = 0.5 * sym.values().pow(2).sum()
            S2 = (row_sum + col_sum).pow(2).sum()
            Wy = torch.sparse.mm(W, y_c)
        else:
            S0 = W.sum()
            sym = W + W.transpose(0, 1)
            S1 = 0.5 * sym.pow(2).sum()
            row_sum = W.sum(dim=1)
            col_sum = W.sum(dim=0)
            S2 = (row_sum + col_sum).pow(2).sum()
            Wy = W @ y_c

        den = y_c.pow(2).sum(dim=0)
        yWy = (y_c * Wy).sum(dim=0)
        eps = torch.finfo(dtype).eps
        E_scalar = -1.0 / (n_t - 1.0)
        expected = torch.empty_like(den).fill_(E_scalar)

        valid = (S0.abs() > eps) & (den > eps)
        I = torch.full_like(den, float("nan"))
        if bool(valid.any().item()):
            I = torch.where(valid, (n_t / S0) * (yWy / den), I)

        b2 = torch.full_like(den, float("nan"))
        b2 = torch.where(den > eps, n_t * y_c.pow(4).sum(dim=0) / den.pow(2), b2)

        A = n_t * (((n_t * n_t - 3.0 * n_t + 3.0) * S1) - (n_t * S2) + (3.0 * S0 * S0))
        B = ((n_t * n_t - n_t) * S1) - (2.0 * n_t * S2) + (6.0 * S0 * S0)
        denom = (n_t - 1.0) * (n_t - 2.0) * (n_t - 3.0) * S0 * S0
        var = (A - b2 * B) / denom - (E_scalar * E_scalar)
        var = torch.where((var < 0.0) & (var > -1e-12), torch.zeros_like(var), var)
        var = torch.where(
            valid & (denom.abs() > eps) & (var >= 0.0),
            var,
            torch.full_like(var, float("nan")),
        )

        z = torch.full_like(den, float("nan"))
        z_valid = valid & (var > 0.0)
        z = torch.where(z_valid, (I - E_scalar) / torch.sqrt(var), z)
        p = torch.full_like(den, float("nan"))
        p = torch.where(z_valid, 0.5 * torch.erfc(z / math.sqrt(2.0)), p)

        return {
            "I": I,
            "z": z,
            "p": p,
            "expected": expected,
            "var": var,
        }

    @torch.inference_mode()
    def __ccm_core(
        self,
        mode,                      # "score" or "predict"
        X_lib_list,                # list[np.ndarray]
        Y_lib_list,                # list[np.ndarray]
        X_sample_list=None,        # list[np.ndarray] | None (required for "predict")
        library_size=None,
        sample_size=None,
        exclusion_window=0,
        tp=0,
        method="simplex",
        seed=None,
        metric="corr",
        subtract_global=False,
        batch_size=None,
        library_sizes=None,        # several sizes in one fused scan; None if it does not apply
        y_width=None,              # pad targets to at least this width
        **kwargs
    ):
        metric_fn = get_metric(metric)
        self.logger.debug(
            "__ccm_core(mode=%s, method=%s, library_size=%s, sample_size=%s, exclusion_window=%s, batch_size=%s, subtract_global=%s)",
            mode, method, library_size, sample_size, exclusion_window, batch_size, subtract_global
        )
        # ---------- 1) dims / lengths ----------
        num_ts_X = len(X_lib_list)
        num_ts_Y = len(Y_lib_list)
        x_dims = tuple(int(X_lib_list[i].shape[-1]) for i in range(num_ts_X))

        max_E_X = torch.tensor([X_lib_list[i].shape[-1] for i in range(num_ts_X)], device=self.device).max().item()
        max_E_Y = max(y_width or 0, *(series.shape[-1] for series in Y_lib_list))

        predict_output_bytes = 0
        if mode == "score":
            min_len = min(
                min(y.shape[0] for y in Y_lib_list),
                min(x.shape[0] for x in X_lib_list)
            )
            self.logger.info(
                "Embedding common_len=%d max_dim=%d",
                int(min_len), int(max(max_E_X, max_E_Y))
            )
            if min_len - tp <= 0:
                raise ValueError("Not enough points after applying tp.")
        else:
            if X_sample_list is None:
                raise ValueError("X_sample_list is required in 'predict' mode.")
            min_len_lib = torch.tensor(
                [Y_lib_list[i].shape[0] for i in range(num_ts_Y)] +
                [X_lib_list[i].shape[0] for i in range(num_ts_X)],
                device=self.device
            ).min().item()

            min_len_lib = min(
                min(y.shape[0] for y in Y_lib_list),
                min(x.shape[0] for x in X_lib_list)
            )
            min_len_pred = min(x.shape[0] for x in X_sample_list)
            self.logger.info(
                "Embedding common_lib_len=%d common_pred_len=%d max_dim=%d",
                int(min_len_lib), int(min_len_pred), int(max(max_E_X, max_E_Y))
            )

            if min_len_lib - tp <= 0 or min_len_pred <= 0:
                raise ValueError("Not enough points for library or prediction.")

        # ---------- 2) method params ----------
        if method == "simplex":
            if "nbrs_num" in kwargs:
                nbrs_num = kwargs["nbrs_num"]
                nbrs_num = torch.tensor([nbrs_num] * num_ts_X, device=self.device) if isinstance(nbrs_num, int) \
                        else torch.tensor(nbrs_num, device=self.device).view(-1)
                if len(nbrs_num) == 1:
                    nbrs_num = nbrs_num.repeat(num_ts_X)
                elif len(nbrs_num) != num_ts_X:
                    raise ValueError("nbrs_num must be an int or have one entry per source series.")
            else:
                nbrs_num = torch.tensor([X_lib_list[i].shape[-1] + 1 for i in range(num_ts_X)], device=self.device)
            target_batch_size_provided = "target_batch_size" in kwargs
            target_batch_size = kwargs.get("target_batch_size")
            if isinstance(target_batch_size, str):
                if target_batch_size != "auto":
                    raise ValueError("target_batch_size must be a positive int, None, or 'auto'.")
            elif target_batch_size is not None:
                target_batch_size = int(target_batch_size)
                if target_batch_size <= 0:
                    raise ValueError("target_batch_size must be positive, None, or 'auto'.")
            if not target_batch_size_provided:
                target_batch_size = "auto"
            global_ridge = 0.0
        elif method == "smap":
            ridge = kwargs.get("ridge", 0.0)
            theta = kwargs.get("theta", 1.0)
            xtwx_precompute = kwargs.get("xtwx_precompute", True)
            xtwy_precompute = kwargs.get("xtwy_precompute", False)
            if not isinstance(xtwx_precompute, bool):
                raise ValueError("xtwx_precompute must be a bool.")
            if not isinstance(xtwy_precompute, bool):
                raise ValueError("xtwy_precompute must be a bool.")
            global_ridge = float(ridge)
        else:
            raise ValueError("Invalid method. Supported methods are 'simplex' and 'smap'.")

        # ---------- 3) size resolution ----------
        if mode == "score":
            # Defaults/auto computed from min_len (not min_len - tp)
            library_size_mode = "explicit"
            if library_size is None:
                library_size_res = min_len
                library_size_mode = "none->min_len"
            elif library_size == "auto":
                library_size_res = min(min_len // 2, 700)
                library_size_mode = "auto"
            else:
                library_size_res = int(library_size)

            sample_size_mode = "explicit"
            if sample_size is None:
                sample_size_res = min_len
                sample_size_mode = "none->min_len"
            elif sample_size == "auto":
                sample_size_res = min(min_len // 6, 250)
                sample_size_mode = "auto"
            else:
                sample_size_res = int(sample_size)

            self.logger.info(
                "library_size=%d (%s, input=%s) sample_size=%d (%s, input=%s) tp=%d",
                int(library_size_res), library_size_mode, str(library_size),
                int(sample_size_res), sample_size_mode, str(sample_size),
                int(tp)
            )
        else:  # predict
            library_size_mode = "explicit"
            if library_size is None:
                library_size_res = min_len_lib
                library_size_mode = "none->min_len_lib"
            elif library_size == "auto":
                library_size_res = min(min_len_lib // 2, 700)
                library_size_mode = "auto"
            else:
                library_size_res = int(library_size)
            self.logger.info(
                "library_size=%d (%s, input=%s) sample_size=%d (predict-uses-all-queries) tp=%d",
                int(library_size_res), library_size_mode, str(library_size),
                int(min_len_pred), int(min_len_lib), int(tp)
            )
            pred_shape = (int(min_len_pred), int(max_E_Y), int(num_ts_Y), int(num_ts_X))
            pred_bytes = int(
                pred_shape[0] * pred_shape[1] * pred_shape[2] * pred_shape[3]
                * torch.tensor([], dtype=self.dtype).element_size()
            )
            predict_output_bytes = pred_bytes
            self._log_predict_output_allocation(pred_shape, pred_bytes)

        points = (min_len if mode == "score" else min_len_lib) - tp
        fused_sizes = [min(int(size), points) for size in (library_sizes or [library_size_res])]
        neighbor_search = kwargs.get("neighbor_search", "auto")
        use_fused = self.__use_fused_kernel(
            kwargs.get("backend", "auto"), method=method, metric=metric,
            library_sizes=fused_sizes, sample_size=sample_size_res if mode == "score" else min_len_pred,
            neighbor_search=neighbor_search,
            **({"x_dims": x_dims, "nbrs_num": nbrs_num} if method == "simplex" else {"theta": theta}),
        )
        # S-Map weights depend on the whole library, so its sizes share no scan.
        if library_sizes is not None and (subtract_global or not use_fused or method == "smap"):
            return None
        if use_fused and batch_size not in (None, "auto") and batch_size <= 0:
            raise ValueError("batch_size must be positive, 'auto', or None.")
        if isinstance(seed, list):
            return self.__cuda_trials(
                X_lib_list, Y_lib_list, seed, min_len, tp, library_size_res, sample_size_res, max_E_X, max_E_Y,
                nbrs_num, fused_sizes, exclusion_window, metric, neighbor_search,
                required=kwargs.get("backend", "auto") == "fused" or neighbor_search == "tree")

        # ---------- 4) indices ----------
        gen_lib = gen_smpl = None
        if seed is not None:
            base = int(seed)
            gen_lib  = torch.Generator(device=self.device).manual_seed(base)
            gen_smpl = torch.Generator(device=self.device).manual_seed(base + 1)
            
        if mode == "score":
            # Indices are still drawn from the valid (min_len - tp) window, like your original
            lib_indices  = self.__get_random_indices(min_len - tp, library_size_res, gen_lib)
            smpl_indices = self.__get_random_indices(min_len - tp, sample_size_res, gen_smpl)
        else:
            lib_indices  = self.__get_random_indices(min_len_lib - tp, library_size_res, gen_lib)
            smpl_indices = torch.arange(min_len_pred, device=self.device)  # same as original

        fused_out = None
        if use_fused and self.device.startswith("cpu"):
            # These kernels take the rows as loaded and centre them themselves: PyTorch
            # operations in between would wake threads that then slow them down.
            self.logger.info("%s backend=fused library_sizes=%s", method, str(fused_sizes))
            if mode == "score":
                rows = (
                    *self.__load_rows(X_lib_list, min_len, [lib_indices, smpl_indices], num_ts_X, max_E_X),
                    *self.__load_rows(Y_lib_list, min_len, [lib_indices + tp, smpl_indices + tp], num_ts_Y, max_E_Y),
                )
            else:
                rows = (
                    *self.__load_rows(X_lib_list, min_len_lib, [lib_indices], num_ts_X, max_E_X),
                    *self.__load_rows(X_sample_list, min_len_pred, [smpl_indices], num_ts_X, max_E_X),
                    *self.__load_rows(Y_lib_list, min_len_lib, [lib_indices + tp], num_ts_Y, max_E_Y), None,
                )
            rows += (lib_indices, smpl_indices, x_dims)
            if method == "simplex":
                fused_out = fused_simplex.scores(
                    *rows, nbrs_num, fused_sizes, exclusion_window, metric, neighbor_search)
            else:
                fused_out = fused_smap.scores(*rows, exclusion_window, theta, global_ridge, metric)
            if fused_out is None:
                raise RuntimeError(_NO_NEIGHBORS)
            if library_sizes is not None:
                return fused_out
            if not subtract_global:
                return fused_out[0]

        # ---------- 5) sampling ----------
        # A ridge penalty also shrinks the intercept, so it is the one setting
        # whose result depends on where the series are centred.
        centre = not (method == "smap" and global_ridge > 0.0)
        prepare = self.__centred if centre else self.__uncentred
        keep = {"keep_constant": True} if centre and method == "smap" else {}
        if mode == "score":
            X_lib, X_sample = prepare(self.__load_rows(
                X_lib_list, min_len, [lib_indices, smpl_indices], num_ts_X, max_E_X), **keep)
            # Every metric compares predictions with targets, so moving both by
            # the same amount leaves the score alone.
            Y_lib_s, Y_smp_s = prepare(self.__load_rows(
                Y_lib_list, min_len, [lib_indices + tp, smpl_indices + tp], num_ts_Y, max_E_Y))
        else:
            X_lib, X_sample = prepare(
                self.__load_rows(X_lib_list, min_len_lib, [lib_indices], num_ts_X, max_E_X)
                + self.__load_rows(X_sample_list, min_len_pred, [smpl_indices], num_ts_X, max_E_X), **keep)
            Y_lib_s, = self.__uncentred(self.__load_rows(
                Y_lib_list, min_len_lib, [lib_indices + tp], num_ts_Y, max_E_Y))
            Y_smp_s  = None

        # ---------- 6) method call ----------
        return_pred = (Y_smp_s is None)
        if method == "simplex":
            auto_batch = (batch_size == "auto")
            nbrs_num_max = nbrs_num.max().item()
            total_samples = int(X_sample.shape[1])
            simplex_extra_base_bytes = 0
            if mode == "score":
                simplex_extra_base_bytes = int(Y_smp_s.numel() * torch.tensor([], dtype=self.dtype).element_size())
            else:
                simplex_extra_base_bytes = int(predict_output_bytes)
            if auto_batch:
                batch_size, batch_auto_meta = auto_batch_size_simplex(
                    X_lib, X_sample, Y_lib_s, nbrs_num_max,
                    dtype=self.dtype,
                    compute_dtype=self.compute_dtype,
                    budget_gb=self.memory_budget_gb,
                    target_batch_size=target_batch_size,
                    extra_base_bytes=simplex_extra_base_bytes,
                )
            else:
                _, batch_auto_meta = auto_batch_size_simplex(
                    X_lib, X_sample, Y_lib_s, nbrs_num_max,
                    dtype=self.dtype,
                    compute_dtype=self.compute_dtype,
                    budget_gb=self.memory_budget_gb,
                    target_batch_size=target_batch_size,
                    extra_base_bytes=simplex_extra_base_bytes,
                )
            if batch_size is not None and batch_size <= 0:
                raise ValueError("batch_size must be positive, 'auto', or None.")
            if fused_out is None and use_fused:
                fused_out = self.__cuda_scores(
                    cuda_simplex, X_lib, X_sample, Y_lib_s, Y_smp_s, lib_indices, smpl_indices,
                    nbrs_num, fused_sizes, exclusion_window, metric, neighbor_search,
                    required=kwargs.get("backend", "auto") == "fused" or neighbor_search == "tree",
                )
                if library_sizes is not None:
                    return fused_out
            out = None if fused_out is None else fused_out[0]
            if out is None:
                selected_batch_size = total_samples if batch_size is None else int(batch_size)
                selected_target_batch_size = int(batch_auto_meta["target_batch_size"])
                selected_peak_bytes = batch_auto_meta["estimated_peak_bytes"] if auto_batch else (
                    batch_auto_meta["base_bytes"] + selected_batch_size * max(batch_auto_meta["per_sample_bytes"], 0)
                )
                self.logger.info(
                    "Batching policy=%s total_samples=%d batch_size=%d num_batches=%d split=%s target_batch_size=%d target_split=%s base_est=%s per_sample_est=%s budget=%s selected_batch_peak_est=%s",
                    "auto" if auto_batch else ("all-at-once" if batch_size is None else "manual"),
                    total_samples,
                    selected_batch_size,
                    max(1, int(math.ceil(total_samples / max(selected_batch_size, 1)))),
                    str(selected_batch_size < total_samples),
                    selected_target_batch_size,
                    str(selected_target_batch_size < int(Y_lib_s.shape[0])),
                    format_bytes(batch_auto_meta["base_bytes"]),
                    format_bytes(batch_auto_meta["per_sample_bytes"]),
                    format_bytes(batch_auto_meta["budget_bytes"]),
                    format_bytes(selected_peak_bytes),
                )
                self._log_base_over_budget(batch_auto_meta)
                out = self.__simplex_prediction(
                    lib_indices, smpl_indices,
                    X_lib, X_sample, Y_lib_s, Y_smp_s,
                    exclusion_window, nbrs_num, metric_fn=metric_fn,
                    return_pred=return_pred, sample_batch_size=batch_size,
                    nbrs_num_max=int(nbrs_num_max),
                    target_batch_size=selected_target_batch_size,
                )


        else:
            auto_batch = (batch_size == "auto")
            total_samples = int(X_sample.shape[1])
            if auto_batch:
                batch_size, batch_auto_meta = auto_batch_size_smap(
                    X_lib, X_sample, Y_lib_s,
                    dtype=self.dtype,
                    compute_dtype=self.compute_dtype,
                    budget_gb=self.memory_budget_gb,
                    xtwx_precompute=xtwx_precompute,
                    xtwy_precompute=xtwy_precompute,
                )
            else:
                _, batch_auto_meta = auto_batch_size_smap(
                    X_lib, X_sample, Y_lib_s,
                    dtype=self.dtype,
                    compute_dtype=self.compute_dtype,
                    budget_gb=self.memory_budget_gb,
                    xtwx_precompute=xtwx_precompute,
                    xtwy_precompute=xtwy_precompute,
                )
            if batch_size is not None and batch_size <= 0:
                raise ValueError("batch_size must be positive, 'auto', or None.")
            if fused_out is None and use_fused:
                fused_out = self.__cuda_scores(
                    cuda_smap, X_lib, X_sample, Y_lib_s, Y_smp_s, lib_indices, smpl_indices,
                    theta, global_ridge, exclusion_window, metric,
                    required=kwargs.get("backend", "auto") == "fused",
                )
            out = None if fused_out is None else fused_out[0]
            if out is None:
                selected_batch_size = total_samples if batch_size is None else int(batch_size)
                selected_peak_bytes = batch_auto_meta["estimated_peak_bytes"] if auto_batch else (
                    batch_auto_meta["base_bytes"] + selected_batch_size * max(batch_auto_meta["per_sample_bytes"], 0)
                )
                self.logger.info(
                    "Batching policy=%s total_samples=%d batch_size=%d num_batches=%d split=%s base_est=%s per_sample_est=%s budget=%s selected_batch_peak_est=%s",
                    "auto" if auto_batch else ("all-at-once" if batch_size is None else "manual"),
                    total_samples,
                    selected_batch_size,
                    max(1, int(math.ceil(total_samples / max(selected_batch_size, 1)))),
                    str(selected_batch_size < total_samples),
                    format_bytes(batch_auto_meta["base_bytes"]),
                    format_bytes(batch_auto_meta["per_sample_bytes"]),
                    format_bytes(batch_auto_meta["budget_bytes"]),
                    format_bytes(selected_peak_bytes),
                )
                self._log_base_over_budget(batch_auto_meta)
                self.logger.info(
                    "SMAP config theta=%s ridge=%s xtwx_precompute=%s xtwy_precompute=%s",
                    str(theta),
                    str(ridge),
                    str(xtwx_precompute),
                    str(xtwy_precompute),
                )

                out = self.__smap_prediction(
                    lib_indices, smpl_indices,
                    X_lib, X_sample, Y_lib_s, Y_smp_s,
                    exclusion_window, theta, metric_fn=metric_fn,
                    return_pred=return_pred,
                    sample_batch_size=batch_size,
                    ridge=ridge,
                    xtwx_precompute=xtwx_precompute,
                    xtwy_precompute=xtwy_precompute,
                )


        if subtract_global:
            self.logger.info("Subtracting global linear baseline from %s output", mode)
            global_out = self.__global_linear_output(
                X_lib,
                X_sample,
                Y_lib_s,
                Y_smp_s,
                x_dims=x_dims,
                metric_fn=metric_fn,
                ridge=global_ridge,
                sample_batch_size=batch_size,
                return_pred=return_pred,
            )
            out = out - global_out.to(device=out.device, dtype=out.dtype)

        return out

    @torch.inference_mode()
    def __simplex_prediction(self, lib_indices, smpl_indices,
                              X_lib, X_sample, Y_lib_shifted, Y_sample_shifted, 
                              exclusion_rad, nbrs_num, metric_fn, return_pred=False, sample_batch_size=None,
                              nbrs_num_max=None, target_batch_size=None):
        num_ts_X = X_lib.shape[0]
        num_ts_Y = Y_lib_shifted.shape[0]
        max_E_Y = Y_lib_shifted.shape[2]
        subsample_size = X_sample.shape[1]

        if (sample_batch_size is None) or (sample_batch_size >= subsample_size):
            sample_batch_size = subsample_size
        target_batch_size = resolve_simplex_target_batch_size(num_ts_Y, target_batch_size)

        if nbrs_num_max is None:
            nbrs_num_max = int(nbrs_num.max().item())

        lib_index = self._prepare_nbr_library(X_lib)
        self.logger.debug(
            "Entering simplex backend (queries=%d, library_points=%d, num_sources=%d, num_targets=%d, Ey=%d, nbrs_max=%d, batch_size=%d, num_batches=%d, target_batch_size=%d, num_target_batches=%d, exclusion=%s)",
            int(subsample_size),
            int(X_lib.shape[1]),
            int(num_ts_X),
            int(num_ts_Y),
            int(max_E_Y),
            int(nbrs_num_max),
            int(sample_batch_size),
            int(math.ceil(subsample_size / sample_batch_size)),
            int(target_batch_size),
            int(math.ceil(num_ts_Y / target_batch_size)),
            str(exclusion_rad),
        )
        stream_kind = get_streaming_metric_kind(metric_fn) if (not return_pred) else None
        stream_state = None
        if stream_kind is not None:
            stream_state = stream_metric_state_init(
                stream_kind,
                max_E_Y,
                num_ts_Y,
                num_ts_X,
                device=self.device,
                dtype=self.compute_dtype,
                shared_target=True,
            )

        # Keep full output off accelerator in score mode so device memory tracks batch size.
        out_device = self.device if ((Y_sample_shifted is None) and return_pred) else "cpu"
        # Flatten target features once so per-batch gathers can use index_select on a
        # dense 2D table instead of slower advanced indexing over a 3D tensor.
        Y_lib_flat = Y_lib_shifted.to(self.compute_dtype).permute(1, 0, 2).reshape(
            X_lib.shape[1], num_ts_Y * max_E_Y
        ).contiguous()
        target_ranges = tuple(
            (y0, min(num_ts_Y, y0 + target_batch_size))
            for y0 in range(0, num_ts_Y, target_batch_size)
        )
        max_target_block_width = int(target_batch_size * max_E_Y)
        # Only the gather + `bmm` path needs the k-fold staging buffers.
        if self._use_fused_reduce(nbrs_num_max, max_target_block_width):
            gather_buf = None
            reduce_buf = None
            bag_offsets = torch.arange(
                0, num_ts_X * sample_batch_size * nbrs_num_max, nbrs_num_max,
                device=Y_lib_flat.device, dtype=torch.long,
            )
        else:
            bag_offsets = None
            gather_buf = torch.empty(
                (num_ts_X * sample_batch_size * nbrs_num_max, max_target_block_width),
                device=Y_lib_flat.device,
                dtype=self.compute_dtype,
            )
            reduce_buf = torch.empty(
                (num_ts_X * sample_batch_size, 1, max_target_block_width),
                device=Y_lib_flat.device,
                dtype=self.compute_dtype,
            )
        #nbrs_mask = (torch.arange(nbrs_num_max).unsqueeze(0) < nbrs_num.unsqueeze(1))
        A = None if stream_kind is not None else torch.empty((subsample_size, max_E_Y, num_ts_Y, num_ts_X), device=out_device, dtype=self.dtype)
        for s0 in batch_starts(self.logger, subsample_size, sample_batch_size, "simplex batches"):
            s1 = min(subsample_size, s0 + sample_batch_size)
            self.logger.debug(
                "Simplex batch [%d:%d) started (batch_queries=%d)",
                int(s0), int(s1), int(s1 - s0)
            )
            timings = {}
            t_batch = tic(self.logger, self.device) if self._debug_enabled() else None

            try:
                with time_block(self.logger, self.device, timings, "neighbors"):
                    X_sample_b = X_sample[:, s0:s1, :].to(device=self.device, dtype=self.dtype, copy=False)
                    weights, indices = self.__get_nbrs_indices_with_weights(
                        X_lib, X_sample_b,
                        nbrs_num, nbrs_num_max, lib_indices, smpl_indices[s0:s1],
                        exclusion_rad, lib_index=lib_index
                    )
            except RuntimeError as e:
                if is_oom_error(e):
                    self.logger.warning("OOM in simplex batch [%d:%d): %s", int(s0), int(s1), str(e))
                    hard_clear(self.logger, self.device)
                raise

            weights_c = weights.to(self.compute_dtype)
            batch_queries = s1 - s0
            flat_indices = indices.reshape(-1)
            weights_rows = weights_c.reshape(num_ts_X * batch_queries, 1, nbrs_num_max)
            weights_flat = weights_c.reshape(-1)
            flat_count = int(flat_indices.numel())
            batch_rows = int(num_ts_X * batch_queries)
            Y_sample_batch_view = None
            if stream_kind is not None:
                Y_sample_batch_view = Y_sample_shifted[:, s0:s1, :].permute(1, 2, 0).to(
                    device=self.device, dtype=self.compute_dtype
                ).contiguous()
            gather_ms = 0.0
            weighted_avg_ms = 0.0
            metric_ms = 0.0
            store_ms = 0.0
            for y0, y1 in target_ranges:
                y_width = (y1 - y0) * max_E_Y

                fused = bag_offsets is not None and self._use_fused_reduce(
                    nbrs_num_max, y_width
                )

                t_part = tic(self.logger, self.device) if self._debug_enabled() else None
                Y_src = Y_lib_flat[:, y0 * max_E_Y:y1 * max_E_Y]
                if fused:
                    Y_idx = None  # folded into the weighted sum below
                elif y_width == max_target_block_width:
                    Y_idx = torch.index_select(
                        Y_src,
                        0,
                        flat_indices,
                        out=gather_buf[:flat_count],
                    ).reshape(batch_rows, nbrs_num_max, y_width)
                else:
                    Y_idx = torch.index_select(
                        Y_src,
                        0,
                        flat_indices,
                    ).reshape(batch_rows, nbrs_num_max, y_width)
                if t_part is not None:
                    gather_ms += toc_ms(self.logger, self.device, t_part)

                t_part = tic(self.logger, self.device) if self._debug_enabled() else None
                if fused:
                    A_y = torch.nn.functional.embedding_bag(
                        flat_indices,
                        Y_src,
                        bag_offsets[:batch_rows],
                        mode="sum",
                        per_sample_weights=weights_flat,
                    ).reshape(num_ts_X, batch_queries, y1 - y0, max_E_Y)
                elif y_width == max_target_block_width:
                    A_y = torch.bmm(
                        weights_rows,
                        Y_idx,
                        out=reduce_buf[:batch_rows],
                    ).reshape(num_ts_X, batch_queries, y1 - y0, max_E_Y)
                else:
                    A_y = torch.bmm(weights_rows, Y_idx).reshape(
                        num_ts_X, batch_queries, y1 - y0, max_E_Y
                    )
                A_y = A_y.permute(1, 3, 2, 0).contiguous()  # (B, E_y, y_blk, n_X)
                if t_part is not None:
                    weighted_avg_ms += toc_ms(self.logger, self.device, t_part)

                if stream_kind is not None:
                    t_part = tic(self.logger, self.device) if self._debug_enabled() else None
                    B_y = Y_sample_batch_view[:, :, y0:y1].unsqueeze(-1).expand(
                        batch_queries, max_E_Y, y1 - y0, num_ts_X
                    )
                    stream_metric_state_update(
                        stream_kind,
                        stream_state,
                        A_y.to(device=self.device, dtype=self.compute_dtype),
                        B_y,
                        y_start=y0,
                        count_samples=(y0 == 0),
                    )
                    if t_part is not None:
                        metric_ms += toc_ms(self.logger, self.device, t_part)
                    del B_y
                else:
                    t_part = tic(self.logger, self.device) if self._debug_enabled() else None
                    A[s0:s1, :, y0:y1, :] = A_y.to(out_device, dtype=self.dtype)
                    if t_part is not None:
                        store_ms += toc_ms(self.logger, self.device, t_part)

                del Y_idx, A_y

            if self._debug_enabled():
                timings["gather"] = gather_ms
                timings["weighted_avg"] = weighted_avg_ms
                if stream_kind is not None:
                    timings["metric"] = metric_ms
                else:
                    timings["store"] = store_ms

            if self._debug_enabled():
                timings["total"] = toc_ms(self.logger, self.device, t_batch)
                self.logger.debug(
                    "Simplex batch [%d:%d) timings: %s",
                    int(s0),
                    int(s1),
                    timings_summary(
                        timings,
                        order=["neighbors", "gather", "weighted_avg", "metric", "store", "total"],
                    ),
                )

            del weights, indices, weights_c, flat_indices, weights_rows, weights_flat, Y_sample_batch_view

        if stream_kind is not None:
            return stream_metric_state_finalize(stream_kind, stream_state)

        if (Y_sample_shifted is None) and return_pred:
            return A

        self.logger.debug("Computing simplex score metric")
        B = torch.permute(Y_sample_shifted, (1, 2, 0)).to(device=A.device, dtype=self.compute_dtype)[:, :, :, None] \
            .expand(Y_sample_shifted.shape[1], max_E_Y, num_ts_Y, num_ts_X)

        r_AB = metric_fn(A.to(dtype=self.compute_dtype), B)

        if return_pred:
            return (r_AB, A)
        else:
            return r_AB

    @torch.inference_mode()
    def __smap_prediction(self, lib_indices, smpl_indices, X_lib, X_sample, Y_lib_shifted, Y_sample_shifted,
                      exclusion_rad, theta, metric_fn, return_pred=False,
                      sample_batch_size=None, ridge=0.0,
                      xtwx_precompute=True, xtwy_precompute=False):
        num_ts_X = X_lib.shape[0]
        num_ts_Y = Y_lib_shifted.shape[0]
        max_E_X  = X_lib.shape[2]
        max_E_Y  = Y_lib_shifted.shape[2]
        subsample_size = X_sample.shape[1]
        subset_size    = X_lib.shape[1]
        stream_kind = get_streaming_metric_kind(metric_fn) if (not return_pred) else None
        stream_state = None
        if stream_kind is not None:
            stream_state = stream_metric_state_init(
                stream_kind, max_E_Y, num_ts_Y, num_ts_X, device=self.device, dtype=self.compute_dtype
            )

        # Keep full output off accelerator in score mode so device memory tracks batch size.
        out_device = self.device if ((Y_sample_shifted is None) and return_pred) else "cpu"
        A_all = None if stream_kind is not None else torch.empty((subsample_size, max_E_Y, num_ts_Y, num_ts_X), device=out_device, dtype=self.dtype)

        if sample_batch_size is None or sample_batch_size >= subsample_size:
            sample_batch_size = subsample_size

        self.logger.debug(
            "Entering smap backend (queries=%d, library_points=%d, num_sources=%d, num_targets=%d, Ex=%d, Ey=%d, batch_size=%d, num_batches=%d, exclusion=%s, theta=%s, ridge=%s, xtwx_precompute=%s, xtwy_precompute=%s)",
            int(subsample_size),
            int(subset_size),
            int(num_ts_X),
            int(num_ts_Y),
            int(max_E_X),
            int(max_E_Y),
            int(sample_batch_size),
            int(math.ceil(subsample_size / sample_batch_size)),
            str(exclusion_rad),
            str(theta),
            str(ridge),
            str(xtwx_precompute),
            str(xtwy_precompute),
        )

        Xc = X_lib.to(self.compute_dtype)                 # (nX, L, Ex)
        Yc = Y_lib_shifted.to(self.compute_dtype)         # (nY, L, Ey)
        onesL = torch.ones((num_ts_X, subset_size, 1), device=self.device, dtype=self.compute_dtype)
        Xint = torch.cat([onesL, Xc], dim=2)             # (nX, L, Ex1)
        Xint_t = Xint.transpose(1, 2).contiguous()       # (nX, Ex1, L)
        Yc_flat = Yc.permute(1, 0, 2).reshape(subset_size, num_ts_Y * max_E_Y).contiguous()
        ex1 = int(max_E_X + 1)

        XTWX_features = None
        if xtwx_precompute:
            self.logger.debug(
                "Building XTWX precompute features (~%s)",
                format_bytes(smap_xtwx_precompute_bytes(X_lib, compute_dtype=self.compute_dtype)),
            )
            XTWX_features = torch.matmul(Xint.unsqueeze(-1), Xint.unsqueeze(-2)).reshape(
                num_ts_X, subset_size, ex1 * ex1
            )
        XTWy_features = None
        if xtwy_precompute:
            self.logger.debug(
                "Building XTWy precompute features (~%s)",
                format_bytes(smap_xtwy_precompute_bytes(X_lib, Y_lib_shifted, compute_dtype=self.compute_dtype)),
            )
            XTWy_features = torch.mul(
                Xint.unsqueeze(-1),
                Yc_flat.unsqueeze(0).unsqueeze(2),
            ).reshape(num_ts_X, subset_size, ex1 * num_ts_Y * max_E_Y)
        I = None
        if ridge and ridge > 0.0:
            I = torch.eye(ex1, device=self.device, dtype=self.compute_dtype)[None, None]
        weighted_design_buf = None
        tail_batch_size = subsample_size % sample_batch_size
        weighted_design_tail_buf = None
        if not xtwy_precompute:
            weighted_design_buf = torch.empty(
                (num_ts_X, sample_batch_size, ex1, subset_size),
                device=self.device,
                dtype=self.compute_dtype,
            )
        if (not xtwy_precompute) and tail_batch_size:
            weighted_design_tail_buf = torch.empty(
                (num_ts_X, tail_batch_size, ex1, subset_size),
                device=self.device,
                dtype=self.compute_dtype,
            )

        for s0 in batch_starts(self.logger, subsample_size, sample_batch_size, "smap batches"):
            s1 = min(subsample_size, s0 + sample_batch_size)
            B  = s1 - s0
            self.logger.debug(
                "SMAP batch [%d:%d) started (batch_queries=%d)",
                int(s0), int(s1), int(s1 - s0)
            )
            timings = {}
            t_batch = tic(self.logger, self.device) if self._debug_enabled() else None

            # Slice the queries 
            with time_block(self.logger, self.device, timings, "slice"):
                X_sample_b = X_sample[:, s0:s1, :].to(device=self.device, dtype=self.dtype, copy=False)  # (num_ts_X, B, max_E_X)

            try:
                with time_block(self.logger, self.device, timings, "local_weights"):
                    weights = self.__get_local_weights(
                        lib=X_lib, sublib=X_sample_b,
                        subset_idx=lib_indices, sample_idx=smpl_indices[s0:s1],
                        exclusion_rad=exclusion_rad, theta=theta
                    )

                with time_block(self.logger, self.device, timings, "square"):
                    weights.square_()  # (nX, B, L) in-place; avoid extra w2 allocation

                # XTWX: (nX, B, Ex1, Ex1)
                with time_block(self.logger, self.device, timings, "XTWX"):
                    if xtwx_precompute:
                        XTWX = torch.matmul(weights, XTWX_features).reshape(num_ts_X, B, ex1, ex1)
                    else:
                        XTWX = torch.einsum("xli,xbl,xlj->xbij", Xint, weights, Xint)
                    if I is not None:
                        XTWX = XTWX + ridge * I

                # XTWy: (nX, B, Ex1, nY, Ey) -> flatten to (nX, B, Ex1, nY*Ey)
                with time_block(self.logger, self.device, timings, "XTWy"):
                    if xtwy_precompute:
                        XTWy = torch.matmul(weights, XTWy_features).reshape(num_ts_X, B, ex1, num_ts_Y * max_E_Y)
                    else:
                        weighted_design = weighted_design_buf if B == sample_batch_size else weighted_design_tail_buf
                        torch.mul(weights.unsqueeze(-2), Xint_t.unsqueeze(1), out=weighted_design)
                        XTWy = torch.matmul(weighted_design, Yc_flat)

                with time_block(self.logger, self.device, timings, "solve"):
                    beta = torch.linalg.solve(XTWX, XTWy)               # (nX, B, Ex1, nY*Ey)

                with time_block(self.logger, self.device, timings, "query_design"):
                    Xq = X_sample_b.to(self.compute_dtype)              # (nX, B, Ex)
                    Xq = torch.cat(
                        [torch.ones((num_ts_X, B, 1), device=self.device, dtype=self.compute_dtype), Xq],
                        dim=2
                    )                                                   # (nX, B, Ex1)

                with time_block(self.logger, self.device, timings, "predict"):
                    pred_flat = torch.matmul(Xq.unsqueeze(2), beta).squeeze(2)  # (nX, B, nY*Ey)

                A = pred_flat.view(num_ts_X, B, num_ts_Y, max_E_Y).permute(1, 3, 2, 0)  # (B,Ey,nY,nX)
                if stream_kind is not None:
                    with time_block(self.logger, self.device, timings, "metric"):
                        B_blk = torch.permute(Y_sample_shifted[:, s0:s1, :], (1, 2, 0)).to(device=self.device, dtype=self.compute_dtype)[:, :, :, None] \
                            .expand(B, max_E_Y, num_ts_Y, num_ts_X)
                        stream_metric_state_update(
                            stream_kind,
                            stream_state,
                            A.to(device=self.device, dtype=self.compute_dtype),
                            B_blk,
                        )
                        del B_blk
                else:
                    with time_block(self.logger, self.device, timings, "store"):
                        A_all[s0:s1] = A.to(out_device, dtype=self.dtype)

                if self._debug_enabled():
                    timings["total"] = toc_ms(self.logger, self.device, t_batch)
                    self.logger.debug(
                        "SMAP batch [%d:%d) timings: %s",
                        int(s0),
                        int(s1),
                        timings_summary(
                            timings,
                            order=["slice", "local_weights", "square", "cast_xy", "design", "XTWX", "XTWy",
                                   "solve", "query_design", "predict", "metric", "store", "total"],
                        ),
                    )

                del weights, XTWX, XTWy, beta, Xq, pred_flat, A
            except RuntimeError as e:
                if is_oom_error(e):
                    self.logger.warning("OOM in SMAP batch [%d:%d): %s", int(s0), int(s1), str(e))
                    hard_clear(self.logger, self.device)
                raise

        if stream_kind is not None:
            return stream_metric_state_finalize(stream_kind, stream_state)

        if (Y_sample_shifted is None) and return_pred:
            return A_all

        self.logger.debug("Computing SMAP score metric")
        B_full = torch.permute(Y_sample_shifted, (1, 2, 0)).unsqueeze(-1).expand(
            subsample_size, max_E_Y, num_ts_Y, num_ts_X
        ).to(device=A_all.device, dtype=self.compute_dtype)
        r_AB = metric_fn(A_all.to(dtype=self.compute_dtype), B_full)

        if return_pred:
            return (r_AB, A_all)
        else:
            return r_AB

    def __get_random_indices(self, num_points, sample_len, generator=None):
        #idxs_X = torch.argsort(torch.rand(num_points, device=self.device, generator=generator))[0:sample_len]

        return torch.randperm(num_points, device=self.device, generator=generator)[:sample_len]


    def __load_rows(self, X, min_len, parts, dim, max_E):
        """
        For each index tensor in `parts`, those rows of every series' last
        `min_len` steps as a (dim, rows, max_E) block, zero-padded on the right.

        Blocks keep the input's precision (float64 for integers), so that
        `__centred` can remove the means before the working dtype rounds them.
        They sit on the device, except on MPS, which has no float64.
        """
        device = "cpu" if self.device.startswith("mps") else self.device
        parts = [p.to(device) for p in parts]

        def load(window):
            if not isinstance(window, torch.Tensor):
                window = torch.as_tensor(np.asarray(window))
            if not window.is_floating_point():
                window = window.to(torch.float64)
            elif window.dtype in (torch.float16, torch.bfloat16):
                window = window.to(torch.float32)
            return window.to(device)

        if dim > 0 and self.__can_stack_sample_block(X, min_len, max_E):
            if isinstance(X, (torch.Tensor, np.ndarray)):
                window = X[:, -min_len:, :]
            elif isinstance(X[0], torch.Tensor):
                window = torch.stack([Xi[-min_len:] for Xi in X], dim=0)
            else:
                window = np.stack([np.asarray(Xi[-min_len:]) for Xi in X], axis=0)
            window = load(window)
            if device.startswith("cpu"):
                # Same rows without waking PyTorch's thread pool; see fused_simplex.
                window = window.detach().numpy()
                return [torch.from_numpy(window.take(p.numpy(), axis=1)) for p in parts]
            return [torch.index_select(window, 1, p) for p in parts]

        if dim > 0 and not any(isinstance(Xi, torch.Tensor) for Xi in X):
            # Pad on the host and move one block per part, not one per series.
            rows = [p.cpu().numpy() for p in parts]
            windows = [np.asarray(Xi)[-min_len:] for Xi in X]
            single = all(w.dtype in (np.float32, np.float16) for w in windows)
            blocks = [np.zeros((dim, len(r), max_E), np.float32 if single else np.float64) for r in rows]
            for i, window in enumerate(windows):
                for r, block in zip(rows, blocks):
                    block[i, :, :window.shape[-1]] = window[r]
            return [load(block) for block in blocks]

        windows = [load(Xi[-min_len:]) for Xi in X]
        single = all(w.dtype == torch.float32 for w in windows)
        blocks = [torch.zeros((dim, p.shape[0], max_E), device=device,
                              dtype=torch.float32 if single else torch.float64) for p in parts]
        for i, window in enumerate(windows):
            for p, block in zip(parts, blocks):
                block[i, :, :window.shape[-1]] = window[p]
        return blocks

    def __uncentred(self, blocks):
        return [self.__to_tensor(block) for block in blocks]

    def __centred(self, blocks, keep_constant=False):
        """
        The blocks in the working dtype, less every column's mean over the first.

        Squared distances are evaluated as ||q||^2 + ||p||^2 - 2 q.p and
        correlations from raw sums, and both cancel catastrophically in float32
        once a series' mean is large against its spread. Distances, intercept
        models and scores do not depend on the shift.

        A constant column becomes exactly zero. S-Map passes `keep_constant`
        because that would turn its nearly singular normal matrix into an
        exactly singular one, and the solve would raise for the whole batch.
        """
        ref = blocks[0]
        if ref.shape[1] == 0:
            return self.__uncentred(blocks)
        shift = ref.mean(dim=1, keepdim=True, dtype=torch.float64)
        if not bool(torch.isfinite(shift).all()):
            finite = torch.isfinite(ref)
            total = ref.masked_fill(~finite, 0).sum(dim=1, keepdim=True, dtype=torch.float64)
            shift = total / finite.sum(dim=1, keepdim=True).clamp_min(1)
        shift = shift.to(ref.dtype)
        first = ref[:, :1]
        constant = (ref == first).all(dim=1, keepdim=True) & torch.isfinite(first)
        shift = torch.where(constant, torch.zeros_like(first) if keep_constant else first, shift)
        return [self.__to_tensor(block.sub_(shift.to(block.dtype))) for block in blocks]

    def __can_stack_sample_block(self, X, min_len, max_E):
        if len(X) == 0:
            return False
        if isinstance(X, torch.Tensor) or isinstance(X, np.ndarray):
            if X.ndim != 3:
                return False
            return (
                int(X.shape[0]) > 0 and
                int(X.shape[1]) >= int(min_len) and
                int(X.shape[2]) == int(max_E)
            )
        first = X[0]
        first_is_tensor = isinstance(first, torch.Tensor)
        first_width = int(first.shape[-1])
        if first_width != int(max_E):
            return False
        if int(first.shape[0]) < int(min_len):
            return False

        for Xi in X[1:]:
            if isinstance(Xi, torch.Tensor) != first_is_tensor:
                return False
            if int(Xi.shape[-1]) != first_width:
                return False
            if int(Xi.shape[0]) < int(min_len):
                return False
        return True

    def __global_linear_output(
        self,
        X_lib,
        X_sample,
        Y_lib_shifted,
        Y_sample_shifted,
        *,
        x_dims,
        metric_fn,
        ridge=0.0,
        sample_batch_size=None,
        return_pred=False,
    ):
        num_ts_X = X_lib.shape[0]
        num_ts_Y = Y_lib_shifted.shape[0]
        subset_size = X_lib.shape[1]
        subsample_size = X_sample.shape[1]
        max_E_Y = Y_lib_shifted.shape[2]
        compute_dtype = self.__linear_compute_dtype()

        if sample_batch_size is None or sample_batch_size >= subsample_size:
            sample_batch_size = subsample_size

        Y_flat = Y_lib_shifted.to(compute_dtype).permute(1, 0, 2).reshape(
            subset_size, num_ts_Y * max_E_Y
        ).contiguous()
        beta_by_source = []
        for x_idx, ex in enumerate(x_dims):
            X_design = self.__with_intercept(
                X_lib[x_idx, :, :ex].to(device=self.device, dtype=compute_dtype, copy=False)
            )
            beta_by_source.append(self.__solve_global_linear_beta(X_design, Y_flat, ridge=ridge))

        stream_kind = get_streaming_metric_kind(metric_fn) if (not return_pred) else None
        stream_state = None
        out_device = self.device if return_pred else "cpu"
        out = None
        if stream_kind is not None:
            stream_state = stream_metric_state_init(
                stream_kind, max_E_Y, num_ts_Y, num_ts_X, device=self.device, dtype=compute_dtype
            )
        else:
            out = torch.empty(
                (subsample_size, max_E_Y, num_ts_Y, num_ts_X),
                device=out_device,
                dtype=self.dtype,
            )

        for s0 in batch_starts(self.logger, subsample_size, sample_batch_size, "global linear batches"):
            s1 = min(subsample_size, s0 + sample_batch_size)
            batch_queries = s1 - s0
            A_blk = None
            if stream_kind is not None:
                A_blk = torch.empty(
                    (batch_queries, max_E_Y, num_ts_Y, num_ts_X),
                    device=self.device,
                    dtype=compute_dtype,
                )

            for x_idx, ex in enumerate(x_dims):
                Xq = self.__with_intercept(
                    X_sample[x_idx, s0:s1, :ex].to(device=self.device, dtype=compute_dtype, copy=False)
                )
                pred_flat = Xq @ beta_by_source[x_idx]
                pred = pred_flat.view(batch_queries, num_ts_Y, max_E_Y).permute(0, 2, 1).contiguous()
                if stream_kind is not None:
                    A_blk[:, :, :, x_idx] = pred.to(device=self.device, dtype=compute_dtype)
                else:
                    out[s0:s1, :, :, x_idx] = pred.to(device=out_device, dtype=self.dtype)

            if stream_kind is not None:
                B_blk = torch.permute(Y_sample_shifted[:, s0:s1, :], (1, 2, 0)).to(
                    device=self.device, dtype=compute_dtype
                )[:, :, :, None].expand(batch_queries, max_E_Y, num_ts_Y, num_ts_X)
                stream_metric_state_update(stream_kind, stream_state, A_blk, B_blk)

        if stream_kind is not None:
            return stream_metric_state_finalize(stream_kind, stream_state)

        if return_pred:
            return out

        B_full = torch.permute(Y_sample_shifted, (1, 2, 0)).unsqueeze(-1).expand(
            subsample_size, max_E_Y, num_ts_Y, num_ts_X
        ).to(device=out.device, dtype=compute_dtype)
        return metric_fn(out.to(dtype=compute_dtype), B_full)

    def __solve_global_linear_beta(self, X_design, Y_flat, ridge=0.0):
        XtX = X_design.transpose(0, 1) @ X_design
        XTy = X_design.transpose(0, 1) @ Y_flat
        eye = torch.eye(XtX.shape[0], device=XtX.device, dtype=XtX.dtype)
        base = max(float(ridge), 0.0)
        jitter = tuple(base + extra for extra in (1e-8, 1e-6, 1e-4))
        for lam in jitter:
            try:
                return torch.linalg.solve(XtX + lam * eye, XTy)
            except RuntimeError:
                continue
        return torch.linalg.pinv(X_design) @ Y_flat

    def __with_intercept(self, X):
        ones = torch.ones((X.shape[0], 1), device=X.device, dtype=X.dtype)
        return torch.cat([ones, X], dim=1)

    def __linear_compute_dtype(self):
        return self._promoted_compute_dtype()

    def _promoted_compute_dtype(self):
        """compute_dtype, with fp16 promoted on CPU where it is slow and unstable."""
        if self.device.startswith("cpu") and self.compute_dtype == torch.float16:
            return torch.float32
        return self.compute_dtype

    def _use_workspace_neighbors(self):
        """
        Whether to run the neighbor search through reusable buffers instead of
        letting `cdist`/`topk` allocate per batch.

        CPU avoids first-touch page faults on large result blocks; CUDA avoids
        rebuilding the library operand and reuses intermediate allocations across
        query batches. MPS retains the native path because its `out=` support
        differs from CPU and CUDA.
        """
        return self.device.startswith(("cpu", "cuda"))

    # `bmm` on (rows, 1, k) x (rows, k, N) leaves its packed kernel once the
    # per-row right operand stops fitting the blocking it uses -- measured at
    # k*N ~ 450 for k in 2..21 -- and past that point it is ~50x slower. Stay
    # under it with margin.
    _BMM_FAST_ELEMS = 384

    def _use_fused_reduce(self, nbrs_num_max, y_width):
        """
        Whether to run the simplex weighted average through `embedding_bag`
        instead of gather + `bmm`.

        The fused path folds the neighbor gather into the weighted sum, so it
        never materializes the (rows, k, y_width) block. Below the threshold
        `bmm` is still the faster of the two.

        CUDA has no width cliff, but skipping the k-fold intermediate pays
        there too, and the target axis is left unsplit on CUDA so the width
        comes from the target count rather than from E_y. MPS keeps `bmm`;
        it has not been measured.
        """
        if not self.device.startswith(("cpu", "cuda")):
            return False
        return int(nbrs_num_max) * int(y_width) > self._BMM_FAST_ELEMS

    def __fused_kernel_applies(self, backend, method, metric):
        """Whether a compiled kernel covers this kind of call, whatever its sizes."""
        cpu_kernel = {"simplex": fused_simplex, "smap": fused_smap}.get(method)
        return (
            backend != "torch" and cpu_kernel is not None
            and (self.device.startswith("cuda") or (
                self.device.startswith("cpu") and cpu_kernel.available() and fused_scores.available(metric)))
            and self.dtype == torch.float32 and self.compute_dtype == torch.float32
        )

    def __use_fused_kernel(self, backend, *, method, metric, library_sizes, sample_size, neighbor_search,
                           x_dims=None, nbrs_num=None, theta=None):
        """Whether the kernel of this device can score this call and, for "auto", should."""
        if backend not in ("auto", "torch", "fused"):
            raise ValueError("backend must be 'auto', 'torch', or 'fused'.")
        if neighbor_search not in fused_simplex.NEIGHBOR_SEARCHES:
            raise ValueError("neighbor_search must be 'auto', 'tree', or 'scan'.")
        cuda = self.device.startswith("cuda")
        applies = (
            sample_size >= 1 and min(library_sizes) >= 1
            and self.__fused_kernel_applies(backend, method, metric)
        )
        if method == "smap":
            applies = applies and (theta is None or (isinstance(theta, numbers.Real) and 0 <= theta < math.inf))
            limits = "a number `theta` of at least 0"
        else:
            applies = (
                applies and int(nbrs_num.min()) >= 1
                and int(nbrs_num.max()) <= min(library_sizes)
                and (not cuda or int(nbrs_num.max()) <= cuda_simplex.MAX_NEIGHBORS)
            )
            limits = f"libraries of at least nbrs_num points (on CUDA at most {cuda_simplex.MAX_NEIGHBORS} neighbors)"
        if backend == "fused" and not applies:
            raise ValueError(
                "backend='fused' needs float32 dtypes, either a CUDA device or device='cpu' "
                f"with the compiled extensions, and {limits}."
            )
        if neighbor_search == "tree":
            if method != "simplex" or not applies:
                raise ValueError(
                    "neighbor_search='tree' needs a compiled kernel for simplex: method='simplex', float32 dtypes, "
                    "a backend other than 'torch', and libraries of at least nbrs_num points "
                    f"(on CUDA at most {cuda_simplex.MAX_NEIGHBORS} neighbors)."
                )
            return True
        if (backend == "auto" and applies and method == "simplex" and metric != "dcorr"
                and not cuda and _MATRIX_UNIT and len(library_sizes) == 1):
            # Distances dominate very wide embeddings over long libraries, and
            # there Apple's matrix unit makes torch's matmul up to twice as fast.
            wide = sum(x_dims) / len(x_dims) > 25
            return not (wide and library_sizes[0] >= 5000)
        return applies

    def __cuda_scores(self, kernel, *args, required, held=0):
        """
        Scores as (n_sizes, E_y, n_Y, n_X), predictions as (1, n_query, E_y, n_Y, n_X),
        or None when the kernels cannot be compiled here. `held` counts bytes of the
        memory budget that are in use already, apart from `args`.
        """
        self._release_nbr_workspace()  # only the PyTorch path uses it
        try:
            out = kernel.scores(
                *args, budget_bytes=int(self.memory_budget_gb * 1024 ** 3) - held, logger=self.logger)
        except KernelUnavailable as error:
            if required:
                raise
            warnings.warn(f"The CUDA kernels are unavailable, so PyTorch operations are used: {error}", RuntimeWarning)
            return None
        if out is None:
            raise RuntimeError(_NO_NEIGHBORS)
        return out

    def __cuda_trials(self, X, Y, seeds, min_len, tp, library_size, sample_size, x_width, y_width,
                      nbrs_num, library_sizes, *args, required):
        """
        Simplex scores for several seeds as (n_sizes, n_seeds, E_y, n_Y, n_X),
        or None if the series and one library with its queries do not leave most
        of the memory budget for scoring.

        The series are loaded once. Each seed draws its library and its queries
        as a separate call would.
        """
        points = min_len - tp
        library_size, sample_size = min(library_size, points), min(sample_size, points)
        budget = int(self.memory_budget_gb * 1024 ** 3)
        single = all(str(series.dtype).endswith(("float32", "float16")) for series in (*X, *Y))
        step = len(X) * x_width + len(Y) * y_width  # values in a time step
        loaded = step * min_len * (4 if single else 8)
        drawn = step * (library_size + sample_size) * (4 if single else 8)
        together = int((min(budget, free_bytes(self.device, budget)) / 4 - loaded) // drawn)
        if together < 2:
            return None

        every = torch.arange(min_len, device=self.device)
        windows = [self.__load_rows(group, min_len, [every], len(group), width)[0]
                   for group, width in ((X, x_width), (Y, y_width))]
        out = []
        for first in range(0, len(seeds), together):
            group = seeds[first:first + together]
            generator = torch.Generator(device=self.device)
            library, queries = (
                torch.stack([self.__get_random_indices(points, size, generator.manual_seed(seed + offset))
                             for seed in group])
                for size, offset in ((library_size, 0), (sample_size, 1)))

            def rows(window, times):  # [seed * series][time][width]
                part = window.index_select(1, times.view(-1)).view(len(window), *times.shape, -1)
                return part.transpose(0, 1).reshape(-1, times.shape[1], window.shape[-1])

            scores = self.__cuda_scores(
                cuda_simplex, *(block for window, lag in zip(windows, (0, tp)) for block in self.__centred(
                    [rows(window, library + lag), rows(window, queries + lag)])),
                library, queries, nbrs_num, library_sizes, *args, required=required, held=loaded)
            if scores is None:
                return None
            scores = scores.reshape(*scores.shape[:3], len(group), len(X))
            out.append(scores.permute(0, 3, 1, 2, 4).cpu())
        return torch.cat(out, dim=1)

    def _release_nbr_workspace(self):
        self._nbr_workspace = {}

    def __workspace(self, name, shape, dtype):
        """Persistent flat buffer for `name`, viewed as `shape`."""
        numel = 1
        for dim in shape:
            numel *= int(dim)
        buf = self._nbr_workspace.get(name)
        if buf is None or buf.numel() < numel or buf.dtype != dtype:
            self._nbr_workspace.pop(name, None)
            try:
                buf = torch.empty(numel, device=self.device, dtype=dtype)
            except RuntimeError as e:
                if is_oom_error(e):
                    self._nbr_workspace = {}
                    hard_clear(self.logger, self.device)
                raise
            self._nbr_workspace[name] = buf
        return buf[:numel].view(*shape)

    def _prepare_nbr_library(self, lib):
        """Build the library-side augmented operand once per call."""
        if not self._use_workspace_neighbors():
            return None
        lib_c = self.__to_tensor(lib, dtype=self._promoted_compute_dtype())
        sq = lib_c.pow(2).sum(-1, True)
        pad = torch.ones_like(sq)
        one_column = (lib_c[..., 1:] == 0).all(-1).all(-1).nonzero().flatten()
        return _NeighborLibrary(torch.cat([lib_c, pad, sq], -1), lib_c.shape[1],
                                one_column if one_column.numel() else None)

    # Candidates selected beyond the k nearest, so that exact distances can
    # settle an order that the matmul form gets wrong.
    _SPARE_NEIGHBORS = 4
    # Coordinates handled at once when queries are searched again.
    _REDO_ELEMS = 1 << 24

    def __exact_nearest(self, lib, sample, dist, near_sq, indices, k, one_column=None):
        """
        Distances and indices of the k nearest, from coordinate differences.

        ||q||^2 + ||p||^2 - 2q.p cancels when q and p are close, and simplex
        weights depend on ratios of exactly those distances. So `near_sq` and
        `indices` only propose candidates. The k nearest are among them unless
        a point left out could be nearer than the k-th within rounding; the few
        queries where that is possible (smooth, noise-free series) search the
        whole library exactly.

        `dist` is the block the candidates came from. Its excluded and missing
        entries are non-finite and stay so.
        """
        comp = near_sq.dtype
        lib, sample = self.__to_tensor(lib, dtype=comp), self.__to_tensor(sample, dtype=comp)
        n_x, n_q, n_sel = indices.shape
        num_lib, width = lib.shape[1], lib.shape[2]
        first_row = torch.arange(n_x, device=indices.device)[:, None, None] * num_lib
        points = lib.reshape(-1, width).index_select(0, (indices + first_row).view(-1))
        exact = points.view(n_x, n_q, n_sel, width).sub_(sample.unsqueeze(2)).square_().sum(-1)
        exact = torch.where(torch.isfinite(near_sq), exact, near_sq)
        if n_sel == k:
            return exact.sqrt_(), indices

        near, pick = exact.topk(k, dim=2, largest=False, sorted=False)
        indices = indices.gather(2, pick)
        if n_sel < num_lib:
            # A product of width + 2 terms is off by at most (width + 2) * eps *
            # (|q|^2 + |p|^2), and |p|^2 <= 2|q|^2 + 2|q - p|^2.
            eps = torch.finfo(comp).eps
            kth = near.amax(2)
            scale = sample.square().sum(-1)
            unsure = near_sq.amax(2) - 3 * (width + 2) * eps * (scale + kth) < kth
            # Rounded data has many points at the same distance. When the spare
            # candidates all tie with the k-th, up to the rounding of the
            # coordinates, any choice is as good and another search is wasted.
            unsure &= exact.amax(2) - kth > 8 * eps * (kth + (kth * scale).sqrt())
            if one_column is not None:
                unsure[one_column] = False  # ranked by differences already
            if unsure.any():
                src, query = unsure.nonzero(as_tuple=True)
                step = max(1, self._REDO_ELEMS // (num_lib * width))
                for x, q in zip(src.split(step), query.split(step)):
                    row = (lib[x] - sample[x, q].unsqueeze(1)).square_().sum(-1)
                    row.masked_fill_(~torch.isfinite(dist[x, q]), float("inf"))
                    near[x, q], indices[x, q] = row.topk(k, dim=1, largest=False, sorted=False)
        return near.sqrt_(), indices

    def __get_nbrs_indices_with_weights(
        self, lib, sample, n_nbrs, n_nbrs_max, lib_idx, sample_idx, exclusion_rad,
        lib_index=None,
    ):
        """
        Weights and library indices of each query's k nearest neighbors.

        Note: the returned tensors alias per-instance workspaces and stay valid
        only until the next call, which both callers respect by consuming them
        before advancing to the next query batch.
        """
        timings = {}
        try:
            with time_block(self.logger, self.device, timings, "cdist"):
                if lib_index is None and self._use_workspace_neighbors():
                    lib_index = self._prepare_nbr_library(lib)
                if lib_index is None:
                    dist = self._cdist(sample, lib)  # (num_ts_X, S_blk, L)
                else:
                    dist = self.__squared_euclidean_dist(sample, lib_index)
        except RuntimeError as e:
            if is_oom_error(e):
                hard_clear(self.logger, self.device)
            raise

        with time_block(self.logger, self.device, timings, "select"):
            if exclusion_rad is not None and not self.__exclude_narrow(dist, lib_idx, sample_idx, exclusion_rad):
                # Keep the broadcast intermediates boolean. Subtracting int64
                # indices would materialize an 8-byte (samples x library) tensor.
                allowed = (
                    (lib_idx[None, :] > (sample_idx[:, None] + exclusion_rad)) |
                    (lib_idx[None, :] < (sample_idx[:, None] - exclusion_rad))
                )
                dist.masked_fill_(~allowed.unsqueeze(0), float("inf"))
            n_sel = max(n_nbrs_max, min(n_nbrs_max + self._SPARE_NEIGHBORS, dist.shape[2]))
            if lib_index is None:
                near_dist, indices = torch.topk(dist, n_sel, largest=False, sorted=False)
                near_dist = near_dist.square()
            else:
                chunk = self._prefilter_chunk(n_sel, dist.shape[2])
                if chunk:
                    near_dist, indices = self.__prefilter_topk(dist, n_sel, chunk)
                else:
                    sel = (dist.shape[0], dist.shape[1], n_sel)
                    near_dist = self.__workspace("near_dist", sel, dist.dtype)
                    indices = self.__workspace("indices", sel, torch.long)
                    self.__select_smallest(dist, n_sel, near_dist, indices)
            near_dist, indices = self.__exact_nearest(
                lib, sample, dist, near_dist, indices, n_nbrs_max,
                one_column=None if lib_index is None else lib_index.one_column)

        with time_block(self.logger, self.device, timings, "weights"):
            weights, indices = self.__weights_from_dists(near_dist, indices, n_nbrs, n_nbrs_max)

        if self._debug_enabled():
            timings["total"] = sum(v for v in timings.values())
            self.logger.debug("Neighbor search timings: %s", timings_summary(timings, ["cdist", "select", "weights", "total"]))
        return weights, indices

    # Random-access cost of the scatter path is roughly one cache line per
    # touched element, so it only beats a streaming pass over the block while
    # the window stays much narrower than the library.
    _EXCLUSION_SCATTER_RATIO = 8

    def __exclude_narrow(self, dist, lib_idx, sample_idx, exclusion_rad):
        """
        Mark the excluded library columns of each query without touching the
        rest of the distance block.

        Only the (2r+1) time steps around a query can be excluded, so the
        columns are found through a time-index -> library-column table instead
        of comparing every query against every library point. Returns False
        when the window is wide enough that a full masked_fill_ is cheaper.
        """
        rad = int(exclusion_rad)
        num_lib = int(dist.shape[2])
        width = 2 * rad + 1
        if rad < 0 or width * self._EXCLUSION_SCATTER_RATIO >= num_lib:
            return False

        num_points = int(lib_idx.max()) + 1
        # Padded on both sides so the query-centred window never needs a bounds
        # check: absent time steps stay at -1, and query indices past the end of
        # the library (prediction mode) clamp onto the guaranteed -1 tail.
        table = torch.full((num_points + 2 * rad + 1,), -1, dtype=torch.long, device=dist.device)
        table[rad:rad + num_points].scatter_(
            0, lib_idx, torch.arange(num_lib, device=dist.device)
        )
        window = torch.arange(width, device=dist.device)
        cols = table[(sample_idx[:, None] + window[None, :]).clamp_(max=table.shape[0] - 1)]
        present = cols >= 0

        # Queries whose window holds no library point must be left alone; for the
        # rest, empty slots are folded onto a column that is excluded anyway so
        # the duplicated scatter writes stay harmless.
        first = cols.masked_fill(~present, num_lib).amin(dim=1)  # (S,)
        has_any = first < num_lib
        cols = torch.where(present, cols, (first * has_any)[:, None])

        idx = cols.unsqueeze(0).expand(dist.shape[0], -1, -1)
        if bool(has_any.all()):
            dist.scatter_(2, idx, float("inf"))
        else:
            keep = dist.gather(2, idx)
            inf = torch.tensor(float("inf"), device=dist.device, dtype=dist.dtype)
            dist.scatter_(2, idx, torch.where(has_any[None, :, None], inf, keep))
        return True

    # `topk` over the library axis is compute-bound rather than bandwidth-bound:
    # on CUDA it runs ~9-22x slower than a plain reduction over the same block.
    # Ranking chunk minima first replaces most of that scan with `amin`.
    _PREFILTER_CHUNK = 128
    _PREFILTER_MIN_LIB = 4096

    def _prefilter_chunk(self, n_nbrs_max, num_lib):
        """
        Chunk width for the prefiltered neighbor selection, or 0 for `topk`.

        The rescan covers k of the chunks, so the saving only survives while
        those are a small share of the block -- below `_PREFILTER_MIN_LIB` the
        candidate gather costs more than the skipped scan saves. CPU keeps
        `topk`, where the two run much closer together and this loses.
        """
        if not self.device.startswith("cuda"):
            return 0
        if int(num_lib) < self._PREFILTER_MIN_LIB:
            return 0
        if int(num_lib) // self._PREFILTER_CHUNK < 2 * int(n_nbrs_max):
            return 0
        return self._PREFILTER_CHUNK

    def __prefilter_topk(self, dist, k, chunk):
        """
        Exact k smallest per row, found through chunk minima.

        Each of the k smallest values sits in a chunk whose minimum is itself
        among the k smallest chunk minima -- otherwise more than k values would
        undercut it -- so rescanning only those k chunks loses nothing. Ties
        break arbitrarily, as they do in `topk`.
        """
        n_x, n_q, num_lib = dist.shape
        n_chunks = num_lib // chunk
        head = dist[..., : n_chunks * chunk].view(n_x, n_q, n_chunks, chunk)

        lowest = head.amin(-1)
        if lowest.isnan().any():
            # `amin` returns NaN for a chunk that holds one, which would hide the
            # chunk's other points behind a single missing library row.
            dist.nan_to_num_(nan=float("inf"), posinf=float("inf"))
            lowest = head.amin(-1)
        candidates = lowest.topk(k, dim=2, largest=False, sorted=False).indices
        scanned = head.gather(
            2, candidates[..., None].expand(n_x, n_q, k, chunk)
        ).reshape(n_x, n_q, k * chunk)
        values, flat = scanned.topk(k, dim=2, largest=False, sorted=False)
        cols = candidates.gather(
            2, flat.div(chunk, rounding_mode="floor")
        ) * chunk + flat.remainder(chunk)

        rest = num_lib - n_chunks * chunk
        if rest:
            # Columns past the last whole chunk, merged the same way.
            tail_k = min(k, rest)
            tail_v, tail_i = dist[..., n_chunks * chunk:].topk(
                tail_k, dim=2, largest=False, sorted=False
            )
            values = torch.cat([values, tail_v], 2)
            cols = torch.cat([cols, tail_i + n_chunks * chunk], 2)
            values, pick = values.topk(k, dim=2, largest=False, sorted=False)
            cols = cols.gather(2, pick)
        return values, cols

    def __squared_euclidean_dist(self, sample, lib_index):
        """
        Squared `cdist(..., "use_mm_for_euclid_dist")` in a reusable buffer.

        These only rank the library: rounding can reorder close points and make
        near-zero values slightly negative, so `__exact_nearest` recomputes the
        distances of the selected ones. One-column sources take the difference
        directly, because along a line many more points are that close.

        The result is a view into rows `knn_dist_row_width` may make longer
        than the library.
        """
        comp = self._promoted_compute_dtype()
        q = self.__to_tensor(sample, dtype=comp)
        sq = q.pow(2).sum(-1, True)
        pad = torch.ones_like(sq)
        augmented = torch.cat([q.mul(-2), sq, pad], -1)
        num_lib = lib_index.num_points
        width = knn_dist_row_width(num_lib, self.device)
        rows = self.__workspace("dist", (q.shape[0], q.shape[1], width), comp)
        dist = rows[..., :num_lib]
        one = lib_index.one_column
        if one is not None and len(one) == len(q):
            return torch.sub(q[..., :1], lib_index.augmented[..., :1].mT, out=dist).square_()
        torch.matmul(augmented, lib_index.augmented.mT, out=dist)
        if one is not None:
            p = lib_index.augmented[one, :, :1]
            dist.index_copy_(0, one, (q[one, :, :1] - p.mT).square_())
        return dist

    _INTEGER_KEY_DTYPES = {torch.float32: torch.int32, torch.float64: torch.int64}

    def __select_smallest(self, dist, k, values, indices):
        """
        `topk(dist, k, largest=False, sorted=False)` into `values`/`indices`.

        On CPU, topk's NaN-aware float comparator makes it ~1.5x slower than on
        the same bits read as integers. Those order identically unless a row
        holds two values with the sign bit set, which reverse, -0.0, which then
        ranks below +0.0, or -NaN, which ranks first rather than last. Sign-bit
        values rank below every other value as integers, so a row that holds
        any shows them in its selection. Such rows, and rows that select NaN,
        are ranked again as floats, so the selection is the float one.
        """
        key_dtype = self._INTEGER_KEY_DTYPES.get(dist.dtype)
        if not self.device.startswith("cpu") or key_dtype is None or k < 2:
            torch.topk(dist, k, dim=2, largest=False, sorted=False, out=(values, indices))
            return
        keys = values.view(key_dtype)
        torch.topk(dist.view(key_dtype), k, dim=2, largest=False, sorted=False,
                   out=(keys, indices))
        lowest, highest = torch.aminmax(keys)
        inf_key = torch.tensor(float("inf"), dtype=dist.dtype).view(key_dtype)
        if lowest < 0 or highest > inf_key:
            redo = ((keys < 0).sum(2) > 1) | (keys == torch.iinfo(key_dtype).min).any(2)
            redo |= values.isnan().any(2)
            if redo.any():
                src, query = redo.nonzero(as_tuple=True)
                redo_values, redo_indices = torch.topk(
                    dist[src, query], k, dim=1, largest=False, sorted=False)
                values[src, query] = redo_values
                indices[src, query] = redo_indices

    def __weights_from_dists(self, near_dist, indices, n_nbrs, n_nbrs_max):
        timings = {}
        eps = torch.finfo(near_dist.dtype).eps
        # Uniform k (the default, nbrs_num = E_x + 1 over equal-width sources)
        # keeps every column, so the mask is only needed when it can drop one.
        trim = int(n_nbrs.min()) < n_nbrs_max

        if trim:
            # The selection arrives from `topk(..., sorted=False)` in no
            # defined order, so dropping all but the leading n_nbrs columns
            # would keep an arbitrary subset rather than the n_nbrs nearest.
            # When the true nearest falls outside them every surviving weight
            # is exp(-d/d0) at d >> d0, which underflows to zero and trips the
            # all-excluded check below. Order the k axis first; it is short,
            # and the uniform-k path skips this entirely.
            with time_block(self.logger, self.device, timings, "sort"):
                near_dist, order = near_dist.sort(dim=2)
                indices = indices.gather(2, order)

        with time_block(self.logger, self.device, timings, "exp"):
            # The floor only keeps a zero distance from dividing by zero. `eps`
            # would flatten the weights of points that are closer than that.
            d0 = near_dist.amin(dim=2, keepdim=True).clamp_min(torch.finfo(near_dist.dtype).tiny)
            w = near_dist.div(d0).neg_().exp_()
            w.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        with time_block(self.logger, self.device, timings, "mask"):
            if trim:
                keep = (torch.arange(n_nbrs_max, device=w.device).unsqueeze(0) < n_nbrs.unsqueeze(1))
                w.mul_(keep[:, None, :].to(w.dtype))

        with time_block(self.logger, self.device, timings, "normalize"):
            sumw = w.sum(dim=2, keepdim=True)
            zero = sumw <= eps
            if zero.any():
                raise RuntimeError(_NO_NEIGHBORS)
            out = w.div_(sumw.clamp_min(eps)).to(self.dtype)

        if self._debug_enabled():
            timings["total"] = sum(v for v in timings.values())
            self.logger.debug("Neighbor weight timings: %s", timings_summary(timings, ["sort", "exp", "mask", "normalize", "total"]))
        return out, indices


    def __get_local_weights(self, lib, sublib, subset_idx, sample_idx, exclusion_rad, theta):
        # Already centred unless a ridge penalty is in play; see __centred.
        centre = lib.nanmean(dim=1, keepdim=True).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        dist = self._cdist(sublib - centre, lib - centre)
        if theta == None:
            weights = dist.neg_().exp_()
        else:
            denom = dist.mean(dim=2, keepdim=True).clamp_min(1e-12)  # (n_X, S, 1)
            weights = dist.mul_(-theta).div_(denom).exp_() 

        #if exclusion_rad > 0:
        if exclusion_rad is not None:
            #allowed = (torch.abs(subset_idx[None] - sample_idx[:,None]) > exclusion_rad)
            allowed = (
                    (subset_idx[None, :] > (sample_idx[:, None] + exclusion_rad)) |
                    (subset_idx[None, :] < (sample_idx[:, None] - exclusion_rad))
                ) 
            weights.masked_fill_(~allowed.unsqueeze(0), 0.0)

        return weights
      
    def _cdist(self, a, b):
        comp = self._promoted_compute_dtype()
        try:
            a = self.__to_tensor(a, dtype=comp)
            b = self.__to_tensor(b, dtype=comp)
            return torch.cdist(a, b, p=2, compute_mode="use_mm_for_euclid_dist")
        except RuntimeError as e:
            if is_oom_error(e):
                hard_clear(self.logger, self.device)
            raise

    def __to_tensor(self, arr, *, dtype=None, device=None):
        dtype  = self.dtype  if dtype  is None else dtype
        device = self.device if device is None else device
        if isinstance(arr, torch.Tensor):
            return arr.to(device=device, dtype=dtype, copy=False)
        return torch.as_tensor(arr, device=device, dtype=dtype)

    def _debug_enabled(self):
        return self.logger.isEnabledFor(logging.DEBUG)
