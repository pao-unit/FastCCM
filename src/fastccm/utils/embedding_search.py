"""Sampled, corresponding-target simplex searches used by ccm_utils."""
import numpy as np
import torch

from ..ccm import _NO_NEIGHBORS
from ..cuda import simplex as cuda_simplex
from ..cuda.batches import free_bytes
from . import fused_scores, fused_simplex
from .centre import column_shift
from .metrics import (
    stream_metric_state_init,
    stream_metric_state_update,
    stream_metric_state_finalize,
)
from .runtime import is_oom_error


def _global_coefficients(ccm, X_lib, target_lib, candidates, groups):
    """Fit corresponding global models in batches of equal embedding width.

    Use the same intercept, normal equations, and initial regularization as
    PairwiseCCM's global baseline. Ill-conditioned systems and nearly constant
    predictions retain its scalar arithmetic, which affects correlation rounding.
    """
    beta = X_lib.new_zeros((X_lib.shape[0], X_lib.shape[2] + 1, target_lib.shape[2]))
    scalar_rows = []
    for width, rows in groups:
        features = X_lib[..., :width].index_select(0, rows)
        design = torch.cat([torch.ones_like(features[..., :1]), features], dim=-1)
        targets = target_lib.index_select(0, rows // candidates)
        gram = design.mT @ design
        rhs = design.mT @ targets
        eye = torch.eye(width + 1, device=gram.device, dtype=gram.dtype)
        fitted, info = torch.linalg.solve_ex(gram + 1e-8 * eye, rhs)
        chol, chol_info = torch.linalg.cholesky_ex(gram)
        diagonal = chol.diagonal(dim1=-2, dim2=-1).abs()
        unstable = ((info != 0) | (chol_info != 0)
                    | (diagonal.amin(-1) < 1e-3 * diagonal.amax(-1)))
        if ccm.device.startswith("cuda"):
            # CUDA correlations accumulate in float32. Avoid changing the
            # arithmetic when a large prediction mean masks its variance.
            mean = (gram[:, :1] @ fitted).squeeze(1) / design.shape[1]
            variance = (fitted * (gram @ fitted)).sum(1) / design.shape[1] - mean.square()
            unstable |= (variance < 0.25 * mean.square()).any(-1)
        if unstable.any():
            for row in torch.nonzero(unstable, as_tuple=False).flatten().tolist():
                scalar_beta = ccm._PairwiseCCM__solve_global_linear_beta(
                    design[row], targets[row])
                fitted[row] = scalar_beta
                scalar_rows.append((int(rows[row]), width, scalar_beta))
        beta[rows, :width + 1] = fitted
    return beta, scalar_rows


def _kernel_scores(ccm, x, y, trial_indices, max_lag, offsets, valid, horizons, dims, nbrs_num,
                   exclusion_window, metric):
    """
    Scores [series, horizon, candidate] through the compiled kernels, averaged over
    the trials, or None if they cannot be used. `x` and `y`, [series][time], are
    centred; `y` is None if it is the same.

    Each series in each trial is a job of its own: its candidates are the sources,
    its values at the horizons the targets. The CUDA kernel takes many jobs at a
    time, as it does for several random libraries.
    """
    y = x if y is None else y
    n_series, trials = len(x), len(trial_indices)
    (c, width), n_targets = offsets.shape, len(horizons)
    library, queries = (torch.stack(part) for part in zip(*trial_indices))  # [trial][time]
    jobs = [(series, trial) for trial in range(trials) for series in range(n_series)]

    job_bytes = (library.shape[1] + queries.shape[1]) * 4 * (c * width + n_targets)
    budget = int(ccm.memory_budget_gb * 1024 ** 3)
    output = np.zeros((n_series, n_targets, c))
    if ccm.device.startswith("cpu"):
        # NumPy, as PyTorch operations would wake threads that then slow the kernel down.
        x, y, offsets, horizons = (values.numpy() for values in (x, y, offsets, horizons))

        def score(job):
            series, trial = job
            times = library[trial], queries[trial]
            at = [each.numpy() + max_lag for each in times]
            inputs = [x[series].take(each[:, None] + offsets[:, None, :]) for each in at]
            inputs += [y[series].take(each + horizons[:, None])[:, :, None] for each in at]
            return fused_simplex.scores(
                *map(torch.from_numpy, inputs), *times, dims, nbrs_num, [library.shape[1]], exclusion_window, metric)

        threads = min(torch.get_num_threads(), len(jobs))
        if 2 * threads > torch.get_num_threads() > 1 and 4 * job_bytes * threads <= budget:
            found = fused_scores.side_by_side(score, jobs)
        else:
            found = map(score, jobs)
        for (series, _), scores in zip(jobs, found):
            if scores is None:
                raise RuntimeError(_NO_NEIGHBORS)
            output[series] += scores[0, 0].numpy()
        return (output / trials).astype(np.float32)

    def sources(series, times):  # [job * candidate][time][width], for one row of times per job
        rows = x[series[:, None, None, None], (times + max_lag)[:, None, :, None] + offsets[:, None, :]]
        return rows.masked_fill_(~valid[:, None, :], 0).view(-1, times.shape[1], width)

    def targets(series, times):  # [job * horizon][time][1]
        return y[series[:, None, None], (times + max_lag)[:, None, :] + horizons[:, None]].view(-1, times.shape[1], 1)

    held = 4 * (x.numel() + (0 if y is x else y.numel()))
    # The times of all values are 64-bit indices while they are gathered.
    together = int(max(1, min((min(budget, free_bytes(x.device, budget)) / 4 - held) // (3 * job_bytes), len(jobs))))
    first = 0
    while first < len(jobs):
        some = jobs[first:first + together]
        try:
            series, trial = torch.tensor(some, device=x.device).T
            times = library[trial], queries[trial]
            inputs = [make(series, each) for make in (sources, targets) for each in times]
            scores = ccm._PairwiseCCM__cuda_scores(
                cuda_simplex, *inputs, *times, nbrs_num, [library.shape[1]], exclusion_window, metric, "auto",
                required=False, held=held)
            if scores is None:
                return None
            scores = scores.view(n_targets, len(some), c).transpose(0, 1).cpu().numpy()
            np.add.at(output, [series for series, _ in some], scores)
            first += together
            continue
        except RuntimeError as error:
            if not is_oom_error(error) or together == 1:
                raise
        inputs = scores = None  # out of the handler, where the tensors of the failed batch are gone
        torch.cuda.empty_cache()
        together = -(-together // 2)
    return (output / trials).astype(np.float32)


@torch.inference_mode()
def paired_embedding_scores(
    ccm, x, y, *, E_range, tau_range, tp_range, library_size, sample_size,
    exclusion_window, trials, seed, series_batch_size, batch_size,
    nbrs_num=None, subtract_global=False, metric="corr",
):
    """Return [series, horizon, tau, E], or None if this call is not covered.

    Only the float32 simplex path calls this helper. The compiled kernels score
    where they apply. PyTorch covers the other calls with metric="corr" whose
    resident grid fits the memory budget. It keeps the original grid-wide
    padding and neighbor count to preserve tie behavior.
    Sampling uses the same common suffix and device RNG as score_matrix.
    """
    device = ccm.device
    n_time, n_series = x.shape
    grid = np.array([(e, tau) for tau in tau_range for e in E_range])
    E, tau = grid.T
    g, width, horizons_count = len(grid), int(E.max()), len(tp_range)
    max_lag = int(((E - 1) * tau).max())
    common_len = n_time - int(max(tp_range)) - max_lag
    L, S = library_size, sample_size
    counts = E + 1 if nbrs_num is None else np.asarray(nbrs_num)
    if counts.ndim == 0:
        counts = np.full(g, counts.item())
    if (counts.shape != (g,) or counts.dtype.kind not in "iu" or np.any(counts < 1)):
        raise ValueError("nbrs_num must be a positive integer or one positive integer per (tau, E) candidate.")
    k_max = int(counts.max())
    if L < k_max:
        raise ValueError("library_size must provide at least the requested number of neighbors.")

    # E = 1 embeds x(t) for every tau, so those candidates repeat one neighbor
    # search. Search each distinct (E, lags, neighbor count) once, and expand
    # the predictions back to the grid before scoring so the metric reductions,
    # and with them the scores, keep their bits.
    key = np.stack([E, np.where(E > 1, tau, 0), counts], axis=1)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    slot = np.empty_like(order)
    slot[order] = np.arange(len(order))
    to_grid = torch.as_tensor(slot[inverse.reshape(-1)], device=device)
    E, tau, counts = E[first[order]], tau[first[order]], counts[first[order]]
    c = len(order)

    columns = np.arange(width)
    valid_np = columns[None, :] < E[:, None]
    offsets = torch.as_tensor(np.where(
        valid_np, (columns[None, :] - E[:, None] + 1) * tau[:, None], 0), device=device)
    valid = torch.as_tensor(valid_np, device=device)
    horizons = torch.as_tensor(tp_range, device=device)
    neighbors_per_candidate = torch.as_tensor(counts, device=device)
    # Draw once per trial so changing batch sizes cannot change the experiment.
    trial_indices = []
    for trial in range(trials):
        lib_gen = sample_gen = None
        if seed is not None:
            lib_gen = torch.Generator(device=device).manual_seed(int(seed) + trial)
            sample_gen = torch.Generator(device=device).manual_seed(int(seed) + trial + 1)
        lib = torch.randperm(common_len, device=device, generator=lib_gen)[:L].clone()
        sample = torch.randperm(common_len, device=device, generator=sample_gen)[:S].clone()
        trial_indices.append((lib, sample))

    def centred(block):
        # Remove each series' mean before the cast: float32 distances and
        # correlation sums cancel when it is large against the spread, and
        # scores do not depend on it.
        block = np.ascontiguousarray(block.T)
        if not np.issubdtype(block.dtype, np.floating):
            block = block.astype(np.float64)
        return torch.as_tensor(block - column_shift(block, axis=1), device=device, dtype=ccm.dtype)

    if not subtract_global and ccm._PairwiseCCM__use_fused_kernel(
            "auto", method="simplex", metric=metric, library_sizes=[L], sample_size=S, neighbor_search="auto",
            x_dims=E, nbrs_num=neighbors_per_candidate):
        if 32 * (L + S) * (c * width + horizons_count) > ccm.memory_budget_gb * 1024**3:
            return None  # score_matrix takes the candidates of a series in batches
        found = _kernel_scores(
            ccm, centred(x), None if y is x else centred(y), trial_indices, max_lag, offsets, valid, horizons,
            E, neighbors_per_candidate, exclusion_window, metric)
        if found is not None:
            return found[:, :, to_grid.cpu().numpy()].reshape(n_series, horizons_count, len(tau_range), len(E_range))
    if metric != "corr":
        return None

    # Conservative working-set estimate: raw inputs, sampled library and its
    # augmented operand, query vectors, distance/topk scratch, gathers, and
    # metric intermediates. Like the core's budget this is an estimate, not a
    # device allocation cap. Fall back if even one resident grid cannot fit.
    budget = int(ccm.memory_budget_gb * 1024**3 * 0.7)
    raw_bytes = 4 * (len(x) + len(y))
    fixed_bytes = raw_bytes + g * (4 * L * (2 * width + 2) + 64 * horizons_count)
    query_bytes = g * (8 * L + 8 * width + k_max * (32 + 4 * horizons_count)
                       + 64 * horizons_count)
    if subtract_global:
        fixed_bytes += g * (4 * L * (2 * width + 1 + horizons_count)
                           + 4 * (width + 1) * (width + 1 + 3 * horizons_count)
                           + 64 * horizons_count)
        fixed_bytes += 4 * S * horizons_count
        query_bytes += g * (4 * (width + 1) + 64 * horizons_count)
    if fixed_bytes + query_bytes > budget:
        return None
    requested_queries = S if batch_size in (None, "auto") else min(S, batch_size)
    if series_batch_size == "auto":
        series_chunk = min(n_series, max(1, budget // (
            fixed_bytes + requested_queries * query_bytes)))
    else:
        series_chunk = n_series if series_batch_size is None else min(n_series, series_batch_size)
    if batch_size == "auto":
        query_chunk = min(S, max(1, (budget // series_chunk - fixed_bytes) // query_bytes))
    else:
        query_chunk = requested_queries
    ccm.logger.info("Embedding search batches: series=%d queries=%d candidates=%d",
                    series_chunk, query_chunk, g)
    # A previous larger call may have left scratch buffers exceeding this plan.
    retained = sum(t.numel() * t.element_size() for t in ccm._nbr_workspace.values())
    if retained > budget // 4:
        ccm._release_nbr_workspace()

    output = np.empty((n_series, horizons_count, g), dtype=np.float32)
    for start in range(0, n_series, series_chunk):
        stop = min(start + series_chunk, n_series)
        raw_x = centred(x[:, start:stop])
        raw_y = raw_x if y is x else centred(y[:, start:stop])
        n = stop - start
        k = neighbors_per_candidate.repeat(n)
        series_offsets = torch.arange(n, device=device)[:, None, None, None] * L
        total = torch.zeros((n, horizons_count, g), device=device, dtype=ccm.compute_dtype)
        if subtract_global:
            dimensions = np.tile(E, n)
            groups = [(int(e), torch.as_tensor(np.flatnonzero(dimensions == e), device=device))
                      for e in np.unique(E)]

        def sampled(times):
            a = raw_x[:, times[None, :, None] + offsets[:, None, :]]
            # Invalid padding must be zero even for non-finite input values.
            a.masked_fill_(~valid[None, :, None, :], 0)
            return a.reshape(n * c, len(times), width).contiguous()

        for lib_indices, sample_indices in trial_indices:
            lib_t = lib_indices + max_lag
            X_lib = sampled(lib_t)
            lib_index = ccm._prepare_nbr_library(X_lib)
            target_lib = raw_y[:, lib_t[:, None] + horizons[None, :]].contiguous()
            state = stream_metric_state_init("corr", 1, horizons_count, n * g,
                device=device, dtype=ccm.compute_dtype, shared_target=False)
            if subtract_global:
                beta, scalar_rows = _global_coefficients(ccm, X_lib, target_lib, c, groups)
                # Preserve the original reduction layout per series. This is
                # significant for nearly constant global predictions on CUDA.
                global_states = [stream_metric_state_init("corr", 1, horizons_count, g,
                    device=device, dtype=ccm.compute_dtype, shared_target=False) for _ in range(n)]
                global_targets = raw_y[:, (sample_indices + max_lag)[:, None]
                                       + horizons[None, :]].transpose(1, 2).contiguous()
            for q0 in range(0, S, query_chunk):
                sample_idx = sample_indices[q0:q0 + query_chunk]
                sample_t = sample_idx + max_lag
                q = len(sample_idx)
                X_sample = sampled(sample_t)
                weights, indices = ccm._PairwiseCCM__get_nbrs_indices_with_weights(
                    X_lib, X_sample, k, k_max, lib_indices, sample_idx,
                    exclusion_window, lib_index=lib_index)
                adjusted = indices.reshape(n, c, q, k_max) + series_offsets
                targets = torch.index_select(target_lib.reshape(n * L, horizons_count),
                                             0, adjusted.reshape(-1))
                pred = torch.bmm(weights.reshape(n * c * q, 1, k_max),
                                 targets.reshape(n * c * q, k_max, horizons_count))
                pred = pred.reshape(n, c, q, horizons_count).index_select(1, to_grid)
                pred = pred.reshape(n * g, q, horizons_count).permute(1, 2, 0).unsqueeze(1).contiguous()
                truth = raw_y[:, sample_t[:, None] + horizons[None, :]]
                observed = truth[:, None].expand(n, g, q, horizons_count).reshape(
                    n * g, q, horizons_count).permute(1, 2, 0).unsqueeze(1).contiguous()
                stream_metric_state_update("corr", state, pred, observed)
                if subtract_global:
                    design = torch.cat([torch.ones_like(X_sample[..., :1]), X_sample], dim=-1)
                    global_pred = torch.bmm(design, beta)
                    for row, width_i, scalar_beta in scalar_rows:
                        global_pred[row] = design[row, :, :width_i + 1].contiguous() @ scalar_beta
                    global_pred = global_pred.reshape(n, c, q, horizons_count).index_select(1, to_grid)
                    for i, global_state in enumerate(global_states):
                        A = global_pred[i].permute(1, 2, 0).unsqueeze(1).contiguous()
                        B = global_targets[i, :, q0:q0 + q].unsqueeze(-1).permute(
                            1, 2, 0).unsqueeze(-1).expand(q, 1, horizons_count, g)
                        stream_metric_state_update("corr", global_state, A, B)
                    del A, B
                    del design, global_pred
                del X_sample, weights, indices, adjusted, targets, pred, truth, observed
            score = stream_metric_state_finalize("corr", state)
            if subtract_global:
                score -= torch.cat([stream_metric_state_finalize("corr", s)
                                    for s in global_states], dim=-1)
                del beta, scalar_rows, global_states, global_targets
            total += score[0].reshape(
                horizons_count, n, g).permute(1, 0, 2)
            del X_lib, lib_index, target_lib, state
        output[start:stop] = (total / trials).cpu().numpy()
    return output.reshape(n_series, horizons_count, len(tau_range), len(E_range))
