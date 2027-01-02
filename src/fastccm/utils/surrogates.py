"""Random-phase surrogates, and testing with them where the CUDA kernels do not apply."""
import numpy as np
import torch
from scipy.fft import irfft

from .fused_scores import side_by_side

LOWER_IS_BETTER = ("mse", "rmse", "mae")
_WORTH_A_THREAD = 1 << 14  # values of a surrogate set


def columns_by_length(Y_emb):
    """
    Every column of the targets, grouped by length: a list of the series and the
    dimensions they come from, each one array, and the columns, [time][column].
    """
    groups = {}
    for i, series in enumerate(Y_emb):
        if isinstance(series, torch.Tensor):
            series = series.detach().cpu().numpy()
        series = np.asarray(series, dtype=np.float64)
        groups.setdefault(len(series), []).append((i, series))
    return [(np.concatenate([np.full(series.shape[1], i) for i, series in group]),
             np.concatenate([np.arange(series.shape[1]) for _, series in group]),
             np.concatenate([series for _, series in group], axis=1)) for group in groups.values()]


def phase_surrogates(spectrum, length, seed, first, stop):
    """
    The surrogates [first, stop) of every target as [surrogate][target][time],
    from the complex64 spectra [target][frequency]. Like the amplitudes, the phase
    of the highest frequency of an even length is kept: it has only two values.
    """
    n_y, n_random = len(spectrum), (length - 1) // 2
    made = np.empty((stop - first, n_y, length), dtype=np.float32)

    def make(number):
        angles = np.random.default_rng([seed, length, number]).random((n_y, n_random), dtype=np.float32)
        angles *= np.float32(2 * np.pi)
        turns = np.empty(angles.shape, dtype=np.complex64)
        turns.real, turns.imag = np.cos(angles), np.sin(angles)
        values = spectrum.copy()
        values[:, 1:n_random + 1] *= turns
        made[number - first] = irfft(values, n=length, axis=1)

    if n_y * length >= _WORTH_A_THREAD:
        side_by_side(make, range(first, stop))
    else:
        for number in range(first, stop):
            make(number)
    return made


def totals(score, columns, spectrum, n_x, n_stats, lower_is_better, n_surrogates, seed, together, advance):
    """
    What `totals` in cuda/surrogates.py returns, with `score` for the scores:
    from targets as [target][time] to [library][target][source].
    """
    def statistics(targets):
        scores = score(targets)
        found = [scores[0]]
        if n_stats == 2:
            found.append(scores[0] - scores[1:].mean(0))
        return scores, np.stack(found)

    length, n_y = columns.shape
    spectrum = spectrum.T.astype(np.complex64, order="C")
    observed, seen = statistics(columns.T)
    result = np.zeros((n_stats, 3, n_y, n_x))
    for first in range(0, n_surrogates, together):
        stop = min(n_surrogates, first + together)
        made = phase_surrogates(spectrum, length, seed, first, stop)
        _, found = statistics(made.reshape(-1, length))
        found = found.reshape(n_stats, stop - first, n_y, n_x)
        worse = found > seen[:, None] if lower_is_better else found < seen[:, None]
        result[:, 0] += (~worse).sum(1)  # a NaN counts, to be on the safe side
        result[:, 1] += found.sum(1, dtype=np.float64)
        result[:, 2] += np.square(found, dtype=np.float64).sum(1)
        advance((stop - first) * n_y * n_x)
    return observed, result
