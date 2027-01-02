"""
Surrogate tests on the GPU: random-phase surrogates of the targets are made,
scored and counted there, and only the counts come back.

Surrogates change the targets and nothing else. The neighbors of a source are
therefore searched once in each library, and all libraries then predict the same
surrogates together.
"""
import numpy as np
import torch

from ..utils.runtime import format_bytes, is_oom_error
from .batches import _MIN_ALLOWANCE, _SUMMED, MAX_GRID, free_bytes, load_program
from .program import max_shared_bytes
from .simplex import (
    _COLLECTED, _COLUMNS, _PREDICT_BLOCK, _PREDICT_BLOCKS, _RUN, _SEARCH_BLOCK, _SHARED_BLOCK, _SHARED_FROM)
from ..utils.metrics import KERNEL_KEEPS

_QUERIES = 2  # per thread of `search`


def totals(load, n_x, width, targets, spectrum, length, first_row, libraries, nbrs_num, exclusion_window, metric,
           lower_is_better, n_surrogates, seed, *, budget_bytes, device, logger, advance):
    """
    Observed scores, [library][target][source], and what the test needs to know
    about the surrogates, [statistic][value][target][source]. The statistics are
    the score with the first library and, if there are others, its difference to
    the mean of theirs. The values are the number of surrogates that are at least
    as good as the target, the sum and the sum of squares. None if some query has
    no usable neighbor.

    `load(x0, x1)` gives these sources as a centred float32 tensor on the GPU,
    [source][time][width], and every time is a query. `targets` are centred NumPy
    columns, [time][target], where the one for a source's time t is in row
    `first_row` + t. `spectrum` is their real Fourier transform. `libraries` are
    index tensors of times.
    """
    with torch.cuda.device(device):
        return _Test(load, n_x, width, targets, spectrum, length, first_row, libraries, nbrs_num, exclusion_window,
                     metric, lower_is_better, n_surrogates, seed, budget_bytes, device, logger, advance).run()


class _Test:
    def __init__(self, load, n_x, width, targets, spectrum, length, first_row, libraries, nbrs_num, exclusion_window,
                 metric, lower_is_better, n_surrogates, seed, budget_bytes, device, logger, advance):
        self.load, self.n_x, self.width, self.device = load, n_x, width, device
        self.logger, self.advance = logger, advance
        self.targets, self.spectrum = targets, spectrum
        (self.length, self.n_y), self.n_q = targets.shape, length
        self.libraries, self.nbrs = libraries, nbrs_num.int()
        self.exclusion = -1 if exclusion_window is None else max(-1, min(int(np.floor(exclusion_window)), 2**31 - 1))
        self.metric, self.lower_is_better = metric, int(lower_is_better)
        self.n_surrogates, self.seed = n_surrogates, seed

        self.k = int(nbrs_num.max())
        self.k_even = self.k + self.k % 2
        keep, self.n_sums = KERNEL_KEEPS[metric]
        self.program = load_program("keep.cu", "simplex.cu", KEEP=keep, E=width, K=self.k, QT=_QUERIES, SPLIT=1,
                                    CAP=_COLLECTED)
        self.maker = load_program("surrogates.cu")

        # Libraries share their targets: the times that any of them uses.
        used, places = torch.unique(torch.cat(libraries), return_inverse=True)
        self.places = places.int().split([len(library) for library in libraries])
        self.query_rows = torch.arange(first_row, first_row + length, device=device)
        self.library_rows = used + first_row
        self.queries_are_library = len(used) == length

        allowance = 0.9 * budget_bytes
        self.allowance = int(min(allowance, 0.8 * free_bytes(device, allowance / 0.8)))
        fit = max_shared_bytes(device.index) // (32 * len(used))
        self.shared_lanes = next((lanes for lanes in (4, 2, 1) if lanes <= fit), 0)
        self.failed = torch.zeros(1, dtype=torch.int32, device=device)
        self.observed = np.empty((len(libraries), self.n_y, n_x), np.float32)
        self.totals = np.empty((min(2, len(libraries)), 3, self.n_y, n_x))

    def run(self):
        x0 = 0
        while x0 < self.n_x:
            n_x = self._sources(x0)
            try:
                table, shared = self._neighbors(x0, n_x)
                y0 = 0
                while y0 < self.n_y:
                    y0 = self._test_targets(table, shared, x0, n_x, y0)
                x0 += n_x
                del table
                if self.failed.item():
                    return None
                continue
            except RuntimeError as error:
                if not is_oom_error(error) or self.allowance <= _MIN_ALLOWANCE:
                    raise
            # Out of the handler, where the tensors of the failed batch are gone.
            table = None
            self._use_less(x0)
        return self.observed, self.totals

    def _use_less(self, x0):
        self.allowance = max(_MIN_ALLOWANCE, self.allowance // 2)
        torch.cuda.empty_cache()
        self.logger.info("GPU memory ran out at source %d; going on with batches of %s",
                         x0, format_bytes(self.allowance))

    # What things take, in bytes.
    def _source_bytes(self):  # its neighbors, twice as they are laid out anew, and its points
        return 16 * len(self.libraries) * self.n_q * self.k_even + 12 * self.n_q * self.width

    def _column_bytes(self):  # a surrogate: its spectrum with room for the transform, its values, and their sums
        return 24 * (self.length // 2 + 1) + 4 * self.length + 20 * self.n_q + 4 * len(self.library_rows)

    def _pair_bytes(self):  # a source and a surrogate: sums and scores
        return len(self.libraries) * (8 * self.n_sums + 4)

    _TOTALS = 48  # bytes for a source and a target

    def _columns(self, n_x):
        """Surrogates that fit next to the neighbors of this many sources, if each is of another target."""
        rest = self.allowance - n_x * self._source_bytes()
        return int(rest // (self._column_bytes() + n_x * (self._pair_bytes() + self._TOTALS)))

    def _sources(self, x0):
        """How many sources to test at once: all, if that leaves room for a good number of surrogates."""
        n_x = min(self.n_x - x0, MAX_GRID // len(self.libraries))
        while n_x > 1 and self._columns(n_x) < min(4096, self.n_y * self.n_surrogates):
            n_x = -(-n_x // 2)
        return n_x

    def _plan(self, n_x, y0):
        """(targets, surrogates of each) to handle at once."""
        most = max(1, min(self._columns(n_x), _COLUMNS * MAX_GRID // 2))
        n_y = self.n_y - y0
        if most < n_y:
            return most, 1
        rest = self.allowance - n_x * self._source_bytes() - n_x * n_y * self._TOTALS
        columns = min(rest // (self._column_bytes() + n_x * self._pair_bytes()), _COLUMNS * MAX_GRID // 2)
        return n_y, int(max(1, min(self.n_surrogates, columns // n_y)))

    def _neighbors(self, x0, n_x):
        """The neighbors of every query in each library, laid out for `predict_shared` if the second result says so."""
        n_q, n_libs = self.n_q, len(self.libraries)
        points = self.load(x0, x0 + n_x)
        table = torch.empty((n_libs, n_x, n_q, self.k_even, 2), device=self.device)
        every = torch.arange(n_x, dtype=torch.int32, device=self.device)
        query_time = torch.arange(n_q, dtype=torch.int32, device=self.device)
        queries_per_block = _SEARCH_BLOCK * _QUERIES
        for found, library, places in zip(table, self.libraries, self.places):
            n_fours = -(-len(library) // 4)  # the kernel reads four points at a time; NaN is never selected
            rows = points.new_full((n_x, 4 * n_fours, self.width), float("nan"))
            rows[:, :len(library)] = points[:, library]
            times = query_time.new_full((4 * n_fours,), -1)
            times[:len(library)] = library.int()
            self.program.launch(
                "search", (-(-n_q // queries_per_block), n_x), _SEARCH_BLOCK,
                rows.view(n_x, n_fours, 4, self.width).mT.contiguous(), every, points, times, query_time,
                self.nbrs[x0:x0 + n_x].contiguous(), torch.tensor([n_fours], dtype=torch.int32, device=self.device),
                found, self.failed, n_fours, 1, n_x, n_q, self.k_even, self.exclusion, 0, n_x,
                shared=8 * _QUERIES * _SEARCH_BLOCK * _COLLECTED)
            row = found.view(torch.int32)[..., 1]  # in the library; from here on, among the times that are used
            for part in row.split(max(1, (1 << 22) // (n_q * self.k_even))):
                part.copy_(places[part.long().clamp_(0, len(library) - 1)])
        del points, rows

        rows, lanes = n_libs * n_x, self.shared_lanes
        table = table.view(rows, n_q, self.k_even, 2)
        block = _SHARED_BLOCK // lanes if lanes else 1
        columns = self._columns(n_x)
        columns = min(columns, self.n_y * self.n_surrogates)
        shared = (lanes and rows >= 0.7 * block * -(-rows // block) and rows * columns >= _SHARED_FROM * _COLUMNS
                  and self.program.max_threads("predict_shared") >= _SHARED_BLOCK)
        return (table.permute(1, 2, 0, 3).contiguous() if shared else table), shared

    def _test_targets(self, table, shared, x0, n_x, y0):
        """Test the next targets, as many as fit, on these sources, and return where to go on."""
        n_y, n_sets = self._plan(n_x, y0)
        y1, x1 = y0 + n_y, x0 + n_x
        self.logger.debug("Surrogate batch: sources [%d:%d), targets [%d:%d), %d surrogates at once",
                          x0, x1, y0, y1, n_sets)
        nbrs = self.nbrs[x0:x1].repeat(len(self.libraries))
        columns = torch.from_numpy(self.targets[:, y0:y1].astype(np.float32)).to(self.device)
        observed = self._scores(table, shared, nbrs, columns)
        del columns
        spectrum = torch.from_numpy(self.spectrum[:, y0:y1].T.astype(np.complex64, order="C")).to(self.device)
        totals = torch.zeros((*self.totals.shape[:2], n_y, n_x), dtype=torch.float64, device=self.device)
        done = 0
        while done < self.n_surrogates:
            now = min(n_sets, self.n_surrogates - done)
            try:
                scores = self._scores(table, shared, nbrs, self._surrogates(spectrum, y0, done, now))
                self.maker.launch("tally", (-(-n_y * n_x // 256),), 256, scores, observed, totals,
                                  now, n_y, len(self.libraries), n_x, self.lower_is_better)
                del scores
                done += now
                self.advance(now * n_y * n_x)
                continue
            except RuntimeError as error:
                if not is_oom_error(error) or n_sets == 1:
                    raise
            self._use_less(x0)
            n_sets = -(-n_sets // 2)
        self.observed[:, y0:y1, x0:x1] = observed.view(n_y, -1, n_x).transpose(0, 1).cpu().numpy()
        self.totals[:, :, y0:y1, x0:x1] = totals.cpu().numpy()
        return y1

    def _surrogates(self, spectrum, y0, first, count):
        """Surrogates [first, first + count) of the targets that these spectra belong to: [time][surrogate * target]."""
        n_y, n_f = spectrum.shape
        made = torch.empty((count * n_y, n_f), dtype=torch.complex64, device=self.device)
        self.maker.launch("surrogates", (-(-len(made) * -(-n_f // 4) // 256),), 256, spectrum, made,
                          self.length, n_f, n_y, y0, count, first, self.seed & 0xFFFFFFFF, self.seed >> 32)
        return torch.fft.irfft(made, n=self.length, dim=1).T

    def _scores(self, table, shared, nbrs, targets):
        """Scores [target][library * source] of these targets, [time][target]."""
        columns, rows, n_q = targets.shape[1], len(nbrs), self.n_q
        stride = -(-columns // 32) * 32

        def laid_out(times):
            out = torch.zeros((len(times), stride), device=self.device)
            out[:, :columns] = targets.index_select(0, times)
            return out

        y_query = laid_out(self.query_rows)
        y_lib = y_query if self.queries_are_library else laid_out(self.library_rows)
        del targets
        mean = y_query.mean(0, dtype=torch.float64).float()
        rest = y_query - mean
        truth = torch.stack([rest.sum(0, dtype=torch.float64), rest.square_().sum(0, dtype=torch.float64)])
        truth = truth[:, :columns].contiguous()
        del rest

        # More blocks than sources and targets give: split the queries, in whole sums.
        lanes = self.shared_lanes if shared else next(n for n in (1, 2, 4, 8, 16) if n == 16 or 4 * n >= columns)
        if shared:
            tiles, groups, blocks = -(-columns // (8 * lanes)), -(-rows * lanes // _SHARED_BLOCK), 1024
        else:
            tiles, groups, blocks = -(-columns // _COLUMNS), -(-rows * lanes // _PREDICT_BLOCK), _PREDICT_BLOCKS
        room = self.allowance // (32 * self.n_sums * rows * columns)
        parts = max(1, min(-(-n_q // _RUN), -(-blocks // (tiles * groups)), room))
        part = -(-n_q // (parts * _RUN)) * _RUN
        parts = -(-n_q // part)
        sums = torch.empty((parts, self.n_sums, rows, columns), dtype=torch.float64, device=self.device)
        arguments = (y_lib, y_query, mean, sums, rows, n_q, columns, stride, self.k_even, part, lanes)
        if shared:
            self.program.launch("predict_shared", (tiles, parts, groups), _SHARED_BLOCK, table, *arguments, len(y_lib),
                                shared=32 * lanes * len(y_lib))
        else:
            self.program.launch("predict", (groups, tiles, parts), _PREDICT_BLOCK, table, nbrs, *arguments,
                                n_q, 0, len(y_lib), rows, rows)
        scores = torch.empty((columns, rows), device=self.device)
        self.program.launch("finish", (-(-scores.numel() // 256),), 256, sums, truth, scores,
                            parts, rows, columns, 1, n_q, _SUMMED.index(self.metric), rows, rows)
        return scores
